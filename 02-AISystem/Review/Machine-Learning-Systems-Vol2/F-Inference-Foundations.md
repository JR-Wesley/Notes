# 附录 F：Inference Foundations｜推理排队与 KV 容量计算

本附录把请求排队、batch 效率和 KV cache 放进统一预算，并标出原书简化公式不能直接用于生产 SLO 保证的地方。来源为 Machine Learning Systems, Volume II 的 `EPUB/text/ch036.xhtml`，原题 **Inference Foundations**。以下引文按原节名定位；数值属于原书 2026-07-03 版本的模型与算例，本次没有部署服务或复现压测。这里的数值复算只核对公式算术，不构成真实性能验证。

## 1. 模型的范围：队列不是 GPU 的完整数字孪生

> Serving performance analysis has two coupled layers.

服务性能分析有两个相互耦合的层次。——原节：Serving performance analysis。

第一层决定请求怎样等待、组成 batch 并被拒绝，第二层决定硬件能容纳多少活跃状态。只根据计算吞吐选 batch，可能触发 KV OOM；只根据显存选最大 batch，可能因等待与服务时长违反 p99。附录的作用是提供初步预算与诊断公式，而不是用一个简化模型替代真实请求分布。

原书用 M/G/c/K 描述 Poisson 到达、一般服务时间、$c$ 个服务器和有限容量。这里的 server 应是能够独立完成请求的逻辑 replica，而不一定是一张物理 GPU：一个 8 卡 TP group 通常只是一个逻辑服务实例。K 的约定也要明确，标准记号常指系统总容量，有些实现则单独规定等待队列长度，两者相差正在服务的请求。容量满时拒绝会改变实际接纳率；计算系统内部的 Little's law 应使用 accepted throughput 而非全部 offered arrivals。

生产流量可能有突发、周期、重试和相关请求，未必满足 Poisson。服务时间又与 prompt、output、batch、cache 命中和 prefill/decode 混排相关，不能简单视为独立于队列状态。有限队列即使负载过高也不会长度无限增长，但会产生更高丢弃与超时；“队列不爆”不等于容量足够或 SLO 满足。

## 2. Batch 服务率与稳定性阈值

令 batch 服务时间满足线性近似：

$$
T_{\mathrm{svc}}(B)=T_{\mathrm{fixed}}+t_{\mathrm{req}}B,
\qquad \mu_{\mathrm{eff}}(B)=\frac{B}{T_{\mathrm{svc}}(B)}.
$$

$T_{\mathrm{fixed}}$ 表示该测量范围的固定开销，$t_{\mathrm{req}}$ 是边际请求成本。随 B 增大，吞吐趋于 $1/t_{\mathrm{req}}$，因此如果到达率已经超过该上限，单纯增加 batch 无法解决问题。模型参数必须由同一模型、精度、硬件与阶段实测拟合，不能把 decode 单步的 $t_{\mathrm{req}}$ 与完整请求 QPS 混用。

对单逻辑 server，负载 $\rho=\lambda T_{\mathrm{svc}}(B)/B$。要求 $\rho\leq\rho_{\mathrm{target}}$ 可得：

$$
B\geq\frac{\lambda T_{\mathrm{fixed}}}
{\rho_{\mathrm{target}}-\lambda t_{\mathrm{req}}},
\qquad \rho_{\mathrm{target}}>\lambda t_{\mathrm{req}}.
$$

选取合法整数 B 并校验设备可执行的 shape。若只要求无限队列的稳定性，应使用严格的 $\rho<1$；恰好等于 1 没有稳定余量。多副本情况下可以先按各副本实际接纳率建模，但分配不均、异构和共享网络仍会使简单平分偏离现实。原书的 0.7—0.8 是可用作起点的 headroom 范围，不是任何服务都必须保留相同比例。

> The effective rate increases with batch size, approaching the asymptotic limit $1/t_{\text{req}}$ as $B \to \infty$.

有效服务率随 batch size 增加，并在 $B\to\infty$ 时趋近渐近上限 $1/t_{\text{req}}$。——原节：Queuing theory for batched inference / The M/G/c/K queue model for GPU serving。

这说明 batch 只能摊薄固定成本，不能无限消除每请求必须完成的工作。实际曲线还可能因 kernel 选择、带宽、缓存和显存限制出现平台甚至下降，因此线性模型只适用于拟合和验证过的范围。

## 3. Batch 形成与等待：原书近似的条件

响应时间可按路径分成排队等待、batch 形成等待与 batch 服务时间，但实现上必须防止同一等待区间重复归类。原书使用 $E[B]\approx\min(B_{\max},\lambda T_{\max})$ 与平均累积延迟约为 $B/(2\lambda)$ 或 $T_{\max}/2$，这些属于流量较平稳时的简化，不是 Poisson 截断随机变量期望的精确表达。

如果 timer 从第一条请求到达开始，该请求已在 batch 内，后续到达才服从时间窗内的 Poisson 计数；$E[\min(B_{\max},1+N)]$ 一般不等于把期望直接放进 min。若必须凑齐固定 B、从第一条请求开始收集且不设 timeout，平均每请求形成等待为 $(B-1)/(2\lambda)$，而非严格的 $B/(2\lambda)$。低流量、小 batch 或 B=1 时，这种差别尤其重要；原书近似在 B=1 仍给出非零凑 batch 延迟，就不能当作精确模型使用。

原书进一步把每 batch 当成 super-request，用 $\lambda_{\mathrm{batch}}=\lambda/B$ 代入 Pollaczek–Khinchine 公式：

$$
E[W]=\frac{\lambda_{\mathrm{batch}}E[T_{\mathrm{svc}}^2]}
{2(1-\rho)}.
$$

该式对符合 M/G/1 前提的 Poisson batch arrivals 有效；但是把原始 Poisson 请求每 B 个合成一个 batch，batch 的间隔通常为 Erlang renewal，已不再是 Poisson。动态 timeout batching 更是状态相关，因此书中的等待公式应标为近似估算而非精确推导。它仍能展示二阶矩和高负载对等待的影响，但生产选型需要符合真实 batch policy 的仿真或测量。

## 4. GPT-3 算例与 p99 的边界

原书设 $\lambda=100$ req/s、$T_{\mathrm{fixed}}=50$ ms、$t_{\mathrm{req}}=0.5$ ms、$\rho_{\mathrm{target}}=0.75$，得 $B_{\min}=5/(0.75-0.05)\approx7.14$，因此满足该余量目标的最小整数是 8。按照书中的近似累积与等待模型，结果如下：

| B | 服务时间 | 有效服务率 | 负载 | 近似平均等待 | 近似形成等待 | 近似平均响应 |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 54 ms | 148.1 req/s | 67.5% | 56.1 ms | 40 ms | 150.1 ms |
| 16 | 58 ms | 275.9 req/s | 36.25% | 16.5 ms | 80 ms | 154.5 ms |
| 32 | 66 ms | 484.8 req/s | 20.625% | 8.6 ms | 160 ms | 234.6 ms |

该表表达 batch 增大会减少排队却增加凑 batch 时间的取舍。原书表注把“低于 8 的 batch 无法稳定”说得过强：稳定性只要求 $B>5/(1-0.05)\approx5.26$，所以 B=6、7 已满足该简单模型的稳定性，只是不满足 75% 负载目标。表中实际列出的 B=1、4 确实不稳定。原书还列平均输出 100 token，但上述表只使用一次简化服务公式，不能把这些响应时间直接当完整 100-token 自回归生成的完成时长。

Little's law $L=\lambda E[T]$ 可检查稳定系统平均在途数。例如 B=16 时 $100\times0.1545=15.45$ 个请求，平均执行中约 $16\times0.3625=5.8$，其余在等待或积累。它是平均量恒等关系，不证明请求到达模型正确，也不提供 p99。平均响应低于 200 ms 并不推出 p99 低于 200 ms。

> For exponential-like response times, P99 is closer to $-\ln(0.01)E[T] \approx 4.6 \cdot E[T]$; use measured percentiles for production sizing.

对于近似指数分布的响应时间，P99 更接近 $-\ln(0.01)E[T]\approx4.6E[T]$；生产容量规划应使用实测分位数。——原节：Decision framework: Batch size selection given SLA / Step 4: Account for tail latency。

原书在同段给出的 $E[T]+2.33\sigma_T$ 是正态分位近似，不是任意 heavy-traffic 队列响应时间的通用保证；排队分布常偏斜，不能因已知均值和标准差就假定正态。指数式 $4.6E[T]$ 也只适用于相应分布。更可靠的过程是拟合服务时间、排除不稳定候选、检查内存，再用实际到达 trace 测各候选的 TTFT/ITL/完成时延分位数，并根据明确目标选择最大吞吐或最低延迟的可行点，两种目标可能得到不同 B。

## 5. KV cache 容量与计算边界

> For serving at scale, this compute saving creates a critical memory-management challenge since KV cache memory can exceed model weights for long contexts.

在大规模服务中，这种计算节省带来了关键的内存管理挑战，因为长上下文的 KV cache 可能超过模型权重本身的大小。——原节：KV cache fundamentals。

Cache 保存历史 token 的 K/V，避免每轮重新计算整个前缀。对 dense attention，一次新增 token 仍需关注历史，因此 attention 随历史长度有线性扫描部分；完整无 cache 前缀重算会引入更大的重复工作。原书使用 $\mathcal{O}(t^2)$ 与 $\mathcal{O}(t)$ 比较的是简化 attention 视角，不能省略权重投影、FFN 和 head dimension 的成本，也不能推广为所有 attention 变体。

原书 $M_{\mathrm{KV}}=2N_LdSBs_{\mathrm{elem}}$ 在 KV 宽度等于 hidden dimension 的标准 MHA 下成立。为避免在 GQA/MQA 上高估，应改写为更一般的：

$$
M_{\mathrm{KV}}=2N_LH_{\mathrm{KV}}d_{\mathrm{head}}SBs_{\mathrm{elem}}.
$$

若请求长度不同，则 $SB$ 改为 $\sum_iS_i$。其中 $H_{\mathrm{KV}}$ 是真正存储的 KV heads，$s_{\mathrm{elem}}$ 是实际 cache 精度；量化 scale、block padding、元数据、并行复制与分片都需额外处理。可用容量还应扣除权重、workspace、runtime 和安全余量。分页减少预留与外部碎片浪费，但不能减少逻辑上必需的 K/V 数量，书中“60%—80% 浪费”只是其选定基线描述。

最终可行 batch 是排队/SLO、KV 容量、实际计算和执行图约束的交集。提高显存利用可能允许更大并发，却增加长上下文 attention 流量和排队；降低 cache 精度可能增加反量化与质量风险。只有把这些条件一起测量，才能从“模型放得下”走到“在目标尾延迟下持续服务得起”。

## 原章节覆盖映射

| 原附录节 | 本笔记对应内容 |
| --- | --- |
| Purpose；How to Use This Appendix；Serving performance analysis | 第 1 节：双层预算与范围 |
| The M/G/c/K queue model for GPU serving | 第 1—2 节：队列记号、服务率和稳定性 |
| Response time analysis；Optimal batch size derivation | 第 2—3 节：阈值、积累与 PK 近似条件 |
| Worked example: GPT-3 serving at 100 QPS | 第 4 节：表格复算、稳定性和工作量单位纠偏 |
| Decision framework；Trade-off curves | 第 4 节：p99、目标函数与可行区 |
| KV cache fundamentals；Summary | 第 5 节：cache 大小、GQA 与联合约束 |
