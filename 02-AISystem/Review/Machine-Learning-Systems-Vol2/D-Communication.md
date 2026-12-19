# 附录 D：通信成本、流水线气泡与压缩收益计算

本笔记面向学习大规模机器学习系统的工程读者，依据 Machine Learning Systems at Scale, Volume II 原书 整理，版本日期为 2026-07-03，原文内部路径为 `EPUB/text/ch034.xhtml`。正文是章节解读与综合总结，精选重要英文与紧邻中文翻译用于核对术语和论证，并非逐字全译；硬件、价格和性能数字均属于原书案例及假设，不表示当前产品保证。


## 符号统一与单消息模型

本附录把通信问题变成可计算预算，适合在实验前筛选方案，在实验后解释偏差。令 $\alpha$ 为一次消息的固定启动时间，$\beta$ 为单向有效 byte/s 带宽，$n$ 为 point-to-point payload，$N$ 为 collective 参与者数，$M$ 为对应 primitive 语义下的张量大小。很多 HPC 文献以 $\beta$ 表示秒/byte，因此引用其他公式时必须先统一单位，不能只按希腊字母名称拼接。

$$
T(n)=\alpha+\frac n\beta,\qquad n^*=\alpha\beta.
$$

以原书 NDR 假设 $\alpha=5\,\mu s$、$\beta=50$ GB/s，得到 $n^*=250$ KB，使用十进制单位。小于该尺度时启动项更重要，大于时传输项更重要；它是单消息两项相等的位置，不是 ring/tree 两种 collective 算法的交点。原书算法选择表按 $M/n^*$ 给直觉分类可以辅助初筛，但真正算法交点还依赖 $N$ 和算法的轮数、每轮字节。

LogGP 更明确区分端点开销、网络传播与注入能力：$T_{\rm long}(n)\approx o_{\rm send}+L+(n-1)G+o_{\rm recv}$，其中 $G$ 是长消息每 byte gap，$g$ 是相邻消息注入的最小间隔，二者不是同一参数。它适合分析大量细粒度消息和 overlap，提醒我们 NIC/CPU/GPU 的发送能力也有限；α–β 是一阶近似，真实争用、协议切换、缓存与软件路径会让分段拟合更准确。

## 集合操作的时间式与 M 的定义

下表采用原书的理想同速链路模型，忽略归约计算成本、拥塞和软件额外开销，ring 各轮假定全双工收发可并行。$M$ 的含义必须按行理解，特别是 AllGather 输入每 rank 只有 $M/N$，而 AllReduce 输入每 rank 有完整 $M$。

| 操作与实现 | 输入/输出语义 | 理想时间 |
| --- | --- | --- |
| Ring AllReduce | 每 rank 的 $M$ 归约并复制完整结果 | $2(N-1)\alpha+2(N-1)M/(N\beta)$ |
| Ring AllGather | 每 rank $M/N$，得到完整 $M$ | $(N-1)\alpha+(N-1)M/(N\beta)$ |
| Ring ReduceScatter | 每 rank $M$，保留归约结果 $M/N$ | $(N-1)\alpha+(N-1)M/(N\beta)$ |
| 等量配对 AllToAll | 每 rank 向每 peer 发不同 $M/N$ 块 | $(N-1)\alpha+(N-1)M/(N\beta)$ |
| 未分段 Tree Broadcast | root 的 $M$ 沿树广播 | $\log_2N(\alpha+M/\beta)$ |
| 简单 Tree AllReduce | 树归约加广播 | $2\log_2N(\alpha+M/\beta)$ |

AllToAll 与 AllGather 的式子相同不代表物理行为相同。AllToAll 是 personalized exchange，若按直接配对轮次执行且路径无争用才可使用表中估计；物理 ring 上任意目的数据需多跳，不能把原书“Ring AllToAll”名称理解为任意环形布线都能达到相同时间。MoE 的变长和偏斜流量又会让最重 sender/receiver 或切面成为瓶颈，需要用实际 traffic matrix 建模。

同一 ring 模型中 AllGather/ReduceScatter 是 AllReduce 的一半，这只是该算法和忽略本地 reduction 成本的结果，并非不同库调用实测时间必然精确二比一。广播分段、scatter-allgather、递归倍增或硬件多播也会改变带宽项；所有复杂度都必须带上算法名称，而不是把某个时间式当作 primitive 的唯一物理下界。

原书示例 $N=256,M=1$ GB、NDR 50 GB/s、启动 5 μs 时，ring 的带宽项约 39.84 ms、启动项约 2.55 ms，总计 42.39 ms；简单 tree 有八层，约 320.08 ms。这个算例说明大 payload 下完整张量逐层树的带宽代价很大，不表示 NCCL 的所有 tree 实现都比 ring 慢七倍，因为生产实现往往分块、流水或使用双树。

## Ring、Tree、递归减半与层次方案

Ring 使用 $2(N-1)$ 轮但每轮只发 $M/N$，适合带宽主导；简单树使用 $2\log_2N$ 轮却每层携带完整消息，适合小消息。递归减半/倍增用变化的消息大小取得较优字节量和对数轮数，通常先以 $N=2^k$ 讲解，非二次幂扩展需要额外处理，而不是数学上永远不支持。网络路径是否互相争用和每 rank 注入能力决定理论优势能否实现。

把两条近似式相等可得到真正模型内交点：

$$
M_{\rm cross}=\alpha\beta\frac{(N-1)-\log_2N}{\log_2N-(N-1)/N}.
$$

该式适用于相同 $\alpha,\beta$、同质链路、无分块流水的两种教学算法，分母不能为零；$N=2$ 时两者本来等价，不能照式相除。它显示交点不仅是 $\alpha\beta$，还随参与数变化；生产 backend 的算法阈值仍应通过目标 topology 与消息区间 benchmark 确定。

层次 AllReduce 有至少两种常见布局。原附录采用节点内 Reduce 到代表、节点间代表 AllReduce、节点内 Broadcast，减少跨节点参与数和启动轮数，但代表可能只用到一个 NIC。正文第六章的本地 ReduceScatter、各 rail 对 shard AllReduce、本地 AllGather 则可并行使用多个 NIC，分摊每 rail payload。二者不能混为同一个时间式，也不能因每 rail 张量变小就宣称节点跨网总流量等比例下降；选择需比较额外本地步骤与外部注入能力。

## Pipeline Arithmetic：气泡、微批与虚拟阶段

对均匀 stage、理想同步流水线，$p$ 个 stage 和 $m$ 个 microbatch 的气泡比例为：

$$
b_{\rm pipe}=\frac{p-1}{p-1+m}.
$$

它表示所选理想调度中 GPU-time 的空闲比例，隐含每 stage 工作均衡、通信不增加额外空闲等条件。GPipe 与常见非交错 1F1B 的渐近 bubble 可相同，但 1F1B 较早退休激活，显存峰值不同，因此不能由 bubble 一样推断两者执行代价完全一样。

要求 $b\leq20\%$ 可解得 $m\geq4(p-1)$，若严格小于 20% 则要求严格大于，原书用 $m\geq4p$ 作为保守方便规则。$p=8,m=16$ 得约 30.4%，改为 $m=32$ 得约 17.9%。增加微批数需要说明 global batch 是否固定：固定时每个 microbatch 更小，可能降低矩阵效率；不固定时 global batch 改变，需要重新审视学习率与收敛。

交错调度每 GPU 承担 $V$ 个 virtual stages，原书近似为 $b_{\rm interleaved}=(p-1)/(p-1+mV)$。$p=8,m=16,V=4$ 给约 9.9%，相比 30.4% 下降约 3.1 倍，而不是恰好四倍；只有当 microbatch 项远大于填充项，降低比例才接近 $V$。更细阶段增加通信次数和调度复杂性，也要求模型可合理切分，因此公式只估 bubble，不是端到端加速公式。

## Compression Economics：先守住延迟底座，再看收敛

若压缩比例为 $r$，基本预算是：

$$
T_{\rm compressed}=T_{\rm encode}+T_{\rm transfer}(M/r)+T_{\rm decode}.
$$

只有编解码总时间小于压缩前后通信时间之差，才有单次通信收益。若原传输 $T=A+BM$，其中 $A$ 是未改变的启动项，则节省是 $BM(1-1/r)$，不是把整个 $T$ 除以 $r$；原书用 $T(1-1/r)$ 的表格只适用于带宽项远大于启动项。压缩也可能增加 scale、索引和其他 metadata，应按实际 payload 计算 $r$。

沿用 256 rank、1 GB 的 ring 例子，64 倍压缩后带宽项约 0.6226 ms，启动项仍为 2.55 ms，传输约 3.17 ms；加 2 ms codec 得约 5.17 ms，对原 42.39 ms 约 8.2 倍。该比率远小于 64，正说明固定延迟不会随着字节消失。Top-k 实际还涉及不同 rank 非零索引的合并，并不一定继续沿用相同 dense ring，因此例子是理想预算而非任意稀疏实现承诺。

最终目标是 time-to-quality。假设压缩后每步快了，但迭代数增加、质量下降或残差状态变大，总体收益可能为负；如果原通信已被计算覆盖，进一步缩小通信时间也未必改变关键路径。应同时测编码/解码、暴露通信、显存占用和完整质量曲线，并明确是否使用 error feedback。附录提供的是决定是否值得投入实验的算术筛选，不替代数值稳定性与目标硬件验证。


## 重要原文与中英对照

原文定位：**How to Use This Appendix**，`#how-to-use-this-appendix-3`。

> Conventions used here follow the book-wide notation.

本附录采用全书统一的符号约定。

原文定位：**AllToAll**，`#sec-appdx-comm-foundations-alltoall`。

> Although the formula matches AllGather and ReduceScatter in form, the communication pattern is fundamentally different: AllToAll is a personalized exchange (each GPU sends different data to each peer), which makes it harder to overlap with computation and more sensitive to network congestion.

虽然公式形式与 AllGather、ReduceScatter 相同，但通信模式完全不同：AllToAll 是个性化交换，每个 GPU 向各 peer 发送不同数据，因此更难与计算重叠，也更敏感于网络拥塞。

原文定位：**Interleaved scheduling**，`#sec-appdx-comm-foundations-interleaved`。

> Smaller, more frequent transfers improve overlap and reduce idle time, but increase the aggregate latency overhead.

更小且更频繁的传输可以改善重叠并减少空闲时间，但会增加累计启动延迟开销。

原文定位：**The compression equation**，`#sec-appdx-comm-foundations-compression-equation`。

> However, the convergence impact must be validated: Top-k sparsification discards information, and the model may require more iterations to reach the same accuracy, potentially negating the per-iteration speedup.

但是必须验证对收敛的影响：Top-k 稀疏化会丢弃信息，模型可能需要更多迭代达到相同精度，从而抵消每轮的速度提升。

## 章节覆盖映射与证据边界

下表将原书全部主要节映射到本笔记的解释位置；原章中的图表与计算案例按机制归纳，练习题不逐题复制。

| 原书节名（及定位） | 笔记对应主题 |
| --- | --- |
| Purpose（`#purpose-20`） | 符号与单消息模型 |
| How to Use This Appendix（`#how-to-use-this-appendix-3`） | 符号与单消息模型 |
| The α\alpha-β\beta Communication Model（`#sec-appdx-comm-foundations-alpha-beta`） | 符号与单消息模型 |
| Latency-dominated vs. bandwidth-dominated regimes（`#sec-appdx-comm-foundations-regimes`） | 符号与单消息模型 |
| The LogGP model extension（`#sec-appdx-comm-foundations-loggp`） | 符号与单消息模型 |
| Collective Operation Complexity（`#sec-appdx-comm-foundations-collective-complexity`） | 集合操作时间式 |
| AllReduce（`#sec-appdx-comm-foundations-allreduce`） | 集合操作时间式 |
| AllGather（`#sec-appdx-comm-foundations-allgather`） | 集合操作时间式 |
| ReduceScatter（`#sec-appdx-comm-foundations-reducescatter`） | 集合操作时间式 |
| AllToAll（`#sec-appdx-comm-foundations-alltoall`） | 集合操作时间式 |
| Broadcast（`#sec-appdx-comm-foundations-broadcast`） | 集合操作时间式 |
| Collective complexity summary（`#collective-complexity-summary`） | 集合操作时间式 |
| Algorithm Selection（`#sec-appdx-comm-foundations-algorithm-selection`） | 算法与层次方案 |
| Ring vs. tree vs. recursive halving-doubling（`#sec-appdx-comm-foundations-ring-vs-tree`） | 算法与层次方案 |
| Hierarchical AllReduce（`#sec-appdx-comm-foundations-hierarchical`） | 集合操作时间式 |
| Pipeline Arithmetic（`#sec-appdx-comm-foundations-pipeline-arithmetic`） | Pipeline Arithmetic |
| Bubble fraction（`#sec-appdx-comm-foundations-bubble-fraction`） | Pipeline Arithmetic |
| Interleaved scheduling（`#sec-appdx-comm-foundations-interleaved`） | Pipeline Arithmetic |
| Compression Economics（`#sec-appdx-comm-foundations-compression`） | Compression Economics |
| The compression equation（`#sec-appdx-comm-foundations-compression-equation`） | Compression Economics |
| Summary（`#summary-1`） | 集合操作时间式 |

本笔记以本地 EPUB 为事实来源，解释性推导及工程判断已在上下文说明，未运行原书代码、训练作业、硬件基准或故障实验，也未将原书标为 measured 的数据当作本次测量。公式是用于预算和诊断的简化模型，不能替代指定设备、软件版本、输入形状、拓扑及数值精度下的验证；引用中的绝对化表述应连同正文给出的边界阅读。
