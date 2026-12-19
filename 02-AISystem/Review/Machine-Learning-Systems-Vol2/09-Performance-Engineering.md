# 第 9 章：Performance Engineering｜从性能诊断到优化闭环

本笔记解释如何从实际运行瓶颈选择量化、融合、编译、算法变化和通信重叠，并将优化结果放回延迟、质量、容量与成本约束中检验。来源为 Machine Learning Systems, Volume II 的 `EPUB/text/ch020.xhtml`，并吸收 `ch019.xhtml` 的 **Deployment-at-Scale Principles** 导言。以下引文按原节名定位，数据与案例均限定为原书 2026-07-03 版本，未在本机或 GPU 集群上复现；不将原书示例阈值、工具行为和速度比视为当前通用保证。

## 1. 部署阶段的目标与性能预算

训练阶段关注有限数据上的吞吐与收敛，生产部署面对持续到达、长度不同、具有用户时限的请求。导言强调低 batch 的 dense Transformer decode 往往由权重读取带宽限制，batch 增大能摊薄权重流量，但 KV cache 与用户延迟随后成为限制；长期高流量推理的累计成本可能超过一次训练，因此推理优化具有生命周期价值。书中的 10—100 倍是情景化的数量级判断，取决于请求量、产品寿命、模型大小与再训练频率，不是所有模型的固定规律。

导言还用 two-choice routing 连接局部性能与集群负载：在理想 balls-into-bins 模型中，从两个随机副本选较空闲者可以显著降低最大负载。这个数学结果依赖模型假设，不直接等于任意有状态、异构且存在缓存亲和性的推理系统都能取得同样的 p99 改善。设备计算、请求调度和服务经济性共同约束最终结果，不能只优化一个 kernel 然后推断整套系统已经优化。

> The memory wall is one term in a larger budget.

内存墙只是更大性能预算中的一项。——原节：The Memory Wall and Roofline Diagnosis / The iron law of ML performance。

原书把执行时间分解为数据搬运、计算与延迟开销：

$$
T=\frac{D_{\mathrm{vol}}}{\mathrm{BW}}
+\frac{O}{R_{\mathrm{peak}}\eta_{\mathrm{hw}}}
+L_{\mathrm{lat}}.
$$

其中 $D_{\mathrm{vol}}$ 是所选层级实际搬运字节量，$\mathrm{BW}$ 为该路径的有效带宽，$O$ 为运算量，$R_{\mathrm{peak}}$ 为选定精度下峰值计算率，$\eta_{\mathrm{hw}}$ 为实现效率，$L_{\mathrm{lat}}$ 表示未计入前两项的启动、同步等固定开销。加法形式描述未隐藏成本的预算；如果计算和数据搬运充分重叠，可以用 $\max(O/(R_{\mathrm{peak}}\eta_{\mathrm{hw}}),D_{\mathrm{vol}}/\mathrm{BW})+L_{\mathrm{lat}}$ 近似。两种表达的假设不同，不能在一个实测结果上任意选择更好看的公式。

## 2. Roofline 先确定受限资源，再选择优化手段

> The performance engineering challenge reduces to a data placement problem: keep the data that the compute units need in the fastest memory that can hold it.

性能工程问题可以归结为数据放置问题：让计算单元需要的数据尽可能停留在能够容纳它的最快存储中。——原节：The Memory Wall and Roofline Diagnosis / The GPU memory hierarchy。

寄存器、shared memory、L2 和 HBM 在容量、带宽与访问成本之间形成层次。扩大 tile 能增加数据复用，却也提高寄存器和 shared-memory 用量，可能减少驻留 block、引起 spill 或降低 occupancy。因而“尽量使用 SRAM”需要明确 tile 大小、访存合并和并行度的条件，不是无上限地把更多中间结果放进寄存器。原书的存储能耗数量级用于说明距离和数据移动成本，并不是按每次程序级访存可直接累加的实测 GPU 功耗模型。

令 arithmetic intensity 为 $I=O/D$，roofline 给出的理想上界是：

$$
P_{\mathrm{achievable}}\leq\min(R_{\mathrm{peak}},\mathrm{BW}\cdot I),\qquad
I_{\mathrm{ridge}}=\frac{R_{\mathrm{peak}}}{\mathrm{BW}}.
$$

比较前必须一致地选择精度、稀疏或稠密峰值、计数的 FLOP 定义和 HBM 或其他存储层级的流量。位于斜线侧说明带宽可能是限制，位于平台侧说明计算可能受限，但远离两条上界还可能由小矩阵、启动、依赖、访存不规则、低 occupancy 或通信导致。原章的诊断顺序是先排除 CPU、输入、I/O 和跨设备通信，再分类剩余的设备计算，避免将所有 GPU 不满载都解释成 HBM 问题。

训练的大矩阵常有较高复用，低 batch decode 的权重读取则难以摊薄；因此 MFU 对训练更有解释力，memory bandwidth utilization 对带宽受限的 decode 更有解释力。两张 HBM 带宽相近的 GPU 可能在这种特定场景中性能接近，但不能据此断言实际 LLM 推理表现必然相同，因为 cache、kernel、通信、量化支持、功耗与容量也会不同。

## 3. Batch 与 prefill–decode 决定运行区间

> The constraint is memory: each additional request in the batch requires its own KV cache (the per-request store of attention keys and values for every token generated so far), and the total KV cache across all requests must fit in GPU memory alongside the model weights.

约束来自内存：batch 中每增加一个请求，都需要自己的 KV cache，即此前各 token 的 attention key 和 value；所有请求的 KV cache 必须与模型权重一起容纳在 GPU 内存中。——原节：Serving Regimes: Batch Size and Prefill-Decode / Batch size as the universal control knob。

Prefill 同时处理 prompt 中许多 token，形成较大的 GEMM；decode 由于自回归依赖，每个请求每轮通常只生成一个 token，batch 来自多个并发请求。简化权重占主导的密集层模型下，decode 运算量约为 $2PB$，权重字节量约为 $Ps_{\mathrm{param}}$，因此增大 $B$ 能提高权重读取的算术强度。原章给出的 $I_{\mathrm{decode}}(B)=2PB/(Ps_{\mathrm{param}}+Bd_{\mathrm{model}}s_{\mathrm{elem}})$ 是简化预算，不包含完整的长上下文 KV 流量，不能直接用于所有序列长度。

Batch 增大同时带来等待、显存和用户延迟成本。系统应分别测量 TTFT、inter-token latency、整体 tokens/s、并发量与上下文分布；较高吞吐并不意味着每个用户更快。Prefill/decode 的瓶颈也不是永久二分：长上下文 decode 可能由 KV attention 主导，短 prompt、小矩阵 prefill 也可能受启动或带宽限制。针对典型运行区间选择优化，再在整个请求分布上验证，才能避免改善平均值却恶化尾部。

## 4. Fusion、CUDA Graphs 与 FlashAttention

Operator fusion 合并相邻计算以减少 kernel launch 和中间 tensor 的 HBM 往返。Elementwise 链比较容易融合，reduction、GEMM epilogue 与跨算子的融合需要考虑布局和同步。融合可能增加寄存器压力、扩大 kernel 或失去优秀的库实现，因此应比较端到端时间，不能按减少几个 kernel 直接宣布同等倍数加速。CUDA Graphs 则针对重复启动图降低 CPU 提交开销，与算子融合处理的是不同层次的成本。

原书使用固定形状、固定内存地址和重复 decode 图解释 CUDA Graph 的适用情形；工程上常通过 batch buckets、预分配和更新机制适配一定动态性，不能把原章的简化条件解读成所有 graph 使用方式绝对不能修改任何参数。动态长度、条件分支和 MoE 路由需要额外设计，实际能力随 runtime 与框架版本变化。本次未执行图捕获或验证原书代码。

> The original breakthrough was a change in how engineers understood the bottleneck: the constraint on attention was the memory hierarchy, not the matrix multiplication.

最初的突破改变了工程师理解瓶颈的方式：attention 的限制来自存储层次，而不是矩阵乘法本身。——原节：Operator Fusion and Kernel Engineering / FlashAttention: Tiled attention as a system primitive。

标准 attention 若把 $S\times S$ score 与 probability 矩阵物化到 HBM，会产生平方级中间存储和流量。FlashAttention 将 Q、K、V 按块加载，在片上计算局部 score 并维护 running maximum、归一化和加权输出，避免完整物化注意力矩阵。对于已有最大值 $m$、指数和 $\ell$、未归一化输出 $o$ 以及新 score 块 $s$，可以用 $m'=\max(m,\max s)$ 更新：

$$
\ell'=e^{m-m'}\ell+\sum_j e^{s_j-m'},\qquad
o'=e^{m-m'}o+\sum_j e^{s_j-m'}v_j.
$$

最终输出为 $o'/\ell'$，实际实现可以选择不同的等价状态表示。重缩放增加一些算术，换来明显减少的 HBM 流量；浮点舍入可能与标准实现不同，但不是简单丢弃 attention 项的近似算法。标准 dense attention 的计算复杂度仍通常是平方级，降低的是中间存储与 I/O，不能把线性 auxiliary state 混同为总算术复杂度线性。

原书 8K 示例强调 full-layer materialized state 的约 65 倍缩减，并提醒不同图表可能只比较 score workspace 与 running statistics；比较时必须保持 accounting boundary 一致。这个状态大小比不是 kernel latency 比，更不是整个模型加速比，prefill、decode、序列长度和实现版本会改变收益。

## 5. 精度工程改变字节数，也改变计算路径

量化要决定量化对象、粒度、scale、校准数据以及 outlier 处理。Per-tensor scale 简单，却可能被少数大值撑大动态范围；per-channel 或 block-wise scale 以元数据和实现成本换取精度。原书以每 128 个 INT8 值配一个 FP32 scale 说明 scale 元数据约占 3.125%，但真实表示还可能有 zero-point、padding 和布局开销。

| 路径 | 主要机制 | 主要取舍 |
| --- | --- | --- |
| LLM.int8() | 对 outlier 使用混合精度分解 | 保留敏感特征，需要额外路径和运行时支持 |
| GPTQ | 利用近似二阶信息补偿权重量化误差 | 需校准及模型处理，效果依数据与 kernel 支持 |
| AWQ | 利用 activation 信息保护重要权重通道 | 常用于低 bit 权重表示，不能保证所有任务质量不变 |
| SmoothQuant | 在权重和激活之间迁移量化难度 | 面向 W8A8 等路径，需正确的缩放与支持的算子 |
| QAT | 在训练或微调中模拟量化影响 | 可恢复部分质量，增加训练和验证成本 |

> The choice depends on the operational regime.

选择取决于实际运行区间。——原节：Precision Engineering / Weight-only vs. weight-activation quantization。

Weight-only INT4 通常降低权重容量和 HBM 读取流量，部分实现仍在 kernel 中反量化到 FP16 执行计算，因此存储缩小四倍不等于算术吞吐扩大四倍。Weight-activation 量化若匹配硬件低精度矩阵单元，可以同时改变运算吞吐，但对误差和算子覆盖更敏感。PTQ 的成本通常低于重新训练，QAT 则允许模型适应量化误差；具体校准时间和训练资源不能脱离模型与硬件沿用书中示例。

KV cache 量化处理的是随上下文和并发增长的请求状态，GQA 则减少 KV head 数量，两者从不同维度减小 cache。权重量化释放显存后，更大 batch 可能让瓶颈从权重读取转移到 KV、算力或延迟；因此量化结果应包含质量指标、显存峰值、吞吐和尾延迟，而不只是模型文件大小。原书把部分 KV 优化主要归入 decode，工程上还应注意 cache 的写入在 prefill 也发生，不能将其影响机械限制为单一阶段。

## 6. 图编译与算法变换不能脱离负载分布

图编译通常经过捕获或 tracing、图重写、融合、内存生命周期规划、kernel 选择及生成。内存规划能在生命周期不重叠时复用 buffer；训练反向传播需要保留的 activation 与纯前向推理不同，不能直接套用同一复用假设。编译器可以完成很多常见优化，但 Python 控制流、graph break、动态 shape 和 unsupported operator 会使收益分散。

原章比较 torch.compile/TorchInductor 的集成便利性、XLA 的整体图优化与 SPMD 分区，以及 TensorRT 的推理 engine 优化。这里是理解工具职责，而非当前版本的详细使用指南：编译模式、backend、dynamic-shape 支持和 engine 可移植性均有版本边界。特别是 `max-autotune` 属于模式概念，不能把书中的泛称当成任意环境下正确的 backend 参数。Triton 让程序员以 tile 表达访存与计算，有助于实现编译器尚未捕获的融合，但生成 kernel 仍需检查 layout、mask、数值与寄存器资源。

编译收益应扣除编译和 warmup 成本；若模型只运行少量请求，或者输入形状变化导致频繁重新编译，steady-state 加速未必能覆盖准备成本。Speculative decoding 则不是单纯执行同一图更快，而是用低成本 draft 提议多个 token，再由 target 验证以提高每次 target 权重读取产生的有效 token 数。收益取决于 draft 成本、接受率、验证成本及 batch；使用正确接受规则才能保留目标采样分布，随意接受 draft 结果不是等价加速。

MoE 通过每 token 激活少量专家降低 active compute，却引入 routing、专家不均衡、All-to-All 和容量限制。总参数量决定存储压力，active 参数量影响计算，两者必须分开；减少 FLOPs 可能把瓶颈转移到网络或专家利用率。算法变化需要同时验证模型质量与系统成本，而不是仅凭理论运算减少宣布更优。

## 7. 通信重叠、profiling 与舰队级测量

Compute/communication overlap 把准备好的梯度 bucket 或其他数据尽早交给通信路径，让后续独立计算继续执行。理想情况下串行成本 $C+M$ 下降到接近 $\max(C,M)$，但依赖、同步以及 NCCL 对 SM 和 HBM 的占用会使实际结果偏离理想。不同 CUDA stream 提供逻辑并发，不保证物理资源独立；正确的 event 与依赖控制必须先成立，否则“重叠”可能只是读取尚未写完的数据。

> Without measurement, performance engineering degenerates into guesswork.

没有测量，性能工程就会退化为猜测。——原节：System Profiling / Profiling at scale。

测量应从应用层指标向下钻取：先看 tokens/s、TTFT、p99 与显存，再比较各节点和 rank 的通信、等待与负载，随后用时间线识别 launch gap、同步和重叠，最后用 kernel 计数器分析带宽、算力和 occupancy。PyTorch Profiler 适合把全局症状映射到 operator；Nsight Systems 连接 CUDA API、GPU 工作、NCCL 和 NVTX；更细粒度分析用于已经识别出的关键 kernel，避免在全部设备上无限制捕获造成巨大开销。

Warmup 后测量稳态，同时单独报告初始化和编译。Profiler 本身可能改变时序、内存生命周期或采样成本，具体影响取决于配置，因此诊断 trace 与最终性能验证应分开。GPU timeline 连续也不等于高效，可能连续运行低效率 kernel；API 比 GPU kernel 耗时长也需检查是否包含同步等待，而不能只凭条形宽度就断言 CPU 发射能力不足。运行数小时的间歇性 straggler 需要持续轻量指标，短 trace 无法排除。

舰队级效率要使用聚合的有效工作和真实 wall time。单卡高 MFU 可能被通信、数据等待、失败恢复和队列放大后显著侵蚀；扩容回归应在相同模型质量、global batch 或明确调整规则下比较。不同优化的加速不能相加，也不能在重叠消除的同一段时间上重复计功：量化改变运行区间后，下一轮必须重新 profile。

## 8. 70B 案例的可迁移方法

原书以 70B 模型、8 张 GPU、FP16 权重和 eager 基线演示顺序优化：先判断低 batch decode 受权重读取限制，再以 INT4 weight-only 减少流量，然后针对 attention 和 elementwise 使用融合及 FlashAttention，并根据 KV 容量和负载选择 cache 压缩、batch 和 speculation。案例中的特定速度、带宽与质量数字仅属于原书示例，本笔记保留的是诊断逻辑。

例如原书用 draft 与 verification 总耗时 $4+32$ ms、平均有效生成 3.5 token，得到约 10.3 ms/token；分母必须是真正接受并提交的平均 token，不能使用提议数量。负载增加后 verification 可能不再利用闲置算力，speculation 应按成本模型切换，而不是永久开启。最终验收要回到完整请求分布和质量基线，确认改动没有使长 prompt、低接受率场景或 p99 变差。

本章的工程闭环是“确定用户约束与基线—定位当前暴露成本—实施一项可归因改动—重新测量并验证质量—按新瓶颈继续”。最高 TFLOP/s、最短单个 kernel、最小 bit 数和最高 batch 都不是独立的终点；只有满足质量与时限的有效输出才构成可比较的性能结果。

## 原章节覆盖映射

| 原章主要节 | 本笔记对应内容 |
| --- | --- |
| Deployment-at-Scale Principles（导言） | 第 1 节：decode、生命周期成本与路由 |
| The Memory Wall and Roofline Diagnosis | 第 1—2 节：时间预算、存储层次与 roofline |
| Serving Regimes: Batch Size and Prefill-Decode | 第 3 节：运行区间和请求状态 |
| Operator Fusion and Kernel Engineering | 第 4 节：融合、graphs、online softmax |
| Precision Engineering | 第 5 节：量化方法、PTQ/QAT、权重和 cache |
| Graph Compilation；Algorithmic Performance Transformations | 第 6 节：编译、Triton、speculation 和 MoE |
| Communication-Computation Overlap；System Profiling | 第 7 节：重叠、层级诊断和工具边界 |
| Measurement at Scale | 第 7 节：舰队效率与回归 |
| The Optimization Playbook: A 70B LLM Case Study | 第 8 节：优化顺序和适用前提 |
| Fallacies and Pitfalls；Summary | 第 8 节及各技术段的边界说明 |
