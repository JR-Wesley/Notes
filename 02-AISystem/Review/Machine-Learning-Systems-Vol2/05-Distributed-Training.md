# 分布式训练：并行策略、收敛与拓扑约束

本笔记面向学习大规模机器学习系统的工程读者，依据 Machine Learning Systems at Scale, Volume II 原书 整理，版本日期为 2026-07-03，原文内部路径为 `EPUB/text/ch015.xhtml`。正文是章节解读与综合总结，精选重要英文与紧邻中文翻译用于核对术语和论证，并非逐字全译；硬件、价格和性能数字均属于原书案例及假设，不表示当前产品保证。


## Distributed ML Principles：为何分布、付出什么代价

前置导言 Distributed ML Principles（`EPUB/text/ch014.xhtml`）把分布式学习定义为将独立加速器协调成一致优化过程的问题。分布既可能由容量迫使，也可能由完成时间和研究迭代周期推动：模型及训练状态能放下不代表单机能在可接受时间内完成，反过来，增加机器也不保证缩短达到目标质量的时间。规模律描述特定训练族的经验关系，不能把 loss 随 compute 改善的幂律简化式当作所有模型或所有数据分布的普遍定理。

导言将代价分成计算、通信和协调，训练步时的一阶近似是：

$$
T_{\rm step}(N)=T_{\rm compute}/N+T_{\rm comm}(N)+T_{\rm sync}(N)-T_{\rm overlap}.
$$

这里 $T_{\rm compute}/N$ 仅对应固定总工作量、理想可分割计算；弱扩展保持每卡 batch 时，每卡计算不应再除以 $N$。通信与同步项也需避免重复计入同一 collective 等待，重叠量由依赖和可并行资源限制。公式用于发现扩展拐点：计算收益随规模缩小，未隐藏通信和等待可能持平或增大，最终新增 GPU 不再划算。

可靠性是另一项代价。独立组件失效率相加时，更多关键组件降低系统 MTBF，因此检查点、超时、重启和作业恢复不是训练以外的附属功能。导言给出 $\tau_{\rm opt}\approx\sqrt{2T_{\rm write}\mathrm{MTBF}}$ 的经典简化检查点间隔，它依赖平稳失效、固定保存代价等假设；真实异步保存、相关故障和恢复时间会改变最优值。本文重点解释并行策略，容错与编排的完整机制在后续章节展开。

## 一个训练步必须保持的一致性

分布式训练的正确性目标是所有参与者实现同一个已定义的更新规则，而不是它们在物理时钟上同时执行每条指令。初始化、数据分配、forward、backward、梯度聚合与 optimizer 更新必须满足一致协议。相同参数和相同平均梯度还不自动保证 bitwise identical，因为浮点归约顺序、随机数、非确定性内核和不同 optimizer 状态均可能产生差异，应区分数学等价、数值近似与可复现实验。

数据并行给每个 worker 一份模型和独立 minibatch。若各本地 batch 大小相同且 loss 使用相同归一化，平均本地梯度等价于对应 global batch 梯度；若样本数不同，应按样本或有效 token 数加权，不能简单平均 worker 均值。DistributedSampler 的目标是可复现地分配样本，末尾 padding 可能引入重复，这在框架中是可配置行为而非自动证明错误；需要记录 drop_last、padding 和 loss 权重，使实际优化目标与预期一致。

每层 backward 产生梯度后可以提前启动对应 bucket 通信，只要 optimizer 使用前已经等待其完成。AllReduce 让各 rank 获取约定归约结果，但并不等价于独立的全局 barrier：异步 API 可先返回，其他不相关流的工作也可继续，严格完成条件由 stream/event 和通信依赖决定。原书用“隐式 barrier”强调更新依赖，不宜外推为所有程序控制流的同步保证。若某 rank 失败、调用次序不一致或 tensor 元数据不匹配，其他 rank 可能等待，需要超时、错误传播和可恢复检查点。

## Data Parallelism 与 ZeRO/FSDP

在纯 DP 中，增加 worker 能提高 batch 处理吞吐，但不能减少每卡完整模型、梯度和 optimizer 的存储。175B FP16 权重已经约 350 GB，因此“每卡一份 175B 模型”的纯 DP 只是概念基线，实际必须结合 TP、PP、分片或 offload。Ring AllReduce 的每 rank 通信预算在大消息条件下约 $2(N-1)M/N$ 的单向发送量，$M$ 是本 rank 待归约张量字节；分片模型下需使用该组实际张量而非全模型总字节。

ZeRO Stage 1 分片 optimizer states，Stage 2 再分片 gradients，Stage 3 再分片 parameters。FSDP 使用相近的全分片思想，但具体参数生命期、reshard 和预取策略取决于实现与配置，不应把所有 FSDP 行为机械等同于单一 ZeRO 实现。全分片让静态持有状态趋向 $1/N$，但当前计算单元仍可能临时 AllGather 成完整参数，激活、workspace 和通信 buffer 也不一定按 $1/N$ 缩小。

| 策略 | 降低哪部分常驻容量 | 增加的通信或执行约束 |
| --- | --- | --- |
| DDP | 通常不降低模型状态冗余 | 梯度归约，可按 bucket 与 backward 重叠 |
| ZeRO-1 | Optimizer states | 分片更新及参数同步 |
| ZeRO-2 | Optimizer states、gradients | ReduceScatter 与必要状态交换 |
| ZeRO-3/FSDP | 再分片 parameters | 层/单元计算前 AllGather、梯度 ReduceScatter |
| Activation checkpointing | 保存的 activations | 额外 forward 重算，不属于 optimizer 分片 |
| CPU/NVMe offload | 把部分状态移出 HBM | Host/PCIe/存储带宽和调度延迟 |

分片不是“免费省显存”，其收益应同时以峰值内存、step time 和可训练模型范围评估。更小的 FSDP 单元降低峰值但可能增加小消息和 launch，较大单元提高传输效率却扩大临时内存。Prefetch 让参数更早到达，同时延长驻留时间；如果参数需要在 backward 重新 gather，通信量与只看一次 forward 会不同。将原书策略落实到框架时，应查明确切版本的参数生命周期并用 profiler 验证，而不是假设包装类自动选出最优配置。

## 扩展效率与收敛：吞吐不能替代 time-to-quality

强扩展效率 $\eta=T_1/(NT_N)$ 衡量固定工作量相对单设备的加速效率；若模型单卡根本放不下，则必须定义一个可执行基线或使用相邻规模比较，不能捏造单卡实测时间。MFU 描述模型算术工作相对于峰值的比例，与扩展效率不同，某个规模 MFU 较高并不说明再加设备仍划算。Amdahl 的串行部分、collective 暴露时间、负载不均与恢复损失共同决定完成时间。

同步 SGD 的理论分析通常假设目标光滑、随机梯度具有适当无偏性和有界方差，并根据凸性/非凸性选择不同误差量。降低梯度方差能使更多 worker 在一定范围内减少达到目标误差的迭代数，但神经网络不自动满足最强形式的定理假设。原书收敛界和示意比较应作为解释噪声与并行的工具，不能当成任意深度模型扩大 batch 后的保证；需要固定 token budget、优化器与评估方式进行实验比较。

BSP 要求使用同一轮参数计算并同步更新，最容易定义一致优化过程，但受 straggler 限制；ASP 允许不同时间产生的梯度应用到新参数，减少等待却引入 staleness；SSP 给落后步数设上界，在二者之间折中。Gradient staleness 是计算梯度与应用梯度之间发生的参数更新数，其影响取决于目标曲率、学习率、延迟分布和梯度噪声。去掉等待可能增加训练步数，因此比较应是到目标质量的 wall-clock，而不是只比较每秒更新次数。

全局 batch 可写成 $B=dba$，其中 $d$ 是 DP 数，$b$ 是每副本每次本地 microbatch，$a$ 是梯度累积次数；TP 和 PP 分割同一模型，不额外乘入样本数。线性学习率缩放与平方根缩放来自不同近似，warmup 用于避免初始阶段过大更新，但不是所有模型统一适用的法则。超过 critical batch size 后，梯度方差进一步下降不再带来成比例的迭代收益。Gradient accumulation 减少同步频率但改变有效 batch、更新时间和激活/调度关系，其收益必须与收敛和延迟一同判断。

## Model Parallelism：TP、PP、稀疏状态与专家

Layer-wise partition 把连续层放到不同设备，减少每卡权重，但若一个完整 batch 串行穿过所有 stage，其他设备会长时间空闲。Pipeline parallelism 将 batch 切成多个 microbatch，使不同 stage 同时处理不同数据，填充和排空仍形成 bubble。在均匀 stage 的简单同步流水线中，效率可近似为 $m/(m+p-1)$，其中 $m$ 为 microbatch 数、$p$ 为 stage 数；不均衡层、forward/backward 调度和 1F1B/interleaving 会改变实际时序。

增大 $m$ 可降低相对 bubble，但并非无条件收益：microbatch 太小会降低 GEMM 效率、增加消息数，太多在途激活增加内存。Pipeline 边界需要传递 forward activation 与 backward activation gradient，不能说 PP 消除了通信。Stage 分配应按计算时长、激活尺寸和权重大小联合均衡，而不是每 stage 分相同层数；embedding 或输出层可能具有明显不同负担。

Tensor parallelism 在单层内部切矩阵，列并行与行并行相互配合，按张量布局在算子边界执行归约或 gather。它能解决单层过大和层内并行问题，但每层频繁交换使其对低延迟和高带宽更敏感，通常放在 NVLink 等紧耦合域。跨节点 TP 并非禁止，而是必须有适当高速 fabric 和足够计算来摊薄通信；把 TP degree 单纯调大可能使每 rank GEMM 变小、通信占比更高。

Parameter server 将 worker 与存储/更新参数的 server 分离，稠密同步训练可能在 server 端产生 incast；embedding 的稀疏访问则只触及少量行，分片 server 或专用 embedding routing 可能合理。原书提到某 GPU 数量后 AllReduce 更优，是案例性经验而非平台无关分界。MoE expert parallelism 将 experts 分布在设备上，经 dispatch AllToAll 把 token 发送到选中专家，再 combine 回原位置；top-k 稀疏激活减少每 token 计算，却不自动减少专家权重容量或消除负载不均。

MoE 的容量因子、热门 expert、token 长度、跨 rank 重复路由和动态分布都会影响流量与尾部，必须把门控分布加入性能模型。增加专家数可在固定激活规模下增加模型容量，但 router、通信和 load balancing 仍增加成本。AllToAll 是交换模式，不应与 AllReduce 的字节和时间公式混用；适合 dense DP 的网络在不规则专家交换下可能遇到完全不同的瓶颈。

## FP8 与 3D Hybrid Parallelism

低精度既是算术选择也是通信选择，若实际 collective 使用较窄表示，payload 可减少；但使用 FP8 Tensor Core 不等于梯度和激活通信一定都是 FP8。E4M3 与 E5M2 在精度、范围上不同，scaling、amax 历史、累加精度和敏感算子的保护共同决定稳定性。对 checkpoint、optimizer 和 master weights 仍应使用实际存储格式，不可按“模型是 FP8”把所有训练状态都除以二。

3D 并行将 $N=dpt$ 个设备分成 DP、PP 和 TP 三个维度。一个 TP 组共同完成某层，一组 PP stage 构成完整模型副本，多个 DP 副本各处理不同数据，再同步相应参数分片。原书 $t=8,p=16,d=128$ 的例子得到 16,384 GPUs，价值在于明确群组与拓扑，不是建议所有 175B 模型采用这一配置。调度必须保持 rank 到设备、NIC、节点和 rack 的映射可解释，否则理论正确的维度组合仍会把高频流量放到慢链路。

更大显存、更强 NVLink 域或封装内带宽可能改变最优 $t,p,d$，因此 Blackwell-class 例子的重点是硬件边界变化会移动并行最优点。不能从 FP4 支持直接推断某训练数值配方已可用，也不能将两机箱通过交换连接与普通跨节点网络等同。实际选型应先排除内存不可行组合，再比较 bubble、GEMM 形状、通信暴露和目标质量；搜索空间应由这些约束收缩，而非任意穷举所有维度。

## 多模型训练：PPO、DPO 与变长序列

PPO-style RLHF 同时调度 policy、reference、reward、value 等角色，部分模型训练、部分只做 forward，生成阶段还具有自回归和 KV cache 压力。Policy/value 的 backward 偏计算密集，reference/reward 的推理及打分有不同工作量，不能用单个模型的训练 GPU 配比照搬。共置降低数据传输但竞争内存并存在阶段性空闲，分池提高专业化程度却增加 rollout、权重同步与调度开销，二者都需要按完整循环核算。

DPO 利用 preference pairs 的目标函数，通常不需要在线 rollout、显式 reward 和 value 模型，因而简化系统；reference log probabilities 可在适当条件下预计算。它不是“同一训练目标无损删掉两个模型”，学习目标、数据要求和在线探索能力均与 PPO 不同。原书资源比较依赖 policy/reference/reward/value 尺寸及状态精度，改变 value 模型规模就会显著改变省下的比例，不能将单一百分比推广为 DPO 的固定内存收益。

变长 prompt/completion 会造成 padding 浪费、激活峰值和 DP straggler。长度分桶、packing 与 token-based batch 可以提高效率，但需要保持 attention mask、loss mask、样本边界和权重正确。按序列数均分可能让一个 worker 拿到远多于其他 worker 的 token 或平方注意力工作量，按 token 均衡也未必完全均衡计算；应关注最终 stage/worker 的耗时与峰值内存，不能只检查 batch count 相同。

## 从原则到运行时：选择与验证顺序

DDP 把梯度同步交给框架，FSDP 管理分片状态生命周期，TP/PP 框架负责张量布局和流水调度，底层 collective backend 再根据拓扑执行。抽象减少手工实现，但不会消除约束，工程师仍需理解 global batch、进程组、内存峰值、通信次序与恢复语义。正确顺序是先验证小规模数值和数据分配，再扩大到目标拓扑，最后评估长期稳定吞吐和收敛。

最常见错误是用 MFU 替代扩展效率、把小规模超参数原样迁移到大 batch、只按显存挑策略、把 accumulation 当无代价、以常数通信开销预测所有模型，或固定 checkpoint 间隔而不考虑系统失效率。应同时保存硬件拓扑、软件版本、精度、batch 与序列形状、parallel degrees、梯度归一化、checkpoint 策略和质量曲线，让性能结论可以复查。未经这些验证的配置只能称为候选方案，不能称为已达到某种训练效率。



## 综合算例：把并行维度、batch 与状态放在同一张账上

以 $t=8,p=4,d=8$ 为一个教学布局，总设备数是 256；一个模型副本跨 32 张 GPU，八个 DP 副本消费不同数据。若每个副本的本地 microbatch 为两条序列、累积八次，那么全局 batch 是 $8\times2\times8=128$ 条，而不是再乘 TP 和 PP 得到 4,096 条。PP 内的 microbatch 是调度单位，DP 的本地 batch 是数据分配单位，名称相似但计数角色不同；只有明确每个符号对应哪一层，学习率和 token budget 才不会被误配。

进一步评估参数状态时，若理想均匀模型切分使每 rank 持有 $P/(tp)$ 参数，那么普通复制 optimizer 的每 rank 状态按这个 shard 计算；再沿 DP 做分片时，某些状态可继续除以 $d$。但 activations 由本地序列、hidden size、stage 层数、checkpoint 配方和在途 microbatch 数决定，不能简单按参数分片比例缩放；当前正在 gather 的完整单元和通信 buffer 还可能形成短时峰值。验证内存必须在真实 forward/backward/update 的峰值处测量，而不是读取模型加载后的空闲显存。

假定局部 backward 很快，而 DP 每步仍需大张量归约，增大 $d$ 可能主要增加全局 batch 和启动轮数，不再带来相同比例的 time-to-quality 改善。若改为更大 $p$，每卡层数减少，显存更宽裕，却增加 pipeline 边界与 bubble；若改为更大 $t$，单层矩阵变小且 collective 更频繁。每种调整都应该先写出预测：哪类状态减少、哪条链路流量增加、哪个计算形状变小，再用测量确认，避免只依据 OOM 是否消失评价配置。

检查数值正确性时，可以先在小规模固定种子、固定输入上比较更新前后的 loss、梯度范数与参数差异，明确允许浮点归约顺序带来的误差；再验证有效 token 的归一化、梯度累积是否只在预期时同步、padding 是否被 mask、optimizer step 是否执行一次。这样能在大规模运行前发现语义错误，但小规模通过仍不代表目标规模的性能和长期收敛已得到证明。

最后把失败和恢复放入同一协议：保存的 step、数据位置与 optimizer 状态应对应同一次逻辑更新，恢复 world size 改变时要明确如何重分片和保持 global batch。短 benchmark 不会暴露几小时后的 checkpoint storm 或不均衡数据 shard，因此最终比较需要一个足以包括这些事件的运行窗口。所有缩放结论都应说明比较的是固定工作量、固定每卡工作量还是固定质量目标，这三种实验不能用同一个“加速比”含混替代。

## 重要原文与中英对照

原文定位：**Engineering trade-offs: Selecting a parallelism strategy**，`#sec-distributed-training-systems-systems-engineering-tradeoffs-selecting-parallelism-strategy-b344`。

> Choosing the right parallelism strategy is not a matter of preference; it is a constraint satisfaction problem governed by parameter count $(P)$, batch size $(B)$, and interconnect bandwidth.

选择合适并行策略不是偏好问题，而是由参数量、batch size 和互连带宽决定的约束满足问题。

原文定位：**Parameter updating**，`#sec-distributed-training-systems-systems-parameter-updating-bb64`。

> Parameter updating closes the data-parallel invariant: after aggregation, every device must apply the same optimizer update from the same gradient values.

参数更新完成了数据并行的一致性要求：聚合之后，每个设备必须使用同一组梯度值执行相同的优化器更新。

原文定位：**Memory-efficient data parallelism: ZeRO and FSDP**，`#sec-distributed-training-systems-systems-memoryefficient-data-parallelism-zero-fsdp-0e69`。

> Sharded Data Parallelism is the data-parallelism variant (implemented as the ZeRO stages and FSDP) that partitions optimizer state, gradients, and at the deepest stage the parameters themselves across the data-parallel workers, reconstructing each shard on demand through collectives so that per-worker memory falls toward $1/N$ of the full training state while every worker still processes its own minibatch shard.

分片数据并行将 optimizer 状态、梯度以及最深分片阶段的参数分配给不同 worker，并通过 collective 按需重建，使每 worker 状态趋向完整训练状态的 1/N，同时每个 worker 仍处理自己的 minibatch 分片。

原文定位：**Pipeline parallelism**，`#sec-distributed-training-systems-systems-pipeline-parallelism-8748`。

> Pipeline parallelism extends layer-wise partitioning by introducing microbatching to minimize device idle time.

流水线并行在按层切分基础上引入 microbatch，以减少设备空闲时间。

原文定位：**Tensor parallelism**，`#sec-distributed-training-systems-systems-tensor-parallelism-d76e`。

> Tensor parallelism takes a fundamentally different approach: instead of assigning complete layers to devices, it splits the weight matrices within each layer.

张量并行采取不同方法：它不是将完整层分给设备，而是切分每层内部的权重矩阵。

原文定位：**Sequence length variance and batching challenges**，`#sec-distributed-training-rlhf-batching`。

> Length variance creates two interacting problems.

长度差异会带来两个互相影响的问题。解读：正文对应 padding 浪费以及 worker 间计算/内存不均衡。

## 章节覆盖映射与证据边界

下表将原书全部主要节映射到本笔记的解释位置；原章中的图表与计算案例按机制归纳，练习题不逐题复制。

| 原书节名（及定位） | 笔记对应主题 |
| --- | --- |
| Purpose（`#purpose-4`） | Distributed ML Principles |
| Why Distribution Is Necessary（`#sec-distributed-training-systems-systems-multimachine-scaling-fundamentals-ff96`） | Distributed ML Principles |
| The physics of the cluster（`#sec-distributed-training-systems-physics-cluster-a42d`） | Distributed ML Principles |
| Multi-machine training requirements（`#sec-distributed-training-systems-systems-multimachine-training-requirements-0277`） | Distributed ML Principles |
| Distributed training complexity trade-offs（`#sec-distributed-training-systems-systems-distributed-training-complexity-tradeoffs-0138`） | Distributed ML Principles |
| Single-machine to distributed transition（`#sec-distributed-training-systems-systems-singlemachine-distributed-transition-1ee4`） | Distributed ML Principles |
| Engineering trade-offs: Selecting a parallelism strategy（`#sec-distributed-training-systems-systems-engineering-tradeoffs-selecting-parallelism-strategy-b344`） | Distributed ML Principles |
| The Distributed Training Step（`#sec-distributed-training-systems-systems-distributed-training-fundamentals-97da`） | 训练步一致性 |
| Data Parallelism（`#sec-distributed-training-systems-systems-data-parallelism-6132`） | Data Parallelism 与分片 |
| Data parallelism implementation（`#sec-distributed-training-systems-systems-data-parallelism-implementation-fa03`） | 训练步一致性 |
| Dataset splitting（`#sec-distributed-training-systems-systems-dataset-splitting-1edf`） | 训练步一致性 |
| Compute phase: Forward and backward passes（`#sec-distributed-training-systems-systems-compute-phase-forward-backward`） | 训练步一致性 |
| Gradient synchronization（`#sec-distributed-training-systems-systems-gradient-synchronization-614b`） | 训练步一致性 |
| Synchronization models（`#sec-distributed-training-systems-systems-synchronization-models-396f`） | 训练步一致性 |
| Barrier semantics and failure modes（`#sec-distributed-training-systems-systems-barrier-semantics-failure-modes-5c94`） | 训练步一致性 |
| Parameter updating（`#sec-distributed-training-systems-systems-parameter-updating-bb64`） | 训练步一致性 |
| Trade-offs: The communication wall（`#sec-distributed-training-systems-systems-data-parallelism-tradeoffs`） | Data Parallelism 与分片 |
| Memory-efficient data parallelism: ZeRO and FSDP（`#sec-distributed-training-systems-systems-memoryefficient-data-parallelism-zero-fsdp-0e69`） | Data Parallelism 与分片 |
| Scaling Efficiency and Convergence（`#sec-distributed-training-systems-systems-distributed-training-efficiency-metrics-9488`） | 扩展效率与收敛 |
| The mathematics of scaling efficiency（`#sec-distributed-training-scaling-math`） | 扩展效率与收敛 |
| Parallelism-infrastructure interaction（`#sec-distributed-training-parallelism-infrastructure`） | 扩展效率与收敛 |
| The physics of scaling: Amdahl’s Law with communication（`#sec-distributed-training-systems-systems-physics-scaling-amdahls-law-communication-4d7f`） | 扩展效率与收敛 |
| Convergence rate for synchronous data parallel SGD（`#sec-distributed-training-systems-systems-convergence-rate-synchronous-data-parallel-sgd-2ed5`） | 扩展效率与收敛 |
| Staleness impact: BSP vs. SSP vs. ASP（`#sec-distributed-training-systems-systems-staleness-impact-bsp-vs-ssp-vs-asp-e153`） | 扩展效率与收敛 |
| Learning rate scaling rules（`#sec-distributed-training-systems-systems-learning-rate-scaling-rules-fa26`） | 扩展效率与收敛 |
| Critical batch size and diminishing returns（`#sec-distributed-training-systems-systems-critical-batch-size-parallelism-hurt-4961`） | 扩展效率与收敛 |
| Worked example: Convergence comparison for 8 vs. 64 workers（`#sec-distributed-training-systems-systems-worked-example-convergence-comparison-8-vs.-64-workers-57ce`） | 扩展效率与收敛 |
| Trade-off: Communication cost vs. convergence speed（`#sec-distributed-training-systems-systems-tradeoff-communication-cost-vs.-convergence-speed-cb7c`） | 扩展效率与收敛 |
| Model Parallelism（`#sec-distributed-training-systems-systems-model-parallelism-7437`） | Model Parallelism |
| Model parallelism implementation（`#sec-distributed-training-systems-systems-model-parallelism-implementation-0728`） | 训练步一致性 |
| Parallelism variations（`#sec-distributed-training-systems-systems-parallelism-variations-592a`） | Model Parallelism |
| Layer-wise partitioning（`#sec-distributed-training-systems-systems-layerwise-partitioning-cf6a`） | Model Parallelism |
| Pipeline parallelism（`#sec-distributed-training-systems-systems-pipeline-parallelism-8748`） | Model Parallelism |
| Tensor parallelism（`#sec-distributed-training-systems-systems-tensor-parallelism-d76e`） | Model Parallelism |
| Parameter servers and embedding sharding（`#sec-distributed-training-systems-systems-parameter-servers-embedding-sharding-8821`） | Model Parallelism |
| Expert parallelism (mixture of experts)（`#sec-distributed-training-systems-systems-expert-parallelism-mixture-experts-bc45`） | Model Parallelism |
| Trade-offs: The bubble vs. bandwidth dilemma（`#sec-distributed-training-systems-systems-model-parallelism-tradeoffs`） | Model Parallelism |
| FP8 for distributed training（`#sec-distributed-training-fp8`） | FP8 与 3D Hybrid |
| Hybrid Parallelism（`#sec-distributed-training-systems-systems-hybrid-parallelism-12a0`） | FP8 与 3D Hybrid |
| The 3D training loop（`#sec-distributed-training-systems-systems-hybrid-parallelism-3d-loop`） | FP8 与 3D Hybrid |
| Hybrid-parallelism worked example（`#sec-distributed-training-systems-systems-hybrid-parallelism-configuration-design`） | FP8 与 3D Hybrid |
| Blackwell-class scaling example（`#sec-distributed-training-systems-systems-hybrid-parallelism-blackwell`） | 扩展效率与收敛 |
| Multi-Model Training: RLHF and Alignment（`#sec-distributed-training-rlhf`） | 多模型训练 |
| The multi-model coordination problem（`#sec-distributed-training-rlhf-coordination`） | 多模型训练 |
| Infrastructure asymmetry: Training vs. inference models（`#sec-distributed-training-rlhf-asymmetry`） | 多模型训练 |
| DPO: Simplifying the fleet（`#sec-distributed-training-rlhf-dpo`） | 多模型训练 |
| Quantitative analysis: PPO vs. DPO resource requirements（`#sec-distributed-training-rlhf-quantitative`） | 多模型训练 |
| Sequence length variance and batching challenges（`#sec-distributed-training-rlhf-batching`） | 多模型训练 |
| Parallelism Strategy Comparison（`#sec-distributed-training-systems-systems-parallelism-strategy-comparison-d92a`） | 从原则到运行时 |
| From Principles to Systems（`#sec-distributed-training-systems-systems-framework-integration-cf71`） | 从原则到运行时 |
| Fallacies and Pitfalls（`#sec-distributed-training-systems-systems-fallacies-pitfalls-e2bc`） | 从原则到运行时 |
| Summary（`#sec-distributed-training-systems-summary`） | 从原则到运行时 |

本笔记以本地 EPUB 为事实来源，解释性推导及工程判断已在上下文说明，未运行原书代码、训练作业、硬件基准或故障实验，也未将原书标为 measured 的数据当作本次测量。公式是用于预算和诊断的简化模型，不能替代指定设备、软件版本、输入形状、拓扑及数值精度下的验证；引用中的绝对化表述应连同正文给出的边界阅读。
