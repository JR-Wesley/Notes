# 集合通信：原语、算法、层次拓扑与计算重叠

本笔记面向学习大规模机器学习系统的工程读者，依据 Machine Learning Systems at Scale, Volume II 原书 整理，版本日期为 2026-07-03，原文内部路径为 `EPUB/text/ch016.xhtml`。正文是章节解读与综合总结，精选重要英文与紧邻中文翻译用于核对术语和论证，并非逐字全译；硬件、价格和性能数字均属于原书案例及假设，不表示当前产品保证。


## 并行策略如何变成物理通信

数据并行需要聚合对应参数的梯度，模型分片需要重建参数或交换部分结果，流水线传递激活及反向梯度，专家并行重新分发 token。它们在语义上完全不同，因此应先确定“各 rank 初始拥有什么、完成后必须拥有什么”，再选择 primitive 与算法。Collective 是集群的基础操作集合，网络不是任意转发消息的背景设施，而是模型更新关键路径的一部分。

数据移动的距离影响时间与能量，片内 SRAM、节点内高速互连和跨节点 fabric 的代价相差明显；原书以梯度的 travel manifest 描述不同模型的通信需求，是为了避免将所有工作负载都当作同一个 AllReduce。Dense 模型常见归约，embedding 与 MoE 更多涉及定向或全交换，后者还依赖路由分布。逻辑 rank 数量不直接等于物理 GPU 或节点数，建模时必须明确 process group 和每个通信域。

## α–β 与 LogP：启动、传输和注入能力

本书使用 $T(n)=\alpha+n/\beta$，其中 $\alpha$ 为每条消息的固定启动开销，$n$ 是字节数，$\beta$ 是有效 byte/s 带宽。临界大小 $n^*=\alpha\beta$ 区分 latency-bound 与 bandwidth-bound：小消息优先减少启动次数，大消息优先减少传输量或提高有效带宽。真实软件路径还包含内存注册、协议选择、kernel 启动和内部流水，应该用与目标消息区间对应的测量值拟合，而不是用线速和一条 ping 延迟代入所有情况。

LogP 用 $L$ 表示传输延迟、$o$ 表示端点处理开销、$g$ 表示连续注入消息的最小间隔、$P$ 表示处理器数量，使“网络仍在传输但处理器能够继续计算”的情况更清晰。α–β 本身并不逻辑要求 CPU 一直空闲，它只是没有显式描述端点资源占用与并发；原书用 LogP 解释 overlap 时，应理解为模型细化而非废弃前一个模型。多消息竞争、有限 NIC 队列与 GPU 通信 kernel 占用都可能让并发远低于理想值。

原书 70B BF16 梯度约 140 GB，是讨论多层网络的输入规模；该模型不能纯复制放在 80 GB 单卡，所以用它进行 DP 通信预算时必须先假定容量已通过分片、offload 或其他方式解决。理论 payload 时间与 NCCL 实测差距来自算法多轮、协议效率和硬件路径，不能把单消息的 $n/\beta$ 与完整多 rank AllReduce 直接比较后，全部差距归因于“软件慢”。

## 六种原语及其状态语义

| 原语 | 初始状态与结果 | 常见用途及边界 |
| --- | --- | --- |
| Broadcast | root 的数据复制到各参与者 | 初始化和状态分发，不执行归约 |
| Reduce | 各 rank 同位置元素归约到 root | 只需 root 结果的统计，避免不必要复制 |
| AllReduce | 各 rank 获得归约后的完整结果 | 复制模型梯度同步；不是数据重分发 |
| AllGather | 每 rank 不同分片拼接到所有 rank | 参数重建，不会相加同位置值 |
| ReduceScatter | 元素归约后各 rank 保留不同结果片 | 分片梯度/optimizer 更新 |
| AllToAll | 每 rank 按目的 rank 划分并交换不同块 | MoE/embedding/布局转换，受流量偏斜影响 |

常见 AllReduce 可以分解为 ReduceScatter 加 AllGather，但这是结果语义和一种实现路径，不意味着每个 backend 都字面调用两次公开 API。选择更窄的 primitive 能减少不必要数据复制：如果最终只需要一个 shard，ReduceScatter 已经足够；如果只是交换 token，AllReduce 会破坏语义。各 rank 必须使用兼容的 communicator、调用顺序、类型和计数，不匹配时可能挂起或产生错误；AllToAllV 等变长交换还需交换计数或提供明确 split 信息。

全分片训练通常在计算单元需要参数时 AllGather，在 backward 后 ReduceScatter 梯度。参数是否在 forward 后释放、backward 前是否再次 gather、是否预取下一单元都会改变通信次数与显存峰值，因此“每层两个 collective”是教学轮廓，不是对所有 FSDP 配置的精确计数。预测网络时应画出实际参数生命期，区分常驻 shard、临时完整参数和正在传输的 buffer。

## AllReduce 算法：量、轮数与实现条件

令 $N$ 为参与者数、$M$ 为每 rank 原始梯度大小、$\beta$ 为单向有效链路带宽。Ring 把 tensor 分成 $N$ 块，先用 $N-1$ 轮 reduce-scatter 累积各块，再用 $N-1$ 轮 allgather 传播结果；每轮各 rank 向下一节点发一块、从上一节点收一块，因此发送和接收可在全双工链路上同时推进。其常见近似为：

$$
T_{\rm ring}\approx2(N-1)\alpha+2\frac{N-1}{N}\frac{M}{\beta}.
$$

其中 $2(N-1)M/N$ 是每 rank 的发送字节量，接收量也相同；若把发送和接收相加则为 $4(N-1)M/N$。原书 lower-bound 段把 $2M(N-1)/N$ 写成 send plus receive，与后续 ring 计数口径不一致，本笔记按标准双阶段传输过程明确区分，避免出现二倍误差。还需区分 algorithm bandwidth、bus bandwidth 和端口 raw rate：它们归一化的字节量不同，不应横向直接比较。

最朴素的中心聚合将所有数据送往一个 root，root 的接收、归约和分发成为集中瓶颈；多个 parameter server 可以分摊但增加分片与协调。简单二叉树 reduce 加 broadcast 将轮数降为 $2\log_2 N$，适合固定启动开销重要的区域，但若每层都搬完整张量，带宽项会随树深度累加。原书使用 $T_{\rm tree}\approx2\log_2N(\alpha+M/\beta)$ 作为教学模型，实际 pipeline tree、分块树和多通道算法不能照搬这一完整张量假设。

Recursive halving-doubling 先递归减半完成 ReduceScatter，再递归倍增完成 AllGather，在 $N$ 为二的幂时容易说明伙伴关系；它结合对数轮数与较优字节量，但跨伙伴路径可能竞争物理网络，对非二次幂规模还需处理额外 rank。Double binary tree 用互补树分担数据和内部节点角色，以兼顾轮数与吞吐；“所有链路都被完全利用”只是理想目标，实际表现仍依端点资源、路由和消息大小。

比较 ring 与简单 tree，可令上述两个时间式相等求交点，但该值只对所选模型有效。真实 NCCL 会根据拓扑、channel、协议、消息大小与硬件能力选择执行路径，交点应通过目标规模测量确认。强制某算法可能帮助诊断，却不宜因一次测试而形成永久全局配置，尤其节点内 NVSwitch 的行为不等于节点外平坦 ring。

## Hierarchical Communication 与网络内归约

多节点系统不均匀，节点内 GPU 互连通常比跨节点 NIC 更快。层次 AllReduce 可以先在节点内 ReduceScatter，把 $M$ 张量分成多个已局部归约的 shard；相同本地 rank 沿各自 rail 在节点间 AllReduce $M/g$ 大小的 shard，其中 $g$ 是每节点 GPU 数；最后节点内 AllGather 恢复完整结果。这既利用快层，也分散多个 NIC 的注入压力，但节点整体跨网发送量仍需按所有 rail 相加，不能误认作所有通信总量天然除以 $g$。

层次结构是否有利取决于各层容量、额外本地步骤和消息区间，小消息可能因多阶段启动成本而不获益。Rail 优化要求 shard 与 NIC 位置对应，若 rank 编号或 GPU 亲和性错误，数据会先绕过跨 NUMA/PCIe 路径。Torus 可沿维度逐步归约，把通信映射到物理邻居，但维度大小、链路速率和流量不均会影响结果；库的拓扑发现可以帮助映射，却不能修复不合理的跨故障域放置。

SHARP 等 in-network reduction 将部分聚合交给交换硬件，让经过网络的部分结果被就地合并，减少某些端点搬运和归约负担。其适用性依赖支持的操作、数据类型、设备和配置，不能把所有集合通信都卸载到交换机。AllToAll 不存在同样的可合并归约语义，任意压缩/自定义操作也未必可用；部署前应确认应用 backend 确实走到该路径，并测收益是否超出配置和资源开销。

## 梯度压缩：缩小字节数还要保住训练过程

量化降低每个元素位宽，稀疏化减少发送元素数量，两者作用不同。FP32 到 FP16 可减半字节，但有时训练本来已用 BF16，不能把同一收益再算一次。Block quantization 为每块单独保存 scale，适应非均匀梯度分布；原书 INT8 加 FP32 scale 的例子中，$d$ 元素、块大小 $b$ 的消息为 $d+4d/b$ bytes，相对 FP32 的压缩比为 $4b/(b+4)$，$b=128$ 时约 3.88，而非严格四倍。编码、scale 归约与解码都有计算代价。

Top-k 稀疏化只发送大幅值元素，还需要索引，因此压缩比不能仅按“保留百分之一”算为一百倍，多个 worker 的非零位置不同也会改变聚合复杂度。总是被丢弃的小梯度可能具有长期作用，朴素截断造成偏差；无偏随机量化、biased compressor 与不同 optimizer 的理论要求不能混为一谈。压缩后传输能否继续使用高效 dense collective，也会影响端到端收益。

Error feedback 保存残差并在下一步重新注入：

$$
u_t=g_t+e_t,\qquad q_t=C(u_t),\qquad e_{t+1}=u_t-q_t.
$$

$g_t$ 为本步梯度，$e_t$ 为未发送误差，$C$ 为压缩器，$q_t$ 为传输值。它把误差延迟到未来而不是永久丢弃，能在适当压缩器与目标假设下改善甚至恢复收敛性质；原书“对任何压缩方案恢复保证”的说法过强，任意压缩器、任意学习率和任意目标并没有无条件保证。需要同时保存/恢复残差状态，并验证残差是否出现数值问题。

1-bit Adam 将压缩与 optimizer 行为结合，利用预热阶段及适当处理的二阶状态，使后续通信更适合压缩；它不是把普通 Adam 梯度随意取 sign 就等价得到的算法。压缩是否值得，应比较达到同一质量的总时间：每步省下的未隐藏通信必须超过编码开销和可能增加的迭代成本。带宽已经被计算覆盖时继续压缩可能没有收益，小消息本来由 $\alpha$ 主导时缩小 payload 也难以改善。

## 通信库与计算重叠

NCCL 面向 NVIDIA GPU 内存与互连，使用数据搬运与 reduction 融合、多 channel 和拓扑感知；MPI 提供标准化 HPC 通信与成熟 CPU/多平台生态，GPU-aware MPI 的能力取决于具体实现；Gloo 适合需要可移植性的 CPU 控制或开发环境。RCCL、oneCCL 等则服务其他硬件平台，API 相似不等于性能相同，也不应把原书某组供应商百分比当成普遍差距。具体框架 build 是否支持某 backend 需要单独确认，不能由库名字推出平台保证。

同一作业可以为 GPU 数据面和 CPU 控制面使用不同 process group/backend，但跨组的依赖仍需显式管理。库初始化、拓扑发现与运行时诊断是正确使用的重要部分；某个端点走 host bounce 或 socket 路径时，性能可能大幅改变。性能记录应包括 GPU/NIC 亲和性、驱动/库版本、传输协议、算法、channel 和 rank mapping，避免只报告一列 GB/s。

Backward 按层产生梯度，较后层的梯度通信可以与较前层的 backward 重叠。Bucket fusion 合并多个小张量摊薄启动成本，但 bucket 越大，最后一个梯度就绪前需要等得越久；bucket 太小又会形成大量启动和低效消息。最佳大小由计算图和网络共同决定，常见默认值只是起点，不能据模型大小单独给出通用最优参数。

Async collective 的返回只是操作已经提交，不证明成本已被隐藏；若下一条计算马上等待其结果，或通信 kernel 与 GEMM 争用 SM/HBM，重叠会失败。最后一个就绪 bucket 没有足够后续 backward 可覆盖，是常见暴露尾部；原书把第一层和最后一层都写成无法重叠过于绝对，最早梯度实际上可以与后续层计算并行，关键应看依赖时序而非层名。有效优化应观察 timeline 上缩短的是哪段关键路径，而不是只确认多个 stream 同时存在。

## 工程诊断与常见误用

分析一次慢 collective，首先核对语义与调用次序，然后确认消息规模、参与组与实际字节量，再区分固定开销、带宽、拓扑争用和慢 rank。小消息测试覆盖 startup，大消息覆盖稳态传输，多节点和并发测试覆盖 fabric；改变消息大小或 rank placement 时都应重新解释结果。正确性校验也不能省略，silent corruption 可能把网络问题伪装成训练不稳定，应根据系统能力使用校验和、误码监控及结果一致性检查。

原书警示包括：只关注带宽、把 AllReduce 用于一切、认为 PP 不通信、默认 ring 永远最优、只按通信 speedup 评估压缩、将 async 当作隐藏成功，以及没有记录 placement 就比较 collective benchmark。统一方法是保留“语义—算法—拓扑—时间线—质量”这一证据链，各层结论都需要相应证据。通信优化最终应减少达到质量目标的时间，而不是只改善一个脱离真实模型的通信数字。



## 综合推导：四个 rank 的 ring 与可观测量

用四个 rank、每 rank 16 MB 张量说明通信量口径：先分成四块，每块 4 MB；reduce-scatter 进行三轮，每 rank 每轮发送和接收一块，并对收到的对应块累加，结束时各自拥有一个完整归约块；allgather 再进行三轮，使每 rank 获得其他三个归约块。于是每 rank 共发送 24 MB、接收 24 MB，收发合计 48 MB。若链路允许同时双向传输，关键路径按六轮各 4 MB 的单向时间估算，不能再把收发之和除以同一个单向带宽而重复乘二。

这个例子中 algorithm bandwidth 用原始 16 MB 除以时间，ring 的归一化 bus bandwidth 常再乘 $2(N-1)/N=1.5$，两者数值自然不同。报告 benchmark 时应明确使用哪一个，不能因为 bus bandwidth 大于应用 payload/time 就断言测量造假，也不能将多链路聚合值与单端口线速直接比较。对 ReduceScatter、AllGather 和 AllToAll，归一化因子及 $M$ 定义还可能不同，最好同时保留原始 size、time 和 benchmark 工具的指标定义。

同样四个 rank 放在一个 NVSwitch 节点与分布在四台服务器上，逻辑结果完全相同，物理执行却可能差别很大。前者可能使用特定硬件或库协议，后者要经过 NIC 与多跳网络；如果两 rank 共享一张 NIC，注入竞争又会改变带宽。算法图只是通信依赖图，不能从图上看见所有实际 PCIe/NVLink/交换路径，拓扑发现结果与 rank mapping 是性能解释必需的旁证。

若加入压缩，必须再问归约如何实现：每 rank 独立 scale 的量化值不能直接按原整数加法获得等价浮点结果，稀疏向量的索引不同也需要合并或重排。某些方案通过约束 scale、分块、额外通信或定制 collective 保持高效，另一些则退化成低效交换。只把 $M$ 除以压缩比而保持原算法时间式，是在编码表示与归约实现仍兼容的假设下做预算，不能省略这项前提。

Overlap 调优最后还需要以可保留的模型更新为边界：通信完成的 event 必须在 optimizer 消费梯度前被等待，异步 buffer 在完成前不能被复用或释放，多个 process group 的 collective 次序也需保持一致。性能 trace 上更少的等待若来自漏掉同步，就只是错误实现更早返回。先验证结果与生命周期，再调 bucket、stream 和 channel，才能把通信时间下降解释为有效优化，而非改变了训练语义。

## 重要原文与中英对照

原文定位：**From Parallelism to Communication Patterns**，`#sec-communication-collective-operations-collective-operations-communication-fundamentals-44eb`。

> The workers are not sending arbitrary messages; they are executing choreographed collective operations.

这些 worker 不是在发送任意消息，而是在执行经过编排的集合操作。

原文定位：**FSDP communication patterns**，`#sec-communication-fsdp-patterns`。

> FSDP trades one step-level collective for two per-layer collectives.

FSDP 用每层两类 collective 交换了步级 collective 的执行方式。解读：这是通信粒度变化的概括，具体 gather 次数依参数是否释放及预取策略而变。

原文定位：**Ring AllReduce**，`#sec-communication-collective-operations-collective-operations-ring-allreduce-ffce`。

> Ring AllReduce9 arranges nodes in a logical ring ($0 \to 1 \to \dots \to N-1 \to 0$).

Ring AllReduce 将节点组织成一个逻辑环。原文的 9 为脚注标号，逻辑环不等于物理拓扑必须是环。

原文定位：**Hierarchical Communication**，`#sec-communication-collective-operations-collective-operations-mapping-collectives-topology-3214`。

> The algorithms above assume a flat network where every link has the same bandwidth.

上述算法假定网络是平坦的，也就是每条链路具有相同带宽。

原文定位：**Error feedback: The memory of the journey**，`#sec-communication-collective-operations-error-feedback`。

> The error is deferred, not destroyed.

误差被延迟了，而不是被销毁了。

原文定位：**When to use compression**，`#sec-collective-communication-use-compression-8519`。

> Compression is worthwhile only when the wall-clock time saved per step exceeds the encoding overhead and the extra steps caused by slower convergence.

只有每步节省的墙钟时间超过编码开销和收敛变慢所增加的训练步骤，压缩才值得使用。

## 章节覆盖映射与证据边界

下表将原书全部主要节映射到本笔记的解释位置；原章中的图表与计算案例按机制归纳，练习题不逐题复制。

| 原书节名（及定位） | 笔记对应主题 |
| --- | --- |
| Purpose（`#purpose-5`） | 并行策略如何变成物理通信 |
| From Parallelism to Communication Patterns（`#sec-communication-collective-operations-collective-operations-communication-fundamentals-44eb`） | 并行策略如何变成物理通信 |
| The physics of data movement（`#sec-communication-collective-operations-physics-data-movement`） | 并行策略如何变成物理通信 |
| The gradient’s travel manifest（`#sec-communication-parallelism-patterns`） | 并行策略如何变成物理通信 |
| Mapping the Terrain: Network Performance Modeling（`#sec-communication-collective-operations-collective-operations-network-performance-modeling-0d8e`） | α–β 与 LogP |
| The alpha-beta cost model: Startup tax and transit fee（`#sec-communication-collective-operations-collective-operations-alphabeta-model-f9b4`） | α–β 与 LogP |
| The LogP model（`#sec-communication-collective-operations-collective-operations-logp-model-e45d`） | α–β 与 LogP |
| Putting the model to work: Llama 70B communication budget（`#sec-communication-llama-budget`） | α–β 与 LogP |
| Theory vs. practice: The NCCL reality gap（`#sec-communication-nccl-reality`） | α–β 与 LogP |
| Choosing the Vehicle: Collective Operation Primitives（`#sec-communication-collective-operations-collective-operations-collective-operation-vocabulary-fdc7`） | 六种原语 |
| The six core primitives（`#sec-collective-communication-six-core-primitives-8a66`） | 六种原语 |
| FSDP communication patterns（`#sec-communication-fsdp-patterns`） | 并行策略如何变成物理通信 |
| Engineering the Flow: AllReduce Algorithms（`#sec-communication-collective-operations-collective-operations-allreduce-algorithms-7545`） | AllReduce 算法 |
| Naive approaches vs. the bandwidth bottleneck（`#sec-communication-collective-operations-naive-vs-optimal`） | AllReduce 算法 |
| The bandwidth-optimal lower bound（`#sec-communication-bandwidth-lower-bound`） | AllReduce 算法 |
| Ring AllReduce（`#sec-communication-collective-operations-collective-operations-ring-allreduce-ffce`） | AllReduce 算法 |
| Tree AllReduce（`#sec-communication-collective-operations-tree-allreduce`） | AllReduce 算法 |
| Recursive halving-doubling (butterfly)（`#sec-communication-butterfly`） | AllReduce 算法 |
| Double binary tree（`#sec-communication-double-tree`） | AllReduce 算法 |
| The algorithm crossover point（`#sec-communication-collective-operations-algorithm-crossover`） | AllReduce 算法 |
| Hierarchical Communication（`#sec-communication-collective-operations-collective-operations-mapping-collectives-topology-3214`） | Hierarchical Communication |
| Hierarchical AllReduce（`#sec-communication-collective-operations-collective-operations-hierarchical-allreduce-1338`） | Hierarchical Communication |
| In-network reduction: SHARP and beyond（`#sec-communication-sharp`） | Hierarchical Communication |
| Topology-aware routing（`#sec-communication-collective-operations-collective-operations-topology-detection-selection-2dc7`） | Hierarchical Communication |
| Torus topology (TPU pods)（`#sec-collective-communication-torus-topology-tpu-pods-68b2`） | Hierarchical Communication |
| Rail-optimized routing (NVIDIA DGX)（`#sec-collective-communication-railoptimized-routing-nvidia-dgx-7081`） | Hierarchical Communication |
| Gradient Compression Under Bandwidth Scarcity（`#sec-communication-collective-operations-collective-operations-gradient-compression-7a5c`） | 梯度压缩 |
| Quantization: Reducing precision（`#sec-communication-collective-operations-collective-operations-quantization-reducing-precision-815b`） | 梯度压缩 |
| Block quantization for gradient communication（`#sec-collective-communication-block-quantization-gradient-communication-c883`） | 梯度压缩 |
| Sparsification: Transmitting only important gradients（`#sec-communication-collective-operations-collective-operations-sparsification-transmitting-important-gradients-2cd2`） | 梯度压缩 |
| Top-k sparsification（`#sec-collective-communication-topk-sparsification-40fc`） | 梯度压缩 |
| The convergence problem（`#sec-collective-communication-convergence-problem-43f6`） | 梯度压缩 |
| Error feedback: The memory of the journey（`#sec-communication-collective-operations-error-feedback`） | 梯度压缩 |
| 1-bit Adam: Compression-aware optimization（`#sec-communication-1bit-adam`） | 梯度压缩 |
| Compression trade-offs: Bandwidth vs. convergence（`#sec-communication-collective-operations-compression-tradeoffs`） | 梯度压缩 |
| When to use compression（`#sec-collective-communication-use-compression-8519`） | 梯度压缩 |
| The Communication Library Landscape（`#sec-communication-collective-operations-collective-operations-communication-libraries-nccl-5307`） | 通信库与计算重叠 |
| NCCL: Why it is central to NVIDIA GPU workloads（`#sec-communication-nccl`） | 通信库与计算重叠 |
| MPI: The HPC foundation（`#sec-communication-mpi`） | 通信库与计算重叠 |
| Gloo: Cross-platform flexibility（`#sec-communication-gloo`） | 通信库与计算重叠 |
| Library selection guide（`#sec-communication-library-selection`） | 通信库与计算重叠 |
| Vendor-specific libraries（`#sec-communication-vendor-libs`） | 通信库与计算重叠 |
| Communication-Computation Overlap（`#sec-communication-overlap`） | 通信库与计算重叠 |
| Layer-by-layer overlap（`#sec-communication-layer-overlap`） | 通信库与计算重叠 |
| Bucket fusion（`#sec-communication-bucket-fusion`） | 通信库与计算重叠 |
| Overlap limits: When hiding fails（`#sec-communication-overlap-limits`） | 通信库与计算重叠 |
| Fallacies and Pitfalls（`#sec-communication-collective-operations-collective-operations-fallacies-pitfalls-9cd0`） | 工程诊断与常见误用 |
| Summary（`#sec-communication-collective-operations-summary`） | 工程诊断与常见误用 |

本笔记以本地 EPUB 为事实来源，解释性推导及工程判断已在上下文说明，未运行原书代码、训练作业、硬件基准或故障实验，也未将原书标为 measured 的数据当作本次测量。公式是用于预算和诊断的简化模型，不能替代指定设备、软件版本、输入形状、拓扑及数值精度下的验证；引用中的绝对化表述应连同正文给出的边界阅读。
