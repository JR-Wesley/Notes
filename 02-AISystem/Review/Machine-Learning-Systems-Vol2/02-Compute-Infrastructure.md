# 计算基础设施：从加速器到机房的约束传递

本笔记面向学习大规模机器学习系统的工程读者，依据 Machine Learning Systems at Scale, Volume II 原书 整理，版本日期为 2026-07-03，原文内部路径为 `EPUB/text/ch011.xhtml`。正文是章节解读与综合总结，精选重要英文与紧邻中文翻译用于核对术语和论证，并非逐字全译；硬件、价格和性能数字均属于原书案例及假设，不表示当前产品保证。


## 物理层次与 Fleet Principles

本章讨论的对象不是孤立的 GPU，而是由 accelerator、node、rack、pod 逐级构成的计算系统，前置导言 Fleet Principles（`EPUB/text/ch010.xhtml`）把这种视角称为 Machine Learning Fleet。单机系统通常围绕 Data、Algorithm、Machine 分析，集群则必须同时核算 Compute、Communication、Coordination：增加算力会提高数据供给和同步需求，扩大内存会增加远程访问，降低某类等待又可能增加调度复杂度。这是分析代价转移的工程框架，并非声称所有优化都不可能同时改善多个指标的严格守恒定律。

原书反复使用 175B 参数模型作为尺度参照，意义在于把抽象限制落到可计算的字节量和功率上。其 FP16 权重约为 350 GB，超过单卡容量，因此首先需要切分；切分之后，层内交换把互连加入关键路径；节点聚集后，功率密度和散热决定机架设计；更多机架连接后，二分带宽、故障域与调度决定能否持续训练。每一层解决上一层的问题，同时暴露新的限制，因此不能在采购完成后才补做网络、冷却和存储规划。

导言中的散热边界可以写成热移除率 $\dot Q_{\rm limit}=\Delta Q/\Delta t$，它约束的是单位时间能移走多少热量，而不是设备摆放是否还有空间。规模增大还使组件故障成为常态，在独立、近似恒定失效率模型下，系统失效率等于关键组件失效率之和；真实电力、网络和冷却故障常有相关性，不能只用 GPU 数量估算。可用算力最终取决于设备能否在完整训练窗口内同时保持工作，而非一瞬间的峰值总和。

## 加速器谱系：专用化、可编程性与封装

CPU 为分支预测、乱序执行、复杂缓存和低延迟控制流投入大量资源，这些设计服务通用程序；大规模矩阵运算拥有规则的数据流和较高复用，专用硬件可以减少这种 generality tax。GPU 通过 SIMT、线程切换和专用矩阵单元兼顾吞吐与可编程性，TPU 的 systolic array 则让操作数在相邻乘加单元间规律流动，减少重复取指与中间数据搬运。定制 ASIC 可进一步贴合稳定工作负载，但模型结构变化、编译器支持和开发周期会变成长期风险，不能把 CPU、GPU、TPU、ASIC 当成从差到好的单向排名。

GPU 的优势不仅来自算术单元，还来自生态和开发迭代速度；不规则控制流、动态形状与自定义算子较多时，编程支持可能比某个标准矩阵 benchmark 更重要。TPU 与 XLA 的共同设计适合可编译成稳定图的数据流，但编译开销和算子映射仍需计入迭代成本。原书回顾 GPU 从 Volta Tensor Core、Ampere 的低精度支持，到 Hopper、Blackwell 针对内存、互连和精度的演化，以及 TPU 从推理芯片向 Pod 级训练系统演化，重点是每代设计回应了什么瓶颈，而非背诵型号。

Wafer-scale engine 通过在整片晶圆上保留计算和通信网络，缩短芯片间路径，但需要缺陷感知路由、大规模供电和专门冷却。它仍受片上 SRAM 容量限制，原书 44 GB 片上存储与 350 GB 权重的比较表明，大模型依然需要外部 weight streaming，通信墙只是从芯片互连转到外部注入带宽。Chiplet 则用多个小 die 通过封装内高速互连接合，绕开单次光刻 reticle 限制并改善制造经济性；其逻辑设备抽象并不意味着 die 间带宽和热分布完全均匀。比较这些方向时，应同时看数据能否驻留、跨边界次数、软件如何调度，以及失效如何被隔离。

## Memory Wall 与 Roofline：先判断数据是否喂得上

内存容量回答“状态能否放下”，带宽回答“状态能否及时送达”，二者不能互代。HBM 通过堆叠 DRAM、宽接口和近距离封装提供高带宽，但不是无限容量，也不是所有算子的实际吞吐。寄存器、shared memory、L2 与 HBM 组成层级，离算术单元越近通常容量越小、访问越便宜；优化的根本工作是借助 tiling、融合与复用，让同一字节支持更多有效计算，而不是单纯增加内存读写次数。

对单个算子或定义明确的阶段，Roofline 模型为：

$$
R_{\rm attainable}\leq\min(R_{\rm peak}, B_{\rm mem}I),\qquad I=F/D,\qquad I_{\rm ridge}=R_{\rm peak}/B_{\rm mem}.
$$

其中 $F$ 是 FLOP 数，$D$ 是所分析内存层级的传输字节，$B_{\rm mem}$ 是该层级可用带宽，$R_{\rm peak}$ 必须与计算精度和稀疏条件一致。原书以 989 TFLOP/s 与 3.35 TB/s 得到约 295 FLOP/byte 的 ridge point；低于该点主要受带宽限制，高于该点才可能接近算术上界。模型给上界而非保证，launch、依赖、占用率、对齐以及算子混合都可能使实际点落在 roofline 下面。

Batch=1 的稠密自回归 decode 可近似每 token 读取一次权重。175B FP16 权重为 350 GB，计算约 $2P$ FLOP，故仅以权重计的强度约 1 FLOP/byte；若只有一个 3.35 TB/s 等效通路，传输下界约为 104 ms，而非对实际多 GPU 服务直接给出的延迟预测。分片可汇聚多卡带宽，量化减少字节，batching 提高复用，KV cache、attention 和同步又增加其他代价。大 batch 训练将矩阵向量乘转为矩阵矩阵乘，提高权重复用，但“超过 ridge 后内存无关”仍只是简化模型，实际激活、优化器和非 GEMM 算子仍会消耗带宽。

## 精度、Tensor Core 与可持续吞吐

Tensor Core 的基础是分块矩阵乘加 $Y=AB+C$，适合 dense linear、卷积映射和部分 attention 运算；embedding lookup、归一化和元素级操作不自动获得相同比例的加速。不同矩阵形状、维度对齐、批大小和 tile 利用率决定有效吞吐，低精度峰值不能代替端到端训练速度。原书跨代图沿用各代宣传的低精度模式，因此含有精度变化，不是严格同精度比较。

降低精度可能同时减少容量、传输量并提高算术吞吐，但适用性由数值范围、舍入误差、累加方式和训练配方共同决定。FP16、BF16、FP8 与更低位格式不能仅用 bit 数排名，尤其优化器状态、master weights、归一化及敏感层可能继续保留高精度。权重量化是否帮助 latency，还依赖解量化开销、内核支持与 batch 区间；峰值精度模式没有被实际算子使用时，采购指标也就没有转化成工作负载收益。

原书强调峰值与持续吞吐的差距，工程上应固定模型、序列长度、全局 batch、精度、并行映射和质量目标，再测 useful tokens/s、time-to-quality、MFU、能耗与稳定性。只跑矩阵乘会隐藏输入管线、通信和检查点成本，只看 GPU busy 又可能把通信 kernel 或无效 padding 计成生产率。数据搬运还具有能耗代价，原书以 HBM 读取 16 bit 操作数与一次 FP16 MAC 比较，说明复用同时改善时间与能量；这些 pJ 数字是案例，不应移植到任意制程和链路。

## Node：互连拓扑与完整内存预算

节点将多卡放在一个机箱中，并不自动把它们变成单一均匀内存设备。NVLink/NVSwitch 服务高速 GPU 间交换，PCIe 连接 CPU、GPU、NIC 和 NVMe，root complex、交换机与 NUMA 归属决定可并行的数据路径。需要区分链路单向带宽、双向合计、每 GPU 注入带宽与全节点汇总带宽；例如原书用 900 GB/s 双向 NVLink 与 450 GB/s 单向传输预算，直接把双向总数代入单向缓冲区拷贝会低估时间。

逻辑 Ring AllReduce 与物理 ring 拓扑并不是同一件事，通信库可以在交换网络上构建逻辑 ring。环形布线节省端口，但任意节点对或多样化并行模式可能需要多跳并竞争链路；全连接随节点数增加布线成本迅速增长；交换式互连以成本、功耗和交换容量换取更灵活的通信映射。原书部分段落将 tensor parallelism 概括为 all-to-all 需求，应读作层内广泛通信需求，而不意味着标准 Transformer TP 必然调用 AllToAll primitive，常见实现使用 AllReduce、AllGather 和 ReduceScatter。

训练预算必须逐项列出权重、梯度、优化器、激活、临时工作区和通信缓冲。以 175B、FP16 权重和梯度、FP32 Adam 两个矩为例，权重 350 GB、梯度 350 GB、两矩 1,400 GB，合计约 2.1 TB，还未计激活及可能的 FP32 master weights；八张 80 GB GPU 的 640 GB 总量显然不够。TP 只分割模型对应的状态，不自动提供 DP 方向的 ZeRO 分片；offload 减轻 HBM 压力但占用 PCIe/DRAM 带宽，activation checkpointing 以重算换空间。容量审计应使用峰值并预留碎片与临时 buffer，而非刚好填满名义 HBM。

节点健康管理同样属于架构设计。纠正性 ECC 上升、温度异常、链路重训练和 NIC 降速可能先表现为慢节点，随后才变成硬错误；一个 TP 参与者失效即可破坏整个组的执行。预先 burn-in、健康检测与分配隔离可减少大作业失败的代价，但不能据一个平均 MTBF 推断所有故障独立。数据加载还会与 checkpoint、NIC 访问共享 PCIe 路径，因此单独测出的各链路峰值不能全部同时相加。

## Rack、Pod 与机房经济性

从节点到机架，核心问题转为电源、热流、布线、结构与维护。高密度机架需要在供电冗余、PDU/VRM、冷却液分配、机柜重量和检修空间之间共同设计；液冷是热密度超过风冷可用包络时的工程响应，不是所有 AI 服务器一律必须使用的定律。冷却液泄漏、烟雾、湿度和振动监控用于保护高价值设备与降低相关故障。原书数值体现特定设备、机架布局和设施条件，不能直接作为建筑设施验收标准。

PUE 定义为 $P_{\rm facility}/P_{\rm IT}$，例如 1.5 表示每单位 IT 功率需要 1.5 单位设施输入；它度量设施额外开销，不衡量模型训练是否有用。低 PUE 集群如果算力长期空闲，其每个有效 token 成本仍可能很高。同步训练还可能使大量设备同时从计算切换到通信，形成电力瞬变；平均功率不能代表瞬态供电、冷却裕量或极端工况。可维护性、供电接入周期和实际 commissioning 往往是落地关键路径。

Pod 把多个 rack 连接成共享的高速网络与设施域，Warehouse-Scale Computer 视角要求把网络当总线、存储当数据供应系统、故障处理当正常执行的一部分。高频 TP 通常留在最快域，PP 在相邻计算岛传递激活，DP 通过较大范围交换梯度，但该映射需要模型大小、微批次数和真实拓扑支持，不能机械按“节点/机架/Pod”三个标签分配。更多 GPU 只在 compute 缩短超过通信、同步与故障损失增加时改善完成时间。

经济比较应以可交付工作量为分母：硬件折旧、设施投入、电力、运维和停机损失共同进入 TCO。提高利用率能把固定成本摊到更多训练工作，却不能为追求占用率而让任务彼此干扰；共享集群必须区分排队利用率、硬件忙碌率和达到质量要求的有效进展。云与自建的利用率交点依赖采购价、租赁价、生命周期和负载弹性，原书强调的是建立阈值模型，不给所有团队统一的采购答案。

## 移动瓶颈的新技术与工程判断

CXL 把内存容量扩展到可组合资源池，适合冷数据、阶段性状态和较慢访问的 embedding/optimizer 部分，但远端容量不能视为 HBM 带宽替代。Wafer-scale 将通信移入晶圆后，外部权重流与容量更重要；2.5D interposer、CoWoS 和 3D stacking 缩短数据路径后，封装功率与热密度更突出。长期机房规划应问每项技术移动了哪一个边界、新边界出现在哪里，而不是简单追逐最新芯片。

本章最有用的操作顺序是先定义工作负载与质量/延迟目标，计算状态容量和数据强度，再选择并行映射与互连，随后验证 rack/pod 电热包络和全生命周期成本。错误通常来自只优化可见规格：先买 GPU 再补冷却、只看 HBM 容量、不看有效带宽、把所有 GPU-hour 当等价、通过升级网络治疗输入饥饿，或把 burn-in 当可压缩工期。任何结论都应能追溯到一个具体的瓶颈及其测量方法，而非“更贵的设备更快”的直觉。



## 综合算例：同一个模型为何需要三份不同预算

把 175B 模型从概念移到设备上，至少要区分推理驻留、训练驻留和长期运行三份预算。第一份只问权重能否放下，FP16 权重 $175\times10^9\times2=350$ GB，八卡平均分片是每卡 43.75 GB；这一步只是静态权重预算，不能据此宣布八张 80 GB GPU 已经足够训练。第二份把同精度梯度和两份 FP32 Adam moments 加回，总量达到约 2.1 TB，每卡平均约 262.5 GB，尚未包含激活和额外 master weights，立即说明还需其他分片维度、offload 或不同训练方法。第三份再问这个配置能否在多周内持续交付训练进展，需要把 checkpoint、重启、机房功率和网络共享计入。

这个算例也解释为什么“加卡”存在多种含义：TP 增加模型切分度，DP 增加不同数据副本，PP 增加模型阶段，三者对内存和通信的影响不同。在每个参数已经归属于一个 TP shard 后，DP 方向的 optimizer 分片可以继续减少冗余；如果没有 DP group，就不能以“开了 ZeRO-1”直接把状态再除以 TP 卡数。严谨预算应按每类状态的实际归属分别计算，再在关键时刻求和，而不是把一个总量依次除以所有并行系数。

对推理，再用权重除以有效带宽得到理想 movement floor：如果八个独立分片可同时流式读取，且各 GPU 均能提供相同有效带宽，权重读取下界可以近似按聚合带宽降低，但生成一 token 仍需层间依赖和 TP collective，不能把八个峰值带宽直接理解为八倍实际 token/s。Batching 会让一次权重加载服务多条序列，提高总吞吐；与此同时，每条序列的 KV cache 和排队时间增加，所以服务目标必须明确是 throughput、time to first token 还是 inter-token latency。

经济预算则把这些路径上的实际时间变成成本。若两款设备峰值相差两倍，但瓶颈都是相同 NIC 上的通信，它们的完整训练时间可能接近；如果较便宜设备需要更多张才能满足容量，额外节点、网络、机架与故障率又可能抵消单卡价差。购买决策应以完整可执行配置比较，并保持相同模型质量和期限，而非比较孤立的美元/TFLOP。任何暂时无法测得的利用率或电价都应标为假设，并做敏感性分析，避免把计划表中的精确小数误认为已确认结果。

## 重要原文与中英对照

原文定位：**The Infrastructure Walls**，`#sec-compute-infrastructure-infrastructure-walls-4f2c`。

> The physical stack begins at the silicon die and expands outward through four levels.

物理系统从硅片出发，向外扩展为四个层级。解读：这里的层级是 accelerator、node、rack、pod，扩展同时改变容量、通信、电热与可靠性约束。

原文定位：**Accelerator Spectrum**，`#sec-compute-accelerator-spectrum`。

> The spectrum is not a ranking from “bad” (general-purpose CPU) to “good” (custom ASIC), but a continuum of trade-offs where each position offers the best match for a different combination of workload characteristics and deployment constraints.

这个谱系并不是从“差”的通用 CPU 到“好”的定制 ASIC 的排名，而是一个权衡连续体，各位置适合不同的工作负载特征与部署约束。

原文定位：**Memory bandwidth and token latency**，`#sec-compute-infrastructure-memory-bandwidth-token-latency-1b38`。

> The distinction between memory capacity (how many gigabytes the HBM can store) and memory bandwidth (how many terabytes per second it can deliver) is one of the most practically important concepts in ML infrastructure.

内存容量意味着 HBM 能保存多少 GB，内存带宽意味着每秒能交付多少 TB；区分二者是机器学习基础设施最重要的实用概念之一。

原文定位：**Peak vs. sustained throughput**，`#sec-compute-infrastructure-peak-vs-sustained-throughput-625a`。

> A critical distinction for infrastructure planning is the difference between peak throughput (the maximum the hardware can achieve on a synthetic benchmark) and sustained throughput (what the hardware actually delivers during real training runs).

基础设施规划必须区分峰值吞吐，即硬件在合成基准下的上限，与持续吞吐，即真实训练实际交付的性能。

原文定位：**Node health and reliability**，`#sec-compute-infrastructure-node-health-reliability-56a6`。

> The node is the fundamental failure domain in the fleet hierarchy.

节点是集群层级中的基本故障域。解读：这一陈述针对节点内紧耦合训练，实际故障影响还取决于进程组、容错设计和故障类型。

原文定位：**Compute express link (CXL)**，`#sec-compute-cxl`。

> An important node-architecture technology is Compute Express Link (CXL)14, a cache-coherent interconnect built on the PCIe physical layer that enables CPUs, accelerators, and memory expansion devices to share a coherent address space.

Compute Express Link（CXL）是一项重要的节点架构技术，它是建立在 PCIe 物理层上的缓存一致性互连，使 CPU、加速器和内存扩展设备能够共享一致地址空间。

## 章节覆盖映射与证据边界

下表将原书全部主要节映射到本笔记的解释位置；原章中的图表与计算案例按机制归纳，练习题不逐题复制。

| 原书节名（及定位） | 笔记对应主题 |
| --- | --- |
| Purpose（`#purpose-1`） | 物理层次与 Fleet Principles |
| The Infrastructure Walls（`#sec-compute-infrastructure-infrastructure-walls-4f2c`） | 物理层次与 Fleet Principles |
| Accelerator Spectrum（`#sec-compute-accelerator-spectrum`） | 加速器谱系 |
| Wafer-scale engines（`#sec-compute-wafer-scale`） | 加速器谱系 |
| Chiplet-based accelerators（`#sec-compute-chiplet-accelerators`） | 加速器谱系 |
| Evolution of GPU architectures（`#sec-compute-infrastructure-evolution-gpu-architectures-566b`） | 加速器谱系 |
| Evolution of TPU architectures（`#sec-compute-tpu-evolution`） | 加速器谱系 |
| The Memory Wall（`#sec-compute-memory-wall`） | Memory Wall 与 Roofline |
| HBM: Breaking the memory wall（`#sec-compute-hbm`） | Memory Wall 与 Roofline |
| HBM generations and the scaling boundary（`#sec-compute-infrastructure-hbm-generations-scaling-frontier-5827`） | Memory Wall 与 Roofline |
| Memory bandwidth and token latency（`#sec-compute-infrastructure-memory-bandwidth-token-latency-1b38`） | Memory Wall 与 Roofline |
| Roofline model（`#sec-compute-roofline`） | Memory Wall 与 Roofline |
| Tensor Cores and matrix units（`#sec-compute-tensor-cores`） | 精度与可持续吞吐 |
| Peak vs. sustained throughput（`#sec-compute-infrastructure-peak-vs-sustained-throughput-625a`） | 精度与可持续吞吐 |
| Power wall and thermal constraints（`#sec-compute-power-wall`） | 工程判断 |
| Accelerator selection for ML workloads（`#sec-compute-accelerator-selection`） | 精度与可持续吞吐 |
| Precision and throughput trade-offs（`#sec-compute-infrastructure-precision-throughput-tradeoffs-49a5`） | 精度与可持续吞吐 |
| Energy cost of data movement（`#sec-compute-infrastructure-energy-cost-data-movement-3cd1`） | 精度与可持续吞吐 |
| Benchmarking accelerator performance（`#sec-compute-infrastructure-benchmarking-accelerator-performance-6920`） | 精度与可持续吞吐 |
| Inference-specific infrastructure considerations（`#sec-compute-infrastructure-inferencespecific-infrastructure-considerations-10c9`） | 精度与可持续吞吐 |
| The accelerator decision matrix（`#sec-compute-infrastructure-accelerator-decision-matrix-8bba`） | 精度与可持续吞吐 |
| The Node（`#sec-compute-node`） | Node |
| Bandwidth hierarchy（`#sec-compute-bandwidth-hierarchy`） | Node |
| The PCIe hierarchy within a node（`#sec-compute-infrastructure-pcie-hierarchy-within-node-c56f`） | Node |
| Dense node designs（`#sec-compute-dense-nodes`） | Node |
| Alternative node architectures（`#sec-compute-infrastructure-alternative-node-architectures-2e3c`） | Node |
| Node health and reliability（`#sec-compute-infrastructure-node-health-reliability-56a6`） | Node |
| Node memory partitioning（`#sec-compute-node-memory`） | Node |
| Putting it together: Memory budget exercise（`#sec-compute-infrastructure-putting-together-memory-budget-exercise-f357`） | Node |
| Data loading and I/O pipeline（`#sec-compute-data-loading`） | Node |
| The Rack（`#sec-compute-rack`） | Rack、Pod 与机房经济性 |
| Rack design considerations（`#sec-compute-rack-design`） | Rack、Pod 与机房经济性 |
| Facility reliability and environmental controls（`#sec-compute-infrastructure-physical-security-environmental-controls-7132`） | Rack、Pod 与机房经济性 |
| The Pod（`#sec-compute-pod`） | Rack、Pod 与机房经济性 |
| WSC architecture principles（`#sec-compute-wsc-principles`） | Rack、Pod 与机房经济性 |
| Infrastructure Technologies That Move the Walls（`#sec-compute-emerging`） | 物理层次与 Fleet Principles |
| Compute express link (CXL)（`#sec-compute-cxl`） | 移动瓶颈的新技术 |
| Wafer-scale integration（`#sec-compute-wafer-scale-integration`） | 移动瓶颈的新技术 |
| Advanced packaging（`#sec-compute-advanced-packaging`） | 移动瓶颈的新技术 |
| Fallacies and Pitfalls（`#sec-compute-fallacies-pitfalls`） | 工程判断 |
| Summary（`#sec-compute-summary`） | 工程判断 |

本笔记以本地 EPUB 为事实来源，解释性推导及工程判断已在上下文说明，未运行原书代码、训练作业、硬件基准或故障实验，也未将原书标为 measured 的数据当作本次测量。公式是用于预算和诊断的简化模型，不能替代指定设备、软件版本、输入形状、拓扑及数值精度下的验证；引用中的绝对化表述应连同正文给出的边界阅读。
