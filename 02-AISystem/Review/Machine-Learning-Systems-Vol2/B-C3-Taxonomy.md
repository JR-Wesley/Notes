# 附录 B：C³ 集群诊断框架与效率口径

本笔记面向学习大规模机器学习系统的工程读者，依据 Machine Learning Systems at Scale, Volume II 原书 整理，版本日期为 2026-07-03，原文内部路径为 `EPUB/text/ch032.xhtml`。正文是章节解读与综合总结，精选重要英文与紧邻中文翻译用于核对术语和论证，并非逐字全译；硬件、价格和性能数字均属于原书案例及假设，不表示当前产品保证。


## 三条轴与同一条关键路径

Compute、Communication、Coordination 分别回答加速器是否有效计算、字节是否及时到达、分布式系统是否因同步与运行管理浪费时间。C³ 延续 D·A·M 的证据驱动诊断方法，但把观测范围扩展到多个设备和完整训练窗口。分类的目的在于选择测量与干预位置，不是断言任何现象只属于一个类别；AllReduce 同时搬数据并依赖参与者就绪，checkpoint 同时涉及 I/O、状态一致性和后台资源争用。

从 D·A·M 过渡时，Algorithm 与 Machine 合并进 Compute，Data 扩展成 Communication，原先较小的调度与同步开销作为 Coordination 被突出。单机并非不存在协调，某些单机 Python dispatch 也可十分昂贵；这里是观察尺度的变化。分析低吞吐时，应先确认时间分母：活跃 kernel 窗口、完整 step、完整 job 还是包含排队的分配窗口，选择不同窗口就会得到不同“利用率”。

## Fleet Law 与不重复计时的预算

本附录沿用：

$$
T_{\rm step}=T_{\rm compute}/N+T_{\rm comm}(N)+T_{\rm sync}(N)-T_{\rm overlap}.
$$

计算项包含 local forward、backward 和 optimizer，通信项包含梯度、参数和激活交换，协调项包含 barrier、bubble 和其他执行等待；故障、维护和周期性 checkpoint 常需要在更长窗口内摊销。不能把一次罕见重启直接当每步常量，也不能将等待慢 rank 的同一时间既放进 collective 又放进同步再不加区分地求和。$T_{\rm overlap}$ 应取实际时间线覆盖部分，不能根据“API 是 async”就默认等于通信总时间。

$f_{\rm compute}=(T_{\rm compute}/N)/T_{\rm step}$ 表示步内计算时间比例，并不是全部硬件效率；即使比例很高，计算本身也可能使用低效 kernel。通信比 $\rho=T_{\rm comm}/(T_{\rm compute}/N)$ 小于一只表示存在潜在覆盖窗口，仍需依赖和资源允许；大于一也不能不看关键路径就认为所有差值都暴露。该框架需要以 trace 辅助，而不是用公式制造虚假的确定性。

## 三个交集决定优化的真实代价

Compute∩Communication 的典型问题是是否可以边算边传。较大 microbatch 提供更多计算覆盖时间，却可能增加显存和全局 batch；gradient accumulation 减少通信频次，却改变优化更新频率；通信 kernel 与模型 kernel 共享 SM/HBM 时，二者同时执行可能都变慢。应比较最终 step time，不能仅比较“重叠百分比”。

Communication∩Coordination 关注参与者不均衡：某个节点先发生输入抖动或降频，其他节点在 collective 内等待，表面像通信慢，根因却不是链路带宽。应对比各 rank 的到达时间与实际传输时间，并查找持续慢节点或偶发尾部。层次归约能改变等待传播路径，但完整同步更新最终仍依赖所有必要贡献，不能无条件声称它缩小了故障影响。

Compute∩Coordination 包括 pipeline bubble、checkpoint 暂停与故障后重算。增加 microbatch 可摊薄填充/排空，但改变激活和算子形状；异步 checkpoint 可减少可见暂停，却需要一致快照和后台容量；elastic shrink 允许剩余资源继续工作，但需调整 rank、分片和 batch 语义。优化不是将某一项写成零，而是证明新开销小于被移走的关键路径代价。

## Scorecard、阈值与工具映射

| 观察方向 | 应记录的证据 | 原书启发式 | 解释边界 |
| --- | --- | --- | --- |
| Compute | per-kernel 效率、完整步 MFU、shape 与精度 | MFU 30%/50% 附近分级 | 推理和不规则模型不能套统一阈值 |
| Communication | collective 时间、暴露尾部、带宽与 rank arrival | 通信占比 20%/40% 附近分级 | 总时长和未隐藏时长必须分别记录 |
| Coordination | 重启、checkpoint、bubble、抢占、goodput | goodput 75%/90% 附近分级 | 分母必须明确是否含排队或维护 |

PyTorch Profiler 与 Nsight Compute 确认局部算子，Nsight Systems 观察计算通信时序，NCCL 日志用于确认 topology/backend 与执行路径，NIC/交换计数检查物理和拥塞。Scheduler、Kubernetes/Slurm 事件与恢复日志对应长期协调损失，goodput dashboard 则需要明确“有用工作”的判定，尤其失败后重算不能和最终保留的训练进展重复累计。

原书红黄绿灯是事故期间缩小搜索范围的启发式，不是普适 SLO，也不能因为三个指标过线就宣布所有容易优化的空间都已耗尽。单一低 MFU 不足以定位 Compute，例如通信和 I/O 会让完整步 MFU 同样下降；必须先对其时间窗口做归因。应先获得无相互重叠的预算，再讨论最大可得收益，避免给每个问题都分配一块相同损失。

## 三个案例如何使用，而不是照搬

案例一给出 4,096 GPU、MFU 15%、通信不到 10% 的设定，将调查引向局部工作供给和 kernel。可检查矩阵精度、shape、融合和 batch，但不能因 normalization 使用 FP32 就认定错误，因为部分算子保留精度是正确数值设计。若在相同模型和质量要求下 MFU 从 15% 提高到 50%，纯算术产出比可达约 3.3 倍；其前提是没有其他瓶颈接替，而不是自动获得整条训练流程 3.3 倍收益。

案例二给出 compute 窗口 45% MFU、55% step time 在通信，因此完整步 MFU 约 $0.45\times0.45=20.25\%$。这清楚区分了局部执行效率和总体效率；即使把通信完全消除，按固定原 compute 时间的 Amdahl 上界也只是 $1/0.45\approx2.22$ 倍。压缩、overlap 与层次归约是候选，但层次归约是否减少每 rail 或节点总量须明确，不能把八 GPU 节点直接解释为跨网总通信必然下降八倍。

案例三给出 goodput 60%，损失来自恢复、pipeline bubble、checkpoint、维护和抢占。诊断段单列的 10%+5%+3%+5%=23% 未列入前文 17% 抢占，两处合起来才是 40%；阅读时应把完整预算补齐，不能沿用缺项相加。加快故障检测也需控制误报，错误重启会使 goodput 更差；异步 checkpoint 降低暂停并不等于写入与恢复成本消失。

## Effective FLOP/s 的乘法必须避免重复折损

原书提出 $R_{\rm effective}=R_{\rm peak,fleet}\times\mathrm{MFU}\times\eta_{\rm scaling}\times\eta_{\rm goodput}$，用来提醒多个损失会相乘。该式只有在三个因子使用不重叠的定义时成立：例如 MFU 是局部无通信计算效率，scaling factor 是分布执行额外折损，goodput 是长期运行管理折损。如果 MFU 已按完整分布 step 的 FLOP/总峰值/步时定义，它已包含通信和 bubble，再乘 scaling 会重复惩罚；goodput 若也计入相同 bubble，又重复一次。

可靠做法有两种：直接用最终保留的 useful model FLOPs 除以完整 wall time，得到端到端 effective FLOP/s；或者严格定义各个条件窗口，建立可以相乘的分层比例。原书 100,000 GPU、0.50×0.35×0.60=10.5% 是假设预算示例，不是物理定律，也不是对任意十万卡集群的测量结论。Scaling laws 本身通常以 algorithmic compute 为自变量，如果预算已经明确是实际交付的算法 FLOPs，就不能再说相同预算因系统效率而减少；效率影响的是实现该预算所需的硬件时间和成本。

最终诊断产物应包含瓶颈假设、证据窗口、计量口径、候选改动和预测收益，以及改动后同口径的比较。对 Compute 改内核，对 Communication 改流量与路径，对 Coordination 改执行管理，但始终检查三者相互影响。C³ 的价值在于让“哪里慢”变成可测量且可修正的问题，而不是用分类标签代替真正的 profiling。


## 重要原文与中英对照

原文定位：**From D·A·M to C$^3$**。

> The C$^3$ taxonomy does not replace D·A·M—it extends it.

C³ 分类体系并不取代 D·A·M，而是对它进行扩展。

原文定位：**Intersection Landscape**，`#sec-appdx-c3-taxonomy-intersection-landscape`。

> Production bottlenecks often sit at an intersection where two axes compound.

生产环境瓶颈经常位于两个轴彼此叠加的交界处。

原文定位：**The effective FLOP/s concept**，`#sec-appdx-c3-taxonomy-effective-flops`。

> A fleet’s Effective FLOP/s is the usable throughput after compounding three independent C$^3$ losses:

集群的 Effective FLOP/s 指经过三类独立 C³ 损失复合后可实际使用的吞吐。解读：独立性与不重复计量是使用该乘法的前提，正文给出了具体口径。

## 章节覆盖映射与证据边界

下表将原书全部主要节映射到本笔记的解释位置；原章中的图表与计算案例按机制归纳，练习题不逐题复制。

| 原书节名（及定位） | 笔记对应主题 |
| --- | --- |
| Purpose（`#purpose-18`） | 三条轴与关键路径 |
| How to Use This Appendix（`#how-to-use-this-appendix-1`） | 三条轴与关键路径 |
| From D·A·M to C3^3（`#sec-appdx-c3-taxonomy-from-dam`） | 三条轴与关键路径 |
| Diagnostic Summary（`#sec-appdx-c3-taxonomy-diagnostic-summary`） | 三条轴与关键路径 |
| The Fleet Law（`#sec-appdx-c3-taxonomy-fleet-law`） | Fleet Law |
| Component decomposition（`#sec-appdx-c3-taxonomy-component-decomposition`） | Fleet Law |
| Intersection Landscape（`#sec-appdx-c3-taxonomy-intersection-landscape`） | 三个交集 |
| Compute ∩\cap communication（`#sec-appdx-c3-taxonomy-comp-comm`） | 三个交集 |
| Communication ∩\cap coordination（`#sec-appdx-c3-taxonomy-comm-coord`） | 三个交集 |
| Compute ∩\cap coordination（`#sec-appdx-c3-taxonomy-comp-coord`） | 三个交集 |
| Rules of Thumb（`#sec-appdx-c3-taxonomy-rules-of-thumb`） | Scorecard 与工具 |
| The C3^3 traffic light（`#sec-appdx-c3-taxonomy-traffic-light`） | Scorecard 与工具 |
| The bottleneck diagnostic table（`#sec-appdx-c3-taxonomy-bottleneck-table`） | Scorecard 与工具 |
| C3^3 Case Studies（`#sec-appdx-c3-taxonomy-case-studies`） | 三个案例 |
| Case 1: The underutilized fleet (Compute)（`#sec-appdx-c3-taxonomy-case-1`） | 三个交集 |
| Symptom（`#symptom`） | 三个案例 |
| Diagnosis（`#diagnosis`） | 三个案例 |
| The fix（`#the-fix`） | 三个案例 |
| Case 2: The communication wall (Communication)（`#sec-appdx-c3-taxonomy-case-2`） | 三个交集 |
| Symptom（`#symptom-1`） | 三个案例 |
| Diagnosis（`#diagnosis-1`） | 三个案例 |
| The fix（`#the-fix-1`） | 三个案例 |
| Case 3: The coordination tax (Coordination)（`#sec-appdx-c3-taxonomy-case-3`） | 三个交集 |
| Symptom（`#symptom-2`） | 三个案例 |
| Diagnosis（`#diagnosis-2`） | 三个案例 |
| The fix（`#the-fix-2`） | 三个案例 |
| Production Troubleshooting（`#sec-appdx-c3-taxonomy-production-troubleshooting`） | Scorecard 与工具 |
| Tooling Map（`#sec-appdx-c3-taxonomy-tooling-map`） | Scorecard 与工具 |
| C3^3 Scorecard（`#sec-appdx-c3-taxonomy-scorecard`） | Scorecard 与工具 |
| Scaling Laws Through the C3^3 Lens（`#sec-appdx-c3-taxonomy-scaling-laws`） | Effective FLOP/s 的计量边界 |
| Why scaling laws assume perfect C3^3（`#sec-appdx-c3-taxonomy-scaling-laws-assumption`） | Effective FLOP/s 的计量边界 |
| The effective FLOP/s concept（`#sec-appdx-c3-taxonomy-effective-flops`） | Effective FLOP/s 的计量边界 |
| Summary（`#sec-appdx-c3-taxonomy-summary`） | Effective FLOP/s 的计量边界 |

本笔记以本地 EPUB 为事实来源，解释性推导及工程判断已在上下文说明，未运行原书代码、训练作业、硬件基准或故障实验，也未将原书标为 measured 的数据当作本次测量。公式是用于预算和诊断的简化模型，不能替代指定设备、软件版本、输入形状、拓扑及数值精度下的验证；引用中的绝对化表述应连同正文给出的边界阅读。
