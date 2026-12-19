# 第 7 章：Fault Tolerance｜大规模训练与服务的容错

本章面向设计分布式训练和推理平台的读者，核心问题是如何在组件持续失效时保留可信状态、恢复有效进度，并把恢复成本纳入容量与服务目标。来源为 Machine Learning Systems, Volume II 的 `EPUB/text/ch017.xhtml`，原章标题 **Fault Tolerance**；定位以下均使用原节名，摘录后紧接中文翻译。笔记以解读和总结为主，不是全章逐句翻译。书中设备故障率、集群规模、存储带宽、成本和性能数字均是原书 2026-07-03 版本中的假设或转述案例，本次未独立实测，不能作为当前设备或平台的保证。

## 1. 规模把故障变为日常工作负载

> Systems must be designed expecting failure, not hoping to avoid it.

系统设计必须预期故障会发生，而不能寄希望于避开故障。——原节：Failure Analysis at Scale / The mathematics of inevitable failure。

单个 GPU 的长寿命无法直接转化为大集群的长时间连续运行。同步训练把设备通过 collective 绑定为一个逻辑执行单元，任一 rank 卡住都可能阻塞其余参与者，因此增加 GPU 一方面增加算力，另一方面增加需要同时正常工作的组件数。容错的目标并不是使所有硬件永远正常，而是使故障的检测、隔离、状态回滚与继续执行成为普通运行路径。这里需要区分 fault、error 与 failure：物理或软件缺陷是故障原因，错误是内部状态偏离，系统失效则是对外服务或计算行为违反要求；错误可能被掩蔽，也可能传播后才显现。

假定组件故障相互独立、故障率在观察期内恒定，而且任何一个组件失败都会中断任务，则组件的存活概率为 $R_i(t)=e^{-\lambda_i t}$，串联系统的可靠性为：

$$
R_{\mathrm{system}}(t)=\prod_{i=1}^{N}R_i(t)
=e^{-t\sum_i\lambda_i},\qquad
\mathrm{MTBF}_{\mathrm{system}}=\frac{1}{\sum_i\lambda_i}.
$$

对相同组件，上式简化为 $\mathrm{MTBF}_{\mathrm{component}}/N$。原书以单 GPU 50,000 小时、10,000 张 GPU 为算例得到 GPU-only MTBF 为 5 小时；计入每 GPU 的 PCIe、每八卡节点共享的电源和网络后，总故障率约为 $0.2708/\mathrm{hour}$，MTBF 下降至约 3.69 小时。共享组件应按实际组件数计入，不能为每张 GPU 重复计入整个节点电源的故障率。这里的 MTBF 是统计均值，不意味着每隔固定时长必然发生一次故障，也不等于某次运行的存活概率。

原书另外用 $0.9999^{10000}\approx0.37$ 说明“每个设备瞬时可用率很高”仍不能保证“所有设备同时可用”。这是独立可用状态的组合示例，与从某个初始时刻持续无故障的可靠性函数不是同一个量。真实集群存在机架电源、交换机、冷却、软件升级等共同原因，不能机械应用独立乘积；生命周期中的早期失效率与老化失效率也违反恒定故障率假设，浴盆曲线因此提示运维要做 burn-in、按设备年龄分层并监测温度和错误计数。

## 2. 故障分类决定检测与恢复方式

> The temporal signature of a hardware fault determines that response.

硬件故障在时间上的表现决定了应采取何种响应。——原节：Hardware Fault Taxonomy / Hardware fault impact on ML systems。

时间维度可分为瞬态、永久和间歇性故障；外部行为又可分为 fail-stop、性能变慢的 gray failure，以及仍返回合法形状但错误数值的 silent data corruption（SDC）。两种分类相互补充，例如永久的计算单元缺陷可能一直产生错误梯度，却从不触发进程退出；瞬时网络拥塞则可能产生超时，实际设备随后恢复。分类的工程价值是决定“重试、回滚、隔离、替换”中哪一种能消除原因。

| 故障形态 | 在 ML 系统中的表现 | 检测与处置的关键边界 |
| --- | --- | --- |
| 瞬态 bit flip 或通信错误 | 权重、激活、梯度或数据被改写 | ECC、校验与重算覆盖不同路径；未被检测到的错误不能靠普通 retry 自动恢复 |
| 永久缺陷 | 特定算术路径反复产生偏差，或设备停止响应 | 隔离并替换设备；单纯重启可能稳定复现同一错误 |
| 间歇性缺陷 | 在高温、高负载或某种访问模式下出现异常 | 保留设备、温度和负载关联证据，避免短时健康检查把坏设备重新放回池中 |
| 软件错误 | 内存泄漏、竞争、死锁、数据预处理和数值错误 | 回到版本、输入、并发顺序及训练状态；硬件冗余不会修复一致的软件缺陷 |
| 相关故障 | 同机架、同电源域或同次部署的多个副本一起失败 | 副本跨故障域部署，明确共同依赖，演练域级失效 |

浮点数的 bit flip 不具有均匀影响：符号位、指数位和尾数位分别改变方向、数量级和精度，不能把“神经网络对噪声鲁棒”推广为“任意硬件错误都无害”。SGD 对一定程度的随机扰动有容忍度，却无法保证承受重复偏置、错误的数据分布或持续污染的 optimizer state。推荐系统还可能对 embedding 新鲜度特别敏感，长时间恢复即使没有损失权重，也可能使业务质量下降；LLM 服务则需要考虑已生成上下文及 KV cache。不同模型的容错优先级因此不能完全共用同一模板。

## 3. SDC 使恢复问题升级为验证问题

> ECC is a necessary layer, but it is not an end-to-end correctness proof for a training run.

ECC 是必要的一层保护，但它并不是一次训练运行端到端正确性的证明。——原节：Fallacies and Pitfalls。

Check-and-verify 的核心是在状态提交之前检查结果可信性。在 gradient shard 或归约缓冲区上计算 checksum、hash 或冗余归约，与正确性上可比较的副本或独立结果核对，若不一致就阻止 optimizer step，避免把局部损坏变成持久参数污染。必须注意，任意两个数据并行 rank 的本地梯度本来就可能不同，只有对应同一逻辑数据的结果才有直接比较意义；对同一错误结果重复计算摘要，也不能发现发生在摘要之前且已被所有副本共同继承的错误。检查的位置和独立性与摘要算法本身一样重要。

数据文件校验、checkpoint shard 校验、梯度与激活异常监测、数值范围检查和周期性模型评估构成多层证据。NaN 检测能拦住某些数值灾难，却不能覆盖“有限但错误”的结果；验证集指标下降可能提示问题，却通常不能快速定位是哪一张卡或哪一个输入损坏。系统需要记录数据标识、代码版本、设备身份、训练 step 和可重放的随机状态，使异常能够在另一设备或受控环境中复现。

> The choice of fault or error model is central to robustness evaluation.

故障模型或错误模型的选择，是鲁棒性评估的核心。——原节：Fault Injection Tools and Frameworks / Fault and error models。

故障注入要说明持续时间、位置和粒度。直接改写 PyTorch 权重张量容易控制，适合观察值错误如何影响模型，但不能完整代表寄存器、控制流、缓存、互连或时序故障；FPGA、微架构仿真和物理注入更贴近不同硬件层，却带来成本和可扩展性限制。一个在单 bit 瞬态模型下有效的检测器，不因此覆盖永久多 bit 缺陷。验证报告应同时给出检出率、误报、恢复是否成功和故障传播范围，不能只以“进程重新启动”为成功标准。

## 4. Checkpoint 必须同时保存状态、协调一致性和可恢复性

训练 checkpoint 不只是参数文件，还通常涉及 optimizer moments、master weights、学习率调度器、随机数状态、数据加载进度及分布式布局信息。保存哪些张量取决于精度策略和训练框架，因此原书不同位置的混合精度 optimizer footprint 与完整训练状态体积不能混为同一个大小。读写时间应由实际总字节数、持续聚合带宽和协调开销决定；多个节点并行写共享出口，不会使出口的物理带宽自动倍增。

> Checkpointing too frequently wastes time on I/O; checkpointing too rarely wastes time re-computing work after a failure.

检查点保存得过于频繁，会把时间浪费在 I/O 上；保存得过少，则会在故障后浪费时间重新计算已经做过的工作。——原节：Failure Analysis at Scale / The Young-Daly law: Optimal checkpointing。

令 $C=T_{\mathrm{write}}$ 为阻塞等效写入成本、$M$ 为系统 MTBF、$\tau$ 为近似的保存间隔，稀疏故障和小开销下的浪费率可写为：

$$
W(\tau)\approx\frac{C}{\tau}+\frac{\tau}{2M},\qquad
\tau_{\mathrm{opt}}\approx\sqrt{2CM}.
$$

前一项是保存开销，后一项是假设故障在间隔内近似均匀时平均损失半个间隔的工作。平方根公式是原章称为 Young–Daly 的一阶近似，不应冒充包含所有恢复、暂停和二阶项的精确 Daly 公式。恢复时间若显著，必须加入总体浪费和服务预算，并采用适合实际假设的恢复感知模型，而不是不加解释地把 restart time 塞进每次保存成本。本章算例 $M=3.69$ 小时、$C=37$ 秒给出约 991 秒、即 16.5 分钟的间隔；图示采用的其他圆整数值会得到不同结果。

同步保存便于建立全局一致切面，但最慢 rank、barrier 和共享存储会放大停顿。异步保存先冻结或复制一致状态，再把 GPU→CPU staging 和持久化放到后台，与后续计算重叠；收益依赖足够的主存、拷贝带宽和后台吞吐，若后台赶不上训练或复制期间状态被覆盖，异步机制会积压或产生不一致。必须区分“已快照到内存”“已写入本地 NVMe”和“已提交到跨节点耐久存储”，三者可抵抗的故障域不同。

集中式 checkpoint 容易管理，却可能受单写入者内存和带宽限制；分布式或 sharded checkpoint 让各 rank 保存本地状态，需用 manifest 标明完整 shard 集合、step、布局、校验值及提交状态。提交协议必须防止部分 shard 已写完但元数据未完成时被错误宣布成功。原书以 two-phase commit 解释 prepare/commit 的协调思想，同时其阻塞风险仍须处理。恢复时只读取经过完整性与一致性验证的已提交 checkpoint，并保留旧版本作为回退；“写文件成功”不等于“恢复演练成功”。

## 5. 检测、恢复与弹性需要共同维护训练不变量

> A mature deployment can use warm restart as the fast path with cold restart as the safety net.

成熟的部署可以把 warm restart 作为快速路径，并用 cold restart 作为安全回退路径。——原节：Failure Detection and Recovery / Warm restart vs. cold restart。

恢复时间由检测、进程或任务重启、状态加载与 warmup 共同组成：$T_{\mathrm{recovery}}=T_{\mathrm{detect}}+T_{\mathrm{restart}}+T_{\mathrm{load}}+T_{\mathrm{warmup}}$。心跳、collective timeout、设备健康指标和进度监测应相互补充；心跳正常只能证明控制线程仍活着，并不能证明 GPU 在推进训练。过短 timeout 会把慢节点当成故障而触发昂贵重启，过长 timeout 则让其余 GPU 空等。书中的 $H+k\sigma_d$ 是对心跳周期和延迟抖动的启发式，不能直接给出任意重尾网络延迟下的误报概率。

Cold restart 丢弃内存状态并从持久化 checkpoint 恢复，逻辑清晰但浪费健康 worker 的有效状态；warm restart 保留可验证的健康状态，只替换故障成员并重建通信组，缩短加载路径却增加 communicator、CUDA 内存、成员视图和失败重入的复杂性。自动恢复流程应先检测与判定，再隔离或替换，随后恢复状态，最后检查训练是否确实继续。若重建过程中再次出错，要能够退回已验证的冷恢复路径，而不是无限循环重试同一个坏节点。

Elastic recovery 改变 worker 数量或分区布局，必须重新 rendezvous、重分配模型和 optimizer shard，并恢复数据消费状态。总 batch size 通常由数据并行度、每 rank microbatch 和梯度累积共同决定，缩容时可以调整累积次数保持其不变，但这会改变 step time；如果改 batch size，就要重新考虑学习率和收敛特性。原书给出的线性或平方根学习率缩放只能视为具有特定研究前提的启发式，不能推广成任何模型恢复后的正确公式。Spot instance 的提前通知能帮助保存状态，但通知窗口不一定足以完成多 TB 写入，弹性也不能代替可验证的 checkpoint。

## 6. Serving 的容错围绕请求时限与会话状态

训练可以用较长恢复换取最终进度，推理服务却要在用户请求时限内处理故障。无状态模型副本能够比较容易地重路由请求；有状态 LLM 服务还涉及 prompt、生成位置、随机采样状态和 KV cache。丢失 cache 未必丢失逻辑对话，但重新 prefill 会显著增加恢复延迟，复制每个 token 的 cache 又消耗互连和存储。不同产品可在热备、异步复制、状态迁移和请求重放之间选择，前提是明确允许的状态损失与恢复时限。

独立副本的理想可用率为 $A=1-\prod_i(1-A_i)$，但只有副本的故障域足够独立且路由、状态存储等共同依赖没有一起失效，冗余才提供预期收益。同机架的三副本不能抵抗机架断电；跨区域放置又会引入状态同步延迟、成本和一致性取舍。健康检查需要区分存活、就绪和真实请求质量，负载均衡器应停止向异常副本送新请求，并处理已有会话的迁移或重试，避免重试风暴放大故障。

Graceful degradation 按成本和质量降级：大模型不可用时回退小模型，特征服务超时时使用缓存或默认特征，过载时按优先级 load shedding，并用 circuit breaker 隔离持续失败的依赖。降级不能只监测错误率，因为模型回退可能保持 HTTP 成功却降低业务质量；应同时监测 p99 延迟、降级比例、特征新鲜度及模型效果，并设计有迟滞的退出条件，避免系统在主模型与回退模型之间振荡。

## 7. 可观测性、案例与工程判断

分布式调试需要把 metrics、logs 与 traces 关联到任务、rank、step、设备和请求。数值异常应联系输入批次、梯度范围、混合精度缩放和 checkpoint 历史；straggler 应比较各 rank 的阶段耗时、数据等待、collective 和 GPU 时钟；服务异常则沿路由、特征、队列、模型、返回路径逐层归因。单个总体利用率无法区分通信等待、数据饥饿、死锁和真正空闲，工具提供的信号只有组成因果证据链才支持定位。

原书的 Meta 大规模 LLM 训练、Google TPU pod、Netflix chaos engineering 和 DeepSpeed 案例分别强调恢复流程、基础设施协同、依赖失效演练与框架支持。它们说明容错是平台、框架和运维共同构成的能力，不能由某个框架名称直接推断任意部署都具有相同恢复时间。成本分析应把直接计算成本、期望故障次数乘单次损失、容错设施开销放在同一预算中；如果定义生产性时间已扣除 replay，就不能在 goodput 中再扣一次同样的重算损失。

Meta OPT-175B 案例尤其区分硬件重启与训练轨迹恢复。原书转述其 992 张 A100、约两个月训练期间既有硬件和网络问题，也有数值稳定性问题；日志更新时间可发现训练停止推进，但一次 loss spike 不能仅靠加载最新 checkpoint 修复，因为最新状态可能已经污染，需要找 last good checkpoint 并调整 optimizer 或学习率。这里最值得迁移的做法是把“设备能运行”和“训练轨迹可信”作为两个恢复验证目标，而不是追求一个统一的重启脚本。

Google TPUv4 案例围绕 cube 和 slice 的故障粒度展开：强耦合拓扑内的坏芯片或坏链路会破坏完整通信结构，原书描述由健康 cube 通过 OCS 重新组成逻辑 slice，而非保证在原运行拓扑中无停顿地绕过任何错误。因此备用资源是否具有兼容形状、控制面重配置和 checkpoint 是否可恢复，共同决定恢复能力。它不是“单个器件失效只损失同等比例算力”的简单容量问题，也不能据此推广为所有互连系统都应放弃原地修复。

Netflix 案例把容错测试的对象从模型进程扩展到 feature store、缓存和下游依赖。模型端点健康而特征查询超时，同样可能造成请求失效；演练应检查 fallback hierarchy 是否真的可用、降级效果是否可接受、依赖恢复后能否平稳退出。DeepSpeed 案例则强调 ZeRO 分片使某个节点拥有其他节点并不完整复制的状态，节点失效后不能凭空由剩余内存恢复全部 optimizer。Universal Checkpointing 提升部分布局变化下的可移植性，但仍以明确保存、加载和 launcher 协作为前提。四个案例共同把容错落实到具体状态、具体失败单位和实际恢复路径。

常见误区包括把 ECC 当端到端证明、把弹性当 checkpoint 替代品、把写成功当恢复成功、把固定百分比开销当物理常数，以及以不断增加 GPU 作为唯一加速方式。合理的完成标准是：有可信且能恢复的状态，故障不会无限扩大，恢复后的训练与服务保持必要语义，且故障注入能够证实这些性质。本笔记没有运行故障注入、编译原书代码或复现案例实验，所有性能结果保留其原书证据级别。

## 原章节覆盖映射

| 原章主要节 | 本笔记对应内容 |
| --- | --- |
| Purpose；Failure Analysis at Scale | 第 1 节与第 7 节：可靠性组合、生命周期与经济边界 |
| Hardware Fault Taxonomy；Software Faults | 第 2 节：时间分类、行为分类与传播 |
| Check-and-Verify: Defending Against Silent Data Corruption | 第 3 节：提交前验证与覆盖边界 |
| Fault Injection Tools and Frameworks | 第 3 节：故障模型、注入层次和评估 |
| Checkpointing: Preserving Progress | 第 4 节：间隔、保存路径、协调及持久化 |
| Failure Detection and Recovery；Elastic Recovery | 第 5 节：检测、冷热恢复、弹性不变量 |
| Serving Fault Tolerance；Graceful Degradation | 第 6 节：状态、副本、失效转移与降级 |
| Distributed Debugging and Observability；Case Studies | 第 7 节：诊断与原书案例 |
| Fallacies and Pitfalls；Summary | 第 7 节及各节适用边界 |
