# 第 8 章：Fleet Orchestration｜集群编排与有效资源分配

本章讨论共享 GPU 集群如何决定任务何时运行、在哪里运行、何时让出资源，以及如何把吞吐、公平、成本和服务时限转化为可执行策略。来源为 Machine Learning Systems, Volume II 的 `EPUB/text/ch018.xhtml`，原章 **Fleet Orchestration**，以下引文以原节名定位。内容是中文解读与重点中英对照，数值均仅对应原书 2026-07-03 版本的示例或案例描述；本次没有部署调度器或复现性能实验。

## 1. 编排优化的是完成的工作，而不只是分配出去的 GPU

> A thousand accelerators sitting idle waiting for scheduling decisions cost the same as a thousand accelerators computing useful work.

一千个因等待调度决策而闲置的加速器，与一千个正在执行有效计算的加速器，具有相同的资源成本。——原节：Purpose。

GPU 集群的调度同时受到容量、拓扑、显存、任务优先级、组织配额、运行时状态和故障恢复能力约束。把空闲设备分给某个任务并不保证有效产出：tensor-parallel group 可能被分散到低带宽路径，任务可能在等待数据，或者已经死锁但仍保留资源。原章因此把 orchestration 看作 shared infrastructure 上的协调问题，其产出应该用任务完成时间、训练有效进展、服务 SLO 和成本衡量，而不是仅报告 GPU allocation。

分布式调度器没有单机调度器那样瞬时且一致的资源视图。节点心跳、资源释放、Pod 状态与框架的 collective membership 可能处于不同时间点；调度控制面认为节点失效时，原 worker 仍可能在运行或阻塞。平台必须通过明确的所有权、成员重建与生命周期协议避免旧实例和新实例对同一状态同时写入。容错不是资源分配之后再附加的功能，因为频繁故障会改变队列、可用拓扑、备用容量和重启成本。

原书用 10,000 张 GPU、每 GPU-hour 2 美元示例说明利用率差异的财务影响，这只是成本口径固定的教学算例。相同“GPU 数量”在不同设备代际和模型上并不代表相同吞吐，容量规划还要把资源异构性和功耗、存储、网络及平台运维纳入 TCO。把利用率由 50% 提高到 80% 所释放的有效容量，也不能不加条件地解释成同等数量任何类型的新设备。

## 2. 排队、装箱和 gang scheduling 的共同约束

吞吐最大化常倾向于运行长时间的大任务，短任务低延迟则倾向于抢占长任务，公平分配可能让资源碎片增多，而最低云账单可能要求使用更容易中断的 spot。不存在对所有目标同时最优的单一策略。对交互实验而言，排队时长会影响研究迭代速度；对在线推理而言，留出余量可能是满足尾延迟要求的必要条件，不能简单称为浪费。

原章使用 M/G/1 排队模型说明高占用率与服务时间变异的作用：

$$
\frac{W_q}{E[S]}=\frac{\rho}{1-\rho}\frac{1+C_s^2}{2},\qquad
\rho=\lambda_{\mathrm{job}}E[S].
$$

其中 $W_q$ 为平均排队时长，$S$ 为服务时间，$C_s$ 为服务时间的变异系数。这个模型假定 Poisson 到达、单逻辑服务台及相应排队纪律，不能直接精确预测多节点 gang 集群；其价值是显示接近饱和时等待会非线性增长，且长短任务混合的高变异性会进一步恶化等待。95% GPU busy 不是一个独立于任务 mix 的普适目标。

Bin packing 把任务需求放进节点容量，可使用 first-fit decreasing、best-fit decreasing 等启发式。实际装箱是多维问题：显存足够但 CPU 不足、卡数足够但缺 NVLink 连通性、节点空闲但 NIC 路径拥塞，都可能使表面可行的分配失效。Over-subscription 只有在各任务峰值确实错开时才获得统计复用收益；对持续 compute-bound 任务超售会增加争用，对显存超售还可能直接 OOM。

> This binary outcome eliminates deadlock by construction, since a job that holds no resources cannot block other jobs.

这种二选一的结果从设计上消除了该类死锁，因为一个不持有资源的作业不能阻塞其他作业。——原节：The Scheduling Problem / Gang scheduling。

Gang scheduling 对一个需要 $N$ 张卡的同步任务提供全有或全无的分配：要么一次满足全部启动资源，要么继续排队且不占住部分卡，从而消除这种 hold-and-wait。这里的“该类”很重要，它并不消除框架内部通信死锁、存储依赖或优先级反转。大型 gang 为等待完整资源可能阻塞队头，backfill 可以利用其间空隙运行较小任务，但需有可靠的运行时间估计、抢占条件和保留窗口；用户高估时长会浪费空隙，低估则可能破坏承诺的启动时刻。

RLHF 等工作流还包含 trainer、reference model、reward model 和 rollout worker 等异构角色，它们不必拥有相同 GPU 数量或同一显存需求。调度单位应表达角色间的启动与依赖约束，而不是把所有 worker 强行视为同构 BSP rank。优先级反转也可能发生在退出路径上：低优先级任务需要 CPU、网络和存储完成 checkpoint，若这些资源被中优先级任务占满，高优先级任务即使请求抢占也无法获得资源；因此抢占控制面必须为释放路径保留能力。

## 3. Slurm 与 Kubernetes 代表不同控制方式

> The fundamental distinction is between imperative and declarative resource management.

根本区别在于命令式与声明式的资源管理。——原节：Orchestration Paradigms。

原章以 Slurm 的批处理和显式资源分配传统，对照 Kubernetes 的 desired-state reconciliation。前者擅长队列、节点与分区约束、fair-share 和大规模批处理；后者擅长服务副本、容器生命周期、标准可观测性及持续调和。这个对照是控制模型的重心，不是说 Slurm 不能恢复、Kubernetes 天生完成分布式训练容错。Slurm 的 requeue 行为需要相应配置，Kubernetes 创建替代 Pod 也不会自动恢复 optimizer 和数据位置。

| 决策维度 | Slurm 侧的典型表达 | Kubernetes 侧的典型表达 |
| --- | --- | --- |
| 作业与资源 | partition、节点和 GPU 请求、队列与 reservation | Pod、Job、Deployment、CRD 与 controller |
| 大任务同步启动 | 批处理资源分配和 gang 需求 | 需结合 PodGroup、coscheduling 或批处理扩展 |
| 故障响应 | 心跳、节点状态、requeue 与应用恢复配合 | 控制器持续调和，但训练语义仍由框架负责 |
| 治理与生态 | fair-share、优先级、HPC 运维 | namespace、quota、RBAC、服务与 CI/CD 生态 |
| 拓扑约束 | 每节点 GPU 数、分区及约束 | node affinity、设备资源和拓扑感知扩展 |

请求 16 张 GPU 并不自动意味着获得两个各有 8 张卡的完整节点。Tensor parallelism 需要快互连时，每节点卡数和 placement 的语义必须明确。Slurm 的高级配置还涉及资源记账、预留、优先级与抢占；Kubernetes 训练生态通过 PyTorchJob、TFJob、MPIJob 等对象配置 rank 和通信环境，并通过高吞吐存储、网络接口和 DCGM 指标补齐训练运行条件。原书这些对象与字段仅作为版本相关示例，实际落地应按部署版本核对。

混合架构可以让 Kubernetes 管理工作流而由 Slurm 分配批处理资源，也可以让训练与服务分别运行在两个调度域，由 capacity broker 迁移节点。混合方案增加状态同步和模式切换成本：drain、重新配置、镜像与模型加载都有时间和失败路径。选择依据是工作负载构成、团队能力和服务目标，不是抽象地判定哪一个产品更先进。

## 4. 拓扑位置本身就是性能资源

> The scheduler must therefore model the cluster not as a flat list of compute slots, but as a hierarchical graph with distinct bandwidth cliffs at each level (GPU, Node, Rack, and Pod) corresponding to NVLink, InfiniBand, and spine-switch boundaries.

因此，调度器应把集群建模为分层图，而不是一份平坦的计算槽位列表；GPU、节点、机架和 Pod 各层分别对应 NVLink、InfiniBand 与 spine 交换机边界，并具有明显的带宽跃变。——原节：Topology-Aware Scheduling / The topology hierarchy。

Tensor parallelism 的频繁细粒度通信通常应放在高带宽、低延迟域；pipeline parallelism 要考虑相邻 stage 的激活传输；data parallelism 需关注 collective 的总体带宽与跨域拥塞。这里的 placement 是把通信图映射到硬件图，不能仅最小化物理距离。原章以 $\mathrm{Cost}_{\mathrm{locality}}=\sum_{i<j}w(d(g_i,g_j))$ 表示距离惩罚的抽象目标，真实部署还需要考虑不同 pair 的通信量、通信时间、路由和链路竞争。

Rail-optimized 网络使对应位置的 GPU/NIC 经特定网络平面连接，任务 rank 与 rail 的映射会影响聚合通信能否充分利用多条路径。拓扑发现因此需要整合 GPU 邻接、PCIe/NVLink、NIC 亲和性与交换机层次，并随链路故障和设备维护更新。等待理想拓扑可能增加排队，立即运行在较差拓扑可能拉长训练，调度策略应比较整体完成时间，不能把“尽量紧凑”当成无条件规则。

## 5. 弹性调度、Spot 与专用研究调度器

Elastic scheduling 依赖 scheduler–framework contract：调度器告诉框架资源可变范围和收回时间，框架说明何时可以安全改变 worker 数、保存状态以及重建成员关系。GPU 数改变不只是容器数量变化，它可能改变 global batch、梯度累积、学习率、模型分片和样本顺序。扩容时若通信开销增加比计算缩短更快，额外卡反而降低集群总有效吞吐；缩容若导致显存不足，也不是单纯减慢任务。

这份契约至少需要可运行范围、转换成本和 scaling efficiency curve。对具有节点内 TP 的任务，常见弹性单位是完整 TP group 或节点，而不是任意一张卡；改变 TP/PP 的结构意味着重新分片或重新安排流水线，其成本可能与仅改变 DP 副本数完全不同。调度器应比较一段时间内吞吐的积分，扣除 resize 的停顿后再判断收益，也要给每次调整设置足够长的稳定运行窗口，避免某张卡一空闲就触发全任务反复 rendezvous。

原章的 24 小时算例说明弹性并非总胜出。128 GPU 吞吐为 1 epoch/hour，256 GPU 为 1.8，512 GPU 为 3.2；立即用 128 卡跑满可完成 24 epochs，等 4 小时后用 512 卡则完成 64 epochs，而先跑 4 小时、再付出约 0.17 小时转换到 256 卡，约完成 39.7 epochs。弹性优于一直小规模运行，却仍落后于能较快获得大 gang 的方案；不同策略实际获得的资源不同，这个比较展示决策方法，不能把差值归因成弹性机制的固定性能损失。

> The economics are compelling when fault tolerance infrastructure is already in place.

当容错基础设施已经就绪时，这种经济性才具有吸引力。——原节：Cost Optimization / Capacity reservation strategies。

Spot 的标价折扣必须换算为每单位有效工作成本。令 $C_{\mathrm{spot}}$ 为单位计费时间价格，$T_{\mathrm{total}}$ 为实际计费时间，$T_{\mathrm{productive}}$ 为贡献于最终成果且不重复计数的有效时间，则：

$$
C_{\mathrm{effective}}=C_{\mathrm{spot}}
\frac{T_{\mathrm{total}}}{T_{\mathrm{productive}}}.
$$

保存、重启、重放、warmup 和抢占频率会改变分母；若 productive time 已扣除重放，后续不能再次乘一个重复扣损的“效率”。基础负载可使用 reservation，短时刚性需求使用 on-demand，能够 checkpoint 或弹性恢复的机会性任务使用 spot，但比例取决于真实需求分布。TCO 还要考虑数据搬运、存储、网络和工程维护，不能只看实例价格。

| 研究调度器 | 利用的 ML 工作负载性质 | 主要目标与边界 |
| --- | --- | --- |
| Tiresias | 已获得的 GPU 服务量可观察，未来时长难准确预测 | 用 service bins 等方式优先短任务，近似有利的完成时间策略，但不是已知剩余时间的精确 SRPT |
| Gandiva | 迭代结构可预测，可在迭代边界切换 | 时间共享、迁移与更灵活的分配，需要考虑切换和状态成本 |
| Themis | 不同任务在独占与共享环境中的完成时间可比较 | 以 finish-time fairness 衡量公平，而不只是分配相同卡数 |
| Pollux | 并行度、batch size 与统计效率相互作用 | 联合调整资源与训练配置，以 goodput 为目标，需依赖性能与收敛模型 |

这些研究启发生产系统表达任务的真实弹性和可抢占性，但不能把论文性能数字直接搬进不同集群。自研调度器还需要故障恢复、权限、安全、治理和长期兼容；先识别主要瓶颈，再选择性引入算法思想，通常比仅追求一个更复杂的全能调度器更可验证。

## 6. 服务资源与多租户治理

Serving autoscaling 应观察队列长度、请求到达率、p99、KV-cache 压力以及副本冷启动时间。GPU utilization 低可能是 decode 受带宽限制或队列策略不合理，不能单独作为缩容信号；负载突发时，反应式扩容还要等待权重加载和 warmup，因此预测性扩容与安全余量有实际价值。模型路由可结合版本、地域、缓存、能力和请求优先级，而训练与服务共享资源时，要明确服务峰值到来后回收训练容量所需的时间。

> The isolation techniques discussed here represent a spectrum from strong (MIG, hardware isolation) to flexible (MPS, software sharing), and the choice depends on the trust boundary between colocated workloads.

这里讨论的隔离技术构成从较强隔离的 MIG（硬件隔离）到较灵活共享的 MPS（软件共享）的一条谱系，选择取决于共置工作负载之间的信任边界。——原节：Serving Resource Management / Resource isolation。

MIG、MPS 和 time-slicing 不是等价替代。硬件分区能够限制部分资源干扰，但具有粒度和适配约束；软件并发更灵活，却要评估显存、缓存、带宽和 kernel 相互干扰。原章将不可信租户的隔离要求置于利用率之前，具体安全边界仍须依设备和部署核验。即使模型权重都能放进显存，共享运行也可能因 KV cache 增长和不同请求长度而突然无法满足 SLO。

Hierarchical fair-share 把组织、部门、团队的配额组合起来，允许在空闲时借用但在拥有者需要时归还。Guaranteed 与 opportunistic 层应成为明确策略，而不是隐藏在管理员习惯中。原章的有效配额公式 $Q_{\mathrm{effective}}=\min(Q_{\mathrm{team}},Q_{\mathrm{department}}-\sum U_{\mathrm{other\ teams}})$ 描述一个约束切片，真实系统还需处理资源类型、借用优先级、预留及当前运行任务的可抢占性。

抢占税由上次 checkpoint 后的丢失工作、保存、加载和 warmup 共同构成，数据流水线恢复也不可忽略。没有保存 shuffle seed、数据 shard 位置和消费进度，重启可能重复或跳过样本；这不仅损失性能，还改变训练统计过程。高优先级任务到来时应评估最小成本的受害者组合，避免连续抢占形成级联。治理上则要处理“为了以后不用排队而先占卡”的动机，配合 idle reclamation、可解释的记账和可靠的借用承诺，而不是只处罚占用者。

## 7. 从低利用率排查到策略校正

诊断应依次比对物理能力、作业请求和策略约束。原书案例中，有些新大显存设备忙满，较小显存和旧设备闲置，队列却仍很长，原因可能是作业模板只接受特定硬件；这属于需求与策略造成的利用率缺口，不应误标为标准 gang scheduler 的部分分配死锁。修复可能包括调整模型内存策略、开放兼容硬件或分配不同类别任务，而不是先修改调度器核心算法。

Zombie job 的特征是仍占显存但长期没有有效执行；data starvation 常呈现计算与等待交替的利用率锯齿；通信瓶颈表现为多个 rank 同步等待；长期服务进程的内存碎片则可能使显存占用很高却无法容纳新请求。原章列出的阈值是诊断示例，实际阈值应由本地基线决定。应区分 requested、allocated、used 和 useful 四种资源口径，否则 chargeback 很清晰却仍无法解释为何模型进展缓慢。

可落实的验证过程是选取代表性训练与服务 mix，固定模型质量及 SLO 约束，记录队列时间、完成时间、拓扑、抢占恢复成本、尾延迟和每单位有效工作成本，再比较策略变更。只改善某一张利用率图不足以证明整体收益；提高吞吐却大幅拖慢交互实验，或提升共享密度却破坏不可信租户隔离，都属于目标函数选错。原章最终强调编排是在协调成本与可持续完成工作之间做选择，这种选择应具有可解释的组织规则和可复核的运行证据。

## 原章节覆盖映射

| 原章主要节 | 本笔记对应内容 |
| --- | --- |
| Purpose；The Scheduling Problem | 第 1—2 节：经济、控制面、队列、装箱、gang 与异构角色 |
| Orchestration Paradigms | 第 3 节：Slurm、Kubernetes、训练生态及混合架构 |
| Topology-Aware Scheduling | 第 4 节：拓扑层次、放置、rail 与发现 |
| Elastic Scheduling；Cost Optimization | 第 5 节：框架契约、扩缩、spot、预留和 TCO |
| Custom ML Schedulers | 第 5 节：四类研究调度器与生产边界 |
| Serving Resource Management | 第 6 节：扩缩、隔离、路由及训练服务共享 |
| Multi-Tenancy and Quotas | 第 6 节：分层公平、借用、记账、安全和抢占 |
| Debugging Cluster Utilization | 第 7 节：能力与策略错配、四类运行异常 |
| Fallacies and Pitfalls；Summary | 第 7 节及全篇适用条件 |
