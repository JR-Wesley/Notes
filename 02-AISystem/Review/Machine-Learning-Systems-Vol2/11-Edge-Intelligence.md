# 第 11 章：Edge Intelligence｜端侧智能与受约束的持续学习

本章将边缘部署从“把静态模型放到设备上”推进到“设备持续使用本地数据进行适应，并可能参与联邦协作”，重点解释资源、数据与治理约束如何共同决定可行方案。来源为 Machine Learning Systems, Volume II 的 `EPUB/text/ch022.xhtml`，原章 **Edge Intelligence**，引文按原节名定位。设备容量、功耗、时延、训练开销与案例数字均限定为原书 2026-07-03 版本的示例或转述，未在本次任务中部署、训练或测试；不作为当前设备能力、医疗效果或监管符合性的保证。

## 1. 先决定是否需要端侧学习

> The transition to on-device learning introduces fundamental tension in machine learning systems design.

向设备端学习的转变，在机器学习系统设计中引入了根本性的矛盾。——原节：The Edge Learning Paradigm。

端侧 inference、端侧 adaptation 和 federated learning 是三个不同层次。静态端侧推理把已训练模型放在本地，减少网络延迟并支持离线；端侧适应进一步利用个人数据更新部分状态或参数；联邦学习则组织多个设备分享更新，以改进公共模型。后两者增加优化器、训练数据管理、版本分叉和质量评估，不能因为模型能在手机上推理，就推断它适合在同一设备完整训练。

合理的采用动机包括本地隐私边界、确实无法满足的网络时限、间歇连接，以及经评估存在价值的个性化差异。更简单的候选方案可能是云端批量更新、规则或用户偏好缓存、检索增强、只更新分类头或保持静态模型。只有这些方案不能满足需求，且适应带来的质量收益超过资源和运维成本，才需要更复杂的本地训练。原书将 knowledge transfer 作为基础：先在资源充足环境学习通用表征，再让小规模本地更新适配具体用户，避免从少量端侧数据重新学习全部能力。

应用包括键盘预测、语音、健康监测、工业设备和机器人视觉，但不同场景的安全边界并不相同。原书举出的相机帧预算、AR/VR motion-to-photon 和控制时限用于说明为何远程 round trip 有时不可接受，实际控制系统仍需要完整的实时与安全设计。硬件 NPU 的能效优势主要依赖受支持的模型和算子；“有 NPU”并不表示 backward、optimizer 或任意动态算子都能够加速。

## 2. 端侧约束需要以训练工作集计量

模型文件大小只覆盖持久化参数，训练还需要 activation、gradient、optimizer state、临时 buffer 与数据。完整 backprop 的峰值可能远高于 inference，具体放大倍数取决于 batch、精度、优化器和训练范围。原书使用内存约 4—12 倍、计算约 2—3 倍等范围说明风险，这些是教学量级而非所有模型的常数。冻结参数可以减少 optimizer state，却不必然消除所有 activation 和反传路径。

资源跨设备等级变化很大：MCU 的 SRAM 与 flash、低端手机的共享 RAM、旗舰 NPU 和较强边缘服务器，应分别建模。系统总内存也不等于应用可用内存，操作系统、前台应用和后台任务会改变剩余容量。电池与热约束还使峰值 TOPS 不代表可持续吞吐；短基准很快，持续训练后降频，可能使学习耗时和用户体验同时恶化。

> The practical corollary follows: when ranking edge accelerator options for transformer decoding, the figure of merit is the GB/s a chip can sustain to its on-package memory, not the peak TOPS on its spec sheet.

由此得到的实际结论是：比较面向 Transformer decode 的边缘加速器时，应关注芯片能够持续实现的封装内存带宽 GB/s，而不能只看规格表上的峰值 TOPS。——原节：Design Constraints / Compute constraints。

这条判断适用于权重超过片上 cache、低 batch decode 被权重读取限制的区间，不能扩大为所有端侧 workload 都只看带宽。视觉算子、预处理、编译覆盖率和 CPU/NPU 数据移动可能是其他瓶颈。Runtime 跨 CPU、GPU 和 NPU 切换还会引入布局转换、同步、共享内存和 unsupported op fallback，因此硬件整合必须测完整链路，而非把每个加速器的峰值能力简单相加。

数据同样受约束：本地标签少、分布偏、样本高度相关，传感器流可能高速到达而不能全部存储。隐私要求也可能限制原始样本留存和遥测。模型、数据与计算三类约束相互作用，最终需要同时规定“哪些参数能变、能保存多少历史、何时训练、可用多少能量以及如何停止”，而不是先设计任意训练算法再想办法压缩。

## 3. 模型适应：限制更新范围换取可持续性

> The engineering challenge centers on navigating a fundamental trade-off space: adaptation expressivity vs. resource consumption.

工程挑战的核心，是在适应表达能力与资源消耗之间寻找可用的取舍。——原节：Model Adaptation。

Weight freezing 保留 backbone，只更新 bias、head 或少量层。Bias-only adaptation 降低可训练参数和优化器状态，且在标签少时有一定正则化作用；但能改变的函数范围有限，较大 domain shift 未必能靠偏置修复。原书以 TinyTL 解释冻结权重、调整少量偏置与轻量残差模块如何减少训练工作集，具体收益依赖模型结构和实现，不能仅按 trainable parameter 比例推算峰值内存。

Structured updates 在冻结主干旁加入 adapter，或用低秩更新 $\Delta W=UV^\top$ 表示参数变化。若原矩阵 $W\in\mathbb{R}^{m\times n}$，$U\in\mathbb{R}^{m\times r}$、$V\in\mathbb{R}^{n\times r}$，可训练参数由 $mn$ 降至 $r(m+n)$，前提是 $r$ 足够小且低秩变化能表达所需适应。LoRA 可以在适当条件下并入权重以减少额外 inference 分支，但量化权重、多 adapter 动态切换和频繁在线更新会增加 merge 的复杂性，不能把零额外延迟当所有部署的保证。

Sparse updates 进一步选择哪些层或通道更新。Contribution analysis 通过测量各部分更新对本地任务的边际收益，寻找资源预算内最有价值的子集；收益不是总与参数数目成比例，而且各层之间可能相互作用，独立测得的贡献不能任意相加。选择策略还应防止一小段特殊数据导致系统永久错误地冻结重要层。

| 适应方法 | 节省的主要资源 | 能力边界与验证重点 |
| --- | --- | --- |
| Head-only 或 bias-only | 参数梯度、optimizer 和部分反传状态 | 依赖通用表征已适用，检查是否欠拟合明显 domain shift |
| Residual adapter | 更新量与训练状态 | 增加推理分支和延迟，需测实际 kernel 路径 |
| LoRA | 低秩参数和可分享更新 | rank 决定表达与成本，合并和量化兼容性需核验 |
| Layer/channel sparse update | 只为有价值的子集付费 | 选择与更新逻辑复杂，需防局部收益评估失真 |
| Full fine-tuning | 提供更大可塑性 | 资源、过拟合和遗忘风险最高，只适合预算允许的场景 |

## 4. 数据效率与持续学习必须同时处理遗忘

Few-shot learning 可以利用预训练表征，只学习小分类头、prototype 或轻量更新，使少量标签产生可用个性化。Streaming update 按到达的数据增量学习，却面临连续样本高度相关、标签延迟和概念漂移；更新频率不应简单等于每个新样本到来一次。伪标签和用户反馈还可能包含系统自身的旧错误，因此“用户修改过”或“模型置信度高”都不自动等于真实标签。

Experience replay 保存小规模历史样本或表示，混合新旧数据减轻遗忘。Buffer 的选择、代表性、压缩方式和留存期限决定它保留什么能力，也决定隐私风险。只保留最新数据会遗忘长期模式，只保留常见样本会忽视少数情形；压缩 embedding 可以节省空间，但如果 backbone 持续改变，旧表示可能与新模型不一致。原始数据、压缩样本与特征回放因此有不同的成本和适用条件。

Unlabeled data 可以通过 self-supervised、contrastive 或 masked objectives 利用，但目标函数必须与任务和设备预算相容。持续适应需要兼顾 plasticity 与 stability：EWC 类方法约束重要参数变化，replay 保留旧经验，有限更新步数和适应幅度限制减少漂移。生物启发提供直觉，不构成某个学习规则在端侧任务上的效果证明；必须以本地与群体评估来决定是否保留更新。

## 5. 联邦算法：通信频率与 client drift 的取舍

FedAvg 的基本过程是服务器发布全局模型，选中客户端本地训练，上传更新，再按数据量等权重聚合。以参与客户端集合 $\mathcal{C}_r$、样本数 $n_k$ 和本地结果 $\theta_k$ 表示，一个常见加权形式为：

$$
\theta_{r+1}=\sum_{k\in\mathcal{C}_r}
\frac{n_k}{\sum_{j\in\mathcal{C}_r}n_j}\theta_k.
$$

这个公式要求被聚合的参数语义、shape 和基准版本相容，样本权重定义明确；如果各客户端采用不同 adapter 或更新子集，还要设计可组合的聚合协议。共享更新而不共享原始数据，降低了直接数据集中化需求，但不自动提供形式化隐私保证。

> The federated scaling heuristic assumes IID data across clients, an assumption that rarely holds in practice.

联邦扩展的启发式假定各客户端的数据独立同分布，而这个假设在实践中很少成立。——原节：Federated Learning: Algorithms / Learning protocols。

原章用 $\mathcal{O}(1/\sqrt{CER})$ 说明客户端数 $C$、本地 epoch 数 $E$ 和轮数 $R$ 的总体计算效应，再用异构参数 $\beta_{\mathrm{het}}$ 写出形如 $(1+\beta_{\mathrm{het}})/\sqrt{CER}+\beta_{\mathrm{het}}^2E^2/R$ 的示意界。它是用于理解系统取舍的 heuristic，不是对所有非凸模型、采样、优化器和 non-IID 数据都成立的统一收敛定理；原书据此估算轮数时隐含的常数也不能直接用于真实训练计划。

增加本地 $E$ 能减少同步频率，却让各客户端更深入地朝自己的局部分布移动，扩大 client drift；增加通信又消耗上传带宽、电池和等待时间。相同 $CER$ 在 IID 简化条件下有相近计算量，但现实中不能保证相同精度或 wall time。系统应通过真实数据分层与实验寻找本地步数、客户端数、聚合频率的平衡，并考虑个性化 head、proximal 约束或其他减轻异构影响的方法，而非只增加 local epochs。

## 6. 联邦系统：设备参与、带宽与隐私

Client scheduling 通常偏好充电、空闲、有合适网络的设备，这保护用户体验，却会让高端设备和稳定连接用户更常参与。参与概率与用户数据分布相关时，全局模型会产生系统性偏差；仅增加总客户端数不能保证代表性。可采用设备和用户分层、适当重加权与覆盖监测，但每个措施又影响通信与隐私预算，必须解释其适用人群。

Bandwidth-aware compression 包括量化、稀疏化、选择性上传和只分享 adapter，各自改变 update 大小、计算和统计误差。稀疏上传需要索引等元数据，压缩误差可能需要累积或补偿；压缩比越高不一定最终越省，因为达到目标质量所需轮数可能增加。个性化方案可以保留本地 head 或部分参数，仅聚合共享部分，既减少带宽又适应 local distribution，但使版本管理和评估更加复杂。

> The asynchronous nature of federated coordination introduces additional complexity in maintaining training convergence guarantees.

联邦协调的异步特征，使维持训练收敛保证变得更加复杂。——原节：Federated Learning: Systems at Scale / Large-scale device orchestration。

设备会迟到、掉线或用旧版本更新，同步轮次需要截止时间与最低参与条件，异步方案需要处理 staleness 和过期更新。上百万设备不应被建模为数据中心里所有参与者永久在线、强同步的 collective；分层聚合、区域协调与有限轮次状态更符合不可靠移动网络。检查的是样本覆盖、有效更新率、轮次耗时及最终质量，而不是仅报告注册设备数。

Secure aggregation 限制服务器直接看到单个客户端更新，differential privacy 则通过裁剪、噪声和隐私记账控制可推断信息。两者解决不同问题，不能相互替代；secure aggregation 也可能减少逐客户端异常检查的可见性，DP 会与效用、参与次数和用户级/样本级定义相关。梯度和模型更新可能泄露训练信息，因此“原始数据未离开设备”仅是架构事实，不等于已经证明隐私安全。

## 7. 生产整合与失败边界

原书将 model adaptation、data efficiency、federated coordination 作为三个支柱，并用大规模语音助手的设备分层案例说明应把它们一起设计：高端设备允许更丰富 adapter 和更大 replay buffer，预算设备采用小更新和小历史，联邦参与再随电量和网络调整。案例中的设备比例、rank 和 MB 数属于设计示例，不能脱离具体模型把 LoRA rank 直接映射为固定上传字节数。

MLOps 面临一个静态云部署没有的状态空间：相同基础版本在不同设备上已经发生不同本地适应。版本记录必须涵盖 base model、adapter、训练策略、数据或 replay 状态以及适应触发器，回滚也要决定保留哪些个性化信息。只覆盖基础权重却沿用已经污染的 replay buffer，可能让同一错误再次被学回。断网设备还需要本地验证和安全回退，不能假定中央服务器始终能及时阻止坏更新。

> The most fundamental risk in on-device learning is unbounded adaptation drift, where continuous learning without constraints causes models to gradually diverge from their intended behavior.

设备端学习最根本的风险，是无界的适应漂移：缺少约束的持续学习，使模型逐步偏离预期行为。——原节：Engineering Challenges and Mitigations / Identifying and preventing system failures。

工程防线包括限制可更新参数和更新幅度、固定验证集或本地 shadow evaluation、过滤低质量反馈、保持可信基础模型、按设备层监测效果，以及明确何时停止学习并回退。群体平均效果改善不代表每类设备和用户都改善，尤其要检查低参与率群体。Resource management 则应把训练置于用户体验之后，依据充电、温度、前台活动和可用内存暂停或缩小更新，避免“模型更好”却导致设备发热、掉帧或电量不可接受。

Distributed observability 必须在隐私边界内观察质量、更新强度、训练失败、电池影响和漂移，而不是试图把所有原始数据收集回中央。未知标签和离线运行意味着某些错误只能延迟发现，因此需明确“未观察到问题”不等于“已证明没有问题”。模型状态、replay 和触发器都是安全敏感资产，应保护其完整性，防止数据投毒、状态篡改和不受控适应。

对涉及人身或高后果决策的系统，“用户可以接管”必须有经过设计的检测、提示、时间余量和独立安全路径，才可作为实际 fallback；不能仅在文档中写有人类即可认为风险解决。原章最终强调 auditable autonomy 的张力：端侧越自主，中央越难直接观察与还原其状态，因此适应范围、可追溯性和恢复机制应在设计开始时确定。这里是系统设计解读，并未提供任何具体场景的合规认证结论。

## 原章节覆盖映射

| 原章主要节 | 本笔记对应内容 |
| --- | --- |
| The Edge Learning Paradigm | 第 1 节：动机、替代方案、知识迁移、应用和架构 |
| Design Constraints | 第 2 节：训练放大、模型/数据/计算与硬件整合 |
| Model Adaptation | 第 3 节：冻结、结构化和稀疏更新 |
| Data Efficiency | 第 4 节：few-shot、streaming、replay 与压缩 |
| Federated Learning: Algorithms | 第 5 节：协议、FedAvg 与 non-IID 取舍 |
| Federated Learning: Systems at Scale | 第 6 节：参与、压缩、个性化、隐私与大规模协调 |
| Continual Adaptation Under Edge Budgets | 第 4 节：无标签数据、遗忘与长期适应 |
| Production Integration；Putting the Pillars Together | 第 7 节：MLOps、设备分层与三支柱整合 |
| Engineering Challenges and Mitigations | 第 7 节：异构、观测、资源、失败、风险和恢复 |
| Fallacies and Pitfalls；Summary | 第 7 节及全篇前提与限制 |
