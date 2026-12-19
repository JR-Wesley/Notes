# 附录 C：Fleet 估算基础、扩展物理与电热边界

本笔记面向学习大规模机器学习系统的工程读者，依据 Machine Learning Systems at Scale, Volume II 原书 整理，版本日期为 2026-07-03，原文内部路径为 `EPUB/text/ch033.xhtml`。正文是章节解读与综合总结，精选重要英文与紧邻中文翻译用于核对术语和论证，并非逐字全译；硬件、价格和性能数字均属于原书案例及假设，不表示当前产品保证。


## HPC、WSC 与机器学习集群的混合设计

HPC 传统强调紧耦合计算、低延迟互连与批式资源申请，WSC 强调大规模服务、冗余和动态调度，ML fleet 需要选择性组合：训练的同步更新更接近 HPC，在线推理的请求路由与副本管理更接近 WSC，而长时间运行和大规模失效又要求灵活恢复。本章把这些作为设计倾向而非严格分类；现代 HPC 也有容错与异构系统，WSC 也并非所有服务都无状态，ML 集群也不一定已经支持无重启弹性。

在作业内，某个 rank 持有独特模型或 optimizer shard，通常不能当作任意可丢弃副本；在作业之间，节点可以回收重分配。这解释了原书“作业内 pets，作业间 cattle”的比喻。调度既需要 gang allocation 使依赖组一起启动，又需要维护、抢占和故障替换；哪种机制可用由状态语义和框架支持决定，不能仅从选择 Kubernetes 或 Slurm 推断。

## 数字速查的重点是单位、范围和比较口径

原书给出 H100 NVLink 单向约 450 GB/s、一个 NDR 400 Gb/s 端口约 50 GB/s，因此两者约九倍。这里比较的是特定代际每 GPU 本地接口与单个外部端口，并非“所有节点内带宽永远比节点外大一个数量级”的物理定律；多 NIC、拓扑、链路聚合及跨机箱高速域都可改变比例。值得保留的是高频通信应尽量留在资源最充足域的设计方法，具体比例必须重新测量。

Byte/s 与 bit/s、单向与双向、per-device 与 aggregate 必须分开。端口线速还不等于 payload throughput，启动延迟随软件、路径和消息类型而变。原书的 TCP 50 μs、跨数据中心 40 ms 等属于示例级参考，不能推出 TCP 永远无法同步训练或所有跨数据中心只能异步；是否可行取决于每次同步间计算量、目标效率和路径条件。硬件参考表含 estimated 值与未来代际假设，本笔记不将其当成已核实产品规格。

| 估算对象 | 应记录的数量 | 最常见口径错误 |
| --- | --- | --- |
| 通信 | 单向有效带宽、启动延迟、消息大小、参与组 | 将双向合计当单向、将一个端口当节点总量 |
| 计算 | 模型有用 FLOP、精度、实际时间、设备数 | 将不同稀疏/精度峰值混比 |
| 可靠性 | 关键组件数、失效率、相关性、故障定义 | 只用 GPU 故障推断整套系统 |
| 检查点 | 实际序列化状态与总字节 | 把训练峰值内存等同于 checkpoint 文件 |
| 设施 | GPU、host、网络、存储功耗及 PUE | 用 GPU TDP 当整个 IT 功率 |

## 故障概率与检查点状态预算

对 $N$ 个独立、同质且恒定失效率的组件，只要任意一个失败就视为系统事件，则失效率相加，得到：

$$
\mathrm{MTBF}_{\rm system}=\frac{\mathrm{MTBF}_{\rm component}}N,\qquad
\Pr(\text{至少一次失败于 }T)=1-e^{-T/\mathrm{MTBF}_{\rm system}}.
$$

原书假定每 GPU 50,000 小时，8,192 GPU 得到约 6.10 小时、约 366 分钟，24 小时内至少一次事件概率约 98%；100,000 GPU 则为约 0.5 小时。这是明确假设下的算术结果，而非本次或所有真实集群的统计。真实系统还包括 NIC、PSU、线缆和交换机，也有相关电力/冷却事件；冗余和局部恢复又会改变“组件坏了”是否等于“任务中断”。

本附录用 14 bytes/parameter 估算常见混合精度 Adam checkpoint：BF16 权重 2 B、FP32 master weights 4 B、两个 FP32 moments 共 8 B。因此 175B 对应约 2,450 GB；正文存储章的 1,750 GB 则未计 4 B master weights，两者属于不同状态假设，不能视为同一个预算。梯度通常可在恢复后重算，不一定序列化；训练时的 activations、workspace 与临时 buffer 又会增加 HBM 峰值，不能照 checkpoint 大小配显存。

若总可用写入带宽 100 GB/s，2,450 GB 纯传输下界为 24.5 秒，实际还受序列化、慢 shard、提交和争用影响。Goodput 示例以 bubble 5%、checkpoint 3%、恢复 10%、维护 5% 相加得到 77%，前提是四项为同一 wall-time 窗口内互不重复的损失。异步保存与 overlap 会改变这些条件，因此需用时间线或明确定义后的统计，而不能把各团队单独报告百分比直接相加。

## Roofline、Amdahl 与通信计算比

单卡 roofline 是 $R_{\rm attainable}\leq\min(R_{\rm peak},IB)$，$I=F/D$ 为所分析层级上的算术强度。原书 H100 989 TFLOP/s 与 3.35 TB/s 得到约 295 FLOP/byte；batch=1 稠密 decode 仅按权重流量估算约 1 FLOP/byte，说明为何提高批量复用和减少权重字节有价值，但 KV、attention、launch 和并行同步会使真实结果偏离简单权重除带宽。由该计算得到的 token/s 是理想预算，而非实测服务保证。

对固定工作量，Amdahl 公式为 $S(N)=1/[s+(1-s)/N]$，$s$ 是不可并行部分；当 $s=0.1$，上限为十倍。真实通信开销还可能随规模变化，并不总是常数串行比例，因此该式用于解释上界，不取代 $T_{\rm comm}(N)$ 的测量。强扩展比较固定总任务，弱扩展让工作量随设备增长，两者回答不同问题，不能因为弱扩展曲线平滑就声称同一模型的训练延迟也线性下降。

原书说 4,096 GPU 只有 1,024 GPU 的 2.5 倍吞吐时，较大规模扩展效率约 31.2%，这里缺失了基线条件：相对于 1,024 GPU 的增量效率实际是 $2.5/4=62.5\%$；只有再假设 1,024 GPU 相对单卡效率约 50%，才得到整体约 31.25%。本笔记保留两种分母，避免把不同基线当成计算错误或同一指标。

通信计算比 $\rho=T_{\rm comm}/T_{\rm compute,local}$ 检查同步间是否有足够工作。大 dense Transformer 计算近似随 $6P\times\text{tokens}$ 增长，梯度 payload 随参数 bytes 增长，因此 batch、sequence length、accumulation 与并行布局都改变 $\rho$，不能只凭参数量判断。$\rho<1$ 提供潜在 overlap 空间，但数据依赖、硬件争用和最后 bucket 仍可使通信暴露；$\rho>1$ 提示减小同步组或增加每同步工作，却必须检查收敛与容量代价。

Effective FLOP/s 也要统一定义：若 MFU 已是完整多卡 step 的有效比例，就不能再重复乘 scaling efficiency；若 goodput 已包含 bubble，也不应把同一项计入两个因子。原书 1,024 GPU、0.50×0.50×0.77≈19.2% 是分离因子假设下的规划例子，不代表集群规模固定后效率必然是这个值。最稳妥的最终验证是直接用保留下来的有效模型工作除以完整运行时间。

## 热密度、PUE 与设施预算

功率最终大部分转为热，设备数量能够摆进机房不代表可供电和可冷却。机架功率密度影响空气流量、冷却液分配、电气冗余与地板载荷，原书 30 kW/rack 风冷限制是设计经验的量级，不是对所有风量、温差和机柜结构严格成立的物理常数。应根据设施设计包络评估液冷必要性，不能用一个阈值替代热工验算。

PUE 为设施总能耗除以 IT 能耗，定义清楚后可写 $P_{\rm facility}=P_{\rm IT}\mathrm{PUE}$。原书 10,000 张 700 W GPU 给出 7 MW，并进一步乘 1.4 得到 9.8 MW；这是只按 GPU 额定功率估算的简化场景，遗漏 CPU、内存、交换和存储等其他 IT 负载，不能据此判断实际功率的严格上下界。TDP 与实测平均/峰值也不同，同步负载导致的瞬变还需单独留裕量。

相同 IT 负载下，从 PUE 1.58 到 1.06 的设施功率下降约 32.9%，非 IT 开销从每 MW 的 0.58 MW 降到 0.06 MW，二者百分比不能混淆。PUE 不反映有用训练量，也不直接表示碳排，因为电源碳强度、时间、地域和制造能耗另有口径。容量规划应把物理可行性放在软件优化之前，同时以模型质量、完成时间和成本来评价最终生产率。

## 如何使用这些估算

最可靠的方法是先固定模型与状态、精度、batch、节点拓扑和故障定义，再用本附录建立容量、通信、恢复与电热的数量级预算，最后找出最敏感的假设。改变某一项输入时，应明确哪些输出跟着变化，例如更大 batch 提高算术强度却扩大激活和全局优化 batch，更大 TP 域降低每卡状态却提高通信参与者数量。预算只用于排除不可行方案和选择测量重点，剩余候选仍需以目标规模、质量与运行窗口验证。


## 重要原文与中英对照

原文定位：**Numbers Every Fleet Engineer Should Know**，`#sec-appdx-fleet-foundations-numbers-to-know`。

> Memorize the ratios and scaling trends; use the specific numbers as sanity checks.

记住比例和扩展趋势，把具体数字用于合理性检查。

原文定位：**Failure scaling law**，`#failure-scaling-law`。

> For $N$ independent components, each with mean time between failures $\text{MTBF}_{\text{component}}$ under a constant-failure-rate assumption, Equation C.1 gives the system MTBF:

在恒定失效率假设下，对于 N 个独立组件，每个组件具有相同的平均故障间隔，公式 C.1 给出了系统平均故障间隔。

原文定位：**Thermal and Power Physics**，`#sec-appdx-fleet-foundations-thermal-power`。

> A cluster that is architecturally sound but thermally infeasible cannot be built.

一个架构上合理但热设计不可行的集群，无法被建成。

## 章节覆盖映射与证据边界

下表将原书全部主要节映射到本笔记的解释位置；原章中的图表与计算案例按机制归纳，练习题不逐题复制。

| 原书节名（及定位） | 笔记对应主题 |
| --- | --- |
| Purpose（`#purpose-19`） | 三类系统与混合设计 |
| How to Use This Appendix（`#how-to-use-this-appendix-2`） | 三类系统与混合设计 |
| The Three System Paradigms（`#sec-appdx-fleet-foundations-system-paradigms`） | 三类系统与混合设计 |
| High-performance computing（`#high-performance-computing`） | 三类系统与混合设计 |
| Warehouse-scale computing（`#warehouse-scale-computing`） | 三类系统与混合设计 |
| The ML fleet: A hybrid architecture（`#the-ml-fleet-a-hybrid-architecture`） | 三类系统与混合设计 |
| Foundations recap（`#foundations-recap`） | 三类系统与混合设计 |
| Numbers Every Fleet Engineer Should Know（`#sec-appdx-fleet-foundations-numbers-to-know`） | 数字口径 |
| The invariants: Ratios that will not change（`#the-invariants-ratios-that-will-not-change`） | 数字口径 |
| Network hierarchy ratio（`#network-hierarchy-ratio`） | 数字口径 |
| Failure scaling law（`#failure-scaling-law`） | 故障与 checkpoint 预算 |
| AllReduce overhead scaling（`#allreduce-overhead-scaling`） | 故障与 checkpoint 预算 |
| Communication numbers（`#communication-numbers`） | 数字口径 |
| Compute numbers（`#compute-numbers`） | 数字口径 |
| Coordination numbers（`#coordination-numbers`） | 数字口径 |
| Failure rates by cluster size（`#failure-rates-by-cluster-size`） | 故障与 checkpoint 预算 |
| Checkpoint sizes（`#checkpoint-sizes`） | 故障与 checkpoint 预算 |
| Overhead budgets（`#overhead-budgets`） | 故障与 checkpoint 预算 |
| Power and sustainability numbers（`#power-and-sustainability-numbers`） | 数字口径 |
| Current hardware reference (c. 2025–2026)（`#current-hardware-reference-c.-20252026`） | 数字口径 |
| Scaling Physics（`#sec-appdx-fleet-foundations-scaling-physics`） | 扩展模型 |
| The single-accelerator roofline（`#sec-appdx-fleet-foundations-roofline`） | 扩展模型 |
| Amdahl’s Law at fleet scale（`#sec-appdx-fleet-foundations-amdahls-fleet`） | 扩展模型 |
| The communication-computation ratio（`#sec-appdx-fleet-foundations-comm-compute-ratio`） | 扩展模型 |
| Weak scaling at fleet scale（`#sec-appdx-fleet-foundations-weak-scaling-fleet`） | 扩展模型 |
| Thermal and Power Physics（`#sec-appdx-fleet-foundations-thermal-power`） | 电热预算 |
| Power density wall（`#sec-appdx-fleet-foundations-power-density`） | 电热预算 |
| The energy hierarchy at scale（`#sec-appdx-fleet-foundations-energy-hierarchy`） | 电热预算 |
| Summary（`#summary`） | 如何使用估算 |

本笔记以本地 EPUB 为事实来源，解释性推导及工程判断已在上下文说明，未运行原书代码、训练作业、硬件基准或故障实验，也未将原书标为 measured 的数据当作本次测量。公式是用于预算和诊断的简化模型，不能替代指定设备、软件版本、输入形状、拓扑及数值精度下的验证；引用中的绝对化表述应连同正文给出的边界阅读。
