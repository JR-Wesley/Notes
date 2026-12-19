# 附录 E：Reliability Foundations｜可靠性计算基础

本附录为第 7—8 章提供可复算的可靠性、checkpoint 和恢复预算，并特别澄清原书中 goodput 分母及 replay 计数的边界。来源为 Machine Learning Systems, Volume II 的 `EPUB/text/ch035.xhtml`，原题 **Reliability Foundations**，以下引文以原节名定位。组件 FIT、设备配置、带宽和时间均为原书 2026-07-03 版本参考值，不是设备保证，也未进行现场故障统计或恢复实测。

## 1. 从 FIT 推导任务中断概率

> A compute node is a series system: if any component fails, the node fails.

一个计算节点可以被建模为串联系统：任何组件失败都会使节点失败。——原节：Failure Probability at Scale / The MTBF cascade。

这句话描述本附录采用的模型，不是所有节点硬件的必然结构。例如冗余电源如果允许一个 PSU 损坏后继续工作，就不能仍把两个电源视为“任一故障即整机失败”的串联组件。先定义什么事件会中断作业，再决定如何组合组件，是可靠性计算的第一步。

FIT 表示每 $10^9$ device-hours 的期望故障数，恒定失效率下 $\lambda=\mathrm{FIT}/10^9$，$\mathrm{MTTF}=1/\lambda=10^9/\mathrm{FIT}$。MTTF 常指不可修复组件到首次失败的时间，MTBF 常指可修复系统相邻失败的时间；在本附录的恒定率近似中数值可对应，但它们并不是所有生命周期模型下都能互换的概念。

对独立且恒定故障率的串联系统：

$$
\lambda_{\mathrm{node}}=\sum_j\frac{n_j}{\mathrm{MTTF}_j},\qquad
\mathrm{MTBF}_{\mathrm{cluster}}=
\frac{1}{N_{\mathrm{nodes}}\lambda_{\mathrm{node}}}.
$$

原书配置为每节点 8 GPU、2 NIC、2 PSU，对应参考 MTTF 分别为 50,000、150,000、100,000 小时，得到节点失效率 $8/50000+2/150000+2/100000\approx0.00019333/\mathrm{hour}$，节点 MTBF 约 5,172.4 小时；10,000 GPU 对应 1,250 节点，集群 MTBF 约 4.14 小时。这与第 7 章的约 3.69 小时不矛盾：第 7 章采用不同的 PCIe、网络与电源计数边界，不能把两组输入交叉拼接。

若故障到达满足 Poisson 过程，则时长 $T$ 的任务至少遇到一次故障的概率为 $1-e^{-T/M}$，其中 $M$ 为集群 MTBF。单次故障率低，乘以大规模设备和长时间后仍会形成接近 1 的中断概率；MTBF 为 4.14 小时并不表示每 4.14 小时按时发生一次故障。该模型只在近似恒定率的 useful-life 阶段适用，burn-in、老化和共同故障原因会使预测偏离。

原书表中的 HBM、光缆、ToR 等参考 FIT 可用于扩展模型，但应避免与已包含这些失败模式的 whole-device MTTF 重复计数。相关故障不能通过独立乘积处理，真实规划应至少单列电源域、网络域、软件版本与运维操作造成的共同失效。

## 2. 检查点大小与保存间隔

> Every checkpoint saves progress but costs time.

每次 checkpoint 都能保存进度，但也会消耗时间。——原节：Checkpoint Optimization。

附录采用 BF16 权重、FP32 master weights 和 Adam 两个 FP32 moments 的持久状态口径，每参数 $2+4+4+4=14$ 字节，所以 $S_{\mathrm{ckpt}}=14P$。通常梯度是恢复后重新计算的瞬态，不必默认写入持久 checkpoint；若在梯度累积中途保存或应用要求精确续跑，所需状态可能增加。随机数、数据消费进度、scheduler 与元数据也需要被正确保存，只是没有包含在简单的每参数预算中。

按十进制单位，175B 参数对应 2,450 GB，聚合持续写带宽为 100 GB/s 时，理想写入时间为 24.5 秒。这个除法忽略序列化、协调、staging、存储排队与校验，因此可作为预算下限，实际输入应使用完整路径测量。并发 writer 不能突破共享存储出口，而所谓异步 checkpoint 也必须保证有一致快照及足够后台吞吐。

令 $C$ 为一次保存的阻塞等效成本，$M$ 为系统 MTBF，$\tau$ 为近似保存间隔；在故障稀疏、保存成本较小且间隔内失败位置近似均匀时，平均丢失工作为 $\tau/2$，故：

$$
W(\tau)\approx\frac{C}{\tau}+\frac{\tau}{2M},\qquad
\frac{dW}{d\tau}=-\frac{C}{\tau^2}+\frac{1}{2M}=0,
\qquad \tau_*\approx\sqrt{2CM}.
$$

原书称它为 Young–Daly formula，但这里展示的是一阶平方根近似；Daly 的二阶修正、重启影响以及“间隔是否包含写入”的约定必须另行指定，不能把所有版本混为同一精确公式。将 $C=24.5$ 秒、$M=4.14\times3600$ 秒代入，得到约 854.6 秒，即 14.2 分钟，save-only 税为约 2.9%。在该最优点，预期丢失工作项也约为 2.9%，所以 2.9% 不是整个容错系统的总开销。

设备数翻倍且保持其他条件不变时 $M$ 减半，间隔缩短为原来的 $1/\sqrt2$，不是缩短一半；反过来，提高持久化带宽可以减少 $C$，但若瓶颈是 barrier 或 staging，就不会按带宽比例降低全部成本。当 $C$ 与 $M$ 接近时，小开销假设失效，频繁 checkpoint/restart 可能无法保住足够 goodput，应改变状态保存架构、引入冗余或调整任务规模。

## 3. 恢复预算与 goodput：先固定分母，避免重复扣损

> Recovery is not a single event but a pipeline of phases, each with its own time budget.

恢复不是单一事件，而是一条由多个阶段构成的流水线，每一阶段都有自己的时间预算。——原节：Recovery Budgets / The anatomy of recovery time。

原书定义 $T_{\mathrm{recovery}}=T_{\mathrm{detect}}+T_{\mathrm{reschedule}}+T_{\mathrm{reload}}+T_{\mathrm{replay}}$。这里已将 replay 纳入恢复；第 7 章也使用不完全相同的恢复分解，包括 warmup，因此两处的 recovery 数字不能未经对齐直接比较。附录算例采用检测 30 秒、调度 60 秒、加载 24.5 秒、平均 replay 约 7.1 分钟，总计约 9 分钟。检测越激进可能误判越多，预留 spare 降低调度等待却增加容量成本，加载时间则受实际读路径与状态重建限制。

原书把 Useful Steps / Total Executed Steps 与 $T_{\mathrm{useful}}/T_{\mathrm{wall}}$ 近似并列，但二者分母不同。前者仅描述已执行 step 中最终保留的比例，不直接包含没有执行 step 的 checkpoint 或等待；后者是 wall-clock 生产性效率，包含这些时间。在正式度量中应将 rawput 定义为执行 step 数每 wall time，将 goodput 定义为最终有效 step 数每 wall time，二者之比才严格等于有效 step / 已执行 step；若要表达相对理想无故障速度的效率，应另用 ideal productive time / actual wall time。

更清晰的时间分账是把训练执行分成最终保留的工作 $T_{\mathrm{useful}}$ 与被故障丢弃的执行 $T_{\mathrm{lost}}$，再加保存和停机成本：

$$
T_{\mathrm{wall}}=T_{\mathrm{useful}}+T_{\mathrm{lost}}
+T_{\mathrm{checkpoint}}+T_{\mathrm{down}},
\qquad \eta_{\mathrm{wall}}=T_{\mathrm{useful}}/T_{\mathrm{wall}}.
$$

同一段训练被执行两次时，只要最终一次有效执行被计入 $T_{\mathrm{useful}}$，前一次丢失执行才进入 $T_{\mathrm{lost}}$；也可以用“恢复期间重放耗时”作为这份重复成本的等价预算，但不能再额外扣同一次 lost work。若使用已经含 replay 的 $T_{\mathrm{recovery}}/M$，又单独加 $\tau/(2M)$，就重复计算。反之，若 $D$ 仅含检测、调度、加载及其他不含 replay 的停机，则近似总浪费可写为 $C/\tau+\tau/(2M)+D/M$。

按附录算例 $D=114.5$ 秒，$D/M$ 约 0.77%，与两项约 2.9% 相加得到约 6.5% 的一阶预算，不能再附加第三份约 7.1 分钟丢失工作。原书另列的生产系统 10%—25% 总开销涵盖更复杂条件，不能视为由这个简化算例直接推导而来。扩大 GPU 数也并不保证时间严格减半，因为通信、失败率和恢复设施会同时改变。

## 4. 策略选择与副本可用率

Checkpoint/restart 用有限 I/O 开销换取失败后回退，适合允许较长恢复的训练；redundancy 维持副本以实现快速 failover，适合严格在线服务；elastic training 在故障后调整 worker 和状态分片，减少闲置但增加 batch、数据和 optimizer 一致性复杂度。三者可以组合，例如训练使用 checkpoint，元数据和存储采用冗余，计算层具备有限弹性。原表的资源百分比和恢复速度只代表典型情景，不是策略名称自带的承诺。

> The independence assumption is critical, however.

然而，独立性假设至关重要。——原节：Strategy Selection / The availability stacking formula。

若每个副本可用率为 $A$，且副本故障相互独立、任一副本即可承载所需服务，则 $A_{\mathrm{system}}=1-(1-A)^k$。以 $A=0.99$，两个副本为 99.99%，三个为 99.9999%。这里是某时刻的系统可用概率，不是前述无故障持续运行的 survival probability；如果剩下一个副本无法承受全部流量，健康副本存在也不等于 SLO 满足。

共同电源、机架网络、软件缺陷、路由层和状态存储会破坏独立性，因此跨 failure domain 放置与共同依赖检查是必要前提。更多副本本身不能修复同一版本的逻辑错误，也不能保证状态复制落后时无数据损失。工程使用本附录时，应先明确失败事件、状态与时间口径，再代入本地测量，最后通过恢复演练检验计算是否覆盖真实路径。

## 原章节覆盖映射

| 原附录节 | 本笔记对应内容 |
| --- | --- |
| Purpose；How to Use This Appendix；Failure Probability at Scale | 第 1 节：FIT、cascade、概率、组件计数与独立性 |
| Checkpoint Optimization | 第 2 节：14 bytes 状态、平方根推导、算例与边界 |
| Recovery Budgets | 第 3 节：恢复阶段、goodput 分母及 replay 去重 |
| Strategy Selection；Summary | 第 4 节：恢复策略和副本可用率 |
