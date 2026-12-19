# 第 6 章　CPU 调度

[阅读目录](README.md) · Chapter 6 CPU Scheduling · [本章原文，第 261 页](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=285)

一个刚完成 I/O 的交互任务和一个还要计算很久的任务同时就绪，让谁先使用 CPU？调度算法给出选择规则，而等待时间、响应时间、吞吐量和截止期限决定怎样评价这个选择。

## 6.1 基本概念（[原书 261–265](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=285)）

进程交替经历 **CPU 执行区间（CPU burst）** 和 **I/O 区间（I/O burst）**。一个进程因等待 I/O 而暂时无法运行时，多道程序系统可以让另一个已就绪进程使用 CPU，使计算和设备活动在时间上重叠。教材给出的执行区间分布中，短区间很多、长区间较少。I/O 密集型进程常只需短暂计算便再次请求设备，CPU 密集型进程则可能持续计算很久。这种差异解释了为什么改变就绪进程的次序，既能影响用户等待，也能影响设备利用率。

**短程调度器（short-term scheduler）** 从内存中已就绪的进程里选出下一个运行者。就绪队列中的记录通常是进程控制块，其具体组织可以是先进先出队列、优先队列或树。当前进程从运行转为等待或终止时，CPU 已经交出，系统必须重新选择。如果运行中的进程因中断退回就绪状态，或某个等待进程因 I/O 完成重新就绪，系统还可以主动改变当前运行者。仅在进程等待或终止时换人的策略称为 **非抢占式调度（nonpreemptive scheduling）**，也称 **协作式调度（cooperative scheduling）**。允许系统主动收回 CPU 的策略称为 **抢占式调度（preemptive scheduling）**。抢占改善及时响应的可能性，但被打断的代码可能正在更新共享数据，内核也要保护尚未恢复一致性的数据结构。推迟内核抢占简化了这类保护，却可能增加高优先级任务的等待。

调度器作出选择后，**分派器（dispatcher）** 才实际交出 CPU。它执行上下文切换、切换到用户态并跳转到目标程序的恢复点。从停止原进程到让新进程开始运行的间隔称为 **分派延迟（dispatch latency）**，每次实际切换都要承担这一开销。

## 6.2 调度评价准则（[原书 265–266](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=289)）

同一条调度时间线可以从系统和单个请求两种角度衡量。**CPU 利用率（CPU utilization）** 表示 CPU 忙碌时间所占的比例，**吞吐量（throughput）** 衡量单位时间内完成的进程数。面向单个进程，**周转时间（turnaround time）** 从提交算到完成，包含等待进入内存、在就绪队列排队、实际执行以及进行 I/O 的时间。**等待时间（waiting time）** 只累加进程在就绪队列里的各段等待。对交互式请求，**响应时间（response time）** 则从提交请求算到系统开始产生首次响应，之后完成计算和输出还可能耗费很久。

通常希望前两项升高、后三项降低，但评价还必须指明统计口径。批处理可用平均等待时间比较一批作业，承诺所有用户都能及时获得服务时更关心最长响应时间，交互体验还受响应时间波动影响。后面的小型算例统一简化为每个进程只有一个 CPU 执行区间，因而可以直接从到达、运行和完成时刻计算等待时间。

## 6.3 调度算法（[原书 266–277](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=290)）

**先来先服务（first-come, first-served，FCFS）** 把新就绪进程放到队尾，队首进程运行到阻塞或结束。用标出起止时刻的 **甘特图（Gantt chart）** 计算教材算例，三个进程同时到达，执行区间依次为 24、3、3 毫秒。长进程先运行时，三者等待 0、24、27 毫秒，平均 17 毫秒。若两个短进程先运行，平均等待降至 $(0+3+6)/3=3$ 毫秒。在混合负载下，许多短进程可能一起等长进程释放 CPU，而后又一起去做 I/O，导致设备和 CPU 交替闲置，这就是 **护航效应（convoy effect）**。

**短作业优先（shortest-job-first，SJF）** 比较各进程下一个 CPU 执行区间的长度。对同时就绪、长度已知的一批区间，交换相邻的一长一短两个区间，让短者先运行，短者节省的等待超过长者增加的等待，由此得到最小平均等待时间。调度时通常不知道下一段实际长度，可以用 **指数平均（exponential average）** 估计：设刚刚测得的长度为 $t_n$，已有预测为 $\tau_n$，下次预测取 $\tau_{n+1}=\alpha t_n+(1-\alpha)\tau_n$。$\alpha$ 越大越重视近期观测。抢占式变体 **最短剩余时间优先（shortest-remaining-time-first）** 会在新任务到来时重新比较。教材算例中，执行长度为 8 毫秒的进程刚运行 1 毫秒，一个只需 4 毫秒的进程到达，短于当前剩余的 7 毫秒，因而立即接手 CPU。

**优先级调度（priority scheduling）** 按系统定义的紧迫程度选择进程，也可以把预测的短区间映射为高优先级，得到 SJF。优先级既可据内存需求、CPU 与 I/O 使用特征等内在指标计算，也可由外部服务政策指定。调度可以抢占，也可在当前进程交出 CPU 后才选择。高优先级工作持续到来时，低优先级进程可能遭遇 **无限期阻塞或饥饿（indefinite blocking / starvation）**。**老化（aging）** 按等待时长逐渐提高其优先级，让等待本身改变未来的选择。

**时间片轮转（round-robin，RR）** 让队首先运行最多一个 **时间片（time quantum / time slice）**，时间片用完仍需运行者回到队尾。仍取 24、3、3 毫秒的进程，时间片为 4 毫秒时，长进程先占 0–4 毫秒，两个短进程依次占 4–7 和 7–10 毫秒，长进程再继续。三者等待分别为 6、4、7 毫秒，平均约 5.67 毫秒。若始终有 $n$ 个进程轮转，忽略切换开销，一个进程两次获选之间最多等待 $(n-1)q$，其中 $q$ 为时间片长度。时间片过大时调度接近 FCFS，过小时上下文切换频繁。教材给出的经验是让约 80% 的 CPU 区间能在一片内完成，具体取值仍取决于负载和切换成本。

| 队列组织 | 进程如何分组或迁移 | 队列内外的选择及影响 |
| --- | --- | --- |
| **多级队列（multilevel queue）** | 按任务类型等属性固定分组，例如前台交互任务与后台批处理任务。 | 队内可分别采用 RR 和 FCFS。队间可让前台具有绝对优先权，也可按比例分配 CPU，例如前台 80%、后台 20%，使后台在繁忙时仍有执行机会。 |
| **多级反馈队列（multilevel feedback queue）** | 进程可根据实际 CPU 使用情况降级，也可因长时间等待而升级。 | 教材示例让新进程先入最高队列，依次享有 8 和 16 毫秒时间片，用完仍未结束便降至下级。最低队列以 FCFS 使用高层剩余的 CPU，短区间因而很快得到服务。队列数、各层算法、初次进入及升降规则共同决定实际效果。 |

## 6.4 线程调度（[原书 277–278](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=301)）

引入线程后，应当分清两次选择。在多对一或多对多模型下，线程库可以从一个进程的多个 **用户级线程（user-level threads）** 中选择一个，放到可用的轻量级进程（LWP）上，这叫 **进程竞争范围（process-contention scope，PCS）**。被选中的用户线程要实际执行，还须由内核从全系统可运行的 **内核级线程（kernel-level threads）** 中选出相应执行者并分配物理 CPU，这叫 **系统竞争范围（system-contention scope，SCS）**。PCS 通常按优先级选择，同优先级线程能否轮转取决于线程库。一对一模型中，每个用户线程都对应内核线程，直接在 SCS 内竞争。

Pthreads 把竞争范围作为创建线程时的属性。程序可用 `pthread_attr_getscope()` 读取属性，用 `pthread_attr_setscope()` 请求 `PTHREAD_SCOPE_PROCESS` 或 `PTHREAD_SCOPE_SYSTEM`，随后用此属性创建线程。在多对多模型中，前者由线程库把多个用户线程分派给已有 LWP，后者可为指定用户线程绑定专属 LWP。接口列出两种范围，具体系统支持的取值仍需核实；第九版举出的 Linux 和 Mac OS X 实现仅支持系统竞争范围。

## 6.5 多处理器调度（[原书 278–283](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=302)）

有多个 CPU 时，调度还需决定任务在哪个处理器运行。教材以功能相同的处理器为前提，即便如此，挂在专用总线上的设备也可能限制可运行该任务的 CPU。**非对称多处理（asymmetric multiprocessing）** 把调度和 I/O 等系统工作集中给一个主处理器，简化共享内核数据的访问。**对称多处理（symmetric multiprocessing，SMP）** 让每个处理器自行选择任务。共享就绪队列便于空闲 CPU 直接取活，但并发出队必须防止同一任务被选中两次或从队列丢失。每核私有队列减少了直接争用，也引入了负载不均。

**处理器亲和性（processor affinity）** 来自迁移的成本，任务在原 CPU 上留下的热缓存未必能在新 CPU 上复用。在 NUMA 系统中，把内存放在靠近执行 CPU 的节点，还能减少远端访问。**软亲和性（soft affinity）** 让调度器尽量维持原有位置，**硬亲和性（hard affinity）** 则限定允许运行的 CPU 集合。**负载均衡（load balancing）** 可能要求迁移。**推迁移（push migration）** 由定期检查负载的一方把任务移出繁忙处理器，**拉迁移（pull migration）** 由空闲处理器主动取走其他队列的任务。两者可以并用，迁移阈值要权衡缩短排队和损失局部性的代价。

**多核处理器（multicore processor）** 还可能在一个核心上支持多个硬件线程，使一个线程遇到 **内存停顿（memory stall）** 时，另一个有机会使用执行资源。**粗粒度多线程（coarse-grained multithreading）** 在长延迟事件发生时切换，可能付出清空和重填流水线的代价；**细粒度多线程（fine-grained multithreading）** 可在指令周期边界交错执行。由此形成两层调度：操作系统把软件线程分配到逻辑处理器，核心再决定哪个硬件线程发射指令。双核、每核两个硬件线程的机器因此向操作系统呈现四个逻辑处理器。

## 6.6 实时 CPU 调度（[原书 283–290](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=307)）

**软实时系统（soft real-time system）** 给予关键任务优先服务，**硬实时系统（hard real-time system）** 必须保证获准任务在截止期限前得到所需服务。**事件延迟（event latency）** 衡量从事件出现到系统作出响应的时间。其中，**中断延迟（interrupt latency）** 从中断到达算至中断服务例程开始，关中断的最长时段会抬高其上界。**分派延迟（dispatch latency）** 是停止原任务并启动新任务的时间，可能包括抢占内核代码、等待低优先级持锁者释放资源和切换上下文。可抢占的优先级调度能改善响应；要作出硬实时保证，还须约束最坏延迟，检查已承诺的处理器需求。

教材令 **周期任务（periodic task）** 的处理时间为 $t$、相对截止期限为 $d$、周期为 $p$，满足 $0\leq t\leq d\leq p$，到达频率为 $1/p$。**准入控制（admission control）** 只接受在现有承诺下还能按期完成的任务。以下例子使用单 CPU、可抢占的独立周期任务，截止期限等于周期，并忽略调度开销。

| 策略 | 决策规则及保证 |
| --- | --- |
| **速率单调调度（rate-monotonic scheduling，RM）** | 周期越短，固定优先级越高。在上述模型下，$N$ 个任务的总利用率 $U=\sum_i t_i/p_i\leq N(2^{1/N}-1)$ 是可调度的充分条件。两项任务的界约为 82.8%，任务数趋于无穷时约为 69.3%；超过该界还须检查任务集。 |
| **最早截止期限优先（earliest-deadline-first，EDF）** | 按当前就绪工作的绝对截止时刻动态排序。该算法可用于能报告截止时刻的非周期工作。在上述理想周期模型中，可调度的总利用率可达 100%，实际系统仍需为中断和切换留出时间。 |
| **比例份额调度（proportional share scheduling）** | 从总共 $T$ 份 CPU 时间中分给任务 $N$ 份，保证其时间份额 $N/T$。若 100 份已分出 85 份，就不能再承诺 30 份。 |

图 6.18–6.19 的两个任务分别取 $(t,p)=(25,50)$、$(35,80)$，总利用率为 93.75%。时刻 50，第二个任务还需要 10 个时间单位，其截止时刻是 80。RM 让新到的短周期任务先运行至 75，第二个任务只能在 85 完成，错过期限。EDF 此时看到新任务截止于 100，允许第二个任务先运行至 60，两个任务均能按期完成。这个差异来自优先级究竟绑定任务周期，还是绑定本次工作的截止时刻。

POSIX 的 `SCHED_FIFO` 与 `SCHED_RR` 均支持实时优先级，前者在相同优先级的线程间按到达顺序运行，后者在同优先级内分时间片轮转；更高优先级的就绪线程均可抢占当前线程。`SCHED_OTHER` 的具体行为取决于系统。Pthreads 可读取或设置线程属性中的调度策略。

## 6.7 操作系统中的调度实例（[原书 290–299](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=314)）

本节比较第九版所述 Linux **任务（tasks）** 与 Windows、Solaris **内核线程（kernel threads）** 的调度。三者都要平衡交互任务尽快取得 CPU 与计算任务持续推进的需要，各自记录的状态和调整优先级的方式不同。

| 书中系统与版本 | 如何选择下一个执行者 | 交互性与特殊类别 |
| --- | --- | --- |
| Linux 2.6.23 引入的默认 **完全公平调度器（Completely Fair Scheduler，CFS）** | 先按 **调度类（scheduling classes）** 选类。普通任务以 **nice 值（nice value）** 决定权重，在 **目标延迟（targeted latency）** 内分配 CPU。运行后按权重累计 **虚拟运行时间（virtual run time，vruntime）**，nice 越低，相同实际时间对应的增长越慢。红黑树按虚拟运行时间排序，并缓存最左节点以便取得最小值。 | 常阻塞于 I/O 的同权任务积累的运行时间较少，唤醒后可较快获得服务。实时 FIFO/RR 类优先于普通任务。此前 2.5 系列的 O(1) 调度器改善了多处理器扩展性，桌面交互响应仍推动了后续改动。 |
| Windows（含 Windows 7） | **分派器（dispatcher）** 按优先级设置队列并挑选最高级就绪线程，1–15 为 **可变优先级类（variable class）**，16–31 为 **实时类（real-time class）**，0 留给特殊的内存管理用途。进程优先级类和线程相对优先级共同决定基础优先级。 | 结束 I/O 等待可提升动态优先级，用足时间片后优先级可逐步回落到基础值。教材例中，普通类前台进程还可获得更长的时间片。Windows 7 的 **用户态调度（user-mode scheduling，UMS）** 提供独立线程上下文，ConcRT 等运行库可在该机制上调度任务。 |
| Solaris（含 Solaris 9 引入的类别） | 各调度类先按自身规则赋予优先级，再映射到全局优先级。分时、交互类用多级反馈队列，时间片耗尽降低优先级，睡眠后就绪则提升。同全局优先级的线程轮转。 | 实时类高于其他普通调度类，处理中断的内核线程有更高的专用区间。系统类用于内核线程。Solaris 9 增加固定优先级类与公平份额类，后者按 **项目（project）** 分配 CPU 份额。 |

## 6.8 如何评价调度算法（[原书 300–304](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=324)）

评价之前要先规定指标及约束，例如在最大响应时间不超过一秒的前提下提高 CPU 利用率。**确定性建模（deterministic modeling）** 取一组已知负载逐项演算。原书让五个任务于时刻 0 依次到达，CPU 区段长度分别为 10、29、3、7、12 毫秒，FCFS 的平均等待时间为 28 毫秒，非抢占 SJF 为 13 毫秒，时间片为 10 毫秒的 RR 为 23 毫秒。结果能精确描述这批输入，推广到其他到达模式和任务长度还需进一步论证。

**排队网络分析（queueing-network analysis）** 把 CPU 和设备抽象为带队列的服务站，通过到达率与服务需求推算平均表现。在稳态下，**Little 公式（Little’s formula）** 给出 $L_q=\lambda W_q$，分别表示平均排队数、到达率和平均排队时间。例如每秒到达 7 个进程，平均有 14 个进程排队，则平均等待 2 秒。队列统计口径必须一致，若长度只计等待者，时间亦只计等待阶段。

仿真可以用分布生成负载，也可以重放实际系统记录的 **事件轨迹（trace tapes）**。只按各类事件出现的频率抽样会丢失先后相关性；在同一轨迹上比较各策略能保留这种相关性，但结论仍受轨迹代表性与模型精度约束。将算法装入真实系统并观测实际工作负载，还会暴露实现成本与行为反馈。书中按终端 I/O 识别交互任务的系统，就遇到程序定期打印无意义字符来获得更高优先级的情形。

## 6.9 本章小结（[原书 304–305](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=328)）

调度器从就绪集合选择下一位执行者，分派器把 CPU 交给它。短任务优先依赖区段长度的预测，优先级策略可能导致饥饿，老化可逐渐提高久等任务的优先级。轮转以更均匀的运行机会改善交互响应，时间片过长会接近 FCFS，过短则增加上下文切换开销。多级反馈队列允许任务随运行行为改变所属队列。在多处理器上，同一次选择还要权衡本地缓存与跨核负载；对有截止期限的任务，还要证明时间约束能被满足。判断一个策略是否适合给定系统，最终要把这些目标与真实工作负载对应起来。

> [!abstract]- 按小节回查原书蓝色粗体术语
>
> | 原书小节 | 英文术语（按出现顺序） |
> | --- | --- |
> | [6.1](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=285) | **cycle**、**CPU burst**、**I/O burst**、**short-term scheduler**、**nonpreemptive**、**cooperative**、**preemptive**、**dispatcher**、**dispatch latency** |
> | [6.2](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=289) | **throughput** |
> | [6.3](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=290) | **first-come, first-served**、**FCFS**、**Gantt chart**、**convoy effect**、**shortest-job-first**、**SJF**、**exponential average**、**shortest-remaining-time-first**、**priority-scheduling**、**indefinite blocking**、**starvation**、**aging**、**round-robin**、**RR**、**time quantum**、**time slice**、**foreground**、**background**、**multilevel queue**、**multilevel feedback queue** |
> | [6.4](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=301) | **process-contention scope**、**PCS**、**system-contention scope**、**SCS** |
> | [6.5](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=302) | **load sharing**、**asymmetric multiprocessing**、**symmetric multiprocessing**、**SMP**、**processor affinity**、**soft affinity**、**hard affinity**、**Load balancing**、**push migration**、**pull migration**、**multicore processor**、**memory stall**、**coarse-grained**、**fine-grained** |
> | [6.6](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=307) | **Soft real-time systems**、**Hard real-time systems**、**event latency**、**Interrupt latency**、**conflict phase**、**periodic**、**rate**、**admission-control**、**rate-monotonic**、**Earliest-deadline-first**、**EDF**、**Proportional share** |
> | [6.7](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=314) | **scheduling classes**、**nice value**、**targeted latency**、**virtual run time**、**dispatcher**、**variable class**、**real-time class**、**idle thread**、**foreground process**、**background processes**、**user-mode scheduling**、**UMS**、**fibers**、**Concurrency Runtime**、**shares**、**project** |
> | [6.8](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=324) | **analytic evaluation**、**Deterministic modeling**、**queueing-network analysis**、**Little’s formula**、**trace tapes** |
