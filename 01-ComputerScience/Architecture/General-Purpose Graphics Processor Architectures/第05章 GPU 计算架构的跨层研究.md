# 第 5 章　GPU 计算架构的跨层研究

[全书阅读目录](README.md) · Crosscutting Research on GPU Computing Architectures · [本章原文，第 85 页](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=105)

一个核心还有空闲的 warp 槽，是否就该让更多线程参与竞争？答案还取决于缓存能否容纳工作集、其他线程是否在等它、CPU 是否也在等待同一个内存控制器。最后一章把这些问题放回调度、并行编程接口、事务提交和异构系统的具体机制中。

## 5.1 线程调度：从成组、放置到逐拍选择（[原书 85](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=105)）

**线程调度（thread scheduling）**包含不同粒度的决策。首先，要决定哪些线程绑定成同一 warp 并共享一次发射，书中的基线按连续线程编号静态成组。其次，设备按可用寄存器、暂存区、warp 槽和块槽成批把 CTA 放入核心，传统基线中块一般运行到结束才释放资源。最后，核心在每拍分别决定为哪些 warp 取指、从哪些 warp 发射指令、何时读写寄存器操作数。

多个 kernel 并行后，块分配和逐拍调度还可能跨越 kernel 边界，例如书中提到的 CUDA Streams 与 Hyper‑Q 所支持的并发。于是看似同样的“增加并行度”，可能是调整 warp 成员、增加驻留块数、扩大实际参与发射的集合，或引入另一项工作；这些改变作用于不同资源，也对应不同研究问题。

### 5.1.1 线程块到核心的分配研究（[原书 86](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=106)）

每块所需资源在启动时已知，基线做法是按轮转把块分配给核心，直到每个核心至少有一类资源无法再容纳一个完整块。未入场的块没有运行机会，驻留上限则只说明“放得下多少”，不能保证全部同时投入执行会更快。Kayiran 等把初始活跃块数设为常规上限的一半，再观察核心空闲周期和等待内存的周期；当内存已拥塞，停止增加块，必要时暂停部分驻留块，以减少请求相互干扰。

**Equalizer** 将这种节流与调频结合。它按区间统计活跃 warp、等待内存数据的 warp、就绪算术 warp 和就绪访存 warp，先决定每个 SM 应运行多少块，再估计计算端与内存端哪一侧过剩或不足。工作分配器按局部决定增减活动块，芯片级频率管理器汇总各核心意见调节频率。节能模式优先降低闲置资源的频率，性能模式优先增强瓶颈资源；二者都依赖负载行为和反馈采样，并非固定要求“并行度越低越好”。

### 5.1.2 逐周期调度决策研究（[原书 88](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=108)）

调度器改变的不仅是哪个 warp 先算，还会改变哪些地址在时间上靠近。早期无硬件数据缓存 GPU 的研究发现，规则且动态指令数较均衡的负载可能受益于公平轮转，邻近访问更易合并并利用 DRAM 行缓冲。**两级调度（two-level scheduling）**则只从较小的活跃池选取，遇到长等待才切换：Gebhart 等借此减少逐拍选择逻辑的能耗，Narasiman 等让不同取指组错开到达长延迟操作的时刻，在组内局部性和组间延迟隐藏之间取舍。

对于有缓存且依赖 warp 内复用的程序，**CCWS（Cache-Conscious Wavefront Scheduling）**保存每个 warp 被逐出缓存的标记；同一 warp 再次缺失而在自身受害标记中命中，表示曾有复用机会但数据已被赶走。由此限制部分 warp 发出访存，可让已优先运行的 warp 先用完自己的工作集。**DAWS** 则预测循环中的每 warp 工作集，随活跃 lane 离开循环而调整估计，主动限制并发。另一些分组策略把不相邻 warp 编入一组、为别组提前取数，兼顾 DRAM bank 并行与行复用；按 CTA 分组及 DWS、DWF、TBC 等分歧处理也会改变哪些线程值得优先。

即使几乎没有复用，调度仍可改善计算与访存重叠。研究方案 **Mascar** 的 **MAS** 在 MSHR 与缺失队列趋满时优先放行能算的 warp，只选一个访存 warp 优先推进到下一处依赖；**CAR** 把被堵住的访存指令暂置在旁路重试队列，让后续本可命中 L1 的访问有机会通过。在受限模式下，非优先 warp 的重试若仍缺失，就回队尾而不立即下发 L2。这里缓解的是内存流水线队首阻塞，机制和 CCWS 针对复用丢失所做的节流不同。

### 5.1.3 多个 kernel 的调度与抢占研究（[原书 92](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=112)）

同时接纳新 kernel 时，要决定怎样为它腾出已被线程块占用的大量状态。Park 等的 **Chimera** 按块从三种操作中选择：完整保存上下文以便原地恢复，等待该块自然结束，或在能安全重算时直接终止并从起点重新启动。第三种方案依赖**幂等性（idempotence）**，具体判断从该块开始到当前时刻已执行的部分是否可重放而不造成重复副作用，无须假设整个 kernel 的每条未来路径都可重算。

完整保存有状态搬运成本，等自然完成的切换延迟可能太长，丢弃后重算则浪费已经完成的工作。Chimera 因此估计每个在途块可选的切换代价，在用户指定的切换延迟目标下，选择对全设备吞吐量影响较小的一组操作。这是论文提出的抢占策略。

### 5.1.4 感知细粒度同步的调度（[原书 93](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=113)）

线程在锁上**自旋（spin）**会不断消耗发射机会与内存带宽。ElTantawy 和 Aamodt 指出，粗略地把“含有取锁失败线程”的整个 warp 降优先级也可能拖慢持锁者，因为同一 warp 的其他 lane 已经获得锁，尚需完成工作并释放。问题不仅是检测循环，还要确定何时推迟重试不会妨碍正在取得进展的线程。

论文提出结合 PC 低位组成的路径历史和谓词寄存器更新历史识别自旋，等 warp 内持锁线程均已释放后，再在自旋循环的向后分支处下调优先级。在作者引用的实验中，相对 Lee 与 Wu 的方案，性能约为 1.5 倍，能耗约为原来的 1/1.6。

## 5.2 表达并行的其他方式：工作队列、嵌套模式与动态启动（[原书 93](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=113)）

对于图等不规则工作负载，预先启动覆盖所有位置的线程可能让许多线程什么也不做；**数据驱动的工作队列（worklist）**只为实际产生的任务分配工作，却容易让线程在一个队列上争用。Kim 与 Batten 给每个 lane 配小 SRAM 保存工作 ID，用专门的 push/pull 指令访问，并周期性将任务从积压 lane 搬给将空闲的 lane，还可跨核平衡并虚拟化有限的片上容量。基于门槛的分配较便宜，按队列长度排序更能均衡但硬件更复杂。这里改变的是动态产生的任务由谁承接。

对嵌套 map、reduce 等规则更明确的模式，Lee 等先决定哪一层并行：可以仅按外层迭代分线程；也可给每个外层迭代一个块或一个 warp，在块或 warp 内并行内层。编译框架选择块形状和每线程负责的元素范围（**span**）；若单线程承包整个内层导致并行度太低，可 **split** 内层并启动额外的合并 kernel。搜索先剔除超出线程块上限等无效配置，再按合并访存、局部性和并行度评分。相同的数学嵌套关系不自动决定同一种理想映射。

**CUDA 动态并行（CDP）**允许设备线程自行启动子 kernel，但在所测 Kepler 工作负载中，大量子 kernel 各仅约 40 个线程，重复的启动配置和有限硬件队列使开销很难摊薄。**DTBL（dynamic thread block launch）**把运行相同代码的子工作合并为已有 kernel 的线程块链表，共享队列资源。在论文修改的 GPGPU-Sim 中，它相对 CDP 约快 1.4 倍，相对已手工优化的非 CDP 版本约快 1.2 倍。后续研究进一步在负载均衡允许时将子块放到父块所在 SM，以利用局部性，在其评估中比简单轮询快 27%。这些结果对应特定实验配置，而非所有动态启动的固定收益。

## 5.3 GPU 对事务内存的支持（[原书 96](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=116)）

对于有不规则细粒度依赖的应用，全块屏障可能迫使原本独立的线程一起等待，基于单字原子操作手写细粒度锁则需要程序员设计复杂的并发协议。**事务内存（transactional memory，TM）**允许程序把一组相关读写声明为一个事务，由实现验证能否原子提交，发生冲突时撤销并重试。它试图保留细粒度独立工作，而把同步正确性的部分负担转交给系统。

GPU 的难点在于同时可能有数万笔足迹很小的事务，按字跟踪可以避免不同字落在同一缓存行产生的无谓冲突，但元数据和验证吞吐量必须相应扩展。一个核心的私有缓存又由数百线程共享，传统 CPU 方案利用不同核心的缓存一致性消息识别冲突，在核内区分事务的能力有限。后面的 Kilo TM 和 WarpTM 都是针对这些约束提出的研究设计。

### 5.3.1 Kilo TM：验证提交与失败线程的重试（[原书 96](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=116)）

**Kilo TM** 用**基于值的冲突检测（value-based conflict detection）**在提交时重新读全局内存，检查先前读到的值是否仍有效，避免每个事务持续维护并交换全局冲突元数据。直接逐笔验证容易让提交串行化，方案以数 KB 的 **recency Bloom filter** 近似压缩正在提交事务的写集合和先后信息，筛选出可并行验证的事务。误报会把本可并行的事务暂时分开，但不同事务无需直接交互，多个内存分区仍能并行服务验证请求。

同一 warp 内可能只有部分线程验证失败。图 5.2 给 SIMT 栈增加重试项 **R** 和记录本轮执行的 **T**：失败线程将自己的位写入 R 的掩码，下一轮只重启这些线程，其余已提交线程不再执行事务体。图中的线程 6、7 因而可以单独重试；待重试掩码为空，移除事务项并恢复原执行掩码，从提交后的指令继续。事务内部普通分支仍按通常的 SIMT 分歧处理。

### 5.3.2 WarpTM 与时序冲突检测（[原书 98](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=118)）

**WarpTM** 利用同一 warp 线程间的空间局部性，先用两阶段并行算法解决 warp 内部的事务冲突，再把多笔事务原本分散的标量验证、提交请求合成宽访问，即 **validation and commit coalescing**。这既摊薄控制开销，也让为向量宽度设计的 GPU 存储系统得到更充分的利用；若省去内部冲突判断而直接合并，不同线程事务的独立语义就难以保证。

**时序冲突检测（temporal conflict detection，TCD）**解决另一项开销。片上多个计时器在初始化时同步，之后各模块只需本地计时；用时间戳判断只读事务的读取与其他事务更新之间的先后关系。能够判定无冲突的只读事务直接提交，无须再次读取数据逐值验证，尤其适用于用事务遍历数据结构的情形。它缩减的是这类事务的验证带宽，并未取消所有读写事务的冲突处理。

## 5.4 CPU–GPU 异构系统中的并发、一致性与共享缓存（[原书 99](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=119)）

**并发管理**要处理 GPU 隐藏延迟与 CPU 等待延迟之间的冲突。Kayiran 等在 GPU 核与 CPU 核数量比为 2∶1、二者共享片上网络与内存控制器的模型中，分别统计控制器输入队列已满、返回网络已满造成的停顿，按阈值减少或增加每个 GPU 核可调度的 warp。CPU 优先策略只看拥塞；面向总吞吐的策略再按 1024 周期窗口记录 GPU 无法发射的周期，用历史移动平均预判进一步限流会不会严重削弱 GPU 隐藏延迟的能力。二者的选择取决于目标是改善 CPU 响应还是维持 CPU、GPU 的总体进展。

**异构缓存一致性**面临目录带宽限制。Power 等让设备一次申请较大内存区域的权限，在持有权限期间，许多访问便可绕过逐缓存行的目录查询，走无需为每次传输重新执行一致性协议的直连通路。这个优化利用的是同一区域内的一批访问可以共用一次权限判断。

**共享末级缓存（LLC）**则要平衡两种处理器对容量的实际收益。Lee 与 Kim 让少数 GPU 核旁路 LLC、另一些核以 MRU 位置插入，按两组性能差异判断 GPU 应用是否依赖缓存；若大量线程已隐藏访存延迟，GPU 多占缓存可能对自身帮助很小。其研究中 GPU 核产生的 LLC 流量可达 CPU 核的 5–10 倍，单按访问频度分配容易挤压对延迟更敏感的 CPU。即使 GPU 负载确实受益于缓存，分配缓存路数时也要校正访问量与延迟敏感度差异。这一节最后把优化目标落在两端程序的实际性能上。

> [!abstract]- 按小节回查术语与研究方案
>
> | 小节原页 | 英文检索词（粗体为原书正文的加粗概念或方案名） |
> | --- | --- |
> | [5.1](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=105) | **Assignment of Threads to Warps** · **Dynamic Assignment of Threadblocks to Cores** · **Cycle-by-cycle Scheduling Decisions** · **Scheduling Multiple Kernels** |
> | [5.1.1](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=106) | **Throttling at the Threadblock Level** · **Dynamically Tuning GPU Resources** |
> | [5.1.2](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=108) | **Early Characterizations of Cycle-by-Cycle Scheduling** · **Two-Level Scheduling** · **Cache-Conscious Warp Scheduling** · **Prefetching-Aware Warp Scheduling** · **CTA-Aware Scheduling** · **Impact of Scheduling on Branch Divergence Mitigation Techniques** · **Scheduling and Cache Re-Execution** |
> | [5.1.3](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=112) | **Supporting Pre-emption on GPUs** |
> | [5.1.4](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=113) | fine-grain synchronization |
> | [5.2](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=113) | **Fine-Grained Work Queues** · **Nested Parallel-pattern Based Programming** · **Dynamic Parallelism** |
> | [5.3](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=116) | **Distinct Challenges for Supporting TM on GPUs** |
> | [5.3.1](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=116) | **Branch Divergence and Transactional Memory** · Kilo TM · recency Bloom filter |
> | [5.3.2](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=118) | validation and commit coalescing · temporal conflict detection |
> | [5.4](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=119) | **Concurrency Management in Heterogeneous Systems** · **Heterogeneous System Coherence** · **Heterogeneous TLP-Aware Cache Management for CPU-GPU Architectures** |
