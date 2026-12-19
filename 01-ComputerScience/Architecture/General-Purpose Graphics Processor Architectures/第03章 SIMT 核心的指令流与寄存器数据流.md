# 第 3 章　SIMT 核心的指令流与寄存器数据流

[全书阅读目录](README.md) · The SIMT Core: Instruction and Register Data Flow · [本章原文，第 21 页](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=41)

一个 warp 已经驻留在核心里，此刻能否执行下一条指令？要先知道它下一条走哪条路径、输入值是否已经产生，还要看同一拍有多少源寄存器可以读出。图 3.1 把这三类问题放在同一条流水线上。后半章的研究方案分别改变线程如何组队、相同值要算多少次，以及活跃值要存在哪里。

下图按图 3.1 简化了数据通路。取指端可以为一个 warp 补充指令，而发射端从另一个 warp 选择源操作数已就绪的指令；进入收集器后，寄存器 bank 的仲裁才决定这些操作数在哪几拍到齐。[原书图 3.1，第 22 页](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=42)

```mermaid
flowchart LR
    F["选取 warp 的 PC 并取指"] --> I["译码与指令缓冲"]
    I --> Q["检查依赖并发射"]
    S["记分牌"] --> Q
    Q --> C["操作数收集器"]
    B["寄存器 banks"] -->|仲裁读取| C
    C --> E["算术单元或访存单元"]
    E -->|完成并写回| B
    E -->|解除在途依赖| S
```

## 3.1 单环近似：一次挑选一个 warp（[原书 22](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=42)）

第一层模型只设一个调度器。每拍挑选一个 **warp**，根据该 warp 的 PC 取指、译码、读源寄存器，同时计算 **SIMT 执行掩码**。随后 SIMD 数据通路执行同一操作，掩码有效的线程在相应 **lane（通道）**上产生效果。整数、浮点、访存和特殊函数等操作可以由不同功能单元负责。warp 是逻辑调度单位，一个实现也可以用较少物理 lane 分多拍执行整个 warp；因此“32 个线程执行同一条指令”本身不能推出物理上有 32 个对应单元或每拍完成一条 warp 指令。

这个近似先把一个 warp 的取指、发射和操作数读取视为同一次选择，并暂设该 warp 的上一条指令完成后才能再发射。它足以解释线程走不同路径时哪些 lane 生效，以及为什么需要多个 warp 轮流推进；同一 warp 内独立指令如何重叠、多个源操作数如何争取读端口，则要在后续近似中展开。

### 3.1.1 SIMT 执行掩码与分支重汇合（[原书 23](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=43)）

**谓词执行（predication）**可决定某线程的某条指令是否产生效果；面对嵌套分支，还需记住当前执行哪条路径、哪些线程暂时搁置、何时恢复到同一路径。作者采用简化的硬件管理 **SIMT stack（SIMT 栈）**，每项存下一 PC、**重汇合 PC（RPC）**与**活跃掩码（active mask）**。warp 从栈顶选路径，掩码控制各 lane，整条路径无活跃线程时可以跳过。路径到达约定的汇合点后切换栈项，最后恢复共同执行；实际 ISA 也可能由专门指令协助管理栈。

图 3.4 用四线程演示两级嵌套。开始在 A 的掩码为 1111，外层分支拆为 B/1110 与 F/0001；B 再拆为 C/1000 与 D/0110。C、D 的三个线程在 E 会合为 1110，外层两路最后在 G 恢复 1111。编译器通常选分支的**直接后支配节点（immediate post-dominator，IPDOM）**作保证所有到出口路径都会经过的最近汇合位置，运行时掌握更多路径信息时有机会更早汇合。把人数较多的子组先压栈、使人数较少的子组先执行，还可把最坏嵌套栈深控制在线程数的对数量级。

### 3.1.2 SIMT 死锁与无栈式重汇合（[原书 26](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=46)）

**SIMT 死锁（SIMT deadlock）**源于线程间显式同步与栈带来的隐式执行次序相互等待。图 3.5 中，同一 warp 的多个线程竞争同一把锁，原子比较交换使其中一个成功、其余继续等待。如果固定的栈顺序让等待方反复运行，同时把已获锁的线程挂在汇合点，持锁方就无法进入临界区并释放锁。每次原子操作本身都可以正确执行，整个 warp 却无法取得进展。这个例子应按书中文字给出的“取锁成功者退出等待循环”理解；图中循环条件的极性与这段叙述不一致。

**无栈式重汇合（stackless reconvergence）**允许调度器在同一 warp 内选择下一 PC 相同且已就绪的一组线程，即一个 **warp split**。作者结合 NVIDIA 专利介绍一种**汇合屏障（convergence barrier）**设计：参与掩码记录谁必须会合，到达状态记录谁已到场，线程还保存执行、阻塞或让出状态以及恢复 PC。ADD 将当前活跃线程登记到指定屏障，WAIT 将到达的一组挂起，参与者到齐时恢复整组；嵌套分支可使用多个屏障。于是不同路径有机会交错推进，包括让持锁线程获得执行机会。Volta 公布的**独立线程调度（Independent Thread Scheduling）**行为与这种机制相容，专利和学术模型不等于已经证实的芯片内部实现。 [对照图 3.5，第 27 页](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=47)

### 3.1.3 Warp 调度与延迟隐藏（[原书 31](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=51)）

若某 warp 在前一条指令完成前不能再次发射，核心仍可通过执行其他 warp 掩盖这段等待。在假设访存延迟固定的理想模型里，**轮转调度（round robin）**按固定次序发射，若活跃 warp 数乘每个 warp 占用的发射时间足以覆盖等待，执行单元就可能持续工作。但快速切换的前提是所有驻留线程的寄存器状态都已在片上；固定芯片面积下，增大每核驻留规模可能挤占执行单元或减少能配置的核心数。

真实内存延迟与访问次序相关。相邻 warp 若在类似程序位置读取共享纹理，轮转有助于它们趁数据还在缓存时复用，并可让邻近 DRAM 地址的访问在时间上靠近；若每个 warp 访问彼此独立的工作集，反复调度同一 warp 反而可能留住它自己的数据。由此，调度优劣取决于延迟隐藏和局部性如何相互影响，单用轮转公平性或驻留 warp 数不能预测性能。

## 3.2 双环近似：把取指与发射分开（[原书 33](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=53)）

单环模型只知道 warp 标识和下一 PC，尚不知道下一条指令是否依赖未完成指令。**双环近似（two-loop approximation）**为解码后的指令加入 **instruction buffer（指令缓冲）**：取指环从有空间的 warp 选择 PC，命中指令缓存或收到缺失填充后放入缓冲；发射环独立从缓冲中挑选依赖已解除的指令。这样，同一 warp 的后续独立指令能在前一条长延迟指令完成之前发射，减少仅靠大量 warp 隐藏延迟的压力。

**记分牌（scoreboard）**跟踪已发射但尚未写回的目的寄存器。简单方案为每个 warp 的每个寄存器设忙位，禁止后续读、写未完成的目的，因此防止 RAW 与 WAW；若要同时保证 WAR，还依赖源寄存器按序读取。按书例的 64 个 warp、每 warp 128 个寄存器，需要 8192 个忙位，若各 warp 的四个操作数每拍都查，还要最多 256 个读端口。Coon 等提出每 warp 只记录少量未完成的目的寄存器，指令进入缓冲时比较一次，把匹配结果作为短依赖位向量随指令保存。写回时清掉对应位，向量全零才有资格发射；若在途条目用尽，仍须等待或重新取指。

## 3.3 三环近似：让寄存器读取也能独立调度（[原书 35](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=55)）

每拍换 warp 而不保存、恢复上下文，需要为多个 warp 留足物理寄存器。作者举例，Kepler、Maxwell、Pascal 一些设计每核心的寄存器文件达 256 KB；如此大的 SRAM 若为每个源操作数都设置独立读端口，面积成本很高。较便宜的办法是采用多个**单端口寄存器体（single-ported register banks）**，用仲裁器和交叉开关把可并行的读送往执行端；同一拍落在同一 bank 的请求仍必须排队。

图 3.12–3.14 的四 bank 例子中，乘加需要的 r5、r4、r6 落在三个不同 bank，可同拍读取；另一条加法的 r5 和 r1 同落 bank 1，还可能撞上优先写回，最后三条指令花六拍才取齐源操作数，其他 bank 却常闲置。第三个调度环由此产生：前两环已决定取哪条、发哪条，寄存器读取环再决定每拍让哪些在途指令从哪些 bank 取得哪些操作数。

### 3.3.1 操作数收集器：跨指令利用空闲 bank（[原书 38](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=58)）

**操作数收集器（operand collector）**让每条进入读寄存器阶段的指令占用一个收集单元，分别暂存已到达的源值；多条指令可同时处于“部分齐备”状态，仲裁器可以从中挑选访问不同 bank 的请求。这样，一条指令因两个源落到同一 bank 而等一拍，其他指令仍可使用空闲 bank。图 3.16 再把不同 warp 的同名寄存器错开放置，例如 warp 0 的 r0 在 bank 0、warp 1 的 r0 在 bank 1，主要缓解不同 warp 处于相似程序位置时的冲突；同一条指令内部的冲突仍靠分拍收集。

增加读阶段的自由度会暴露**读后写冒险（WAR，后写越过先读）**：较老指令因 bank 冲突尚未读出旧值，年轻指令却可能先写入同一寄存器。限制同一 warp 按程序顺序离开收集器是一种保护方式。Mishkin 等比较了几种研究方案：**release-on-commit** 只准每 warp 一条指令在途，代价较大；**release-on-read** 只限制同时收集的一条指令，允许其后执行重叠；**bloomboard** 用小型 Bloom filter 跟踪未完成读取，保留更多指令级并行。这些比较来自论文所测负载，不能当成所有商用 GPU 都采用的固定策略。

### 3.3.2 指令重放与结构冒险（[原书 40](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=60)）

某条 warp 指令可能因收集单元用尽而无法前进，单条访存指令也可能分解为多个不能同时占用同一管线资源的操作，这些都是**结构冒险（structural hazard）**。若像简单顺序 CPU 一样把停顿信号反向传播并冻结所有年轻指令，长管线上的信号时序和缓冲都会付出代价，而且不需要该资源的其他 warp 也被阻塞。

**指令重放（instruction replay）**允许在指令缓冲中保留该指令，等其可继续时重新调度，直到确认指令完成或各部分都已执行。这样，其他 warp 可以继续占用没有冲突的资源。这里重放的原因是结构资源或分批执行；作者拿 CPU 对推测性唤醒的恢复作对照，以说明同名机制服务于不同的性能目标。

## 3.4 分支分歧研究：损失发生在哪里（[原书 41](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=61)）

同一个 warp 中的线程遇到取决于数据的分支，可能选择不同目标。基准 **SIMT 栈**按目标依次发射指令，用活动掩码禁止走另一条路径的线程改变状态，并在编译器指定的点重汇合。这同时引出四个可以分别处理的问题：执行某个分支时出现空 lane，降低 SIMD 利用率；一个分支在等访存时，独立的另一分支也被迫等待；强制在指定位置重新同步，可能与细粒度锁的进展条件冲突，也难描述异常带来的控制流；每个常驻 warp 即使极少分歧，仍需预留栈空间。后面的跨 warp 压实、warp 内多路径、有限 MIMD 及低复杂度机制各有不同目标，不能以“减少分歧”概括其收益。

### 3.4.1 Warp 压实：把走同一条路径的线程组成有效执行组（[原书 42](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=62)）

若多个静态 warp 执行同一核，并在同一分支各留下少量活跃线程，那么某条路径的活跃线程总数可能足够填满执行组，只是分散在多个 warp 中。**动态 warp 形成（DWF）**按当前要执行的指令重新组队，减少带稀疏掩码的发射。前提是这批线程在接近的时间抵达同一处；一味优先发满 warp 可能使少数线程长期饥饿。原先相邻的线程拆散后，全局访存更难合并、共享存储器 bank 冲突也可能增加；依赖固定 warp 隐式同步的软件甚至会改变行为。因此在分歧区重组、回到一致区恢复原组，往往比全程重组稳健。

| 方案 | 何时、在哪个范围压实 | 为什么有收益，代价在哪里 |
| --- | --- | --- |
| **TBC（thread block compaction）** | 同一线程块内在分歧分支及汇合边界同步和重组，用块级栈管理 | 其他常驻线程块可在本块等待重组时推进；若只有很少块可运行，这份等待会降低可用线程级并行度。 |
| **LWM（large warp microarchitecture）** | 一组 warp 更紧密地同步，逐指令压实 | 连谓词失活、无条件转移都可能得到收益，但锁步会进一步减少可调度工作，需更细的线程级记分牌缓解。 |
| **CAPRI** | 在 TBC 上按分支历史预测压实是否足够有效 | 对预计收效小的分支跳过强制会合，把独立 warp 留给调度器以隐藏延迟。 |
| **Warp 内周期压缩** | 仅在一个 warp 内，跳过全不活跃的物理宽度子组 | 32 线程经 16 个 lane 要两拍发完，若整半组关闭就可省一拍；掩码零散时效果有限，可调整线程到 lane 的排列，创造整组空闲。 |

重组还需回答寄存器在哪里。保留线程原 lane 可以免迁其寄存器，却可能让多个同方向线程争同一个 lane；静态 **lane permutation** 通过改变初始映射减少这种偏置。支持任意重组的寄存器堆则可把宽端口拆为更多窄 bank，在不搬移状态的条件下选取不同线程，访问和控制硬件随之改变。动态微内核是另一选择：循环迭代间用片上暂存区中转线程状态，把尚未完成的工作压紧。

软件也可以重排工作。条件流按分支结果拆成子流，前缀和可为同类任务计算连续位置；延迟着色把命中相同材质的光线放在一起，使着色器少走空 lane。CPU 边重排、GPU 边执行的流水化方案还可兼顾空间局部性，但会产生数据和上下文搬运。对于图搜索等任务量不均的核，**CCC（Collective Context Collection）**预先为每个 warp 分配多项任务，线程可把未完成上下文存入 warp 私有的共享内存栈，等后续迭代有空 lane 再取出。它将重排限制在快速片上存储可支持的范围。

### 3.4.2 Warp 内多路径执行与提前汇合（[原书 47](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=67)）

一个 warp 分歧后，沿同一目标前进的线程子集称为 **warp-split**。分支两侧若都要读内存，基准栈会让先走一侧的缓存缺失连另一侧也挡住；图 3.18 让两条路径交错发射，使另一组线程在第一组等待时发出自己的读取。这里增加的是可隐藏延迟的**线程级并行（TLP）**，每条指令的活动 lane 数可以完全不变。这与上一节把同一条指令的活跃线程压紧是两个不同机制。

| 多路径方案 | 可以并发推进什么 | 需要跟踪什么 |
| --- | --- | --- |
| **DWS（dynamic warp subdivision）** | 按控制分歧拆 warp，还可让同一次访存中 L1 命中的线程先行 | 增设子组表；若依赖仍按整个 warp 跟踪，一个子组可能被另一子组的等待误挡。 |
| **DPS（dual-path SIMT stack）** | 限制为栈顶的两条路径，较深路径暂缓 | 只增加一套 PC 和掩码，扩充记分牌以独立跟踪这两个子组，用较少状态获取主要收益。 |
| **MPM（multi-path execution model）** | 所有已分裂、尚未到汇合点的子组均可发射 | 子组表保存 PC、活动掩码、汇合 PC 和表索引；汇合表收集到达者，全部到齐才重新激活。依赖按线程区分，不必完整复制每线程记分牌。 |

另一个目标是**提前重汇合**，即把走回相同代码的线程重新放进一条更满的指令。直接后支配点是所有路径保证经过的最早位置，实际执行的部分路径可能更早相遇。图 3.19 的循环偶尔执行 `break`，所以 F（循环出口）是保证汇合点；多数未退出的线程在循环内 E 就已相遇，继续分开发射会浪费 lane。**可能汇合点**由分析或剖面标出 E，栈用附加条目先收集到 E 的线程，同时保留 F 作为最终保证。**线程前沿（thread frontiers）**让编译器按控制流次序布置基本块并把循环出口排到循环体后，调度优先执行较小 PC 上的线程，落后者追上时自然合流。**OREC** 则在硬件插入新子组时匹配其起始 PC 与汇合 PC，若与现有子组相符，便在已先行子组的下一 PC 设置一个提前汇合点，不要求编译器预先枚举机会。

### 3.4.3 为分歧执行加入有限的 MIMD 能力（[原书 52](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=72)）

线程取同一条路径时，一次取指、译码能服务许多 lane；分歧严重时，允许不同 lane 或窄执行组分别取指，可以少花周期等待稀疏掩码下的各条路径轮流执行。关键取舍转移到取指前端、指令缓存带宽和控制能耗。**Vector-thread** 在一致区由共享 L1 指令缓存广播，在分歧区各 lane 从自己的 L0 取指并独立前进。**Temporal SIMT** 则让一个 warp 的线程在单一 lane 上分时执行同一条只取一次的指令，不同 lane 可处理不同 warp；前端成本由时间上连续的线程分摊。

**可变 warp 宽度（VWS）**以窄切片内的小 warp 为基元，规则代码将各切片的小 warp 组成 gang，共用前端锁步取指；控制或访存分歧时逐步拆 gang，最小时每片独立使用本地 L0。各组 PC 再次相同可合并，也可在首个分歧分支的直接后支配点设 gang 级屏障。在论文评估的配置中，每片 256 B L0 已过滤多数请求，约两倍基准共享 L1 带宽能覆盖大部分额外取指需求。**SBI/SWI（分支／warp 交织）**从另一端改善空 lane，扩展前端使每拍可发两条不同指令，SBI 可同时向同一 warp 分歧后的两个目标发射。它与仅在不同周期交错选择两个子组的 DPS 有根本的带宽差别。

### 3.4.4 以较低硬件复杂度管理分歧（[原书 54](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=74)）

每 warp 独占一套最坏情况下够用的 SIMT 栈，面积会随常驻 warp 数增加；分歧少的程序也支付这笔成本。AMD GCN 让编译器用**标量寄存器堆**保存掩码并配合专门指令模拟栈，仅在可能分歧时分配寄存器。若每次先运行活跃线程较少的分支，沿最深嵌套每层人数至少减半，所需深度按线程数的对数增长。线程前沿则按需在寄存器堆为每个线程保存 PC，以较小 PC 优先的规则汇合；没有潜在分歧的核可把寄存器留作普通用途，寄存器受限时有助提高驻留度。

**无栈 SIMT** 在编译器证明收敛的区域保持锁步，进入分歧区后各线程凭私有 PC 运行，离开时用 `syncwarp` 会合。代价是可能漏掉嵌套分歧中的提前汇合。编译器从线程 ID、原子及 volatile 访存引入的线程差异出发，沿数据和控制依赖传播；已证明 warp 一致的分支可跳过动态检测与额外同步。

**谓词执行（predication）**把是否产生效果附在每条指令上，短 if 段由此省去压栈和弹栈；线程感知的控制依赖图还能为复杂控制流推导谓词。静态证明全体方向一致时可用普通一致分支，运行时发现掩码全空则用 `cbranch.ifnone` 跳过整段，避免空发射。不同目标用不同谓词，编译器可交错安排两侧指令，但若不能证明活跃 lane 互斥便很难复用寄存器，增加的寄存器压力会降低驻留度。动态统一性检查本身也消耗指令，研究因此提出 `cbranch.ifany` 及用于枚举间接目标的 `find_unique`。

## 3.5 标量化与仿射执行：利用线程间的值结构（[原书 57](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=77)）

SIMT 已用一次取指服务同路径的线程，但相同指令的各个操作数仍可能被重复存储、搬运、计算。**一致值（uniform value）**在被考察的一组线程中完全相同，一个标量即可表示；**仿射值（affine value）**能写成基值加线程号乘固定步长，一对标量即可还原整组值。算法 3.3 里的参数 $a$ 与阈值可统一保存，连续数组元素的地址可写成 $\mathrm{base}+\mathrm{sizeof(int)}\times\mathrm{threadIdx.x}$；元素本身从内存读出的内容却未必具有同样结构。能否识别这一差别，决定哪些操作可用标量或紧凑表示，哪些必须保留逐线程向量语义。

### 3.5.1 如何检测一致值与仿射值（[原书 57](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=77)）

编译器可从参数常量、字面量与线程 ID 出发，沿数据和控制依赖推导值结构。GCN 由编译器选择可交给标量流水线的指令；Temporal SIMT 的收敛性和变异性分析还需证明执行区域合适，必要时在分歧区返回一致区时同步。**DAC（decoupled affine computation）**进一步寻找从 kernel 起点便保持仿射的指令链，将它们提取到独立的仿射 kernel，以队列向原计算供值。静态做法不必逐次比较实际值，但会漏掉仅对本次输入成立的机会。

动态方案有两类。**标签传播**给寄存器标上一致、仿射或普通向量，线程 ID 是仿射的，一址广播读出的是一致的，算术指令按表 3.1 将输入标签传给输出。规则便宜但可能保守，例如该表把一致数乘仿射数归入普通向量。FG-SIMT 加入仿射分支解析和惰性展开：部分线程写目的寄存器时必须保留非活动 lane 的旧值，但只在实际需要时把基值、步长展开为向量，比首次分歧就展开所有寄存器省事。

**写回比较**直接看结果。Gilani 等检查各 lane 是否完全相等，相等则重定向到标量寄存器；Lee 等压缩为 base–delta–immediate，G-Scalar 则抽取所有 lane 的公共字节，在分歧时还可仅比较当前活动 lane，识别局部一致的操作数，但不把这样的部分写回误压成整寄存器一致。Warp Approximation 检测的是结果共享多少个最高位，据阈值选择代表线程，属于允许误差的近似执行，须与严格保持逐位语义的一致值检测区分。

### 3.5.2 如何利用值结构减少存储、计算与访存开销（[原书 60](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=80)）

第一种收益来自少存或少读。GCN 的标量寄存器或 FG-SIMT 的仿射寄存器堆可以只保存一份一致值或基值、步长，若真的释放容量便可能多驻留 warp；BDI 压缩的另一种设计仍为每个寄存器预留完整槽，只访问实际存放压缩值的 bank，再在读取时解压，这主要节省动态能量，不能据此声称提高驻留度。DAC 则让一个专用仿射 warp 的不同 lane 分别存放多个普通 warp 的基值或差值，不必增加同样多的单独标量寄存器文件。

第二种收益是少算。对一致操作数，按原语义算一次再广播即可；对仿射操作，须能直接在其紧凑表示上得到正确结果。GCN 选择专用标量流水线，FG-SIMT 的控制处理器还能执行一些仿射操作；G-Scalar 复用现有 SIMD 或特殊功能通道，选一个 lane 执行并对其余 lane 做时钟门控。DAC 把多个 warp 的仿射工作聚在一条向量指令里，一次为多组普通线程服务。前者要决定哪些指令值得在标量硬件上再实现，后者仍会占用向量流水线资源。

第三种收益来自**可预测地址**。已知基值与固定步长，就能较简单地生成各 lane 地址、判断跨了哪些缓存行并合并事务，不必对一组任意地址逐一匹配。DAC 的仿射 warp 还可提前生成地址，把数据预取到 L1，普通 warp 稍后通过相应取数操作消费；实际收益依赖仿射工作能提前多少，以及数据是否在使用前仍留在缓存。

## 3.6 寄存器文件架构的研究方向（[原书 62](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=82)）

快速切换 warp 的前提是其线程状态已驻留片上。作者以 Fermi 为例，全芯片可有两万余个在途线程，寄存器总容量达 2 MB。宽 SIMD 指令每次又同时索取多条 lane 的操作数，因此寄存器文件常用多个低端口数 **SRAM bank** 并行供数，**operand collector** 再错开冲突访问。大型阵列每次读写的动态能耗和持续漏电都会累积，书中引用 GTX280 的寄存器文件耗电接近整片功耗的一成。

以下研究分别追问哪些值很快用完、哪些条目很久不碰、哪些逻辑寄存器此刻真正活跃，以及当前几条指令究竟需要多大的操作数工作集。答案决定应减少主阵列访问、降低闲置条目电压、回收物理容量，还是把长尾值移入后备存储。

### 3.6.1 分层寄存器文件（[原书 63](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=83)）

Gebhart 等在所测图形与计算负载中观察到，指令产生的值最多约 70% 只读一次。其 **register file cache（RFC）** 为新产生的目的值分配小型 FIFO 项，从主文件读取但未命中 RFC 的源操作数不再填入，以免挤走刚写入的短命值。编译器还给最后一次读取加标记，已死亡的值驱逐时就不用写回主文件。两级调度器把 RFC 容量集中在 32 个驻留 warp 中约 4–8 个活动 warp；遇到长延迟加载而换出时，须清理该 warp 的 RFC 项。

后续方案增加 **Last Result File（LRF）**，专门缓冲每个活动 warp 最近一条指令的结果，并用编译器管理的 **operand register file（ORF）** 取代硬件标签查找。这样节省查询和部分数据搬移，但编译器要协调调度边界，保证换出前把仍然活跃的 ORF 值转回主文件。

### 3.6.2 可进入低漏电保持态的寄存器文件（[原书 64](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=84)）

Abdel‑Majeed 与 Annavaram 将条目划分为 **ON、OFF 和 Drowsy** 三种状态：ON 可读写，OFF 不保留数据，Drowsy 降低漏电并保留值，但必须先唤醒才能访问。未分配寄存器可以完全关闭；对于已分配条目，方案在每次访问后立即转入保持态。细粒度多线程使同一寄存器的连续访问常被其他 warp 隔开，这段间隔才是节能来源。较深的流水线为提前唤醒留出了时间，因此书中方案的额外访问延迟较易隐藏；其目标主要是静态漏电。

### 3.6.3 寄存器文件虚拟化（[原书 64](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=84)）

一个线程要按其最大寄存器需求预留多少空间，与它在某一时刻真正需要保留多少值，可能相差很大。Tarjan 与 Skadron 观察到等待访存时不少寄存器已经不活跃，提出用**寄存器重命名（register renaming）**按需分配：线程启动时不占物理寄存器，译码到写目的寄存器时再分配，最后一次读取结束后回收。编译器可标记最后读，但控制流分歧时，同一 warp 的另一条路径可能仍需要该寄存器，不能只凭当前路径判死。

Jeon 等用**元数据指令**集中编码回收时机，并让长寿命寄存器沿用固定映射。在书中所述 128 KB 寄存器文件上，选择性重命名把额外映射硬件从 3.8 KB 减到 1 KB。单纯把容量减半、靠溢出到内存补足，在该研究中使执行时间平均增加 73%；配合生命周期分析与重命名，作者报告可在其评估条件下把文件减半而不损失性能。

### 3.6.4 按访问频率划分寄存器文件（[原书 65](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=85)）

**Pilot Register File** 把寄存器互斥地分到快速文件 **FRF** 和慢速文件 **SRF**，warp 存续期间映射固定。小型 FRF 用常规 SRAM，每个 warp 有 4 项；较大的 SRF 用近阈值电压 SRAM，访问要数周期，但动态能耗和漏电较低。启动 kernel 时先运行一个 **pilot CTA**，记录访问最频繁的寄存器，后续 warp 查表把这些寄存器放进 FRF；少数慢访问由操作数收集器协调。FRF 还可随 warp 不活跃而进入低功耗状态。

它与寄存器缓存的区别在于同一值只属于一个分区，不因一次命中或替换而在层级间流动。收益因而依赖先导线程块的访问频率能代表后续线程块，以及多数访问确实落在很小的快速集合中。

### 3.6.5 RegLess：用操作数暂存单元替代大寄存器文件（[原书 65](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=85)）

Kloosterman 等观察到，在其 GTO 或两级调度器实验中，许多应用的任意一个被考察的 100 周期窗口只碰到 2048 KB 寄存器文件的一小部分，常低于 10%。**RegLess** 由编译器把基本块内的连续指令切成区域，边界优先放在活跃寄存器较少的位置。值的后备存储分配在全局内存，可由 L1 缓存；**Capacity Manager（CM）** 在进入区域前预取所需值，逐 warp 记录就绪状态，只有资源足够且数据已到达的 warp 才可发射。

核内 **Operand Staging Unit（OSU）** 以八个 bank 为每周期两条指令供数，仿射值压缩进一步降低预取与写回流量。研究纳入 Verilog 综合及寄生参数估算，报告 512 项 OSU 对其 2048 KB 寄存器文件基线性能略有提高、面积约为四分之一，整 GPU 能耗降低 11%。这些结果建立在区域划分、调度和预取协同工作的条件下。

> [!abstract]- 按小节回查术语与研究方案
>
> | 小节原页 | 英文检索词（粗体为原书正文的加粗概念或方案名） |
> | --- | --- |
> | [3.1](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=42) | warp · SIMT front end · SIMD datapath |
> | [3.1.1](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=43) | SIMT stack · active mask · reconvergence point · predication |
> | [3.1.2](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=46) | warp barrier · barrier participation mask · thread state |
> | [3.1.3](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=51) | round-robin · greedy scheduling |
> | [3.2](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=53) | instruction buffer · scoreboard |
> | [3.3](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=55) | register bank · bank conflict |
> | [3.3.1](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=58) | operand collector · bank arbitration · warpboard · bloomboard |
> | [3.3.2](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=60) | instruction replay · structural hazard |
> | [3.4](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=61) | **Lower SIMD Efficiency** · **Needless Serialization** · **Inadequate MIMD Abstraction** · **Area Cost** |
> | [3.4.1](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=62) | **Dynamic Warp Formation** · **Thread Block Compaction** · **Large Warp Microarchitecture** · **Compaction-Adequacy Predictor** · **Intra-Warp Compaction** · **Simultaneous Warp Interweaving** · **Dynamic Micro-Kernels** · **SIMD Lane Permutation** · **Intra-warp Cycle Compaction** · **Warp Scalarization** |
> | [3.4.2](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=67) | **Dynamic Warp Subdivision** · **Dual-Path Execution** · **Multi-Path Execution** · **Likely-Convergence Points** · **Thread Frontiers** · **Opportunistic Early Reconvergence** |
> | [3.4.3](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=72) | **Vector-Thread Architecture** · **Temporal SIMT** · **Variable Warp Size Architecture** · **Simultaneous Branch Interweaving** |
> | [3.4.4](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=74) | **SIMT Stack in Scalar Register File** · **Thread Frontiers** · **Stackless SIMT** · **Predication** |
> | [3.5](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=77) | **Uniform Variable** · **Affine Variable** |
> | [3.5.1](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=77) | **Tag-Based Detection** · **Comparison at Write-Back** |
> | [3.5.2](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=80) | **Scalar Register File** · **Partial Register File Access** · **Dedicated Affine Warp** · **Dedicated Scalar Pipeline** · **Clock-Gated SIMD Datapath** · **Aggregate to Affine Warp** |
> | [3.6](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=82) | register file · operand lifetime |
> | [3.6.1](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=83) | **Compile-Time Managed Register File Hierarchy** · register file cache |
> | [3.6.2](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=84) | drowsy state |
> | [3.6.3](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=84) | register renaming |
> | [3.6.4](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=85) | Pilot Register File |
> | [3.6.5](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=85) | RegLess |
