# 第 23 讲 · RCU

[[MIT6.S081|返回课程目录]]

- [[#23.1 使用锁带来的问题|23.1 使用锁带来的问题]]
- [[#23.2 读写锁（Read-Write Lock）|23.2 读写锁]]
- [[#23.3 RCU 实现（1）——基本实现|23.3 RCU 实现（一）：基本实现]]
- [[#23.4 RCU 实现（2）——Memory Barrier|23.4 RCU 实现（二）：内存屏障]]
- [[#23.5 RCU 实现（3）——读写规则|23.5 RCU 实现（三）：读写规则]]
- [[#23.6 RCU 用例代码|23.6 RCU 用例代码]]
- [[#23.7 RCU 总结|23.7 RCU 总结]]

## 23.1 使用锁带来的问题

> 章节入口：[MIT 6.S081 中文翻译：23.1 使用锁带来的问题](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec23-rcu-robert/23.1-shi-yong-suo-dai-lai-de-wen-ti)。Lecture 23 的课前阅读是 McKenney 等人的论文 [Read-Copy Update: Using Execution History to Solve Concurrency Problems](https://pdos.csail.mit.edu/6.828/2020/readings/rcu-decade-later.pdf)；本节先建立 RCU 要解决的性能问题，尚未展开 RCU 的实现规则。

### 多核内核的并行机会与共享状态

现代计算机通常有多个同时运行的 CPU core，操作系统内核因而也是一个并行程序。课程给出的理想图景是：如果八个 CPU core 都能独立完成有效工作，系统吞吐量就可能接近单核的八倍。许多 workload 的确天然提供这种并行机会，例如多个进程分别执行 system call，或者两个进程读取不同的 pipe、操作不同的文件；从应用语义看，这些工作彼此无关，理应同时推进。

真正限制并行性的因素是内核中的共享状态。表面上互不相关的 system call 仍可能共同访问 physical memory allocator、CPU scheduler、disk cache 或 inode cache 等全局资源，因此它们会在内核数据结构处相遇。内核必须同时满足两个目标：一方面保证一个 core 不会看到另一个 core 尚未完成的更新、悬空指针或被破坏的数据结构，另一方面又要避免把本来可以并行的工作全部串行化。课程此前使用 spinlock 解决前一个问题，本节则开始追问它对后一个目标的代价。

```mermaid
flowchart LR
    A[不同进程执行彼此独立的 system call] --> B[访问共享内核资源]
    B --> C[共享链表、allocator、cache 或 scheduler 状态]
    C --> D{并发控制方式}
    D -->|排他 spinlock| E[保证一致性但形成串行点]
    D -->|后续课程讨论| F[Read-Write Lock 与 RCU]
```

### 读多写少的链表模型

本节以一条由全局 `head` 指针进入的单链表为例，每个元素保存字符串数据和指向下一元素的 `next` 指针，最后一个元素的 `next` 为 null。假如链表永远不变，多个线程可以自由扫描它，因为读取者之间不会互相破坏状态；现实情况则是写入虽然少，却仍可能修改元素内容、插入新元素或删除旧元素。读取者一旦与这些更新并发，就可能看到更新到一半的数据、沿着无效的 `next` 指针继续访问，甚至引用已经被释放的对象，所以“写入很少”不能等同于“不需要同步”。

xv6 采用排他式 spinlock 保护这种共享结构，无论线程准备修改还是只准备读取链表，都必须先取得同一把锁。这样做容易论证正确性：持锁者独占整个 critical section，读取过程不可能与结构修改交错。然而，这把锁并不知道两个操作都是只读的，因此两个本可以安全并发的读取者也只能逐个扫描链表。锁解决了读写冲突，同时人为制造了读读冲突；当读取远多于写入时，后者就可能成为主要扩展性瓶颈。

| 并发组合 | 数据层面是否天然冲突 | 排他式 spinlock 的处理 | 性能结果 |
| --- | --- | --- | --- |
| reader 与 reader | 两者都不修改链表，通常可以并行 | 仍只允许一个 reader 进入 | 无必要地串行化高频路径 |
| reader 与 writer | reader 可能观察到中间状态或无效指针 | 阻止两者重叠 | 用串行执行换取正确性 |
| writer 与 writer | 两次结构更新可能互相覆盖或破坏不变量 | 阻止两者重叠 | 必需的互斥，但写入较少时不是主要 workload |

### Lock overhead、contention 与 cache-line bouncing

锁的成本不只是在真正发生写入时等待。每次读取都要执行 acquire 和 release，涉及原子指令、memory ordering 约束以及对共享锁状态的写入；这些工作没有增加链表查询本身的有效产出，属于 lock overhead。只有一个 reader 时，这部分成本可能只是固定常数，但 reader 数量增加后，同一把排他锁会把 critical section 变成串行点：正在等待的 core 形成 lock contention，系统的完成速率最多受单个持锁路径限制，而不能随 core 数量线性增长。

在 cache coherence 层面，即使各个 core 读取的是链表中不同的元素，它们在 acquire 或 release 时仍要修改同一个 lock word。为了写入该值，执行原子操作的 core 通常需要取得包含 lock word 的 cache line 的独占所有权；下一个 core 随后又要取得所有权，于是这条 cache line 在各 core 的 cache 之间反复转移，这种现象称为 cache-line bouncing。转移会产生 coherence traffic 和等待延迟，而竞争者反复检查锁还会增加共享互连与 cache 系统的压力。因此，共享锁同时带来两类代价：互斥语义让 reader 的有效工作排队，锁变量自身又成为反复通信的热点。

这里需要区分证据边界：课程本页明确说明 xv6 的排他 spinlock 会阻止 reader 并行，并据此引出 Read-Write Lock；它没有给出 lock latency、cache miss 数量或吞吐量曲线。上述 cache-line bouncing 是对常见 cache-coherent multiprocessor 上共享 spinlock 的机制解释，实际代价会随处理器的 cache coherence 协议、锁实现、critical section 长度、NUMA 拓扑和竞争程度变化，不能从本页直接推出具体倍数。

### 为什么核心数增加不能自动换来吞吐量

如果每次链表扫描都由同一把排他锁覆盖，那么无论机器增加多少 CPU core，同一时刻仍只有一个 reader 能执行受保护区域。其他 core 即使有可运行的请求，也只能等待锁；锁交接和 cache-line bouncing 的成本还可能随竞争者数量增加。于是增加 core 只增加了潜在并行度，却没有移除共享路径上的串行部分，整体 speedup 会被这部分工作限制。这正是 scalability 问题：性能瓶颈来自并发控制方式，而不是缺少可并行请求。

课程接下来先考察 Read-Write Lock，因为它允许多个 reader 同时进入，仅让 writer 保持排他访问。这个方向修复了排他 spinlock 最直接的“读读串行化”，但 reader 仍需共同维护锁的状态，因此不一定消除共享 cache line 与原子操作造成的成本；也正是这种剩余代价推动了 RCU 的设计。RCU 的目标不是让写入消失，而是针对读多写少的内核数据结构，把高频 read-side path 的同步开销压到极低，同时让低频 writer 承担更多更新与回收工作。

### 本节结论

本节建立了 Lecture 23 的问题模型：多核内核拥有大量独立请求，却会在共享数据结构上汇合；排他式 spinlock 能阻止 reader 看到不一致结构，但也让本可并行的 reader 互相排斥。对读多写少的数据而言，低频 writer 决定了同步仍然必要，高频 reader 则决定了不能忽视每次 acquire、release、contention 和 cache-line transfer 的累计成本。判断一个方案能否扩展，因而不能只问“它是否正确”，还要问“读取者是否修改同一同步状态，以及增加 CPU core 后共享热点是否仍把有效工作串行化”。

## 23.2 读写锁（Read-Write Lock）

> 章节入口：[MIT 6.S081 中文翻译：23.2 读写锁（Read-Write Lock）](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec23-rcu-robert/23.2-du-xie-suo-readwrite-lock)。Lecture 23 的课前阅读是 McKenney、Boyd-Wickizer 与 Walpole 的论文 [RCU Usage In the Linux Kernel: One Decade Later](https://pdos.csail.mit.edu/6.828/2020/readings/rcu-decade-later.pdf)。本节考察读写锁能否解决读多写少数据结构的扩展性问题：它消除了 reader 之间的语义互斥，却仍让所有 reader 原子地修改同一个共享计数器，因而没有消除多核 cache coherence 上的同步热点。

### 读写锁的正确性语义

普通 spinlock 同一时刻只允许一个执行者进入 critical section，而读写锁把访问分成 read side 与 write side。reader 通过 `r_lock`/`r_unlock` 进入和离开，writer 通过 `w_lock`/`w_unlock` 进入和离开；锁允许多个 reader 同时持有读锁，或者允许恰好一个 writer 持有写锁，但不能让 reader 与 writer 同时持锁，也不能让两个 writer 同时持锁。这样，纯读取操作能够并行执行，而可能破坏数据结构不变量的写入仍保持独占。

| 当前持锁者 | 新 reader | 新 writer | 目的 |
| --- | --- | --- | --- |
| 无人持锁 | 可以进入 | 可以进入 | 从空闲状态选择一种访问模式 |
| 一个或多个 reader | 可以继续进入 | 必须等待 | 保留 reader 并行，同时阻止读写交错 |
| 一个 writer | 必须等待 | 必须等待 | writer 独占受保护数据 |

这种排斥依赖内核代码遵守锁协议，并不是锁对象自动拦截每一次内存写入。正如 xv6 的 spinlock 不会阻止错误代码绕过 `acquire` 直接修改共享对象，读写锁也只能在所有访问者都按约定调用相应接口时保证正确性；课程把内核开发者视为可信主体，所以错误使用锁会直接产生错误结果。这里的保证是同步协议建立的程序不变量，而不是硬件级 memory protection。

### 一个共享整数如何表示锁状态

课程使用一个简化的 Linux 风格实现说明机制，其中 `rwlock` 只保存共享计数器 `n`。`n == 0` 表示锁空闲，`n == -1` 表示一个 writer 持有写锁，`n > 0` 表示当前有 `n` 个 reader 持有读锁。记录 reader 数量是必要的，因为 writer 只有在最后一个 reader 离开、计数降到 0 后才能把状态改成 -1。

```text
n = 0    lock is free
n = -1   one writer owns the lock
n > 0    n readers own the lock
```

`r_lock` 反复读取 `n` 的快照到局部变量 `x`。如果 `x < 0`，说明 writer 正在持锁，reader 继续等待；如果 `x >= 0`，reader 尝试以 compare-and-swap（CAS）原子地执行“仅当 `n` 仍等于 `x` 时，把它改成 `x + 1`”。检查与更新不能拆成普通的 load 和 store，否则 writer 可能在两步之间把 0 改成 -1，而 reader 又把 -1 覆盖成 1，使双方同时进入 critical section。CAS 把“比较旧值”和“写入新值”组合为一个原子操作：匹配时更新并报告成功，不匹配时保持内存不变并报告失败。

```text
r_lock(l):
    loop:
        x = l->n
        if x < 0:
            continue
        if CAS(&l->n, x, x + 1):
            return

w_lock(l):
    loop:
        if CAS(&l->n, 0, -1):
            return
```

局部快照 `x` 是正确性的一部分。即使 CPU 在计算 `x + 1` 或调用 CAS 之前被中断，`x` 仍保存最初观察到的值；恢复后，只有当共享的 `n` 仍与 `x` 相等时更新才会成功，否则 CAS 失败并重新读取。中断不要求 CAS 跨越整个循环保持原子性，真正需要原子化的只是最终比较和写入。若直接多次引用随时可能改变的共享 `n`，第二个参数所代表的预期旧值便不再是一个稳定快照，检查与更新之间的推理也会失效。

### 多个 reader 的并发获取为何需要重试

假设 `n` 从 0 开始，两个 CPU 上的 reader 都可能先读到 `x = 0`，并各自尝试 `CAS(&n, 0, 1)`。CAS 对同一地址按原子次序执行，所以只有一个 reader 能把 0 改成 1；另一个 reader 发现实际值已经是 1，第一次 CAS 失败，回到循环后读取 `x = 1`，再通过 `CAS(&n, 1, 2)` 成功。最终计数为 2，两个 reader 都可以进入数据结构的只读 critical section，因此读写锁在功能上确实提供了 reader 并行。

问题在于，获取读锁本身不是只读操作。每个成功的 `r_lock` 都必须写 `n`，失败者也要重新读取并重试；`r_unlock` 随后还要原子地递减同一个计数器。虽然 reader 对受保护的数据只读，它们对锁的元数据却形成了 writer 式竞争。读写锁因此只消除了业务数据上的读读互斥，没有消除同步状态上的共享写入。

### Writer starvation 与公平性边界

简化的 `w_lock` 只能在 `n == 0` 时通过 CAS 把状态改成 -1。如果一批 reader 已经使 `n > 0`，writer 就会循环等待；与此同时，这个实现没有“writer 正在排队”的状态，也没有阻止新的 reader 继续把正计数加一。只要新 reader 源源不断地到来，使计数始终没有降到 0，writer 就可能无限期等待，这就是 writer starvation。

这也说明互斥正确性与公平性是两个不同性质：即使锁始终满足“reader 与 writer 不同时进入”，也不保证每个等待者最终获得锁。本页的简化算法没有 FIFO 排队、writer preference 或 bounded waiting，因此不能声称具有公平性。生产级读写锁可以增加排队状态或优先策略，以减少 writer starvation，但这些策略会引入额外状态、分支、cache traffic，甚至可能转而延迟后续 reader；课程本页没有分析具体生产实现，所以这里不能把简化算法的饥饿行为外推为所有读写锁的必然属性。

### 共享计数器如何引发 cache contention

在 cache-coherent multicore 上，每个 CPU core 都有自己的 cache。多个 CPU 可以各自缓存 `n` 所在的 cache line，但某个 core 要用 CAS 修改它时，必须取得该 cache line 的可写所有权，并使其他 core 中的副本失效。第一个 reader 成功把 `n` 从 0 改成 1 后，其他 reader 先前读取的 0 已经过期；它们的 CAS 失败，回到循环重新取数。下一个成功者又把 1 改成 2，再次触发 invalidation。于是锁计数器的 cache line 在 CPU 之间反复转移，即使真正受保护的数据完全没有被修改。

```mermaid
sequenceDiagram
    participant C0 as CPU 0 cache
    participant N as shared cache line: n
    participant C1 as CPU 1 cache
    participant C2 as CPU 2 cache
    C0->>N: CAS 0→1 succeeds
    N-->>C1: invalidate cached n=0
    N-->>C2: invalidate cached n=0
    C1->>N: CAS 0→1 fails, reload n=1
    C2->>N: CAS 0→1 fails, reload n=1
    C1->>N: CAS 1→2 succeeds
    N-->>C0: invalidate cached n
    N-->>C2: invalidate cached n
```

课程以 `N` 个 CPU 同时获取同一把读锁为例给出量级分析：成功者依次把计数从 0 增至 `N`，等待者平均需要经历约 `N/2` 轮，每轮共享 cache line 的修改又可能向其余 CPU 产生 `O(N)` 级 cache-coherence 消息，因此这一批并发获取的通信成本可表现为 `O(N^2)`。这里的结论针对课程中的单一共享计数器、同批高竞争获取以及简化的一致性成本模型；它揭示了热点随核心数恶化的机制，但不等于每一次 `r_lock` 在任意实现和任意负载下都固定具有 `O(N^2)` 延迟。具体代价还受 cache coherence 协议、互连拓扑、CAS 实现、到达时序、锁是否分片及 NUMA 布局影响。

### 为什么读锁可能吞掉全部并行收益

如果受保护操作只是读取已经位于本地 cache 的一个简单对象，有效工作可能只需几十个 CPU cycle；共享计数器在重度竞争下则可能带来数百乃至数千个 cycle 的原子操作、cache-line transfer 和重试。此时多个 reader 最终虽然能同时进入 critical section，进入之前的同步成本却随核心数上升，锁的开销可能超过真正读取数据的成本，使增加 CPU core 无法带来预期吞吐量，甚至令性能下降。

读写锁相较排他 spinlock 仍有明确价值：当 read-side critical section 足够长、竞争较低或实现能够降低共享热点时，允许 reader 重叠可以减少串行等待。本节的结论不是“读写锁总是比 spinlock 慢”，而是它无法满足本课程为高频、极短、读多写少路径提出的更强目标。课程指定论文也把这一边界表述为：传统 read-write lock 不允许 reader 与 updater 同时访问同一数据，获取和释放还要使用昂贵的 atomic instruction 或 memory barrier；相比之下，RCU 追求 concurrent reading and updating、极低 read-side computation/storage overhead，以及可预测的 reader 完成时间。

### 本节结论

读写锁在语义上把冲突准确缩小到 reader–writer 和 writer–writer，使多个 reader 能并行读取；简化实现则用一个取值为 0、-1 或正数的共享计数器及 CAS 维持这一不变量。它的扩展性弱点恰好来自该计数器：每个 reader 即使不修改业务数据，也必须写共享 cache line，进而产生 CAS 重试、cache invalidation、cache-line bouncing 和可能达到平方量级的批量通信成本，而且缺少公平策略时连续 reader 还可能使 writer 饥饿。RCU 接下来要解决的关键问题由此明确：让 read-side path 真正保持局部且接近只读，把协调、复制与延迟回收等更高成本尽量转移给较少出现的 updater。

## 23.3 RCU 实现（1）——基本实现

> 章节入口：[MIT 6.S081 中文翻译：23.3 RCU 实现（1）——基本实现](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec23-rcu-robert/23.3-rcu-shi-xian-1-ji-ben-shi-xian)。Lecture 23 的课前阅读是 McKenney、Boyd-Wickizer 与 Walpole 的论文 [RCU Usage In the Linux Kernel: One Decade Later](https://pdos.csail.mit.edu/6.828/2020/readings/rcu-decade-later.pdf)。本节讲的是用于建立直觉的基本模型：写入者通过锁彼此串行，读取者不获取共享锁；Memory Barrier、grace period 的判定以及 Linux RCU API 的完整规则将在后续小节补齐。

### 无锁读取首先暴露三类并发错误

如果链表只有读取者，遍历节点及其字符串内容并不困难；一旦允许写入者与读取者并发执行，直接原地修改就不再安全。课程用修改、插入和删除三个场景说明问题，它们分别破坏内容一致性、发布顺序和对象生命周期。RCU 的目标不是让所有参与者都无需同步，而是把常见的读取路径做得尽可能便宜，同时把构造新版本、发布更新和延迟回收的复杂性移到较少执行的写入路径上。

| 写操作 | 朴素实现中的竞态 | 读取者可能看到的结果 | 基本修复方向 |
| --- | --- | --- | --- |
| 修改节点内容 | 写入者在原节点上逐字节改字符串 | 一部分旧内容与一部分新内容组成的混合状态 | 不原地修改，先构造完整的新节点，再替换指针 |
| 插入节点 | 头指针先指向尚未完成初始化的新节点 | 无效内容或无效 `next` 指针 | 先完成数据与链接初始化，最后一次性发布新节点 |
| 删除节点 | 写入者断开节点后立即释放内存，而旧读取者仍持有指针 | use-after-free，读到已被重用的垃圾数据 | 先从可达结构中移除，再把释放推迟到旧读取者结束之后 |

课程在这一基本模型中假定多个写入者仍使用 spinlock 一类机制相互协调。RCU 本身并不自动解决 writer-writer race；这里讨论的是如何让读取者不再争用同一把读锁。也正因为如此，“RCU 是 lock-free”只能描述本节中的 read-side 路径，不能外推为整个更新算法完全没有锁。

### Read-Copy-Update 把修改变成构造与发布

假设单向链表为 `E1 → E2 → E3`，写入者要更新 `E2`。它不能在 `E2` 上原地改数据，而是分配新节点 `E2'`，把新内容写入其中，并令 `E2'.next` 指向原来的 `E3`；只有当 `E2'` 已经成为一个完整可遍历的节点后，写入者才用一次不可拆分的指针写，把 `E1.next` 从 `E2` 改为 `E2'`。课程把最后这次写称为 **committing write**，它也是 update 真正对后续读取者生效的线性化点。

```text
# 抽象伪代码；Memory Barrier 与具体 RCU API 留待后续章节
reader():
    p = head
    while p != null:
        use(p.data)
        p = p.next

writer_update_E2(new_data):
    lock(writer_lock)
    new = allocate_node()
    new.data = new_data
    new.next = E3
    atomic_store(E1.next, new)   # committing write
    retire(old_E2)              # 此时不能立即 free
    unlock(writer_lock)
```

```mermaid
flowchart LR
    E1[E1] --> O[旧 E2]
    O --> E3[E3]
    W[写入者] -->|1. 分配并初始化| N[新 E2']
    N -. next 已指向 .-> E3
    W -->|2. 单次原子 committing write| E1
    R1[较早的读取者] -. 仍可沿旧指针读取 .-> O
    R2[较晚的读取者] -. 沿新指针读取 .-> N
```

这个方案的关键不在于两个读取者一定看到相同版本，而在于每个读取者看到的都是完整版本。若读取发生在 committing write 之前，它可能取得旧 `E2`，而旧节点尚未被改变；若读取发生在 committing write 之后，它取得已经初始化完成的新 `E2'`。原子指针切换排除了“半个旧指针、半个新指针”这一状态，copy-before-publish 又排除了读取尚未初始化对象的状态。课程下一节会进一步说明，现代多核处理器和编译器可能重排普通内存操作，因此“源代码中先初始化、后发布”还需要正确的 Memory Barrier 才能成为硬件可观察到的顺序；本节的伪代码暂时把这一点抽象掉。

### 发布正确不等于可以立即回收旧版本

committing write 之后，新的读取者不会再从 `E1` 到达旧 `E2`，但在切换前已经读取 `E1.next` 的线程仍可能持有旧指针并继续访问旧节点。因此 writer 只能把旧对象标记为 retired，不能立即 `free(old_E2)`。从完整 RCU 生命周期看，一次更新由 copy、publish、等待 grace period 和 reclaim 四步组成；其中 **grace period** 是一段足以保证发布前已经存在的相关 read-side critical sections 全部结束的时间，只有它过去以后才能执行 deferred reclamation。

本节实际上只完成了 copy/publish，并通过保留旧 `E2` 暴露出延迟回收的必要性；它没有给出怎样识别读取者、如何判定 grace period 已结束或如何异步执行回收。这些问题属于后续小节的实现规则。因此，不能仅凭一次原子指针替换就释放旧节点，也不能把“旧节点已从新版本断开”误认为“系统里已不存在旧引用”。

| 路径 | 本节承担的工作 | 正确性条件 | 主要成本 |
| --- | --- | --- | --- |
| Reader | 读取入口指针并沿既有链接遍历 | 所见节点必须已经完整初始化，持有期间不能被回收 | 不获取共享锁，也不为引用计数写共享内存 |
| Writer | 用锁协调其他写入者，复制或构造变化部分，再原子发布 | 发布前初始化完成；发布点可由一次原子写表达 | 分配、复制、锁与后续回收管理均落在写路径 |
| Reclaimer | 在旧版本不再可达后推迟释放 | 必须等所有可能持有旧引用的既有读取者结束 | 需要 grace-period 检测，且旧对象会暂时占用内存 |

### 数据结构必须能找到单一提交点

RCU 的基本技巧要求更新能够归结为一次 committing write。单向链表的局部替换可以通过改写前驱的一个 `next` 指针发布；树也很适合这种思路，写入者可以创建包含修改路径的新分支，复用没有变化的子树，最后用一次根指针替换切换到新版本。这种做法更接近 path copying，而不必复制整棵树。

双向链表则揭示了基本模型的边界：删除一个节点通常需要同时修改前驱的 `next` 和后继的 `prev`，普通机器无法用一次单地址原子写同时提交两个指针。如果读取算法要求两个方向始终一致，它就可能观察到两次写之间的中间状态。实际 Linux 可以借助专门的 RCU list API、受限遍历方向和更细致的顺序规则处理某些链表操作，但这已经超出本节的单一提交点模型；不能从“树和单向链接易于发布”推导出任意数据结构都可直接套用 RCU。

### 本节结论

RCU 的第一层思想是把“修改共享对象”重写为“构造新版本，再以一次原子指针写发布”。这样，读取者即使不争用共享锁，也只会落在完整的旧版本或完整的新版本上；相应代价是写入路径更复杂，并且旧版本必须暂时保留。一次 committing write 解决的是可见版本的切换，Memory Barrier 解决的是初始化与发布的观察顺序，grace period 与 deferred reclamation 解决的是旧对象何时能够安全释放，三者缺一不可，而本节只建立了其中第一部分及其回收问题。

## 23.4 RCU 实现（2）——Memory Barrier

> 章节入口：[MIT 6.S081 中文翻译：23.4 RCU 实现（2）——Memory Barrier](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec23-rcu-robert/23.4-rcu-shi-xian-2-memory-barrier)。Lecture 23 的课前阅读是 McKenney、Boyd-Wickizer 与 Walpole 的论文 [RCU Usage In the Linux Kernel: One Decade Later](https://pdos.csail.mit.edu/6.828/2020/readings/rcu-decade-later.pdf)。本节继续使用 `E1 → E2 → E3` 的简化链表模型，讨论新节点已经在源代码中“先初始化、后发布”时，为什么仍需对编译器与 CPU 的内存重排施加约束；Linux 的实际实现可进一步对照内核文档中的 [`rcu_assign_pointer()` 与 `rcu_dereference()`](https://www.kernel.org/doc/html/latest/RCU/rcu_dereference.html)。

### 源代码顺序不自动等于跨 CPU 的观察顺序

上一节中，写入者先创建新节点 `E2'`，写入它的数据和 `next` 指针，最后才把 `E1.next` 从旧 `E2` 切换为 `E2'`。这个算法依赖一个发布不变量：任何能够从共享入口到达 `E2'` 的读取者，都必须看到已经初始化完成的 `E2'`。然而，普通 C 代码中的书写顺序本身不足以建立这个跨线程保证。编译器可能在不改变单线程可观察结果的前提下重排、合并或消除内存访问；弱内存序 CPU 也可能借助 store buffer、乱序执行和 cache coherence 协议，使其他 CPU 以不同于程序顺序的次序观察独立内存位置上的访问。

| 层次 | 可能出现的变化 | RCU 中的风险 | 所需约束 |
| --- | --- | --- | --- |
| Compiler | 调整普通 load/store 的生成顺序，或把访问保存在寄存器中 | 发布指针的 store 可能在生成的代码中越过节点初始化；读取操作也可能被提前 | 使用具有规定语义的 atomic/RCU primitive 或 compiler barrier |
| CPU microarchitecture | 指令可以乱序发射、store 先进入 buffer、不同 cache line 的可见时间不同 | 其他 CPU 可能先观察到 `E1.next = E2'`，随后却读到 `E2'` 的旧值或未初始化值 | 使用目标体系结构提供的 release/acquire 或相应 Memory Barrier |
| Cache coherence | 通常保证同一位置的写入具有一致次序，但不自动为不同地址建立完整先后关系 | `E1.next` 的一致性不能替代对 `E2'.data` 与 `E2'.next` 的发布顺序保证 | 需要跨地址的 memory-ordering 关系，而不是只依赖单地址原子性 |

因此，“指针写入是原子的”只说明读取者不会取得由新旧比特拼成的损坏指针，并不说明新指针指向的所有字段都已对该读取者可见。RCU 的 committing write 必须同时承担**发布（publication）**语义：初始化写不能跑到它之后，观察到它的读取者也不能把后续解引用跑到取得指针之前。

### 写入端在 committing write 之前建立发布边界

课程把写入端 Memory Barrier 放在 committing write 之前。它要求 barrier 之前对 `E2'` 的初始化写，在发布 `E1.next = E2'` 之前完成并按内存模型要求变得可观察。用现代术语表达，这通常对应一次 **release store**；它只需要阻止之前的访问越过发布点，并不一定要求像 full fence 那样禁止两侧所有方向的重排。

```c
// 语义示意，不是可直接替代 Linux RCU API 的完整代码
new->data = new_data;
new->next = old->next;
atomic_store_explicit(&E1->next, new, memory_order_release);
```

这里的线性化点仍是最后的指针替换，但 release 语义把它与更早的初始化绑定起来。写者可以继续使用锁串行化多个写入者；该锁解决 writer-writer race，发布操作则解决新版本怎样安全地交给无锁读取者，两者承担不同职责。Memory Barrier 也不会等待旧读取者结束，因此它不能替代 grace period，更不能让写者在发布后立即释放旧节点。

### 读取端先取得共享指针，再解引用对象

课程要求读取者先把 `E1.next` 加载到临时寄存器 `r1`，随后经过 Memory Barrier，最后读取 `r1` 指向的字段。其目的不是强迫读取者得到新指针，而是约束“取得版本”与“使用该版本”之间的顺序：读取者可以得到旧 `E2`，也可以得到新 `E2'`；如果它得到的是由写者发布的新 `E2'`，那么后续字段读取必须观察到发布前完成的初始化。

```c
// 语义示意：与上面的 release store 配对
node *p = atomic_load_explicit(&E1->next, memory_order_acquire);
consume(p->data);
node *next = p->next;
```

现代内存模型通常用 **acquire load** 表达这种读端约束。当 acquire load 读取了 release store 发布的值时，写入端 release 之前的初始化 **happens-before** 读取端 acquire 之后对新节点字段的访问。这个关系可以概括为：

```mermaid
flowchart LR
    W1[写者：初始化 E2'.data] --> W2[写者：设置 E2'.next]
    W2 -->|程序顺序受 release 约束| P[release publish<br/>E1.next = E2']
    P -->|读取到该发布值<br/>synchronizes-with| A[acquire load<br/>p = E1.next]
    A -->|程序顺序受 acquire 约束| R1[读者：读取 p.data]
    A --> R2[读者：读取 p.next]
```

这个保证是条件性的：只有读取端实际观察到这次发布时，release/acquire 才为新节点建立相应顺序；读取者若得到旧指针，就继续访问仍然有效的旧版本。Barrier 不负责让所有 CPU 立即看到最新值，也不是“刷新全部 cache”。RCU 允许新旧版本暂时并存，要求的是每个读取者所使用的版本在内容上完整，并在其访问期间不被回收。

### 课程的通用 barrier 是用于建立直觉的简化模型

页面把写入者和读取者两侧都描述为放置 Memory Barrier，并用“先完成 barrier 前的访问，再完成 barrier 后的访问”解释效果，这准确抓住了 publish/consume 的核心顺序，但不应据此推导所有平台都需要同一种 full memory barrier。不同 Instruction Set Architecture 的内存模型不同，编译器 atomic primitive 与 Linux Kernel Memory Model 也会把所需保证映射为不同指令；强内存序机器可能只需要 compiler 约束，弱内存序机器可能生成 acquire/release 指令或 fence。

Linux 中通常用 `rcu_assign_pointer()` 发布新指针，用 `rcu_dereference()` 读取受 RCU 保护的指针。前者为对象初始化与指针发布提供 release 类保证；后者保留必要的单次读取、compiler 约束及目标架构所需的依赖顺序。实际读路径可能利用 **address dependency**，而不总是生成通用 acquire fence，因此不要把上面的 C11 acquire/release 伪代码等同于 Linux RCU 的逐指令实现。相反，在普通用户态 ISO C/C++ 程序中，仅给非 atomic 共享指针前后插入一个泛化 barrier，也不自动消除 data race；应使用语言内存模型规定的 atomic 操作或经过验证的并发库。

页面末尾有学生追问：既然后续字段访问依赖寄存器 `r1` 中刚读出的地址，硬件怎样能把它提前？授课教师当场说明没有准备好一个确定实例，并以 cache 中的旧数据作推测。这里应保留这一不确定性，不能把该回答当作具体微架构事实。更稳妥的结论是，跨平台代码不能仅凭源代码依赖和直觉推断顺序；哪些 dependency 被体系结构承认、compiler 是否可能破坏 dependency、是否必须使用 read barrier，都应由目标平台的内存模型和 RCU primitive 决定。历史上某些极弱内存序架构对依赖读取需要额外处理，正是 Linux 把这些差异封装在 RCU API 中的原因之一。

### 本节结论

RCU 的第二个组成部分是安全发布：写入者必须保证新对象的所有初始化先于 committing write，读取者必须先取得被发布的指针，再访问它指向的内容。release/acquire 或等价的 RCU barrier 把这两端连接成 happens-before 关系，使读者看到新指针时也能看到完整的新节点；读到旧指针仍然合法，而旧节点何时可以释放仍由后续的 read-side 规则、grace period 与 deferred reclamation 决定。原子指针切换决定“看到哪个版本”，Memory Ordering 决定“该版本是否完整”，两者解决的是不同问题。

## 23.5 RCU 实现（3）——读写规则

> 章节入口：[MIT 6.S081 中文翻译：23.5 RCU 实现（3）——读写规则](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec23-rcu-robert/23.5-rcu-shi-xian-3-du-xie-xian-zhi)。Lecture 23 的课前阅读是 McKenney、Boyd-Wickizer 与 Walpole 的论文 [RCU Usage In the Linux Kernel: One Decade Later](https://pdos.csail.mit.edu/6.828/2020/readings/rcu-decade-later.pdf)。本节采用课程中的简化 RCU 模型，重点回答写入者在发布新版本之后必须等待多久，才能安全回收旧对象。

### 发布新版本后仍存在旧引用

假设写入者已经构造好新节点 `E2'`，并用一次原子的 committing write 把 `E1.next` 从旧 `E2` 切换到 `E2'`。这次发布只保证后来的读取者会沿新指针访问新节点，并不能让发布前已经取得旧指针的读取者立即消失；旧读取者可能仍在查看 `E2`，因此写入者若在指针切换后立刻执行 `free(E2)`，就会造成 use-after-free。RCU 在这里要解决的是对象生命周期问题：怎样确定所有可能持有旧引用的读取者都已经结束，从而安全地回收旧对象。

为每个对象设置 reference count 是一种直觉方案，但读取者每次进入和离开都要修改共享计数，大量 CPU 会争用同一 cache line，这与 RCU 尽量消除 read-side 共享写入的目标冲突。带 Garbage Collection 的语言也能在对象不再被引用时自动回收内存，但课程讨论的是以 C 编写的 Linux 内核，不能依赖通用 GC；论文也没有把 GC 的性能收益当作已成立的前提。因此，RCU 选择让读写双方遵守一组可由调度器观察的规则，以 grace period 代替逐对象引用跟踪。

### 读写双方必须遵守的规则

课程中的核心约束可以概括为下表。RCU 主要降低 reader-reader 和 reader-writer 之间的同步成本，并不自动处理 writer-writer race；多个写入者仍需通过 spinlock 等独立机制串行化更新。写入者还必须遵守上一节建立的 copy-before-publish 规则：不能原地修改读取者正在访问的对象，而应先完成新对象的初始化，再用单次原子写发布它。

| 参与者 | 必须遵守的规则 | 允许的并发 | 禁止或不保证的操作 |
| --- | --- | --- | --- |
| Reader | 只在 RCU read-side critical section 中持有受保护对象的指针，并在离开该区域前用完该指针 | 多个读取者可并发，且可与发布新版本的写入者并发 | 持有该指针时不得主动出让 CPU、阻塞或发生 context switch；因此不能拿着指针等待磁盘 I/O |
| Writer | 先构造完整新版本，再以原子 committing write 发布；写入者之间用额外的锁或其他机制串行化 | 发布时允许旧读取者继续使用旧版本，新读取者使用新版本 | 不得原地更新可被并发读取的对象，也不得在 grace period 结束前释放旧对象 |
| Reclaimer | 在发布后等待所有发布前已经存在的 read-side critical sections 结束 | grace period 期间新读取者仍可进入，它们只会取得新版本 | 不能把“旧对象已从数据结构断开”直接等同于“旧对象已无人引用” |

这里真正影响接口使用的限制是 reader 不得在临界区内阻塞或出让 CPU，而不只是临界区应当尽量短。RCU 区域通常由原本已经很短的 locking 区域改造而来，所以执行时间往往不长；但即使一段代码计算量不大，只要它会等待 I/O、睡眠或以其他方式触发调度，就不能跨越该等待继续持有受 RCU 保护的指针。

### Context switch 如何界定 grace period

在本节的非抢占式简化模型中，进入 RCU read-side critical section 会禁止线程被抢占，所以正在持有旧指针的读取者不可能在临界区中间发生 context switch。写入者完成 committing write 后，只需等待系统中的每个 CPU 至少经历一次 context switch：某个 CPU 一旦发生切换，发布时可能在该 CPU 上运行的旧读取者便必然已经离开临界区；当所有 CPU 都满足这一条件时，发布前可能持有旧指针的读取者就全部结束，这段等待就是 grace period。发布后新进入的读取者不需要被这次等待覆盖，因为它们从 `E1.next` 取得的是 `E2'`，不会重新获得已断开的旧 `E2`。

```mermaid
flowchart LR
    A[构造并初始化 E2'] --> B[原子发布：E1.next 指向 E2']
    B --> C[旧 E2 从共享结构中断开]
    C --> D[等待每个 CPU 至少经历一次 context switch]
    D --> E[发布前的 read-side critical sections 均已结束]
    E --> F[安全释放旧 E2]
```

论文用一个便于理解的实现说明这种判断：调用方可以设法在每个 CPU 上短暂运行一次，使每个 CPU 都完成一次 context switch；实际 Linux 实现会维护调度相关状态，等待所有 CPU 经过相应的 quiescent state，而不会简单地把同一个写入线程逐核运行。这个区分说明了本节的正确性依据，却不能据此把示意算法当成现代 Linux RCU 的完整实现；可抢占 RCU、不同 RCU flavor、离线 CPU 和中断上下文还需要更复杂的追踪规则。

### 同步等待与异步回收

同步接口 `synchronize_rcu()` 会一直等待本次 grace period 结束。写入路径的抽象顺序是“完成修改并发布新版本 → 调用 `synchronize_rcu()` → 释放旧对象”。课程指出这次等待可能接近毫秒量级，代价并不小；RCU 的适用前提之一正是读取远多于更新，因此系统愿意把较高成本集中到较少发生的写入路径上。`synchronize_rcu()` 只等待调用时已经存在的相关 read-side critical sections，并不阻止新的读取者开始，也不要求等待调用之后才进入的读取者结束。

若写入者不能阻塞等待，可以调用 `call_rcu(old, callback)`：系统记录待回收对象及回调后立即返回，在后台确认 grace period 结束，再执行回调释放对象。异步接口缩短了当前写入操作的等待时间，却没有消除回收成本；如果生产待回收对象的速度长期高于 grace period 完成和回调处理速度，callback 队列及尚未释放的对象会不断占用内存，极端情况下可能触发 OOM。因此 `call_rcu()` 是延迟等待的手段，而不是无限积压回收工作的许可。

| 接口 | 调用方是否等待 | 旧对象何时释放 | 主要代价与边界 |
| --- | --- | --- | --- |
| `synchronize_rcu()` | 是 | grace period 结束后由调用方释放 | 写入延迟较高，但回收节奏直接、待释放对象不易无限积压 |
| `call_rcu()` | 否，登记后立即返回 | grace period 结束后由后台执行 callback | 写入返回快，但需要保存对象和回调；积压过多会造成显著内存压力，甚至 OOM |

### 两类正确性问题必须分别解决

“读取者不会看到更新到一半的数据”和“旧对象不会在仍被读取时释放”是两项不同保证。前者由 copy-before-publish、Memory Barrier 和原子 committing write 提供：新对象先完整初始化，再一次性替换入口指针，因此读取者看到的是完整旧版本或完整新版本。后者由 read-side 不发生 context switch 的规则和 grace-period 等待提供：写入者先把旧对象从结构中断开，再等所有既有读取者离开，最后才回收旧对象。仅有原子指针替换不能证明旧对象已经无人引用，仅有 grace period 也不能修复原地更新产生的半成品状态。

本节建立的 RCU 回收不变量是：发布新版本之后，旧版本可以继续存活并供既有读取者完成访问；只有确认一个 grace period 已经过去，旧版本才可释放。代价分配也由此清晰起来——读取路径避免共享引用计数和全局锁，写入路径承担复制、writer serialization、grace-period 等待与 deferred reclamation，而具体 Linux 实现则在这一原则上用更复杂的调度状态追踪降低整体成本。

## 23.6 RCU 用例代码

> 章节入口：[MIT 6.S081 中文翻译：23.6 RCU 用例代码](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec23-rcu-robert/23.6-rcu-yong-li-dai-ma)。Lecture 23 的课前阅读是 McKenney、Boyd-Wickizer 与 Walpole 的论文 [RCU Usage In the Linux Kernel: One Decade Later](https://pdos.csail.mit.edu/6.828/2020/readings/rcu-decade-later.pdf)。本节代码是课程用于串联前述 RCU 原理的简化示例：读取者遍历受保护链表，写入者在普通锁保护下替换首节点，等待 grace period 后再释放旧节点；它用于说明调用顺序与对象生命周期，不是现代 Linux RCU 的完整实现。

### 示例把一次更新拆成发布与回收

页面中的上半段读取链表，下半段替换链表的第一个元素。为了清楚呈现讲解中的控制流，可把图片代码等价整理为以下伪代码；其中字段名和错误处理均从简，重点是 RCU 操作的相对顺序，而不是可直接编译的 Linux kernel code。

```c
/* Reader：只在 read-side critical section 内使用节点指针 */
rcu_read_lock();
for (e = rcu_dereference(head); e != NULL;
     e = rcu_dereference(e->next)) {
    use(e->x);
}
rcu_read_unlock();

/* Writer：用普通锁串行化写入者 */
spin_lock(&writer_lock);
old = head;
e = alloc_node();
e->x = new_value;
e->next = old->next;
rcu_assign_pointer(head, e);     /* publish 新节点 */
spin_unlock(&writer_lock);

synchronize_rcu();              /* 等待既有 reader 离开 */
free(old);                       /* grace period 后才能回收 */
```

这段更新在数据结构层面相当于“删除旧首节点并插入新首节点”，但页面没有定义通用的 `insert()` 或 `delete()` API。课程强调的是两个彼此独立的时刻：`rcu_assign_pointer()` 使新节点对后续读取者可见，这是 publish；旧节点虽然已经从链表断开，却仍可能被较早进入临界区的读取者持有，因此必须等 `synchronize_rcu()` 返回之后才能 `free(old)`，这是 reclamation。把两者混在一起并在发布后立即释放旧节点，会产生 use-after-free。

```mermaid
flowchart LR
    A[写入者持有 writer lock] --> B[保存 old = head]
    B --> C[分配并完整初始化新节点 e]
    C --> D[rcu_assign_pointer<br/>发布 head = e]
    D --> E[释放 writer lock]
    E --> F[synchronize_rcu<br/>等待 grace period]
    F --> G[free old]
```

### 读取路径避免共享 cache line 上的写竞争

`rcu_read_lock()` 与 `rcu_read_unlock()` 划定 read-side critical section。课程采用的简化模型中，`rcu_read_lock()` 设置每个 CPU 的状态，要求定时器中断即使发生也不要在临界区中触发 context switch，`rcu_read_unlock()` 则撤销该状态。这里仍有状态写入，但它是 per-CPU 状态，不像 read-write lock 的全局 reader counter 那样让所有 CPU 反复争用同一 cache line，因此读取者之间不会产生同等级别的 cache-coherence 流量。页面据此把这两个操作描述为几乎不做工作、速度极快；这是本课程简化模型下的性能解释，不应据此推断所有 RCU flavor 的实现细节完全相同。

遍历时通过 `rcu_dereference()` 取得 `head` 或 `next` 指针。按页面的讲法，该操作先读取共享指针并配合 memory barrier，再返回可安全解引用的指针，使读取者在看见已经发布的节点地址之后，也能看见写入者在 publish 之前完成的字段初始化。它并不会延长节点生命周期，所以返回的节点指针只能在 `rcu_read_lock()` 与 `rcu_read_unlock()` 之间使用；`rcu_dereference()` 解决的是“怎样正确观察已发布对象”，grace period 解决的才是“旧对象何时可以释放”。

### 写入者仍需锁，并且必须先初始化再发布

RCU 不负责串行化多个写入者，因此示例仍用普通 spinlock 保证一次只有一个 writer 修改链表。写入者先保存 `old = head`，因为稍后需要回收旧首节点；接着分配新节点，设置其数据，并令 `e->next` 指向旧首节点的后继。只有新节点已经完整初始化后，才调用 `rcu_assign_pointer(head, e)` 完成 committing write。按课程说明，`rcu_assign_pointer()` 在更新共享指针前提供所需的 memory-ordering 保证，使 publish 之前的字段写入不会被重排到 publish 之后；因此并发读取者要么继续使用完整的旧节点，要么沿新 `head` 看到完整的新节点，而不应观察到尚未初始化完的对象。

写锁在 publish 之后即可释放，因为 writer-writer serialization 已经完成，但这不表示旧节点已无人使用。`synchronize_rcu()` 等待 publish 时可能已经持有旧节点指针的读取者全部经过 quiescent state；在课程的非抢占式简化模型中，这通过等待相关 CPU 发生一次 context switch 来论证。函数等待期间会出让 CPU，而不是一直忙等，但 wall-clock latency 仍可能很长。只有它返回以后，`free(old)` 才满足本例的生命周期不变量。

| 阶段 | 示例操作 | 提供的保证 | 尚未提供的保证 |
| --- | --- | --- | --- |
| Reader 进入 | `rcu_read_lock()` | 受保护指针使用期间不会因课程模型中的定时器抢占而跨越 context switch | 不会阻止 writer 发布新版本 |
| 取得指针 | `rcu_dereference()` | 以正确的内存顺序观察已发布对象 | 不会让指针在临界区之外继续有效 |
| Writer 串行化 | `spin_lock()` / `spin_unlock()` | 多个 writer 不会同时破坏链表 | 不会等待旧 reader 结束 |
| 发布 | `rcu_assign_pointer()` | 新节点先初始化、后对 reader 可见 | 旧节点仍可能被已有 reader 持有 |
| Grace period | `synchronize_rcu()` | 调用前可能持有旧引用的 reader 已离开临界区 | 本身不执行 `free(old)` |
| 回收 | `free(old)` | 在 grace period 之后释放旧对象 | 若提前执行则会破坏 RCU 正确性 |

### 受保护指针不能逃逸出临界区

页面特别指出，不能编写一个在内部完成 `rcu_read_unlock()` 后仍把链表节点返回给调用者的 `list_lookup()`，也不能返回指向节点内部字符串的指针。函数一旦退出 read-side critical section，调用者就可能被调度出去，与此同时 writer 可以完成 grace period 并释放该节点；调用者恢复执行后再解引用返回值，就会访问已经释放的内存。正确做法是在临界区中直接使用数据，或者在退出前把所需内容复制到生命周期独立的存储中再返回。若 `e->x` 是字符串，可以返回字符串副本；直接返回 `&e->x` 或节点内的其他指针仍然错误。

这个限制给出了本例最重要的读取侧不变量：从 RCU 保护的指针出发得到的节点指针及其内部指针，只能在相应 read-side critical section 内解引用。RCU 提高读取性能的代价之一，就是调用边界与对象所有权必须围绕这条规则设计，不能把原先返回裸指针的查找接口原样套入 RCU。

### 性能收益取决于读写比例和临界区长度

课程将读取成本概括为接近数据访问本身的成本，额外工作主要是 `rcu_read_lock()`、`rcu_read_unlock()` 的 per-CPU 状态维护，以及 `rcu_dereference()` 所需的 memory-ordering 操作；与争用共享锁相比，这些开销通常很小。不过，如果链表本身很长，遍历成本仍然会随数据量增长，RCU 只减少同步开销，并不会改善数据结构的算法复杂度。

写入路径则保留了原来的加锁成本，还增加了分配新节点和等待 `synchronize_rcu()` 的代价。grace period 可能需要等待所有相关 CPU 到达 quiescent state，所以 writer 的完成时间可能明显增加。因而 RCU 更适合读取频繁、更新较少、read-side critical section 较短的工作负载；页面最后强调，是否采用 RCU 必须结合实际 workload 做性能测试，不能仅凭“读取无锁”就假定整体性能一定提高。

本节代码最终串起了 RCU 的完整正确性链条：reader 在明确的临界区内取得并使用指针；writer 用锁处理 writer-writer race，先构造完整新版本，再以 `rcu_assign_pointer()` 发布；旧版本从共享结构断开后仍保留到 grace period 结束，最后才释放。publish 保证新对象可被正确观察，grace period 保证旧对象可以安全回收，两项保证缺一不可。

## 23.7 RCU 总结

> 章节入口：[MIT 6.S081 中文翻译：23.7 RCU 总结](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec23-rcu-robert/23.7-rcu-zong-jie)。Lecture 23 的课前阅读是 McKenney、Boyd-Wickizer 与 Walpole 的论文 [RCU Usage In the Linux Kernel: One Decade Later](https://pdos.csail.mit.edu/6.828/2020/readings/rcu-decade-later.pdf)。本节回到工程选择层面，概括 Read-Copy-Update（RCU）为何能显著降低读路径成本、它把哪些复杂性转移给了写入与回收路径，以及哪些一致性语义和数据结构限制决定了它不能成为通用的锁替代品。

### RCU 优化的对象是高度偏斜的读写比例

RCU 的核心价值是让读取者在访问共享数据时不争用同一个锁或全局引用计数。传统 spinlock 会串行化所有参与者，Read-Write Lock 虽然允许读取并行，却仍要求每个读取者原子地修改共享状态，CPU 数量增加后，这类共享 cache line 的所有权迁移和失败重试会显著放大成本。课程采用的简化 RCU 中，读取者进入和离开 read-side critical section 时只操作 CPU-local 的抢占状态，取得受保护指针后直接读取；读取者之间没有共享写入，读取者也能与发布新版本的写入者并发。

“无锁读取”不等于读取路径完全没有成本。读取者仍需遵守 `rcu_read_lock()` / `rcu_read_unlock()` 的临界区规则，使用具有正确 Memory Ordering 语义的 `rcu_dereference()` 一类接口，并确保持有受保护指针期间不阻塞、不睡眠，也不把该指针带过 context switch。课程还提醒，读侧可能会写入关闭抢占的 CPU-local 标志；它避免的是会在 CPU 间争用的共享写入，而不是消灭所有指令和所有 store。因此，RCU 的优势来自读侧成本低、可预测且随并发读取者数量扩展得较好，而不是来自“读取成本为零”。

与之对应，写入者需要承担更复杂的工作：先复制或构造一个完整的新版本，串行化并发写入者，以一次原子的 committing write 发布新入口，然后等待 grace period，最后才能回收旧对象。RCU 不会自动解决 writer-writer race，Linux 中的写入者通常仍使用锁；`synchronize_rcu()` 还可能带来较长等待，而 `call_rcu()` 虽可异步返回，却会积压 callback 和待释放对象，生产速度长期超过回收速度时会形成显著内存压力。RCU 因而适用于读取远多于更新、并且系统愿意把成本集中到少数写入操作上的数据，而不适合写入频繁或要求更新立即完成的通用场景。

| 路径 | RCU 提供的机制 | 获得的收益 | 需要承担的限制或成本 |
| --- | --- | --- | --- |
| Reader | 在 read-side critical section 中取得并解引用已发布指针 | 不争用共享锁或全局读计数，可与其他读取者及写入者并发 | 不能持有指针睡眠或跨越 context switch；必须通过 RCU pointer primitive 保持正确顺序 |
| Updater | 构造副本后，以单次 committing write 替换共享入口 | 读取者只会取得完整旧版本或完整新版本 | 复制对象、处理 writer-writer synchronization，并承担更复杂的更新代码 |
| Reclaimer | 发布后等待一个 grace period，再释放旧版本 | 不需给每个对象增加共享 reference count | 同步等待会增加写延迟；异步 callback 积压会占用内存 |

### 发布、顺序与回收是三项不同的保证

RCU 的完整正确性不能只靠一次原子指针替换。第一步是 **copy-before-publish**：写入者不能原地修改仍可被读取的对象，而应先完成新对象的构造，再通过一个原子入口变更提交新版本。第二步是 **safe publication**：发布端的 release 类约束和读取端的 acquire 或 dependency ordering 必须保证，读取者一旦取得新指针，就能看到新对象已经初始化完成的字段。第三步是 **deferred reclamation**：即使旧对象已经从共享结构中断开，发布前取得旧指针的读取者仍可能使用它，写入者必须等这些既有 read-side critical sections 全部结束，也就是经过一个 grace period，才能释放旧对象。

```mermaid
flowchart LR
    A[复制并完整初始化新版本] --> B[按发布顺序原子替换入口]
    B --> C[新读取者可取得新版本]
    B --> D[既有读取者可继续使用旧版本]
    D --> E[等待 grace period]
    E --> F[安全回收旧版本]
```

Memory Barrier 解决的是“看到新入口的读取者是否也看到新对象的完整初始化”，grace period 解决的是“旧对象是否仍可能被既有读取者引用”，两者都不保证每个读取者立即得到最新版本。本节特别指出，一个读取者可能在写入者替换入口之前取得旧指针，随后在写入完成甚至输出完成提示之后才真正读取旧对象内容；再强的发布 barrier 也不会把已经取得的旧指针自动改成新指针。RCU 允许这种版本陈旧性，因为并发读写本来就没有天然的全局先后顺序；如果业务语义要求“更新完成后开始的观察必须看到新值”，调用方需要额外的同步或重新查找机制，不能仅依赖 RCU。

### Grace period 以生命周期安全换取写路径延迟

课程中的简化非抢占模型规定，读取者持有受保护指针时不能发生 context switch；因此写入者发布新版本后，只要确认每个 CPU 都经过一次 quiescent state，就能推断发布前可能存在的读取者已经离开临界区。这段等待就是 grace period。`synchronize_rcu()` 让写入者同步等待，`call_rcu()` 则登记回调并把回收延后到后台，但二者的安全依据相同：从数据结构中删除对象只会阻止未来读取者获得它，经过 grace period 才能证明过去的读取者不再持有它。

这个模型解释了 RCU 也可以被视为一种专门的 Garbage Collection 技术：它不跟踪每个对象的精确引用数，而是利用 read-side 规则和系统级 quiescent state 批量判定一组旧对象何时可回收。代价是回收粒度较粗，写入者等待时间可能明显长于某个具体读取者真正结束的时间，而且临界区不能跨越磁盘 I/O 等睡眠操作。实际 Linux 还包含可抢占 RCU、不同 RCU flavor、CPU hotplug 和中断上下文等更复杂机制，本课的 context-switch 模型用于解释核心不变量，不能当作现代 Linux RCU 的完整逐行实现。

### 数据结构必须具有可原子提交的更新边界

RCU 容易应用于可以先离线构造新节点、再用一次指针替换发布变化的数据结构，例如单链表和许多树结构。它不适合直接套用到必须原地修改多个相互关联字段、且无法把更新压缩为单一 committing write 的复杂结构；此时读取者可能观察到跨字段的不一致状态。某些问题可以通过更复杂的 RCU 更新协议解决，课程也提到 sequence lock 能允许原地更新并让读取者检测变化，但这些方法具有不同的重试、一致性和性能代价，不能据此把任意复杂结构都视为天然适合 RCU。

RCU 的读侧限制同样会塑造程序结构。如果代码必须在拿到对象后睡眠，它需要在睡眠前结束 RCU critical section，醒来后重新进入并再次查找，因为原对象在这段时间内可能已经被删除和回收。这样的重新验证会让代码变得不直观，也说明选择同步机制时应同时考虑控制流和对象生命周期，而不能只比较无竞争状态下的指令条数。

| 条件 | 适合 RCU | 不适合直接使用 RCU |
| --- | --- | --- |
| 读写比例 | 读取远多于写入，热点主要在读侧 | 更新频繁，写路径延迟或复制成本主导 |
| 更新形式 | 可先构造新版本，再原子替换入口 | 必须原地修改多个字段，无法给出清晰提交点 |
| 读取控制流 | 临界区短，不阻塞，不跨 context switch 持有指针 | 读取过程需要等待 I/O、睡眠或长期保存裸指针 |
| 一致性需求 | 允许并发读取者暂时看到完整旧版本 | 更新完成后所有观察者必须立即看到最新版本 |
| 生命周期管理 | 可以延迟释放旧对象 | 内存紧张且无法容忍 deferred reclamation 的积压 |

### 写密集数据优先减少共享

RCU 没有给写密集型共享数据提供同样通用的加速方法。本节给出的首要思路是重新设计数据布局，消除不必要的共享；如果数据必须存在，也可以把它切分为 per-CPU 或近似私有的分片，让每个 CPU 大多数时候只修改自己的 cache line。课程用 locking lab 中的 per-CPU free list 说明这种方法：CPU 通常从自己的链表分配和释放，只有本地资源耗尽时才查看其他 CPU 的链表；Linux 的内存分配、调度队列也采用类似局部化思想。

频繁更新而很少读取的计数器也可按 CPU 分片。写入时只更新本地计数器，读取总值时再加锁汇总所有 CPU 的局部值。这个设计把工作从高频写路径转移到低频读路径，与 RCU 把工作从高频读路径转移到低频写路径遵循相同原则：先识别操作频率的不对称，再让最常见路径尽量避免共享 cache line、全局锁和跨 CPU 协调。代价同样明确，汇总读取更慢，并且若需要实时精确总值，还要定义额外的一致性语义。

### 性能结论与证据边界

课程把 RCU 称为 Linux 中非常成功的同步技术，并指出 block cache 等大量内核数据确实具有读多写少的特征；论文也报告 RCU API 的使用从 2002 年的零增长到 2013 年的 6500 多处，并说明多数主要 Linux 子系统都已采用 RCU。这些材料能够支持“RCU 在 Linux 中应用广泛、适合消除特定读侧瓶颈”的结论，却不能证明它对所有数据结构、处理器数量和工作负载都优于锁。本节没有给出新的受控 benchmark，也没有给出可跨机器套用的加速倍数；实际收益仍取决于读写比例、竞争强度、cache topology、grace-period 实现、旧对象积压和具体 RCU flavor。

因此，RCU 的最终工程判断不是简单的“lock-free 比 locking 更快”，而是是否存在一个足够频繁、足够短且不阻塞的读取路径，能从消除共享锁和共享读计数中获得超过写入复制、Memory Ordering、grace-period 等待与维护复杂度的收益。它的突破在于以版本并存和延迟回收换取高度可扩展的读取，而它的边界也来自同一个选择：写入更昂贵、读者可能看到旧版本、对象不能立即释放，程序员必须明确维护发布、访问与回收三阶段的不变量。
