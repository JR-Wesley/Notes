# 第 13 讲 · Sleep/Wakeup 与进程退出

[[MIT6.S081|返回课程目录]]

- [[#13.1 线程切换过程中锁的限制|13.1 线程切换过程中锁的限制]]
- [[#13.2 Sleep & Wakeup 接口|13.2 Sleep/Wakeup 接口]]
- [[#13.3 Lost wakeup|13.3 Lost wakeup]]
- [[#13.4 如何避免 Lost wakeup|13.4 如何避免 Lost wakeup]]
- [[#13.5 Pipe 中的 sleep 和 wakeup|13.5 Pipe 中的 sleep 与 wakeup]]
- [[#13.6 exit 系统调用|13.6 exit 系统调用]]
- [[#13.7 wait 系统调用|13.7 wait 系统调用]]
- [[#13.8 kill 系统调用|13.8 kill 系统调用]]

## 13.1 线程切换过程中锁的限制

> 章节入口：[MIT 6.S081 中文翻译：13.1 线程切换过程中锁的限制](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec13-sleep-and-wakeup-robert/13.1-lock-limitation-during-thread-switching)。实现依据可对照 [2020 版 xv6 book，第 6.7、7.3 节](https://pdos.csail.mit.edu/6.828/2020/xv6/book-riscv-rev1.pdf)。

### 本节知识点

第 13 讲将从线程切换进入进程间的**协调（coordination）**：进程等待某个事件时睡眠，事件发生后被唤醒。讨论 `sleep` 与 `wakeup` 前，需要先记住 xv6 在调用 `sched`、通过 `swtch` 切回调度器时的两条锁约束。

| 切换时的约束 | 原因 | 违反后可能发生什么 |
| --- | --- | --- |
| 必须持有当前进程的 `p->lock`，直到离开它的内核栈 | 在状态改变与现场保存之间，进程虽然可能已标为可运行，仍占用当前 CPU 和自己的内核栈 | 另一颗 CPU 过早选中同一进程，两颗 CPU 同时使用同一内核栈 |
| 除 `p->lock` 外，不得带着其他自旋锁进入 `sched` | 持有自旋锁的进程需要继续运行才能释放锁；其他进程对该锁的 `acquire` 会自旋且关闭本 CPU 中断 | 当前 CPU 可能一直自旋，无法靠定时器切回锁的持有者，形成死锁 |

第一条约束使锁的**获取者和释放者跨执行流交接**：进程先获取 `p->lock`、更新状态，再通过 `sched` 切到本 CPU 的调度器线程；调度器在自己的栈上恢复执行，清除 CPU 对旧进程的引用后才释放该锁。此时另一颗 CPU 才能安全地把该进程当作可运行对象。多核共享同一物理内存中的进程表与锁，因此这并非只在单核上才要考虑的问题。

### 关键解读

第二条约束可用单核死锁说明：P1 持有自旋锁 L 后让出 CPU；调度器运行 P2；P2 想取得 L，只能在 `acquire(L)` 中等待 P1 释放；但 P1 已暂停，P2 的自旋又使 CPU 无法继续运行 P1。xv6 获取自旋锁时会关闭本 CPU 的中断，因此**定时器中断也不能在这段自旋中抢占 P2**。这解释了为什么 `sched` 检查调用者只持有 `p->lock`，以及为什么不能把“持锁等待”直接写成“持锁睡眠”。

这里的限制针对 xv6 的**自旋锁和 `sched` 切换路径**，不应扩展成“任何种类的锁都不能跨睡眠”。xv6 另有 sleep lock，设计上允许持有者在等待较慢的操作时让出 CPU。页面回顾中把 `RUNNING → RUNNABLE` 用作示意，准确说那是 `yield` 的状态变化；真正等待事件的 `sleep` 会将进程标为 `SLEEPING`，再进入同一调度机制。后续小节将讨论怎样在遵守这两条约束的同时避免丢失唤醒。

## 13.2 Sleep & Wakeup 接口

> 章节入口：[MIT 6.S081 中文翻译：13.2 Sleep & Wakeup 接口](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec13-sleep-and-wakeup-robert/13.2-sleep-wakeup)（[翻译仓库原文](https://github.com/huihongxiao/MIT6.S081/blob/master/lec13-sleep-and-wakeup-robert/13.2-sleep-wakeup.md)）。接口语义可对照 [2020 版 xv6 book，第 7.5～7.6 节](https://pdos.csail.mit.edu/6.828/2020/xv6/book-riscv-rev1.pdf)。

### 本节知识点

锁解决共享数据的互斥访问；**协调（coordination）**解决进程需要等待某个事件的问题。例如，读者等待空管道出现数据，进程等待磁盘完成 I/O，父进程在 `wait` 中等待子进程退出。等待者可以反复检查条件（busy-wait），但若事件可能经过毫秒甚至更久才发生，持续占用 CPU 就会浪费本可用于其他工作的时间。对极短且可预期的硬件等待，忙等仍可能合适；等待较慢事件时，xv6 使用 `sleep` 让出 CPU，并由事件发生处调用 `wakeup`。

本节用**课堂上改写的 UART 驱动**说明这一接口，并非声称所有版本的 xv6 都按每个字符睡眠一次：Shell 的 `write` 最终进入 `uartwrite`；驱动写入一个字符后，需要等 UART 可以接收下一个字符。示例让写入者在条件未满足时睡眠；UART 传输完成后触发中断，`uartintr` 检查状态寄存器中的 `LSR_TX_IDLE`，设置表示完成的 `tx_done`，再调用 `wakeup`。被唤醒的写入者重新检查条件，继续发送。示例逐字符等待便于讲解，真实驱动可批量传输并减少中断次数。

### 关键解读

`sleep(chan, lock)` 与 `wakeup(chan)` 通过相同的 **sleep channel（等待通道）**配对。通道是调用双方约定的标识，常取与等待条件有关的内核对象地址；内核无需知道它代表“UART 空闲”还是“管道有数据”。`sleep` 将当前进程设为 `SLEEPING` 并让出 CPU；`wakeup` 查找在同一通道睡眠的进程，将其设为 `RUNNABLE`，随后由调度器决定何时运行。若当时无人等待，`wakeup` 不会为未来的 `sleep` 保存一次通知；因此通道本身也不是事件状态，真正的条件仍需由共享数据记录。

`sleep` 的第二个参数是保护等待条件的锁。调用者检查条件时持有该锁，并将它传给 `sleep`；`sleep` 负责在进入睡眠时释放锁，醒来返回前重新取得锁。这个接口为避免 **lost wakeup（丢失唤醒）**所必需：如果在检查条件与真正睡眠之间，事件已经发生且 `wakeup` 已运行，随后才睡眠的进程可能再也等不到通知。具体的锁交接与并发时序是下一节的重点。理解本节时要记住：**等待的是条件，通道只负责匹配唤醒对象；醒来后仍应在循环中重查条件。**

## 13.3 Lost wakeup

> 章节入口：[MIT 6.S081 中文翻译：13.3 Lost wakeup](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec13-sleep-and-wakeup-robert/13.3-lost-wakeup)（[翻译仓库原文](https://github.com/huihongxiao/MIT6.S081/blob/master/lec13-sleep-and-wakeup-robert/13.3-lost-wakeup.md)）。原理可对照 [2020 版 xv6 book，第 7.5 节](https://pdos.csail.mit.edu/6.828/2020/xv6/book-riscv-rev1.pdf)。

### 本节知识点

**Lost wakeup（丢失唤醒）**指等待条件已经变为真，唤醒操作也已经执行，但等待者随后才进入睡眠，因而错过了这次唤醒。`wakeup(chan)` 只查找*当时*在 `chan` 上睡眠的进程；它不保存通知供未来的 `sleep` 消费。本节故意构造只接收通道、不接收锁的 `broken_sleep(chan)`，用上一节课堂改写的 UART 驱动展示这个竞态，并非描述 xv6 正式 `sleep` 的实现。

UART 示例用共享变量 `tx_done` 表示前一个字符是否已传输完成。`uartwrite` 在 `tx_done == 0` 时等待；`uartintr` 检查设备状态、设置 `tx_done = 1` 并调用 `wakeup(tx_chan)`。两处都会访问共享状态和设备寄存器，所以需要同一把条件锁。若写入者**持锁睡眠**，中断处理程序无法取得锁来改变条件和唤醒它，会造成死锁；但若写入者在调用 `broken_sleep` **之前释放锁**，又出现下面的窗口。

| 时序 | `uartwrite`（等待者） | `uartintr`（唤醒者） |
| --- | --- | --- |
| 1 | 持锁发现 `tx_done == 0`，准备睡眠 | — |
| 2 | 释放条件锁，尚未将自己标为 `SLEEPING` | — |
| 3 | — | 获得锁，设置 `tx_done = 1`，调用 `wakeup(tx_chan)`；因为没有睡眠者，唤醒无效 |
| 4 | 调用 `broken_sleep(tx_chan)`，进入 `SLEEPING` | 已完成本次唤醒 |

结果是条件已经满足，写入者却可能一直睡着。课堂演示中，启动输出偶尔停住、输入一个字符后又继续，是因为输入中断也会经过同一个 UART 中断处理程序，碰巧再次检查发送状态并调用 `wakeup`；这只是示例驱动的偶然恢复，不能视作正确机制。竞态是否出现取决于调度和中断时序，因此程序有时正常运行也不能证明它没有丢失唤醒。

### 关键解读

`tx_done` 是**条件状态**，`wakeup` 是让等待者重新运行的**通知**，两者不能互相替代。即使没有丢失唤醒，同一通道上的多个写入者也可能同时被唤醒，而只有一个能先取得锁并使用 UART；其他写入者醒来后仍可能发现 `tx_done == 0`。因此，等待代码要在循环中重新检查条件。循环能处理这种竞争，却不能修复“条件检查之后、真正睡眠之前”发生的丢失唤醒；要关闭该窗口，`sleep` 必须与条件锁协作，具体交接留到 13.4。

## 13.4 如何避免 Lost wakeup

> 章节入口：[MIT 6.S081 中文翻译：13.4 如何避免 Lost wakeup](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec13-sleep-and-wakeup-robert/13.4-avoid-lock-wakeup)（[翻译仓库原文](https://github.com/huihongxiao/MIT6.S081/blob/master/lec13-sleep-and-wakeup-robert/13.4-avoid-lock-wakeup.md)）。实现机制可对照 [2020 版 xv6 book，第 7.5～7.6 节](https://pdos.csail.mit.edu/6.828/2020/xv6/book-riscv-rev1.pdf)。

### 本节知识点

[[#13.3 Lost wakeup|上一节]]的竞态来自条件锁释放后、等待者真正进入 `SLEEPING` 前的空窗。解决它需要让**检查等待条件**与**登记自己正在睡眠**之间始终有锁保护。xv6 的接口是 `sleep(chan, lk)`：调用者先持有保护条件的锁 `lk`，在条件仍不满足时把锁交给 `sleep`；唤醒者在修改同一条件并调用 `wakeup(chan)` 时，也遵守这把条件锁的约定。

以课堂改写的 UART 驱动为例，`uartwrite` 持有 `uart_tx_lock` 检查 `tx_done`，在 `tx_done == 0` 时调用 `sleep(tx_chan, &uart_tx_lock)`；`uartintr` 取得同一锁后设置 `tx_done = 1`，再调用 `wakeup(tx_chan)`。`sleep` 并不知道 `tx_done` 的含义，它需要的是保护这个条件的锁，以便安全地完成锁交接。进程醒来后，`sleep` 会重新取得传入的条件锁才返回，调用者便可在锁保护下重查条件。

### 锁交接如何关闭空窗

| 顺序 | 等待者持有的锁与动作 | 唤醒者受到的约束 |
| --- | --- | --- |
| 1 | 持有条件锁，检查条件并进入 `sleep` | 无法在检查之后、调用 `sleep` 之前改变受保护的条件 |
| 2 | `sleep` 先取得当前进程的 `p->lock`，再释放条件锁 | 此时虽可改变条件并调用 `wakeup`，但检查该进程前必须等待 `p->lock` |
| 3 | 在 `p->lock` 保护下记录 `chan`，设为 `SLEEPING`，调用 `sched` | 仍不能越过 `p->lock` 把进程漏看成未睡眠 |
| 4 | 调度器切离该进程后释放 `p->lock` | `wakeup` 取得 `p->lock`，看到匹配的 `SLEEPING` 进程并设为 `RUNNABLE` |

这里的“原子地释放锁并睡眠”是**对并发唤醒者可观察到的效果**，由条件锁与 `p->lock` 的重叠持有实现，并非单条硬件原子指令。`wakeup` 自身遍历进程表，逐个取得进程锁后检查其状态和通道；“唤醒者同时受两把锁约束”指调用方持有条件锁，而 `wakeup` 在检查目标进程时持有其 `p->lock`。若事件先于等待者检查条件发生，等待者会看到条件已满足而不睡眠；若事件在检查之后发生，唤醒者必须等到等待者已登记睡眠才能检查它。这两个时序都不会丢失唤醒。

`wakeup` 仅将进程变为 `RUNNABLE`，并不保证它恢复运行时条件仍成立。多个进程可等待同一通道，因此调用者仍要在循环中检查条件；锁交接解决的是**漏掉一次唤醒**，循环解决的是**醒来后条件可能又不满足**。

## 13.5 Pipe 中的 sleep 和 wakeup

> 章节入口：[MIT 6.S081 中文翻译：13.5 Pipe 中的 sleep 和 wakeup](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec13-sleep-and-wakeup-robert/13.5-sleep-and-wakeup-in-pipe)（[翻译仓库原文](https://github.com/huihongxiao/MIT6.S081/blob/master/lec13-sleep-and-wakeup-robert/13.5-sleep-and-wakeup-in-pipe.md)）。代码语义可对照 [2020 版 xv6 book，第 7.7 节](https://pdos.csail.mit.edu/6.828/2020/xv6/book-riscv-rev1.pdf)。

### 本节知识点

上一节的 UART 示例由**设备中断**改变等待条件；Pipe 则由**另一个进程**读写缓冲区来改变条件。xv6 的 `struct pipe` 用 `nread`、`nwrite` 记录累计读写字节数，`pi->lock` 保护这些计数与缓冲区。`nwrite == nread` 表示空，`nwrite == nread + PIPESIZE` 表示满；实际访问环形缓冲区时再用计数对 `PIPESIZE` 取模。读者和写者都在持有 `pi->lock` 时检查条件，并把这把锁传给 `sleep`，从而沿用 [[#13.4 如何避免 Lost wakeup|13.4 的锁交接]]，防止检查条件与真正睡眠之间丢失唤醒。

| 操作 | 需要等待的情况 | 睡眠通道 | 谁使条件可能变为真并唤醒它 |
| --- | --- | --- | --- |
| `piperead` | 缓冲区空：`nread == nwrite` | `&pi->nread` | `pipewrite` 写入数据后调用 `wakeup(&pi->nread)` |
| `pipewrite` | 缓冲区满：`nwrite == nread + PIPESIZE` | `&pi->nwrite` | `piperead` 读走数据后调用 `wakeup(&pi->nwrite)` |

通道只是读写双方约定的标识，`nread` 与 `nwrite` 的地址在这里不负责储存唤醒通知。分别使用两个地址可避免只需唤醒读者时也唤醒写者，反之亦然。`pipewrite` 在缓冲区满时可先唤醒可能等待数据的读者，再调用 `sleep(&pi->nwrite, &pi->lock)`；`sleep` 释放 `pi->lock`，读者才能进入临界区取走数据，并唤醒等待空间的写者。`piperead` 等待数据的流程与之对称。

### 关键解读

`sleep` 返回前会重新取得 `pi->lock`，但**醒来不等于条件仍满足**。例如多个读者都因写入一个字节被唤醒，只有先取得锁的读者能读到这个字节；后续读者获得锁时，管道可能已经再次为空。因此 `piperead` 和 `pipewrite` 都把 `sleep` 放在检查条件的循环里。锁保证检查和修改缓冲区时的一致性，`sleep` 的锁交接防止 lost wakeup，循环则处理多个等待者竞争同一份数据。

课堂最后将此机制与 semaphore 比较：semaphore 把计数和同步规则封装在内部，适合等待可计数的资源；`sleep`/`wakeup` 可以围绕管道是否空、设备是否就绪等不同条件工作，但调用者必须明确条件、锁和重复检查的规则。

## 13.6 exit 系统调用

> 章节入口：[MIT 6.S081 中文翻译：13.6 exit 系统调用](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec13-sleep-and-wakeup-robert/13.6-exit-systemcall)。资源回收边界可对照 [2020 版 xv6 book，第 7.8 节](https://pdos.csail.mit.edu/6.828/2020/xv6/book-riscv-rev1.pdf)；内核栈分配方式见 [2020 年页表实验说明](https://pdos.csail.mit.edu/6.828/2020/labs/pgtbl.html)。

### 本节知识点

进程退出不只是改变一个状态：它可能还在使用自己的内核栈和进程表项，也可能有打开的文件及尚未退出的子进程。因此，xv6 把退出与最终回收分成两个阶段。`exit` 由当前进程执行，先处理自己已不再需要的资源和亲子关系，再进入 `ZOMBIE` 并永久让出 CPU；父进程之后通过 `wait` 回收剩余资源。直接在另一个 CPU 上强制销毁一个正在运行、持锁或更新内核数据的进程同样不安全，这也是本讲稍后讨论 `kill` 时要面对的问题。

| `exit` 中的步骤 | 作用 |
| --- | --- |
| 关闭该进程打开的文件描述符，释放当前工作目录的引用 | 结束退出进程对文件和目录的持有；底层对象是否立即释放仍取决于引用计数 |
| 将自己的子进程交给 `init`（reparent） | 原父进程退出后，子进程仍有进程可执行 `wait`，避免无人回收 |
| 唤醒可能正在 `wait` 的父进程 | 通知父进程重新检查子进程的退出状态 |
| 保存退出状态、将自身标为 `ZOMBIE`，调用 `sched` | 停止运行，同时保留父进程稍后需要读取和回收的进程信息 |

`ZOMBIE` 不是可再次分配的空闲表项：调度器只会选取 `RUNNABLE` 进程，因此它不会再执行，但其进程结构和部分资源仍保留。父进程的 `wait` 看到 `ZOMBIE` 后，才取得退出状态、释放尚存的用户内存、页表、trapframe 等资源，并将表项恢复为可复用状态。课堂把释放栈也列为进程退出的清理目标；就 **2020 版未修改的 xv6** 而言，内核栈在 `procinit` 中为进程槽预先分配，随槽位复用，并非每次 `exit` 或 `wait` 都释放。无论具体分配策略如何，`exit` 都不能在仍使用自己的内核栈时将它回收。

### 关键解读

父进程可能正睡在 `wait`，所以 `exit` 的唤醒与 `ZOMBIE` 状态变更必须遵守锁的顺序，以免出现 lost wakeup 或让父进程过早回收仍在运行的子进程。2020 版 xv6 在唤醒父进程和切换前使用进程锁保护这段交接；即使唤醒调用出现在设置 `ZOMBIE` 之前，父进程也不能在子进程完成状态更新与调度切换前安全地回收它。具体的 `wait` 循环及锁顺序留待 13.7 展开。

## 13.7 wait 系统调用

> 章节入口：[MIT 6.S081 中文翻译：13.7 wait 系统调用](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec13-sleep-and-wakeup-robert/13.7-wait-systemcall)。实现与并发约束可对照 [2020 版 xv6 book，第 7.8 节](https://pdos.csail.mit.edu/6.828/2020/xv6/book-riscv-rev1.pdf)。

### 本节知识点

[[#13.6 exit 系统调用|`exit`]] 把当前进程标为 `ZOMBIE` 后不再运行，却不能在仍使用自己内核执行环境时完成全部回收。父进程的 `wait` 因此既是“等待某个子进程退出”的接口，也是**回收该子进程剩余资源**的执行者。它在循环中扫描进程表，查找 `parent` 指向自己的进程，并依据子进程状态决定下一步。

| 扫描结果 | `wait` 的行为 |
| --- | --- |
| 找到 `ZOMBIE` 子进程 | 取得其退出状态与 PID，调用 `freeproc` 释放 trapframe、用户页表及用户内存等资源，将进程槽设为 `UNUSED`，返回该子进程 PID |
| 有子进程，但尚无 `ZOMBIE` | 在父进程自身的等待通道上 `sleep`，被唤醒后重新扫描 |
| 没有子进程，或等待者已被标记为 killed | 返回 `-1`，继续等待已无意义或应退出当前操作 |

由此可见，`ZOMBIE` 与 `UNUSED` 是两个不同阶段：前者保留退出结果，等待父进程认领；后者表示槽位可供后续 `fork` 复用。如果父进程先退出，`exit` 会把其子进程交给持续调用 `wait` 的 `init`，避免留下无人回收的僵尸进程。2020 版未修改的 xv6 为进程槽预先分配内核栈，`freeproc` 不在每次 `wait` 时释放该栈；课堂中“若需要释放内核栈，也应由父进程做”的说法是在说明**不能由仍在栈上运行的退出进程自行释放**。

### 关键解读

2020 版 xv6 的 `wait` 先持有父进程的 `p->lock`，扫描子进程时再取得子进程的锁；没有已退出子进程时，调用 `sleep(p, &p->lock)`。这把父进程锁充当等待条件的锁，使“检查子进程是否 `ZOMBIE`”与“进入睡眠”之间不会丢失 `exit` 的唤醒。由于这里传入的条件锁恰好就是当前进程的 `p->lock`，`sleep` 必须处理这一特殊情况，不能重复获取同一把自旋锁。

子进程的 `exit` 遵守**先父进程锁、后子进程锁**的顺序，避免与 `wait` 相互等待。它可以先唤醒父进程，再将自己设为 `ZOMBIE`：父进程即使变为 `RUNNABLE`，也要取得子进程锁才能检查和回收；该锁会一直保护子进程，直到它切回调度器、不再占用自己的内核栈。因而父进程看不到可回收却仍在执行的中间状态。课堂对父子进程同时退出的部分保留了口头不确定性；这里按 2020 版教材所述的锁顺序与状态交接理解，不把单次讲课中的猜测当作实现结论。

## 13.8 kill 系统调用

> 章节入口：[MIT 6.S081 中文翻译：13.8 kill 系统调用](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec13-sleep-and-wakeup-robert/13.8-kill-systemcall)（[翻译仓库原文](https://github.com/huihongxiao/MIT6.S081/blob/master/lec13-sleep-and-wakeup-robert/13.8-kill-systemcall.md)）。机制与局限可对照 [2020 版 xv6 book，第 7.8～7.9 节](https://pdos.csail.mit.edu/6.828/2020/xv6/book-riscv-rev1.pdf)。

### 本节知识点

在 xv6 中，`kill(pid)` 是**请求目标进程退出**，不是由调用者立刻销毁目标进程。目标可能正在另一颗 CPU 上运行、持有锁，或执行需要完整完成的内核更新；在这些位置强行拆除进程会破坏共享状态。`kill` 找到目标后设置其 `p->killed` 标志；如果目标处于 `SLEEPING`，还将其状态改为 `RUNNABLE`，使调度器有机会重新运行它。这个状态变化只是唤醒，不等于已经执行 `exit`。

| 目标进程的位置 | 收到 `kill` 请求后的路径 |
| --- | --- |
| 正在用户态运行 | 下次系统调用或设备、定时器中断进入内核时，`usertrap` 检查 `p->killed` 并在安全位置调用 `exit` |
| 正在执行系统调用 | 返回用户态前再次检查 `p->killed`；内核代码可先完成不宜中断的操作 |
| 正在 `SLEEPING` | `kill` 先将其设为 `RUNNABLE`；进程从 `sleep` 返回后，由调用处决定能否提前结束等待 |

以 Pipe 读取为例，进程可能因等待输入而长期睡眠。`kill` 让它可运行后，`piperead` 的循环检查 `p->killed`，可返回错误并逐层回到 `usertrap`，随后由目标进程自己执行 `exit`。相反，磁盘驱动中的等待可能属于文件系统的一组更新；相关循环不因 `p->killed` 立即放弃 I/O，而是等待操作完成，之后再到安全检查点退出。因此 **`kill` 到实际退出可能有延迟**，不能把“唤醒睡眠者”理解为“立即终止”。

### 关键解读

唤醒可能发生在原先等待的条件仍不成立时，所以等待代码既要重新检查条件，也要在允许取消的地方检查 `p->killed`。这与前面 Pipe 的 sleep/wakeup 规则一致：`RUNNABLE` 仅表示可以被调度，不能说明等待的数据已到达。2020 版教材还指出 xv6 的取消机制并不完善：`kill` 若恰好发生在睡眠循环检查 `p->killed` 之后、调用 `sleep` 之前，目标可能再次睡眠，直到另一个事件将它唤醒。

本节还指出两个 xv6 教学实现的边界：它没有完整的用户权限控制，`kill` 不按真实多用户系统那样检查调用者身份；`init` 负责持续 `wait` 和回收孤儿进程，因此 `exit` 会阻止 `init` 自身退出。关机与文件系统崩溃恢复属于后续主题，不能把关机等同于对进程逐个调用 `kill`。
