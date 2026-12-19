# 第 22 讲 · Meltdown 与侧信道

[[MIT6.S081|返回课程目录]]

- [[#22.1 Meltdown 发生的背景|22.1 Meltdown 发生的背景]]
- [[#22.2 Speculative execution(1)|22.2 推测执行（一）]]
- [[#22.3 Speculative execution(2)|22.3 推测执行（二）]]
- [[#22.4 CPU caches|22.4 CPU 缓存]]
- [[#22.5 Flush and Reload|22.5 Flush and Reload]]
- [[#22.6 Meltdown Attack|22.6 Meltdown 攻击]]
- [[#22.7 Meltdown Fix|22.7 Meltdown 的修复]]

## 22.1 Meltdown 发生的背景

> 章节入口：[MIT 6.S081 中文翻译：22.1 Meltdown 发生的背景](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec22-meltdown-robert/22.1-meltdown-fa-sheng-de-bei-jing)。Lecture 22 的课前阅读是 Lipp 等人的论文 [Meltdown: Reading Kernel Memory from User Space](https://pdos.csail.mit.edu/6.828/2020/readings/meltdown.pdf)。

### 从操作系统隔离假设到微架构攻击

操作系统安全首先依赖隔离：用户程序不能读取内核数据，也不能读取其他用户程序的数据。课程此前讨论的 User/Supervisor mode、Page Table 权限位，以及系统调用对用户指针所做的防御性检查，都是实现这一隔离边界的具体机制。按照处理器公开的体系结构语义，如果用户态指令访问一个仅允许 Supervisor mode 使用的内核页，处理器必须拒绝该访问并产生 Page Fault，因此软件通常把 Page Table 的权限检查视为可靠的硬件安全边界。

Meltdown 对这一认识造成冲击，因为它没有通过修改 Page Table 或获得内核权限来绕过检查，而是利用处理器内部实现与公开体系结构语义之间的时间差泄露受保护数据。课程将它归入 Microarchitectural Attack：攻击者观察并利用 speculative execution、cache 等通常不会完整暴露给软件的 CPU 实现细节。论文发表于 2018 年，本节把它作为操作系统安全史上的代表事件来学习；课程还判断 Meltdown 已能够修复，但这一说法针对已知的 Meltdown 机制，不能外推成所有 speculative execution 或其他微架构侧信道都已被消除。

| 分析层次 | 本节中的含义 |
| --- | --- |
| 体系结构语义 | 用户态读取 Supervisor-only 页应触发 Page Fault，失败指令的结果不能作为正常程序输出 |
| 微架构实现 | CPU 可能在权限异常正式生效前预测执行后续指令，并在 cache 中留下可观测状态 |
| 安全后果 | 即使秘密值无法作为寄存器结果正常提交，攻击者仍可能从微架构状态间接推断它 |

### 简化攻击序列表达了什么

课程用一段 C 与汇编混合的伪代码展示攻击核心。攻击进程先在自己的可访问内存中准备 `buffer`，再令 `kernel_address` 指向希望窃取的内核数据；下面的表达保留了原示例的数据依赖，其中 `r2` 只取秘密值的最低一位，因此一次只编码一个 bit。

```c
r2 = *(uint8_t *)kernel_address;  // 读取目标内核地址
r2 = r2 & 1;                     // 只保留最低 bit
r2 = r2 * 4096;                  // 将 0/1 转换为两个相距一页的偏移
r3 = buffer[r2];                 // 根据秘密访问 buffer[0] 或 buffer[4096]
```

如果 CPU 严格按可见的顺序执行，第一个读取会因 Page Table 权限检查失败而产生 Page Fault，后续访问不会成为可由程序读取的正常结果，最后增加 `printf` 也无法打印出秘密。Meltdown 的关键不在于让这次非法读取成功提交，而在于使秘密值参与 transient execution，并把值为 0 或 1 的差异编码成 `buffer[0]` 与 `buffer[4096]` 中哪一个位置进入 cache。后续章节才会解释攻击者如何通过访问延迟辨认 cache 状态；因此，本页的四行代码只是泄露通道的前半部分，不是可以独立运行的完整攻击程序。

```mermaid
flowchart LR
    A[用户进程尝试读取内核地址] --> B[权限检查最终产生 Page Fault]
    A -. 暂态执行 .-> C[秘密最低位选择 buffer 偏移]
    C --> D[buffer 其中一页进入 cache]
    D --> E[后续通过访问时间推断秘密 bit]
    B --> F[寄存器结果不能正常提交]
```

### 攻击依赖的历史页表布局

论文所针对的常见操作系统会把完整的内核映射放进每个用户进程的 Page Table，只是不在这些内核 PTE 上设置允许用户访问的权限位；用课程熟悉的 RISC-V 术语表达，就是内核映射存在，但 `PTE_U` 没有置位。这样做的性能动机是，system call 从用户态进入 Supervisor mode 后可以继续使用同一套 Page Table，既免去切换 Page Table 的直接开销，也避免相关缓存状态被扰动。CPU 厂商和操作系统长期围绕这种布局进行优化，但它也让攻击进程提供的内核虚拟地址能够完成地址翻译，并把权限拒绝留到执行过程中的检查阶段。

xv6 的设计构成了重要对照：当 xv6 进程运行于用户空间时，其用户 Page Table 包含用户映射、trampoline 和 trapframe 等少量特殊映射，并不包含完整内核映射；进入内核后，xv6 使用另一套内核 Page Table。课程用这一差异说明，Meltdown 论文的攻击前提不是“所有页表系统天然都会泄露”，而是特定 CPU 行为与当时广泛采用的共享页表布局结合后形成的漏洞。将内核映射从用户 Page Table 移除是直接缓解思路，但会重新引入系统调用切换 Page Table 等性能成本。

### 攻击者模型与地址随机化的边界

本节假设攻击者能够在目标计算机上运行普通用户进程，例如登录分时共享机器，或租用同一主机上的服务；攻击者不能合法读取目标数据，但秘密仍位于物理内存中，可能属于内核，也可能与其他进程相关。简化示例还要求攻击者提供目标内核虚拟地址。实际系统会使用 Kernel Address Space Layout Randomization（KASLR）随机化内核加载位置，使地址猜测更困难，但课程采用保守的安全分析方法：应假定有充足时间的攻击者可能通过研究内核数据结构、利用其他信息泄露或遍历候选地址，最终找到有价值的目标。

这并不表示 KASLR 毫无作用，而是说明它主要增加攻击成本，不能替代对非法读取本身的阻断。同样，本页只建立“本地非特权代码、目标地址或可搜索的地址空间、内核映射存在于进程页表”这一教学攻击模型，没有证明任意远程攻击者都能直接读取任意机器，也没有在此处给出泄露速度、成功率或跨 CPU 型号的一致结论；这些结论需要结合具体处理器、操作系统缓解措施和完整实验验证。

### 本节的学习结论

Meltdown 揭示了一个关键安全原则：体系结构规定某条指令最终失败，并不自动保证它在失败前没有留下可观测的微架构痕迹。传统 Page Table 权限仍会产生 Page Fault，但 speculative execution 可能让秘密暂时影响后续内存访问，而 cache 又可能把这种影响保存成时间差。后续 22.2 开始分别展开 speculative execution 和 cache，学习时应持续区分“指令是否提交”“异常何时被处理”和“微架构状态是否已经改变”这三个问题，因为 Meltdown 正是利用了三者并不同步这一事实。

## 22.2 Speculative execution(1)

> 章节入口：[MIT 6.S081 中文翻译：22.2 Speculative execution(1)](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec22-meltdown-robert/22.2-speculative-execution-1)。Lecture 22 的课前阅读是 Lipp 等人的论文 [Meltdown: Reading Kernel Memory from User Space](https://pdos.csail.mit.edu/6.828/2020/readings/meltdown.pdf)，MIT 课程的原始讲义为 [6.S081 2020 Lecture 22: Meltdown](https://pdos.csail.mit.edu/6.828/2020/lec/l-meltdown.txt)。本节暂不展开攻击过程，而是先说明现代处理器为何进行 branch prediction 与 speculative execution，以及为何错误路径上的寄存器结果能够回滚、异常却可能延迟到 instruction retirement 才对程序可见。

### 用预测执行覆盖长延迟

课程从一段简化的寄存器级代码开始。`r0` 保存一个可能有效、也可能无效的地址；处理器先从内存读取 `valid`，只有当其值为 1 时才解引用 `r0`。代码表达的是一个普通的软件安全检查：如果分支条件不成立，程序按顺序执行时根本不应访问 `r0`。

```text
r0 = <可能有效或无效的地址>
r1 = valid
if (r1 == 1) {
    r2 = *r0
    r3 = r2 + 1
} else {
    r3 = 0
}
```

问题在于 `r1 = valid` 可能需要从较慢的内存层次取数。课程用 2 GHz 处理器和数百个 CPU cycles 描述一次访问主存的量级，意图说明等待时间可能远长于简单算术指令；这只是课堂中的近似性能模型，实际延迟取决于缓存命中层级、内存系统和具体微架构。如果处理器严格等到 `valid` 返回才继续，后续执行单元会在很长一段时间内闲置。现代乱序处理器因此把指令取入 pipeline，寻找操作数已经就绪、能够提前执行的工作，从而把一次长 load 与后续计算重叠起来。

论文给出的简化结构可以概括为：front-end 取指并把 x86 指令解码为 micro-operations（µOPs），scheduler 将就绪的 µOPs 送往不同 execution units，reorder buffer（ROB）跟踪尚未提交的操作，并最终按程序顺序 retire。这里的“乱序”主要发生在执行阶段，程序对外看到的提交顺序仍受 ROB 约束。

```mermaid
flowchart LR
    A[Instruction fetch] --> B[Decode to µOPs]
    B --> C[Allocation and register renaming]
    C --> D[Scheduler]
    D --> E1[ALU and branch units]
    D --> E2[Load/store and address units]
    E1 --> F[Reorder buffer]
    E2 --> F
    F -->|按程序顺序 retire| G[Architectural state]
    H[Branch predictor] -.预测下一条取指路径.-> A
```

### Branch prediction 打开预测执行窗口

`if (r1 == 1)` 是 conditional branch，但其方向依赖尚未完成的 `valid` load。Branch predictor 会根据该分支过去的行为等信息猜测 taken 或 not taken；即使信息不足，处理器通常也必须选择一条路径继续取指。若预测 `r1 == 1`，处理器便可能在 `valid` 返回以前先执行 `r2 = *r0`，随后以临时得到的 `r2` 计算 `r3 = r2 + 1`。这种在尚未确认控制流正确时执行预测路径的行为就是本节所说的 speculative execution。

预测正确时，这些已完成的工作无需重做，长延迟被部分隐藏；预测错误时，处理器清除错误路径上尚未退休的操作，从正确分支重新开始。现代实现通常依靠 register renaming、物理寄存器和 ROB 保存推测期间的结果，因此源代码里看似已经写入 `r2`、`r3`，并不表示相应值已经成为程序可见的 architectural registers。课程将这些位置直观地称为“临时寄存器”，表达的是同一原则，而不是对某一 Intel 型号内部结构的完整公开描述。

Branch prediction 与 out-of-order execution 紧密配合，但概念范围并不完全相同。Meltdown 论文把 speculative execution 较窄地用于“沿预测分支提前运行”，把 out-of-order execution 用于“一条操作在此前指令尚未提交时就已执行”的一般情形；课程本节则较宽泛地用 speculative execution 描述整个提前执行过程。二者共同目标是提高 instruction-level parallelism，让 division、memory load 等长延迟操作与其他工作重叠。

### Retirement 保证精确的程序语义

一条指令执行完成并不等于已经 retired。它要退休，至少需要自身已经完成，而且所有更早的指令也已退休；处理器只有到这时才能确认其控制流没有因 branch misprediction 被取消，并且此前没有应先交付的 exception。ROB 因而允许 µOPs 乱序完成，同时让 architectural state 以程序顺序更新。若 `valid == 1`，预测路径正确，解引用和加法可以依次退休；若 `valid == 0`，这两条错误路径指令会被 squash，其临时寄存器结果不会进入 architectural state。

这种按序退休也维持了 precise exception。假设 `r0` 是非法地址：在 speculative load 执行期间，硬件可能已经发现访问不能合法完成，但它不能立刻把 Page Fault 交付给程序，因为更早的 branch 最终可能证明这条 load 根本不属于正确路径。只有当 `valid == 1`、该 load 确实应当执行并走到 retirement 时，fault 才成为 architectural event；若 `valid == 0`，错误路径被丢弃，程序不应观察到 Page Fault。因而，异常是否交付可能被推迟到分支条件解析之后，这个推迟窗口正是后续 Meltdown 机制需要利用的时间窗口。

```mermaid
flowchart TD
    A[valid load 尚未完成] --> B[预测 r1 等于 1]
    B --> C[推测执行 r2 = *r0]
    C --> D[推测执行 r3 = r2 + 1]
    D --> E{valid 最终值}
    E -- 1，预测正确 --> F{r0 访问是否合法}
    F -- 合法 --> G[按序 retire 并提交结果]
    F -- 非法 --> H[在 retirement 路径交付 fault]
    E -- 0，预测错误 --> I[清除错误路径临时结果]
    I --> J[执行 else 分支，不交付该 load 的 fault]
```

### Architectural state 与 microarchitectural state

预测失败时“像从未执行过”只严格适用于体系结构承诺的可见结果。Architectural state 是指令集规范对软件开放的状态和行为，例如退休后的通用寄存器值、内存写入、程序计数器以及应当交付的 exception；microarchitectural state 则是处理器为了实现性能而维护、通常不属于 ISA 语义的内部状态，例如 cache 内容、branch predictor 历史、TLB、load/store buffers 和 ROB 条目。处理器能够撤销错误路径的寄存器提交，却未必撤销执行期间造成的所有缓存与预测器变化。

| 状态层次 | 本例中的对象 | 分支预测错误后的目标行为 | 与 Meltdown 的关系 |
| --- | --- | --- | --- |
| Architectural state | `r2`、`r3` 的已提交值，控制流，Page Fault | 清除错误路径结果，使软件观察到与顺序执行一致的状态 | 单看这一层，预测执行应当透明，错误路径不会泄露一个可读寄存器值 |
| Microarchitectural state | 临时物理寄存器、ROB、cache、预测器等 | ROB 与临时寄存器可以清理，但某些性能状态可能留下变化 | 后续章节利用可计时的 cache 痕迹，把瞬态数据转为软件可观察信息 |

本节页面还谨慎指出：若合法的 `r0` 数据已经位于 cache 中，推测 load 可以快速取得它；若数据不在 cache 中，课堂讲解并未断言所有处理器都会继续从主存取回数据。类似地，本节关于非法指针的例子能证明“fault 的架构交付必须等到正确路径确定”，却不能单独证明任何 CPU 都会在权限检查失败后把真实的特权数据转发给依赖指令。Meltdown 论文报告的额外事实是，受影响的乱序处理器会让非特权代码暂时获得并使用 privileged load 的数据，随后才因权限异常撤销 architectural results；正是这种具体 microarchitectural behavior，而不是 branch prediction 本身，构成了攻击条件。

### 权限检查与异常交付不能混为一谈

讨论“权限检查发生得晚”时应区分内部检测和架构交付。页表或 TLB 中的 user/supervisor、read/write 等权限可能在地址翻译或 cache access 附近已经被硬件查询，处理器也可能已经知道访问会失败；为了维持按序、精确异常，它仍要等到该 load 成为正确路径上可退休的指令时，才把异常暴露给软件。因此，本节可以可靠得出的结论是 **permission fault 或 Page Fault 的 architectural delivery 会延迟**，而不是“CPU 一律到 retirement 才检查权限”。在存在 Meltdown 漏洞的实现中，真实数据还会在 fault retirement 以前被 transient instructions 使用；安全实现则可以在权限确认前不转发真实数据，或对失败访问只转发无敏感性的值。

### 本节结论

Speculative execution 用预测的控制流和乱序调度覆盖内存等长延迟，ROB 再通过按序 retirement 保持 architectural state 与顺序执行一致。错误分支上的寄存器结果可以撤销，非法访问的 fault 也只有在指令确认属于正确路径后才交付；然而，推测执行造成的 cache 等 microarchitectural state 未必随之恢复。22.2 建立的是这一时序基础：执行完成、确认正确、退休提交和异常交付是不同时间点，而 Meltdown 将利用它们之间的窗口以及未完全回滚的微架构副作用。

## 22.3 Speculative execution(2)

> 章节入口：[MIT 6.S081 中文翻译：22.3 Speculative execution(2)](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec22-meltdown-robert/22.3-speculative-execution-2)。Lecture 22 的课前阅读是 Lipp 等人的论文 [Meltdown: Reading Kernel Memory from User Space](https://pdos.csail.mit.edu/6.828/2020/readings/meltdown.pdf)，MIT 课程的原始讲义为 [6.S081 2020 Lecture 22: Meltdown](https://pdos.csail.mit.edu/6.828/2020/lec/l-meltdown.txt)。上一节解释了 branch prediction、speculative execution 与 instruction retirement；本节继续追问一个更具体的问题：当 speculative load 指向已有页表映射、但当前 privilege level 无权读取的地址时，处理器会在何时阻止数据，以及错误路径回滚是否足以保证安全。

### 从控制流推测扩展到 load 能否成功的推测

沿用上一节的简化代码，`r0` 保存一个内存地址，处理器尚未取得 `valid` 的值时先预测条件分支成立，于是提前执行 `r2 = *r0` 和依赖它的 `r3 = r2 + 1`。这里不仅存在“分支会走哪一边”的控制流推测，还存在“这条 load 最终能够合法完成”的推测。在课程讨论的受影响 Intel 处理器上，如果 `r0` 指向一个已有页表映射、数据也可从 cache 取得，但 PTE 的用户权限位不允许当前用户程序访问的地址，例如 `PTE_U = 0` 的内核页，那么真实数据仍可能先进入 `r2` 的临时版本，依赖指令也能在 transient execution 窗口内使用这个值。

只有当这条 load 到达 retirement、必须成为 architectural state 的一部分时，处理器才把权限失败表现为 Page Fault，并取消它及后续未退休指令对 architectural registers 的修改。因此，程序在异常处理上下文中看不到被写入 `r2`、`r3` 的秘密值，寄存器状态看起来仍符合 ISA 规定；但真实秘密已经在处理器内部短暂参与过计算。课程用“到 retirement 才检查权限”直观描述这一现象，更严谨的理解是：受影响微架构可能已经识别出权限问题，却在 fault 成为可精确交付的 architectural event 以前，仍把 load 的真实结果转发给依赖的 transient instructions。权限检测、数据转发和异常交付是三个可能发生在不同时间点的内部事件。

```mermaid
sequenceDiagram
    participant BP as Branch predictor
    participant LD as Load pipeline
    participant EX as Dependent execution
    participant RT as Retirement
    participant AS as Architectural state
    BP->>LD: 预测 valid 分支成立
    LD->>LD: 地址已有映射，但 PTE_U = 0
    LD-->>EX: 受影响实现暂时转发真实数据
    EX->>EX: 使用秘密执行依赖指令
    RT->>RT: 确认 load 无权访问
    RT-->>AS: 交付 Page Fault
    RT-->>AS: 丢弃临时寄存器结果
```

这一描述有明确适用边界。页面指出，如果 `r0` 在 Page Table 中完全没有映射，课堂并未断言处理器会返回什么，因而不能据此推导“任意虚拟地址都能被瞬态读取”。本节确认的 Meltdown 前提是目标虚拟地址存在有效映射，但当前代码缺少访问权限；数据是否已经在 cache 中、具体 CPU 是否允许权限失败的 load 转发真实值，以及 transient window 是否足够长，也都会影响攻击能否成功。

### Architectural rollback 没有清除已经发生的内部过程

Architectural behavior 是指令集架构向软件承诺的行为，例如 `add` 如何读取和写入寄存器、无权访问页面应产生 Page Fault，以及异常发生后程序能看到哪些已提交状态。Microarchitectural behavior 则是处理器为了实现这些承诺和提高性能而采用的内部机制，例如 speculative execution、register renaming、reorder buffer、cache 与权限失败 load 的转发策略；这些细节通常不由 ISA 完整规定，同一指令集的不同处理器也可以采用不同实现。

CPU 设计者希望微架构优化对程序保持透明：如果预测错误或 load 无权访问，就撤销临时寄存器结果，使最终 architectural state 与没有执行过这些指令相同。然而，**architectural rollback 只说明被撤销的指令没有提交其架构结果，并不等于处理器内部所有变化都恢复原状**。本节尚未展开具体的观测手段，下一节将讨论 cache；此处可以先建立安全推论：只要依赖秘密的 transient instructions 能改变某种不会随寄存器回滚而消失、且攻击者随后能够测量的 microarchitectural state，攻击者就可能把短暂获得的秘密转化为可观察信号。Meltdown 攻击的核心因此不是让非法 load 正常 retire，而是利用 fault 交付以前的瞬态窗口和回滚不完整的内部痕迹。

| 层次 | 受影响 Intel 实现中的过程 | Page Fault 后的结果 | 安全含义 |
| --- | --- | --- | --- |
| Architectural state | 非法 load 与依赖指令尚未 retire，寄存器写入只保存在临时位置 | 临时寄存器结果被丢弃，Page Fault 按 ISA 语义交付 | 直接检查寄存器看不到秘密，顺序执行语义仍成立 |
| Microarchitectural execution | 映射存在但权限不足的 load 暂时取得真实数据，依赖指令继续运行 | ISA 不要求所有内部影响随 fault 一并恢复 | 若内部影响可被计时或以其他方式测量，秘密仍可能泄露 |
| ISA specification | 规定无权限访问必须失败，不规定所有内部流水线细节 | 不同实现可产生相同的架构结果 | 相同指令集不意味着具有相同的 Meltdown 易感性 |

### 相同 ISA 不代表相同的瞬态数据转发策略

课程以 Intel 与 AMD 对比说明 architectural compatibility 与 microarchitectural equivalence 的差别。两者可以实现相同的 x86 指令集，并都在正常执行无权限 load 时产生 Page Fault，但当年的 Meltdown 实验并未在所测试的 AMD 处理器上生效。课程给出的普遍解释是，AMD 的实现不会在 speculative execution 期间把无权读取地址中的真实数据转发给后续指令；随后较新的 Intel 处理器也采用了阻止这类转发的做法。这样仍可保留预测执行和精确异常，同时在权限确认失败时切断秘密进入 transient dataflow 的路径。

这些内容应当按历史与证据边界理解。页面记录的是 2020 年课程结合 Meltdown 论文与当时处理器行为给出的解释，并明确提醒 Intel、AMD 没有公开全部内部细节，其中一部分属于基于实验现象的合理推断；它不是对所有 AMD、Intel 型号以及后续处理器的永久安全保证。课程还认为两种权限处理顺序没有明显性能差别，并猜测延后处理可能节省晶体管，但这同样不是公开微架构数据支持的量化结论。可靠结论是：Meltdown 依赖具体 CPU 是否会把权限失败 load 的真实结果交给 transient instructions，不能仅凭 ISA、操作系统名称或“支持 speculative execution”判断漏洞是否存在。

### 本节结论

22.3 把上一节的预测执行模型推进到了 Meltdown 的关键硬件条件：在某些受影响 Intel 微架构中，一个已有映射但用户无权访问的 load 会先把真实数据转发给临时执行路径，直到 retirement 才以 Page Fault 阻止它提交；处理器随后可以精确回滚寄存器等 architectural state，却无法由此证明所有 microarchitectural side effects 都已消失。AMD 与后续 Intel 实现能够在权限失败时不转发真实数据，说明这一漏洞来自特定微架构选择，而不是 x86 ISA 必然要求的行为。下一节关于 CPU cache 的内容将解释攻击者如何观察没有被 architectural rollback 清除的内部痕迹，并把瞬态秘密恢复出来。

## 22.4 CPU caches

> 章节入口：[MIT 6.S081 中文翻译：22.4 CPU caches](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec22-meltdown-robert/22.4-cpu-caches)。Lecture 22 的课前阅读是 Lipp 等人的论文 [Meltdown: Reading Kernel Memory from User Space](https://pdos.csail.mit.edu/6.828/2020/readings/meltdown.pdf)。本节使用简化的 cache hierarchy 说明缓存为何能显著提高访存性能，以及这种可测量的性能差异为何会成为 Meltdown 的 side channel 基础。

### Cache hierarchy 用空间换取时间

CPU core 包含寄存器与算术、除法等执行单元，但执行 load/store 时必须与内存系统交互。若每次访问都直接等待 DRAM，处理器会浪费大量执行周期，因此硬件把近期使用的数据保存在更小、更快的 cache 中。课程用一个典型但近似的数量级来建立直觉：L1 data cache 可能约为 64 KB，命中后只需几个 CPU cycles；L2 cache 更大但可能需要几十个 cycles；两级都 miss、最终访问 RAM 时则可能需要数百个 cycles。在 2 GHz 时钟下，一个 cycle 约为 0.5 ns，因此 cache 是否命中会造成足以测量的时间差。

Cache 并不是按单个字节独立存取，而是以 cache line 为搬运和管理单位，课程示例采用每条 line 约 64 bytes。一次 load 命中某条 line 后，同一 line 中相邻字节也随之可快速访问，这既利用了程序的 spatial locality，也意味着某个秘密相关地址是否被访问，可以影响整条 line 的缓存状态。上述容量、line size 和延迟都是课程为解释机制给出的代表性数值，实际结果会随处理器型号、cache level、频率和系统负载变化。

| 层级或结构 | 课程中的定位方式与作用 | 典型延迟量级 | 课程模型中的关键特点 |
| --- | --- | --- | --- |
| L1 data cache | 首先检查 load 的虚拟地址是否已有匹配数据 | 几个 cycles | 每个 core 附近的小型高速缓存；课程将其简化为以虚拟地址索引，并关联相应 PTE 权限 |
| TLB | 缓存 Page Table Entry，完成虚拟页到物理页的快速转换 | 命中时避免 Page Table walk | L1 miss 后需要物理地址时查询；TLB miss 会触发读取页表项的额外内存访问 |
| L2 cache | 使用转换所得的物理地址查找数据 | 数十个 cycles | 容量大于 L1，既可保存普通数据，也可保存 Page Table walk 需要的页表内容 |
| RAM | cache miss 后按物理地址取回数据 | 数百个 cycles | 返回的数据可填入 L1、L2，再交给 CPU core |

```mermaid
flowchart LR
    A[CPU core 发出 load] --> B{L1 命中?}
    B -- 是 --> C[数个 cycles 返回数据]
    B -- 否 --> D{TLB 命中?}
    D -- 否 --> E[Page Table walk<br/>读取 PTE]
    E --> F[得到物理地址]
    D -- 是 --> F
    F --> G{L2 命中?}
    G -- 是 --> H[数十个 cycles 返回数据]
    G -- 否 --> I[访问 RAM<br/>数百个 cycles]
    I --> J[填充 L2 与 L1]
    J --> K[数据返回 CPU core]
    H --> K
```

### Address indexing、tagging 与地址转换

理解 cache 查找时，可以把地址在概念上分成三个部分：line offset 选择一条 cache line 内的字节，index 选择候选 cache set，tag 再确认候选 line 是否确实对应目标地址。因此，“由某种地址索引”只说明查找候选位置时使用哪一类地址位，不能自动推出 tag 也一定是虚拟地址或物理地址。课程为了说明 Meltdown，采用“L1 通过虚拟地址索引、L2 通过物理地址索引”的简化图景：CPU 可以先用虚拟地址快速尝试 L1；若 L1 miss，则通过 TLB 得到物理地址，再访问 L2 或 RAM。L1 中还必须有足够的信息，使权限不允许的用户态 load 即使找到了内核数据，也不能把它作为合法结果提交，而应产生 Page Fault。

这一图景适合跟踪本节的数据流，但不是所有处理器的统一电路规格。现实中的 L1 data cache 常见 virtually indexed, physically tagged（VIPT）等设计，较低层 cache 常按物理地址组织；具体的 set associativity、tag 形式、TLB 与 cache 的并行关系，以及切换地址空间时是否必须清空某一级 cache，都依赖处理器实现。课程提到更换 Page Table 会改变虚拟地址的含义，因而朴素的虚拟地址缓存可能需要失效；现实硬件还可以借助物理 tag、地址空间标识符或其他机制区分不同地址空间，从而减少或避免整级清空。这些属于平台相关实现边界，不改变本节要强调的因果关系：地址转换和 cache lookup 必须协作，而不同命中路径具有显著不同的时间成本。

### 用户与内核数据为什么会同时留在 cache

Meltdown 论文所研究的系统把用户地址与完整内核地址映射放在同一套 Page Table 中，只通过页表权限阻止用户态读取内核页。这样，system call 在用户态与内核态之间切换时不必更换 Page Table；返回用户态后，原先有用的用户数据仍可能保留在 L1，内核刚使用的数据也可能同时留在 cache，从而提高 system-call 性能。L2 按物理地址组织，因此本来就可能包含来自不同权限域的数据；课程的简化 L1 模型也允许用户数据和内核数据共同存在，并依靠由 PTE 得到的权限信息阻止非法访问。

这里需要区分“数据位于 cache”与“用户程序有权读取数据”。Cache 是跨权限域复用的性能结构，并不因为某条 line 保存了内核数据就授予用户态访问权；按体系结构语义，用户态 load 仍应接受 Page Table 权限检查并在越权时触发 Page Fault。Meltdown 的问题在于特定受影响处理器允许该数据在异常退休之前参与 transient execution，随后又没有撤销其造成的 cache 痕迹，而不是 cache 命中本身直接取消了页表保护。

### 性能差异构成 cache side channel

Microarchitecture 原本应尽量不改变程序的体系结构语义，但它不可能在性能上完全透明。攻击者若能精确测量一次 load 的耗时，就能区分“几个 cycles 返回”的 cache hit 与“数百个 cycles 返回”的 RAM access，进而判断目标 cache line 先前是否被访问。CPU 厂商不会公开所有内部实现细节，但编译器作者和性能工程师会利用优化手册、实验测量等信息研究 cache 与 branch predictor，因为这些结构直接决定程序速度。

对 Meltdown 而言，cache 提供的是从 transient secret 到可观察时间差之间的存储媒介。攻击指令先让秘密值决定访问哪一个用户可读地址，使相应 cache line 进入缓存；即使异常随后清除寄存器中的暂态结果，缓存状态仍可能保留。攻击者再测量候选地址的读取时间，便可推断哪条 line 被加载。单纯观察 cache 不能直接读出 line 的内容，完整攻击还需要“按秘密选择地址”的编码步骤、可重复的计时方法，以及下一节介绍的 Flush and Reload 等探测技术。

```mermaid
flowchart LR
    A[秘密值参与 transient execution] --> B[秘密选择一个用户可访问地址]
    B --> C[对应 cache line 被加载]
    C --> D[异常撤销 architectural result]
    C --> E[cache 状态未完全撤销]
    E --> F[攻击者测量候选 load 延迟]
    F --> G[由 hit 或 miss 推断秘密]
```

### 多核 cache 与 Page Table walk 的补充

课堂问答强调，cache hierarchy 并没有固定的跨厂商结构。现代多核处理器通常为每个 core 配置很小、很快的 L1，常见设计还为每个 core 配置更大的 L2，并让多个 core 共享 L3；另一类设计可以把各 core 的 L2 组织成可相互访问的整体，使本地部分更快、远端部分稍慢。因而“L1 私有、L2 共享”不能当作普遍规律，分析具体机器时应查询对应处理器文档。

TLB 可以理解为与 L1 lookup 紧密配合的 PTE cache，而 MMU 并不必然是一块位置清晰、功能孤立的单元；地址翻译逻辑可以分布在处理器的多个部分。TLB miss 触发的 Page Table walk 本质上也在读取物理内存中的页表，因此这些 PTE 本身可能命中 L2 或其他 cache。这说明 cache 不只加速程序数据，也加速完成地址翻译所需的元数据访问。

### 本节结论

CPU cache 通过把近期数据保存在靠近执行核心的高速层级中，将常见 load 的延迟从数百个 cycles 降到几个或几十个 cycles；TLB 则缓存虚拟地址到物理地址的翻译，使 L1、L2 与 RAM 之间的查找能够高效衔接。相同机制也带来 side channel：cache hit 与 miss 的延迟差可被软件测量，而用户数据与内核数据可以因性能需要共存于硬件缓存。页表权限仍决定一次访问能否合法提交，但只要 transient execution 能让秘密影响 cache，随后又能用时间测出这种影响，缓存就会把本应不可见的微架构事件转化为攻击者可观察的信息。

## 22.5 Flush and Reload

> 章节入口：[MIT 6.S081 中文翻译：22.5 Flush and Reload](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec22-meltdown-robert/22.5-flush-and-reload)。本讲阅读论文为 Lipp 等人的 [Meltdown: Reading Kernel Memory from User Space](https://pdos.csail.mit.edu/6.828/2020/readings/meltdown.pdf)。本节先解释 Flush and Reload 这一缓存侧信道原语；它与 transient execution 组合后才成为 Meltdown 的数据恢复通道。

### Flush and Reload 回答什么问题

Flush and Reload 利用“从 cache 读取数据比从更低层存储重新取数更快”这一时间差，回答一个受限的问题：在给定观察窗口中，某段代码是否访问过特定内存地址 $X$？攻击者先把 $X$ 对应的 cache line 清出 cache，再让被观察代码运行，最后重新读取 $X$ 并测量耗时；若 reload 很快，说明 $X$ 很可能在中间被访问并重新进入 cache，若 reload 很慢，则说明它很可能没有被访问。由此可见，cache 不只保存性能状态，也保存了可由时间测量观察的执行痕迹。

课程特别限定：单独使用 Flush and Reload 时，观察者必须能够访问地址 $X$。用户程序可以测量自己的内存，进程也可能测量与其他进程共享的页面，但不能仅凭这一技术直接读取另一个进程的私有地址或内核地址。因此，本节描述的是一种 cache side channel；下一节的 Meltdown 才利用 transient execution 把原本无权读取的值编码到攻击者有权访问的 probe array 中，再用 Flush and Reload 解码。

### 四阶段测量过程

虽然名称只包含 Flush 和 Reload，完整实验还需要让目标代码在两者之间运行，并对 reload 精确计时。课程给出的逻辑可以整理为下表。

| 阶段 | 操作 | 观察意义 |
| --- | --- | --- |
| Flush | 对地址 $X$ 执行 `clflush`，使其对应的 cache line 失效 | 建立“$X$ 当前不在 cache”这一基线；没有专用指令时，也可访问足够多的冲突数据进行 eviction，但是否能可靠逐出目标取决于 cache 结构 |
| Victim access | 运行可能访问 $X$ 的目标函数或代码片段 | 若目标执行了对 $X$ 的 load，硬件通常会把相应 cache line 带回 cache |
| Timed reload | 在读取 $X$ 前后读取 cycle counter，并计算 reload 延迟 | cache hit 通常延迟较低，cache miss 通常延迟较高 |
| Classification | 把测得延迟与实验校准出的阈值比较 | 低于阈值推断“目标访问过 $X$”，高于阈值推断“没有观察到该访问” |

```mermaid
flowchart LR
    F[Flush X] --> V[运行被观察代码]
    V --> T[计时 Reload X]
    T --> H{延迟低于阈值?}
    H -->|是| Y[推断 X 被访问]
    H -->|否| N[未观察到 X 被访问]
```

在课程示例中，Intel x86 的 `clflush` 用来清除指定地址对应的 cache line，`rdtsc` 返回自处理器启动以来经过的 cycle 数；若处理器频率为 2 GHz，一个 cycle 对应约 0.5 ns，因此 cycle counter 能分辨 cache hit 与较慢的内存访问。课程用“个位数 cycle”和“超过 100 cycles”说明两类延迟可能相差很大，但这些数字只是讲解示意，并不是可移植阈值。实际阈值会随微架构、cache 层级、频率、内存系统和运行负载变化，必须在目标平台上分别采样已缓存与未缓存访问后校准。

### Cache hit/miss 如何编码信息

对单个地址而言，cache 状态提供一个近似二元通道：目标访问 $X$，reload 得到 cache hit，可编码为 1；目标未访问 $X$，reload 得到 cache miss，可编码为 0。Meltdown 论文进一步用多个可访问位置编码更多状态：对于一个 byte 的 256 种取值，transient instruction 按 secret 选择 `probe_array[secret * 4096]`，接收端再逐一测量 256 个候选页面。哪一个页面出现 cache hit，其页号就对应 secret 值。这是论文对 Flush and Reload 的应用，而不是本节单地址测量自行具备的越权能力。

论文采用 4096-byte stride，使相邻候选位置相隔一个 4 KiB page；于是 256 个 byte 值映射到 $256 \times 4096$ bytes 的 probe array。较大的间距有两个作用：不同 secret 值不会落到同一候选位置，并且降低硬件 prefetcher 因连续访问而把邻近候选项一并载入 cache 的概率。stride 的具体选择仍依赖 page size、cache line、prefetcher 与地址映射，不能把 4096 当成所有平台通用的 Flush and Reload 参数。

### 推断不是绝对结论

Reload 延迟是带噪声的观测，而非目标代码行为的直接证明。即使目标访问过 $X$，随后发生的 cache conflict 或容量压力也可能再次逐出它，形成 false negative；即使目标没有访问 $X$，hardware prefetch、另一个线程或共享页面使用者也可能把它带入 cache，形成 false positive。中断、上下文切换、乱序执行、计时指令与目标 load 的执行顺序、CPU 迁核、动态频率和测量循环自身的访问模式都会改变延迟分布。因此，严谨实现通常需要校准 hit/miss 阈值、约束计时边界、打乱候选项的探测顺序并重复采样，以统计结果而非单次时间差作判断。

| 课程中的简化表述 | 实际测量所需假设或边界 |
| --- | --- |
| `clflush(X)` 后 $X$ 不在 cache | 这是 x86 提供的 cache-line flush 能力；其他 ISA、虚拟机或受限执行环境未必提供等价指令，只能尝试 eviction |
| 两次 `rdtsc` 之差就是 load 延迟 | 必须保证计时读取与目标 load 的先后顺序足够明确；真实代码通常还需使用合适的 ordering/serialization 方法 |
| 时间短即表示目标访问过 $X$ | 结论依赖可区分的 hit/miss 延迟分布和正确阈值，并可能受到 prefetch、竞争访问与调度噪声干扰 |
| 时间长即表示目标未访问 $X$ | 目标可能访问后又把该 line 逐出，因此更准确的说法是“本次 reload 未观察到 cache residency” |
| 观察者可以检测任意目标数据 | 经典 Flush and Reload 需要观察者能够 reload 对应地址，跨进程监控通常还要求共享物理页面；Meltdown 另用 transient execution 绕过了这一前提中的权限边界 |

论文讨论的经典 Flush+Reload 依赖其研究平台上的共享、inclusive last-level cache，并可在 cache-line 粒度观察访问；现代处理器的 cache inclusion policy、`clflush` 行为、计时器权限和缓解措施可能不同，所以跨核可见性与信噪比必须按具体 CPU 验证。论文还把它称为低噪声、高速的 covert channel，但这是相对于其他候选侧信道以及论文实验平台而言，不能外推为所有机器上的固定性能保证。

### 本节结论

Flush and Reload 把不可直接读取的 cache residency 转换成可读的时间差：先 flush 建立未缓存基线，在观察窗口中允许目标代码运行，再通过 timed reload 区分 hit 与 miss。其基本输出只是“某个可访问位置很可能被访问过”，并受到 eviction、prefetch、调度和计时顺序等噪声影响；Meltdown 的关键组合则是让 transient execution 根据 secret 访问 probe array 中不同的 4 KiB 间隔位置，再用这套时间测量恢复被编码的值。至此，前几节的 speculative/out-of-order execution、CPU cache 与 Flush and Reload 已组成理解下一节完整 Meltdown attack 的三块前置机制。

## 22.6 Meltdown Attack

> 章节入口：[MIT 6.S081 中文翻译：22.6 Meltdown Attack](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec22-meltdown-robert/22.6-meltdown-attack)。Lecture 22 的课前阅读是 Lipp 等人的论文 [Meltdown: Reading Kernel Memory from User Space](https://pdos.csail.mit.edu/6.828/2020/readings/meltdown.pdf)。本节将此前分别介绍的 speculative execution、CPU cache 与 Flush+Reload 组合成完整攻击链；课程中的主体示例一次只编码秘密的 1 bit，论文中的实用攻击则可以沿目标地址逐字节恢复数据。

### 攻击目标与成立条件

Meltdown 的目标不是让无权限的 load 正常完成，也不是修改 Page Table，而是让受保护数据在权限异常正式交付以前短暂进入 transient execution，再把秘密编码进攻击者随后能够测量的 cache 状态。最终 Page Fault 仍会发生，非法 load 及其后续指令对寄存器等 architectural state 的修改也会被撤销；泄露之所以成立，是因为攻击者可见的 cache 变化没有随指令回滚而恢复。

这一攻击链需要多个前提同时成立。目标虚拟地址必须存在于攻击进程当前使用的地址空间，只是 PTE 权限禁止用户态读取；攻击者通常还需要知道目标地址，或有能力搜索候选地址。处理器的具体微架构必须允许权限失败的 load 把真实数据转发给 transient instructions，暂态窗口也要长到足以完成一次依赖秘密的 probe-array 访问。攻击者还必须能够冲刷自己的 probe array 并以足够精度测量重新加载的延迟。因此，Meltdown 不能由“处理器支持 speculative execution”这一事实单独推出，也不能直接读取一个完全没有地址翻译的任意虚拟地址。

```mermaid
flowchart TD
    A[Flush probe array 对应的 cache lines] --> B[用户态 transient load 读取受保护地址]
    B --> C[秘密值选择 probe array 中的一个位置]
    C --> D[选中的 cache line 被带入 cache]
    D --> E[非法 load 在 retirement 交付 Page Fault]
    E --> F[异常处理或抑制后继续执行]
    F --> G[Reload 并计时所有候选位置]
    G --> H[由最快候选恢复 bit 或 byte]
    H --> I[重复、统计并移动到下一目标地址]
```

### Transient load 如何得到秘密

课程用一段简化代码说明核心数据流。假设 `kernel_address` 是一个已经映射、但用户态无权读取的内核地址，`buffer` 属于攻击进程；为了便于讲解，代码只保留目标字节的最低位，因此缓存编码只有两个候选位置。

```c
secret = *(uint8_t *)kernel_address; // 最终会触发 Page Fault
bit = secret & 1;
offset = bit * 4096;
value = buffer[offset];             // transient cache encoding
```

在课程讨论的受影响 Intel CPU 上，第一条 load 即使最终因权限不足而失败，其真实结果仍可能在 retirement 以前被转发给依赖指令。课程还在非法 load 前安排耗时较长的操作，使较早的指令迟迟不能 retire；由于处理器必须保持按程序顺序 retirement，非法 load 的异常交付也随之推迟，从而扩大后续指令的 transient execution 窗口。这里的精确表述是“权限失败尚未作为 architectural exception 被提交，而真实值已经沿内部数据依赖传播”，并不意味着 CPU 不知道权限有问题，也不意味着 Page Fault 被取消。

等非法 load 到达 retirement，CPU 会交付 Page Fault，并丢弃未提交的寄存器结果，所以程序无法直接从 `secret`、`bit` 或 `value` 读取秘密。然而，最后一条 load 已经根据秘密访问了 `buffer[0]` 或 `buffer[4096]`，其中一个位置对应的 cache line 因此进入 cache。Cache 属于 microarchitectural state，这项变化没有被 architectural rollback 清除，秘密便从不可见的暂态寄存器结果转化成了可计时的持久痕迹。

### 为什么以 4096 字节间隔编码

在一次只读取 1 bit 的课堂版本中，秘密为 0 时访问 `buffer[0]`，为 1 时访问 `buffer[4096]`。两个候选位置相隔一个 4 KiB Page，明显大于一条 cache line，也减少了硬件 prefetcher 因观察到一次访问而顺带预取相邻候选位置的风险。若两个候选字节靠得很近，它们可能落在同一 cache line；即使稍微拉开，顺序访问模式仍可能触发预取，这都会使 Reload 阶段看到多个看似命中的位置，破坏秘密值与 cache 状态之间的一一对应关系。

论文中的逐字节版本把秘密字节 `s` 编码成 `probe_array[s * 4096]`，因此需要至少 `256 × 4096` 字节的 probe array，每个可能字节值对应一个相隔 4 KiB 的候选页。乘以 4096 的目的不是把秘密数值本身放大，而是建立更容易区分、较不易受 cache-line 合并和相邻预取干扰的 256 个缓存通道。

### Page Fault 之后如何继续攻击

攻击者必须在每次非法 load 最终失败后重新获得控制，才能执行 Reload 并攻击下一个地址。异常处理与异常抑制都能达到这一流程目标，但它们的机制不同。

| 方法 | Page Fault 的处理方式 | 对权限检查的含义 | 主要代价与边界 |
| --- | --- | --- | --- |
| Exception handling | 让 fault 正常发生，由用户进程注册的异常或信号处理路径恢复到攻击循环；在类 Unix 系统中通常对应捕获 `SIGSEGV` 后跳回可继续执行的位置 | 权限检查仍然有效，操作系统确实接收并处理异常 | 每轮进入内核和信号处理的开销较大，还要正确恢复控制流 |
| Exception suppression | 把 transient sequence 放进 Intel TSX 等硬件事务；非法访问使事务 abort，architectural changes 被放弃，而程序从 abort 路径继续 | 异常被事务转换为 abort，没有让无权限 load 合法 retire | 依赖处理器提供并启用相应机制；并非所有 CPU 或系统都可用 |

“抑制异常”只是在攻击程序的可见控制流中避免昂贵的操作系统异常处理，并没有取消 Page Table 权限。无论采用哪种方法，攻击都依赖异常发生或事务 abort 以前留下的 cache side effect；如果硬件在权限确认前不把秘密值转发给依赖指令，换用异常处理技巧也不会凭空产生泄露。

### Flush+Reload 如何恢复编码值

每轮攻击开始前，攻击者对可能被访问的 probe-array 位置执行 `clflush`，使候选 cache lines 都处于冷状态。Transient sequence 完成后，攻击者依次读取候选位置，并在每次读取前后通过 CPU 时间戳计算访问延迟；已经被暂态访问带入 cache 的位置通常比仍需从较低层 cache 或 RAM 获取的位置更快。课堂的一位学生指出，如果读取 `buffer[0]` 的时间差小于读取 `buffer[4096]` 的时间差，就应推断秘密最低位为 0，教师确认了这一判断。

```text
flush(buffer[0], buffer[4096])
transiently encode secret_bit
recover from Page Fault or transaction abort
t0 = reload_time(buffer[0])
t1 = reload_time(buffer[4096])
secret_bit = 0 if t0 < t1 else 1
```

实际恢复不能只比较一次测量。中断、上下文切换、其他核的 cache 活动、预取器、分支预测和目标数据所在的 cache 层级都会造成噪声；测量代码本身也可能改变 cache。较可靠的实现会先校准 cache hit 与 miss 的时间阈值，打乱候选页面的 Reload 顺序以减少顺序预取影响，对同一目标重复大量轮次，并按候选命中次数投票或累计置信分数。每轮开始重新 flush probe array，出现多个命中、没有命中或计时不稳定时则丢弃该轮。课程依据论文结果指出，有些位置需要成千上万次重试，某些场景的泄露速率可能低至约 10 bytes/s，结果图中的 `X` 表示始终未能可靠恢复的数据位置；这说明 Meltdown 是带噪侧信道，而不是确定性的普通内存读取接口。

### 从一个 bit 扩展为连续字节

课堂代码一次只在两个候选页之间编码最低 1 bit，要恢复一个字节可以对同一地址改变 bit mask 和移位位置，连续执行 8 组二选一测量，然后按位重组；恢复 64-bit 值则可逐 bit 重复 64 次。另一种更接近论文完整攻击的方案是一次把整个秘密字节编码到 256 个候选页之一，然后 Reload 所有 256 个位置。前者每个 bit 只比较两个候选页面，恢复一字节至少涉及 16 次候选 Reload；后者只需一次 transient encoding，却要检查 256 个候选位置。课程据此指出，逐 bit 方案在这一简单成本模型下可能反而更快，但具体实现还受异常开销、重试次数、计时噪声和 CPU 行为影响，不能只凭候选数量断言所有平台上的最优粒度。

无论使用哪种编码粒度，连续泄露的外层过程相同：选择目标地址，重复瞬态编码与 Reload 直到得到可信结果，保存恢复出的 bit 或 byte，再把目标地址移到下一个位置。已知的文件格式、字符串结构或目标数据结构能够帮助攻击者识别错误结果；针对未知内存则需要更多重复和统计。课程还推测，目标数据已经位于 L1 cache 时更容易在有限 transient window 内取得，而从 RAM 取数可能来不及完成，但同时指出论文观察到的成功与失败并没有一个能够解释所有现象的简单条件，因此这应视为机制层面的合理解释，而不是课程已经证明的充分必要条件。

### 攻击场景与平台边界

在课程描述的旧式 Linux 地址空间中，内核映射存在于每个用户进程的 Page Table，只靠权限位阻止用户态访问；如果内核还直接映射大量物理内存，成功的 Meltdown 可能间接暴露内核 I/O buffer、network buffer 以及其他进程驻留在物理内存中的内容。共享主机上的本地用户、同一云主机上的恶意租户，以及执行不可信插件、JavaScript 或 WebAssembly 的浏览器，都是课程讨论的威胁场景，但其可行性分别取决于页表和 VMM 布局、计时精度、代码执行能力及现有缓解措施。课程明确表示没有确认 JavaScript/WebAssembly 场景的实际可行性，尤其 JavaScript 难以直接获得示例所用的高精度计时，因此这些内容不能写成已经验证的攻击结论。

论文主要报告了当时若干 Intel 微架构上的结果；课程和论文都没有证明所有 Intel、AMD、ARM 或后续处理器具有相同行为。容器通常共享宿主内核，因而其边界与完整虚拟机不同；完整虚拟机还受 guest Page Table、VMM 与二阶段地址翻译约束，攻击是否能越过 guest 边界不能仅凭“运行在云上”判断。现代系统是否易受攻击必须结合具体 CPU 型号、微码、操作系统是否采用 Kernel Page-Table Isolation（KPTI），以及虚拟化配置重新验证。

### 本节结论

完整的 Meltdown 攻击把三个原本分离的机制连接起来：权限失败的 transient load 短暂获得秘密，依赖秘密的 probe-array load 把秘密编码进 cache，异常恢复后的 Flush+Reload 再把 cache 命中转换成攻击者可见的 bit 或 byte。Page Fault 最终发生、寄存器结果被回滚以及 Page Table 权限保持不变，都不足以阻止这条通道，因为真正携带信息的是没有随 architectural state 一同恢复的 microarchitectural state。它同时是一项强依赖平台与统计重试的攻击，成功需要目标映射、易感 CPU、足够的 transient window、可用计时通道和噪声控制；下一节的 Meltdown Fix 将从移除用户页表中的内核映射以及修改 CPU 数据转发行为两方面切断这些前提。

## 22.7 Meltdown Fix

> 章节入口：[MIT 6.S081 中文翻译：22.7 Meltdown Fix](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec22-meltdown-robert/22.7-meltdown-fix)。Lecture 22 的课前阅读是 Lipp 等人的论文 [Meltdown: Reading Kernel Memory from User Space](https://pdos.csail.mit.edu/6.828/2020/readings/meltdown.pdf)。有关 Linux 实际实现细节，可对照内核官方文档 [Page Table Isolation (PTI)](https://www.kernel.org/doc/html/next/x86/pti.html)；本节首先还原课程讲解，再用该文档澄清 Page Table 切换、TLB、cache 与 PCID 的边界。

### 修复目标是让用户态无法翻译内核地址

Meltdown 之所以能破坏操作系统隔离，不是因为用户程序最终获得了读取内核页的体系结构权限，而是因为当时常见的 Page Table 布局把完整内核映射放在每个用户进程的地址空间中，只用 Supervisor 权限位禁止用户态访问。受影响的 CPU 会在权限异常正式提交前让 transient execution 使用被保护的数据，并通过 cache side channel 泄露该数据。因此，软件缓解不必先消除全部 speculative execution；只要用户态 Page Table 根本没有目标内核地址的翻译，攻击者提供的内核虚拟地址就无法沿页表得到目标物理页，Meltdown 的关键 transient load 便失去输入。

论文发表前后迅速部署的方案最初称为 KAISER，进入 Linux 后通常称为 Kernel Page-Table Isolation（KPTI 或 PTI）。KAISER 原本用于降低针对 Kernel Address Space Layout Randomization（KASLR）的侧信道泄露，论文指出它也会显著阻碍 Meltdown；操作系统随后把这种页表隔离作为软件缓解广泛部署。本节的核心安全变化可以概括为：过去是“用户页表能翻译内核地址，但权限检查拒绝访问”，启用 KPTI 后则是“用户态正在使用的页表中没有大部分内核映射，因而目标地址不能被翻译”。这仍需 CPU 正确处理缺页与 TLB 状态，但不再依赖受影响处理器在 transient data use 之前完成 Supervisor 权限检查。

| 运行状态 | 当前 Page Table 的主要内容 | 对 Meltdown 的影响 |
| --- | --- | --- |
| 未启用 KPTI 的用户态 | 用户映射和完整内核映射同时存在，内核页仅由权限位保护 | 受影响 CPU 可能在异常提交前让 transient execution 使用已翻译的内核数据 |
| 启用 KPTI 的用户态 | 用户映射加上进入、退出内核所必需的极小映射 | 大部分内核虚拟地址没有有效翻译，攻击链无法据此读取目标内核页 |
| 启用 KPTI 的内核态 | 完整内核映射，并保留访问当前用户地址空间所需的用户映射 | 内核可以正常执行系统调用、异常和中断处理，但进出内核都要维护页表切换 |

### 两套页表之间需要一座最小的入口桥梁

系统不能简单地从用户 Page Table 删除全部内核内容，因为 `syscall`、interrupt 或 exception 发生时，CPU 首先仍在当前用户 Page Table 下取得入口指令；如果入口代码本身也没有映射，处理器就无从执行切换页表所需的指令。KPTI 因而保留一个很小的 entry/exit mapping，其中包含入口 trampoline 及其所需的 per-CPU entry data、描述符和栈切换资源。它与 xv6 的 trampoline 思路相似：同一小段入口代码在切换前后的地址空间都可执行，先保存最低限度的状态并把 x86 的 `CR3` 改为完整 kernel Page Table，随后才跳转到普通内核代码；返回用户态时则先准备好返回状态，再切回受限 user Page Table。

Linux 的具体映射集合并不等于 xv6 的映射布局。官方 PTI 文档指出，用户页表只保留进入和退出内核所需的最少内核数据，例如 entry/exit code 与 Interrupt Descriptor Table（IDT），相关 per-CPU 区域位于固定虚拟地址；x86 `SYSCALL` 入口使用专门的 trampoline，以减少必须暴露在用户页表中的资源。这里“映射”只表示 CPU 能翻译这些页，并不意味着用户态可以随意读写它们，相应 PTE 仍应具有合适的 Supervisor、read/write 与 execute 权限。

```mermaid
flowchart LR
    U[用户代码<br/>受限 user Page Table] -->|syscall / interrupt / exception| T[最小 entry trampoline<br/>两套页表均映射]
    T -->|写 CR3| K[完整 kernel Page Table]
    K --> H[内核处理系统调用或异常]
    H --> R[exit trampoline<br/>准备返回状态]
    R -->|写 CR3| U
```

这条路径的安全不变量是，切换到完整 kernel Page Table 之前只能访问两套地址空间共同映射的入口资源，而切回 user Page Table 之后不能再执行只存在于完整内核映射中的代码。页表分离也不是把物理内存复制两份：两套 Page Table 是两种虚拟地址翻译视图，用户空间的底层页表与物理页可以共享，差异主要位于内核范围的顶层映射及入口所需的少量结构。

### `CR3` 切换的主要成本在 TLB，而不是清空 L1 data cache

x86 使用 `CR3` 指向当前页表根。没有额外机制时，切换 `CR3` 会使原地址空间的 TLB 翻译失效或不可继续复用，因此一次 system call 需要在进入和退出时各承担一次页表切换，并在随后重新进行部分 page-table walk。Interrupt、exception 和 page fault 也会走类似入口路径，所以 kernel entry/exit 频繁的 workload 更容易感受到 KPTI 成本；纯用户计算占比高、较少进入内核的 workload 受到的整体影响通常较小。

课程页面把页表切换的代价描述为清空 TLB，并进一步说会清空 L1 cache。前半句表达了关键成本，后半句不能当作一般的 x86 体系结构规则：普通 `CR3` 切换主要改变地址翻译上下文，通常不会因此把 L1 data cache 的所有 cache line 逐条清空。数据仍可能留在 cache 中，但缺少可用的地址翻译时，用户态攻击指令不能据此定位并取得内核数据；与此同时，更多 TLB miss、page-table walk、入口代码和工作集变化仍会间接扰动 cache locality。KPTI 的安全性依赖隔离映射与正确失效旧翻译，不依赖每次清洗整个 L1 cache。

Process-Context Identifier（PCID）为 TLB entry 标记地址空间上下文，使多个 Page Table 的翻译能够同时留在 TLB 中。支持 PCID 的处理器可在写 `CR3` 时请求保留不需要失效的 entry，从而降低 user/kernel 两套页表来回切换所造成的全量 TLB flush 成本；Linux 还必须在页表更新、进程切换和安全要求需要时，对相应 user PCID 与 kernel PCID 执行正确的定向失效。PCID 减少的是翻译缓存重建，并不会取消 `CR3` 写入、trampoline、栈与寄存器处理等固定开销，也不表示 TLB entry 永远无需刷新。

| 性能来源 | 为什么出现 | PCID 能否缓解 |
| --- | --- | --- |
| 进入和退出内核时额外写 `CR3` | user/kernel 使用不同页表根 | 不能消除写入和入口路径，只能让切换更便宜 |
| TLB translation 丢失与重新 page-table walk | 两套地址翻译上下文需要隔离，旧翻译不得被错误复用 | 可以保留带不同 PCID 标签的有效 entry，显著减少无条件全量 flush |
| 最小 trampoline、栈切换和额外分支 | 完整内核映射在切换前不可用 | 不能直接消除 |
| 部分 global mapping 复用能力下降 | 大多数内核结构不再同时映射于 user/kernel Page Table | PCID 只能部分缓和 TLB miss，不能恢复已撤销的映射 |

课程引用了当时评估中“大约 5%”的整体影响，并据此说明软件方案很快被接受；这个数字应理解为特定机器与 workload 的经验量级，而非 KPTI 的固定成本。Linux 官方文档同样强调开销随 system call、interrupt 与 context switch 密度变化，因此评价实际系统时必须结合 CPU 是否支持 PCID、内核版本、缓解配置和工作负载，而不能把单一百分比外推到所有场景。

### 硬件修复把权限拒绝提前到数据可用之前

另一条路线是在 CPU 内部修复 Meltdown 的根因。处理器可以在从 L1 cache 或更低层存储取回受保护数据时尽早完成权限检查，在 load 没有通过当前 privilege level 与 Page Table 权限验证时，不把秘密值转发给依赖它的 transient instructions。异常仍可在指令按序 retirement 时以体系结构规定的方式报告，但 speculative/out-of-order execution 无法再用未授权数据选择 probe array 位置，因此 cache covert channel 没有秘密可编码。

课程将 AMD 当时的处理器与较新的 Intel 处理器描述为采用了这种更早的权限检查，并推测早期 Intel 设计延后检查是为了缩短 CPU core 与 L1 cache 之间的关键延迟路径。这里要区分事实与解释：受影响 CPU 上的 Meltdown 行为及硬件修复目标有论文和厂商缓解信息支撑；“省下几个逻辑门或 cycle”是课堂中的设计动机推测，并非页面提供的 Intel 实现证明。硬件是否已经免疫、操作系统是否因此停用 KPTI，也必须由具体 CPU 型号、microcode、内核漏洞枚举和启动策略判断，不能仅凭厂商名称决定。

| 修复路线 | 阻断位置 | 优点 | 边界与代价 |
| --- | --- | --- | --- |
| KPTI/KAISER 软件隔离 | 用户态页表不再翻译大部分内核地址 | 可为既有易受攻击 CPU 部署，无需等待更换硬件 | 增加 kernel entry/exit、TLB 管理与页表维护成本；PCID 只能缓解其中一部分 |
| CPU 提前权限检查 | 未授权 load 的数据不转发给 transient instructions | 从根因阻断这一类 Meltdown 数据流，可避免 KPTI 的主要切换成本 | 结论只适用于实现了相应修复并经系统确认的处理器；不能自动解决 Spectre 等其他 transient-execution attack |

### 修复 Meltdown 不等于恢复对所有微架构隔离的信心

课程最后把 Meltdown 与 Spectre 放在更大的安全问题中讨论。KPTI 针对的是共享 user/kernel address space 与 Meltdown 的越权 transient load，不能普遍阻断利用 branch prediction、共享 cache、网络或磁盘竞争形成的其他 side channel；即使某款 CPU 已从硬件上修复 Meltdown，也不能据此判定所有 speculative-execution vulnerability 均不存在。操作系统仍需依据硬件暴露的 vulnerability status 选择软件缓解，并把同一物理机上的进程、容器与虚拟机共享微架构资源视为需要持续分析的攻击面。

本节由此给出两层结论。对已知 Meltdown 机制，KPTI 用“撤掉翻译”绕过有缺陷的权限检查时序，硬件修复则保证权限失败的数据不会进入 transient data flow，两者都能切断攻击链；从更广的系统设计看，体系结构上不可见的 cache、TLB、predictor 与共享设备状态仍可能承载信息，隔离论证不能只检查最终是否触发 Page Fault，还必须检查执行失败前是否留下可测量的微架构副作用。
