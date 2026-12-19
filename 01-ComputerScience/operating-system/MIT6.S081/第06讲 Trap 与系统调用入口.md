# 第 6 讲 · Trap 与系统调用入口

[[MIT6.S081|返回课程目录]]

- [[#6.1 Trap 机制|6.1 Trap 机制]]
- [[#6.2 Trap 代码执行流程|6.2 Trap 代码执行流程]]
- [[#6.3 ECALL 指令之前的状态|6.3 ECALL 指令之前的状态]]
- [[#6.4 ECALL 指令之后的状态|6.4 ECALL 指令之后的状态]]
- [[#6.5 uservec 函数|6.5 uservec 函数]]
- [[#6.6 usertrap 函数|6.6 usertrap 函数]]
- [[#6.7 usertrapret 函数|6.7 usertrapret 函数]]
- [[#6.8 userret 函数|6.8 userret 函数]]

## 6.1 Trap 机制

> 原页面：[MIT 6.S081 中文翻译：6.1 Trap 机制](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec06-isolation-and-system-call-entry-exit-robert/6.1-trap)。补充说明依据 [RISC-V 特权架构规范：Supervisor-Level ISA](https://docs.riscv.org/reference/isa/priv/supervisor.html)与 [xv6 book：Traps](https://pdos.csail.mit.edu/6.1810/2025/xv6/book-riscv-rev5.pdf)。本节先建立用户态进入内核的整体图景，具体入口指令和 xv6 实现留待后续小节。

### 本页知识点

用户程序执行系统调用、发生异常（例如缺页），或者设备发出中断时，处理器需要把控制权交给内核。这类控制转移统称为 trap。课程以 Shell 调用 `write` 为例：程序原本在 user mode 执行，trap 之后内核要在 supervisor mode 处理请求。由于系统调用和某些异常发生频繁，入口过程既要保证隔离，也要控制开销。

切换前，处理器的状态适合继续执行用户程序：通用寄存器中可能有参数、临时值和栈指针，程序计数器指向用户指令，`satp` 对应当前地址转换设置。课程还点名了几个与 trap 相关的监督模式控制寄存器：`stvec` 给出 trap 入口位置，`sepc` 保存需要恢复的程序位置，`sscratch` 为入口汇编提供临时状态。原页的 `SSRATCH` 是 `sscratch` 的笔误。

进入内核 C 代码前，必须妥善保存用户程序之后还需要的执行状态，取得 supervisor 权限，将地址转换切换到内核使用的页表，并把栈指针转到内核栈，最后才能按内核的调用约定运行 C 函数。尤其对于异步中断，用户程序并未主动准备调用内核；内核处理完毕后，应让程序能够从正确位置继续，并保持应保留的寄存器值。

trap 入口还承担安全边界的职责。用户寄存器里的值可能由不可信程序控制，入口代码必须把它们当作数据保存，不能把未经验证的值直接当作可信的内核栈、页表或跳转目标。与此同时，安全的切换过程只保证了入口边界；`write` 等系统调用的内核实现仍须检查来自用户空间的参数。

### 关键解读

**trap 不是普通的函数调用。** 普通调用发生在既定的执行环境中，遵循调用约定即可；trap 可能在任意用户指令处发生。进入内核时，权限、地址空间、栈和可用寄存器都需要安排，因此不能直接把用户程序的当前栈和寄存器当成内核 C 函数的运行环境。

**权限提升与地址映射是两件事。** supervisor mode 允许操作受限的控制寄存器并访问满足权限检查的监督模式页，但不会使任意物理地址自动可读写。内核访问内存仍要经过当前页表的虚拟地址转换。原页说监督模式不能使用 `PTE_U=1` 的页面，是对本课通常配置的简化叙述；精确行为还取决于 RISC-V 的访问权限规则及 `sstatus.SUM` 等状态，不能将其当作无条件禁令。

**先记住要保存什么，再研究谁来保存。** 本节列的是完成切换所需的状态与目标，并不表示硬件会自动保存全部 32 个通用寄存器、切换页表和栈。后续阅读 trap 入口汇编时，应逐项追踪硬件完成的步骤、软件保存用户寄存器的位置，以及何时开始安全地执行内核 C 代码。

## 6.2 Trap 代码执行流程

> 原页面：[MIT 6.S081 中文翻译：6.2 Trap 代码执行流程](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec06-isolation-and-system-call-entry-exit-robert/6.2-trap-dai-ma-zhi-xing-liu-cheng)。控制流与关键细节对照课程年代的 [2020 xv6 book，第 4 章](https://pdos.csail.mit.edu/6.828/2020/xv6/book-riscv-rev1.pdf)；不同年份的 xv6 函数名和实现可能变化。

### 本页知识点

本页以 Shell 的 `write` 系统调用串起一次完整的用户态到内核态再返回的过程。用户代码看起来是在调用 C 函数 `write`，但系统调用包装代码会执行 RISC-V 的 `ecall`，使处理器进入 supervisor mode，并从事先设置的 trap 入口开始执行。课程把入口、处理和返回概括为以下顺序：

1. `ecall` 后先进入 `trampoline.S` 中的 `uservec` 汇编代码。此时仍使用用户页表，入口汇编保存用户寄存器，准备内核栈与内核页表，然后转入 C 函数 `usertrap`。
2. `trap.c` 中的 `usertrap` 判断 trap 原因。对于系统调用，它调用 `syscall`；`syscall` 根据系统调用编号找到对应的实现，本例是 `sys_write`。实现返回后，`syscall` 将结果留给用户态的返回值寄存器。
3. 控制权回到 `usertrap`，随后由 `usertrapret` 准备返回用户态所需的控制寄存器和状态，再进入 `trampoline.S` 中的 `userret`。后者在汇编中切换回用户页表、恢复用户寄存器，并通过 `sret` 回到用户程序。

原页问答还解释了 `vm.c` 中的函数为何能操作内存：它们是内核代码，在 supervisor mode 下运行，但访问仍以虚拟地址经过当前页表翻译。xv6 的内核页表提供了一些方便的直接映射，使内核虚拟地址对应到目标物理地址；在 `uservec` 切换页表之前，不能假定这些内核映射已经生效。

课程最后借 `read`、`write` 的切换开销引出内存映射文件（memory-mapped file）。文件内容映射到进程地址空间后，程序可通过普通内存访问读取或修改映射区域，某些访问场景可以减少反复调用 `read`、`write` 的成本。不过建立映射、缺页处理和持久化仍涉及内核工作，不能理解为完全绕开系统调用。

### 关键解读

**看清汇编与 C 代码的分工。** `uservec` 必须在尚未建立普通内核 C 运行环境时保存寄存器、换栈和换页表；`usertrap`、`syscall` 才能在准备好的环境中进行分派和处理。返回方向同理，`usertrapret` 先准备控制状态，`userret` 再完成需要汇编精确控制的页表切换与寄存器恢复。

**`syscall` 不直接调用 `usertrapret`。** 原页在流程说明中把这一步写进 `syscall`，但 2020 版 xv6 的实际控制流是 `syscall` 返回 `usertrap`，由 `usertrap` 调用 `usertrapret`。记住这一层返回关系，才能在调试器中正确理解调用栈。

**系统调用从 `ecall` 的下一条指令继续。** trap 时保存的 `sepc` 指向触发 trap 的 `ecall`；xv6 在系统调用路径将保存的用户程序计数器加 4，再为 `sret` 设置返回位置。若直接回到原 `ecall`，就会重复触发同一个系统调用。这是系统调用返回路径的具体要求，不可机械套用到所有异常和中断。

## 6.3 ECALL 指令之前的状态

> 原页面：[MIT 6.S081 中文翻译：6.3 ECALL 指令之前的状态](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec06-isolation-and-system-call-entry-exit-robert/6.3-before-ecall)。本节通过 GDB 和 QEMU 观察 Shell 执行 `write` 时、`ecall` 尚未执行前的处理器状态。

### 本页知识点

Shell 使用 `write(2, "$ ", 2)` 输出提示符。用户态的 `write` 包装函数位于 `usys.S`：它先把系统调用号 `SYS_write`（课程版本中为 16）装入 `a7`，再执行 `ecall`；内核处理结束后，从 `ecall` 后面的 `ret` 继续，最终返回 Shell。这里同时使用了两套约定：`a0`、`a1`、`a2` 依次携带文件描述符、缓冲区地址和字节数，`a7` 携带系统调用号。

课程在 `sh.asm` 中找到 `ecall` 的地址并设置断点。停下后，程序计数器仍指向用户空间中的 `ecall`，通用寄存器仍保存用户程序状态；检查 `a1` 指向的内存，可以看到准备输出的美元符号和空格。此时 `pc`、`sp` 都位于较低的用户虚拟地址，表明处理器尚未进入 trap 入口。

当前 `satp` 对应 Shell 的用户页表。QEMU 的 `info mem` 显示，该页表主要映射 Shell 的代码、数据和栈，还包含靠近虚拟地址顶端的 `TRAPFRAME` 与 `TRAMPOLINE` 页面。两者没有设置 `PTE_U`，所以用户态不能访问；它们却必须出现在用户页表中，因为 trap 刚发生时硬件不会自动换页表，入口代码需要在原页表下先执行并保存状态。

页表项的 `R`、`W`、`X` 表示读、写、执行权限，`U` 控制用户态访问，`A`（Accessed）记录页面是否被访问，`D`（Dirty）记录页面是否被写入。较完整的操作系统可利用 `A`、`D` 判断页面活跃程度及换出时是否需要回写；xv6 本身没有实现这类页面置换策略。

### 关键解读

**断点展示的是切换前的基线。** 在执行 `ecall` 前，寄存器、程序计数器、栈和页表都属于用户进程。下一节观察 `ecall` 后的状态时，应逐项与此基线比较，才能分清硬件自动改变了什么，以及入口汇编还必须完成什么。

**系统调用参数没有被单独复制到特殊硬件区域。** 它们最初只是普通参数寄存器中的值。trap 入口必须先保存寄存器，内核随后才能从 trapframe 中可靠地取得系统调用号和参数；其中的指针仍是用户虚拟地址，内核使用前还必须检查并安全访问。

**高地址映射是 trap 得以启动的桥梁。** 用户页表不包含普通内核代码与数据映射，但包含不可由用户访问的 trampoline 和 trapframe。这样既保持用户与内核的隔离，又让处理器在尚未切换 `satp` 时有一小段可信入口代码和保存状态的空间可用。

## 6.4 ECALL 指令之后的状态

> 原页面：[MIT 6.S081 中文翻译：6.4 ECALL 指令之后的状态](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec06-isolation-and-system-call-entry-exit-robert/6.4-ecall-zhi-ling-zhi-hou-de-zhuang-tai)。硬件状态的补充说明参照 [RISC-V 特权架构规范：Supervisor-Level ISA](https://docs.riscv.org/reference/isa/priv/supervisor.html)。

### 本页知识点

执行 `ecall` 后，程序计数器从低地址的用户指令跳到 `stvec` 指向的高地址，即 xv6 映射的 trampoline 页面；处理器已经进入 supervisor mode，但 `satp` 没有改变，当前仍是 Shell 的用户页表。trampoline 以相同虚拟地址映射进每个用户页表和内核页表，使入口代码既能在切换页表前开始运行，也能在切换后继续执行。

此刻绝大多数通用寄存器仍保存用户程序的数据。入口代码在保存它们之前不能随意覆盖任何寄存器，因此 `uservec` 的第一条关键指令使用 `csrrw` 交换 `a0` 与 `sscratch`：用户的 `a0` 暂存在 `sscratch`，而内核预先放入 `sscratch` 的 trapframe 地址进入 `a0`。这样入口代码获得一个可用的通用寄存器和保存其他状态的目标地址。

课程将 `ecall` 的核心效果概括为：进入 supervisor mode，把触发异常的用户程序计数器写入 `sepc`，并把程序计数器设置为 `stvec` 指定的入口。硬件没有保存全部通用寄存器，没有切换到内核页表，也没有设置内核栈，更没有直接调用内核 C 函数。这些工作随后由 `uservec` 完成。

这种最小硬件机制把策略留给操作系统：某些系统可让用户和内核共享页表，从而避免切换；某些快速路径可能只保存必要寄存器；简单处理也可能暂时不需要内核栈。xv6 选择完整保存用户状态、切换页表和内核栈，是其隔离模型与实现结构的选择。

### 关键解读

**“已进入内核态”不等于“内核运行环境已经就绪”。** `ecall` 后权限已经提高，执行位置也进入受保护的 trampoline，但页表、栈和通用寄存器仍延续用户态状态。只有入口汇编完成保存和切换后，才能安全地调用普通内核 C 代码。

**trampoline 同时解决可达性和隔离问题。** 因为硬件不切换 `satp`，`stvec` 指向的入口必须存在于当前用户页表；其 PTE 又不设置 `PTE_U`，用户态无法执行或修改这段监督模式代码。相同虚拟地址的双重映射保证切换页表时取指地址仍有效。

**原页的“三件事”是教学简化。** 按 RISC-V 特权规范，trap 进入 S-mode 时还会记录原因到 `scause`，按异常类型设置 `stval`，并更新 `sstatus` 中的 `SPP`、`SPIE`、`SIE` 等状态。因此应把原页表述理解为本段调试最关注的三项变化，而不是完整的硬件状态转移清单。

## 6.5 uservec 函数

> 原页面：[MIT 6.S081 中文翻译：6.5 uservec 函数](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec06-isolation-and-system-call-entry-exit-robert/6.5-uservec)。实现细节对照课程使用的 [2020 xv6 book，第 4 章](https://pdos.csail.mit.edu/6.828/2020/xv6/book-riscv-rev1.pdf)；后续版本的 xv6 可能调整函数名、参数和汇编细节。

### 本页知识点

`uservec` 是用户态 trap 进入 xv6 后首先执行的汇编入口。刚开始时仍使用用户页表，所有通用寄存器都保存用户程序状态，内核既没有可随意使用的通用寄存器，也不能依赖用户栈。xv6 通过每进程 trapframe 与 `sscratch` 共同打破这个困局。

内核把每个进程的 trapframe 映射到用户页表中的固定虚拟地址 `TRAPFRAME`，但不设置 `PTE_U`，所以用户代码不能访问。trapframe 一部分槽位用于保存用户寄存器，另一部分由内核预先写入进入内核所需的信息，包括内核页表的 `satp` 值、进程内核栈顶、`usertrap` 地址以及当前 hart 的编号。这使入口代码在尚未切换页表时就能取得可信的内核状态。

进入用户态前，内核让 `sscratch` 保存 trapframe 地址。`uservec` 首先执行 `csrrw a0, sscratch, a0`，交换 `a0` 与 `sscratch`：用户的 `a0` 暂存进 `sscratch`，而 `a0` 获得 trapframe 地址。随后一系列 `sd` 指令以 `a0` 为基址保存用户寄存器，最后再把 `sscratch` 中原来的用户 `a0` 保存到对应槽位。

寄存器保存完成后，`uservec` 从 trapframe 取出 `kernel_sp` 写入 `sp`，取出 hart ID 写入 `tp`，把 `usertrap` 地址和内核页表对应的 `satp` 值装入临时寄存器。接着写 `satp` 切换至内核页表，并按实现需要使用 `sfence.vma` 处理地址转换缓存，最后通过间接跳转进入 `usertrap`。到这里，处理器才拥有内核栈、内核页表和可供 C 代码使用的寄存器环境。

页表切换不会令当前代码失效，因为 trampoline 页面以相同虚拟地址映射到用户页表和内核页表，并指向同一物理页面。程序计数器在切换前后指向同一虚拟地址，取到的仍是同一段 `uservec` 指令，这正是 “trampoline” 名称所表达的过渡作用。

### 关键解读

**trapframe 是受内核控制、但在入口阶段可寻址的桥接区。** 它出现在用户页表中不代表属于用户可访问内存；`PTE_U=0` 阻止用户态访问，而固定映射让 supervisor mode 的入口汇编能在用户页表仍生效时保存上下文。内核不能把寄存器直接压到用户栈，因为用户 `sp` 可能无效、恶意，或者指向内核不了解的语言运行时结构。

**入口所需信息必须在返回用户态前准备好。** 第一次运行用户进程也不例外：机器从内核启动，进入用户态只能经过内核构造好的返回路径。该路径预置 `stvec`、`sscratch` 和 trapframe 中的内核状态，之后执行 `sret`；因此进程第一次触发 trap 时，`uservec` 已具备全部入口条件。

**课程中“交换 `satp` 和 `t1`”是口头简化。** 关键动作是把预先编码好的内核页表值写入 `satp`，旧 `satp` 是否保留在该临时寄存器取决于具体指令与课程版本。阅读源码时应以实际的 CSR 指令以及紧邻的 `sfence.vma` 为准，不要把描述理解成固定的双向交换协议。

## 6.6 usertrap 函数

> 原页面：[MIT 6.S081 中文翻译：6.6 usertrap 函数](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec06-isolation-and-system-call-entry-exit-robert/6.6-usertrap)。本节描述课程所用 2020 版 xv6；新版源码可能把返回准备工作改名为 `prepare_return` 等函数。

### 本页知识点

`uservec` 保存用户寄存器、切换到内核栈和内核页表后，跳入 `trap.c` 中的 `usertrap`。此时普通 C 代码已经可以运行。`usertrap` 的职责有两部分：保存后续仍需保留的硬件状态，以及读取 trap 原因并分派到系统调用、设备中断或异常处理路径。

函数首先把 `stvec` 改为内核 trap 入口 `kernelvec`。这是因为内核处理当前 trap 时仍可能再次发生中断或异常，而此时已经使用内核页表和内核栈，不应重新走面向用户态的 `uservec`。随后 `myproc()` 根据当前 hart 的 `tp` 值找到正在运行的进程，并把 `sepc` 中的用户程序计数器保存进该进程的 trapframe，避免进程切换或后续 trap 覆盖这个每 hart 的控制寄存器。

`scause` 指明 trap 原因。在本页的 `write` 示例中，其值表示来自 U-mode 的环境调用，因此进入系统调用分支。xv6 先检查进程是否已被标记终止，再把 trapframe 中保存的用户程序计数器加 4，使返回位置越过固定长度的 `ecall` 指令；接着在保存完相关控制状态后重新允许中断，并调用 `syscall()`。

`syscall()` 从 trapframe 的 `a7` 槽位取得系统调用号，以它索引系统调用函数表，本例最终调用 `sys_write`。系统调用参数仍在 trapframe 的 `a0`、`a1`、`a2` 等槽位中，对应用户调用时的参数寄存器。实现函数返回后，`syscall()` 把返回值写入 trapframe 的 `a0`；返回用户态时该值被恢复到真实的 `a0`，于是用户程序按照 RISC-V 调用约定获得系统调用结果。

处理结束后，控制权回到 `usertrap`。它再次检查进程是否已被终止，然后进入 `usertrapret`，开始为返回用户态做准备。课程这一节只走系统调用分支；设备中断、缺页或非法操作会根据 `scause` 走不同分支，不能都套用 `sepc += 4`。

### 关键解读

**`stvec` 会随当前执行环境切换。** 用户态运行时，它指向 trampoline 中的 `uservec`；进入内核后，`usertrap` 尽早把它改为 `kernelvec`。这样嵌套 trap 会按“发生时所在的环境”选择入口，避免在内核状态下错误重复用户态入口流程。

**`sepc` 必须从 CPU 寄存器转存到每进程内存。** `sepc` 属于当前 hart，而用户恢复位置属于具体进程。内核可能调度其他进程，新的 trap 会改写同一 hart 的 `sepc`，所以 xv6 用 trapframe 保存该进程自己的恢复位置。

**trapframe 同时连接硬件状态与系统调用 ABI。** 入口汇编把寄存器快照写入 trapframe，C 代码从中读取系统调用号和参数，再把结果写回 `a0` 槽位。返回汇编恢复寄存器后，用户态看到的效果就像普通函数从 `write` 返回，但中间实际经历了权限切换、系统调用分派与受控的用户内存访问。

## 6.7 usertrapret 函数

> 原页面：[MIT 6.S081 中文翻译：6.7 usertrapret 函数](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec06-isolation-and-system-call-entry-exit-robert/6.7-usertrapret)。本节对应课程使用的 2020 版 xv6；新版源码已可能重构为 `prepare_return` 等函数，阅读时应以所用版本为准。

### 本页知识点

`usertrap` 处理完系统调用、异常或中断后，调用 `usertrapret` 准备返回用户态。它首先关闭中断，因为接下来要把 `stvec` 从内核 trap 入口 `kernelvec` 改回 trampoline 中的 `uservec`。在配置转换尚未完成时若发生内核中断，处理器却跳入面向用户态的入口，会在错误的页表、栈和上下文假设下运行，因此这段过渡区必须保持不可中断。

随后函数把 `stvec` 设置为 `uservec`，并为下一次用户态 trap 填充 trapframe 中的入口数据：内核页表的 `satp` 值、当前进程的内核栈顶、`usertrap` 地址以及当前 hart ID。这些字段不是为了本次返回恢复用户寄存器，而是让进程下一次进入 `uservec` 时能够重新建立内核执行环境。

接下来，`usertrapret` 配置 `sstatus`：清除 `SPP`，使之后的 `sret` 返回 U-mode；设置 `SPIE`，使 `sret` 把中断使能状态恢复为开启。它还把此前保存在 trapframe `epc` 字段中的用户程序计数器写回 `sepc`，因为 `sret` 会从 `sepc` 指定的位置恢复执行。

普通内核 C 代码不能在切换为用户页表后继续执行，因为用户页表没有映射一般内核代码。因此函数先计算用户页表对应的 `satp` 值，以及 trampoline 中 `userret` 的虚拟地址，再像调用函数一样进入 `userret`。课程版本把 trapframe 地址和用户 `satp` 值作为参数放入 `a0`、`a1`；余下的页表切换和寄存器恢复由 trampoline 汇编完成。

### 关键解读

**返回路径也在为下一次进入内核做准备。** `kernel_satp`、`kernel_sp`、`kernel_trap` 和 hart ID 在本次 `userret` 中不一定立即使用，但下一次 `uservec` 依赖它们。trap 的进入与返回因此形成一个闭环：返回阶段预置下一次入口需要的可信状态。

**关闭中断保护的是一个配置不一致窗口。** 当 `stvec` 已指向 `uservec`、CPU 却仍在内核态运行时，系统暂时不满足任一完整入口协议。关中断避免异步设备中断落入这个窗口；完成 `sstatus` 配置并执行 `sret` 后，再由硬件按 `SPIE` 恢复用户态的中断使能状态。

**`sepc` 可以在汇编或 C 中保存，但通用寄存器必须先由汇编保存。** 编译后的 C 函数会使用并覆盖通用寄存器，所以 `uservec` 必须在调用 C 代码前保存它们。`sepc` 是控制寄存器，只要在可能被覆盖或进程切换前转存即可；xv6 选择在 `usertrap` 中完成，是实现选择而非硬件强制。

## 6.8 userret 函数

> 原页面：[MIT 6.S081 中文翻译：6.8 userret 函数](https://mit-public-courses-cn-translatio.gitbook.io/mit6-s081/lec06-isolation-and-system-call-entry-exit-robert/6.8-userret)。本节完成 Lec06 的系统调用往返路径，具体寄存器偏移对应课程使用的 xv6 版本。

### 本页知识点

`usertrapret` 配置好控制寄存器并跳入 trampoline 后，`userret` 接管最后的返回工作。它首先把作为参数传入的用户页表值写入 `satp`，并通过 `sfence.vma` 处理地址转换缓存。切换后，普通内核映射不再可用，但 trampoline 在内核页表和用户页表中具有相同的虚拟地址映射，所以当前汇编指令仍能继续执行。

课程版本中，`a0` 保存固定的 trapframe 虚拟地址。`userret` 先从 trapframe 的 `a0` 槽位取出用户应看到的值，并暂存进 `sscratch`。对于本页的 `write` 示例，这个槽位已经被 `syscall()` 改写为返回值 2。随后汇编以 trapframe 为基址，把先前保存的用户寄存器逐一恢复；此时 `a0` 暂时仍要充当 trapframe 指针，所以留到最后处理。

大部分寄存器恢复后，用户的 `sp`、参数寄存器及其他执行状态已经重新出现。最后一条 `csrrw` 交换 `a0` 与 `sscratch`：`a0` 获得系统调用返回值，`sscratch` 再次保存 trapframe 地址，为下一次 trap 的 `uservec` 入口做好准备。这样同一条交换指令在进入和返回方向上形成对称协议。

最后执行 `sret`。此前 `usertrapret` 已把 `sstatus.SPP` 清零、把 `SPIE` 置位，并将恢复地址写入 `sepc`；因此 `sret` 将权限降回 U-mode，把 `sepc` 复制到程序计数器，并按 `SPIE` 恢复中断使能状态。程序从 `ecall` 后面的 `ret` 继续，先返回用户态 `write` 包装函数，再返回 Shell。

### 关键解读

**页表必须在 trampoline 内切换。** 一旦装入用户页表，普通内核 C 代码和内核栈通常无法再按原虚拟地址访问。只有同时映射在两套页表中的 trampoline 可以跨越这一瞬间，继续完成寄存器恢复和 `sret`。

**`a0` 承担了三种连续角色。** 进入系统调用前它是第一个参数；处理期间 trapframe 的 `a0` 槽位被改写为返回值；返回汇编开始时真实 `a0` 又暂作 trapframe 指针。最后与 `sscratch` 交换，才让真实 `a0` 变成用户应收到的返回值，并为下一次入口保留 trapframe 地址。

**`sret` 的效果由预先配置的控制状态决定。** 原页把它概括为返回用户态、跳到 `sepc` 并打开中断；更准确地说，目标权限由 `SPP` 决定，中断状态从 `SPIE` 恢复。`sret` 并不自行判断应该回到哪个进程，也不负责恢复通用寄存器，这些条件都必须由前面的 C 代码和 `userret` 汇编准备好。

本讲展示了完整闭环：`ecall → uservec → usertrap → syscall → usertrapret → userret → sret`。系统调用表面上像普通函数调用，背后却需要硬件与软件共同保存状态、切换权限和地址空间，并始终把用户提供的状态视为不可信数据。
