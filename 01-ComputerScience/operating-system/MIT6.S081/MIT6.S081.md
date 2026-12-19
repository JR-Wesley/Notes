# MIT 6.S081：Operating System Engineering

> MIT 6.S081 课程笔记索引。以 xv6-riscv 为阅读对象，按课程顺序记录操作系统接口、地址空间、Trap、中断与驱动、并发与锁、线程切换、文件系统与日志、虚拟内存应用，以及微内核、虚拟机、高级语言实现 OS、网络、Meltdown 与 RCU 等专题。

这门课的主线不是把 xv6 的每个函数逐行读完，而是沿着「用户程序发出请求 → 内核接管 → 权限与地址空间切换 → 内核数据结构被修改 → 控制权交回」这条路径反复走，每一讲替换其中一个环节。第 1、3、4、6 讲建立接口、隔离与地址空间的基本坐标；第 5 讲补上读内核代码所需的 RISC-V 汇编与 C 语言细节；第 8、9 讲把内存与设备纳入同一套 Trap 机制；第 10、11、13 讲处理并发与调度；第 14—16 讲从文件系统过渡到崩溃恢复与日志；第 17—23 讲是相对独立的专题，可以按兴趣跳读。

阅读时建议对照固定版本的 xv6-riscv 源码确认符号名与调用关系，笔记中的结论属于课程语境下的实现事实，不等于所有类 Unix 内核的通用设计。

## 第一部分：接口、隔离与地址空间

- [[01-ComputerScience/operating-system/MIT6.S081/第01讲 操作系统接口|第 1 讲 · 操作系统接口]]
- [[01-ComputerScience/operating-system/MIT6.S081/第03讲 隔离、防御与 xv6 启动|第 3 讲 · 隔离、防御与 xv6 启动]]
- [[01-ComputerScience/operating-system/MIT6.S081/第04讲 页表与地址空间|第 4 讲 · 页表与地址空间]]
- [[01-ComputerScience/operating-system/MIT6.S081/第05讲 读内核所需的汇编与 C 语言|第 5 讲 · 读内核所需的汇编与 C 语言]]
- [[01-ComputerScience/operating-system/MIT6.S081/第06讲 Trap 与系统调用入口|第 6 讲 · Trap 与系统调用入口]]

## 第二部分：内存、设备与并发

- [[01-ComputerScience/operating-system/MIT6.S081/第08讲 缺页异常与按需分页|第 8 讲 · 缺页异常与按需分页]]
- [[01-ComputerScience/operating-system/MIT6.S081/第09讲 中断与设备驱动|第 9 讲 · 中断与设备驱动]]
- [[01-ComputerScience/operating-system/MIT6.S081/第10讲 多核与锁|第 10 讲 · 多核与锁]]
- [[01-ComputerScience/operating-system/MIT6.S081/第11讲 线程切换与调度|第 11 讲 · 线程切换与调度]]
- [[01-ComputerScience/operating-system/MIT6.S081/第13讲 Sleep、Wakeup 与进程退出|第 13 讲 · Sleep/Wakeup 与进程退出]]

## 第三部分：文件系统、崩溃与日志

- [[01-ComputerScience/operating-system/MIT6.S081/第14讲 文件系统|第 14 讲 · 文件系统]]
- [[01-ComputerScience/operating-system/MIT6.S081/第15讲 文件系统崩溃与日志|第 15 讲 · 文件系统崩溃与日志]]
- [[01-ComputerScience/operating-system/MIT6.S081/第16讲 ext3 日志|第 16 讲 · ext3 日志]]

## 第四部分：专题

- [[01-ComputerScience/operating-system/MIT6.S081/第17讲 虚拟内存的高级应用|第 17 讲 · 虚拟内存的高级应用]]
- [[01-ComputerScience/operating-system/MIT6.S081/第18讲 微内核|第 18 讲 · 微内核]]
- [[01-ComputerScience/operating-system/MIT6.S081/第19讲 虚拟机|第 19 讲 · 虚拟机]]
- [[01-ComputerScience/operating-system/MIT6.S081/第20讲 用高级语言实现操作系统|第 20 讲 · 用高级语言实现操作系统]]
- [[01-ComputerScience/operating-system/MIT6.S081/第21讲 网络|第 21 讲 · 网络]]
- [[01-ComputerScience/operating-system/MIT6.S081/第22讲 Meltdown 与侧信道|第 22 讲 · Meltdown 与侧信道]]
- [[01-ComputerScience/operating-system/MIT6.S081/第23讲 RCU|第 23 讲 · RCU]]

## 相关笔记

- [[01-ComputerScience/01-ComputerScience#操作系统|操作系统]]：本目录的领域入口
- [[01-ComputerScience/operating-system/OSTEP/OSTEP|OSTEP]]：另一条操作系统教材路线，可按概念互相对照
- [[01-ComputerScience/operating-system/操作系统核心|操作系统核心]]、[[01-ComputerScience/operating-system/进程与线程|进程与线程]]、[[01-ComputerScience/operating-system/虚拟内存|虚拟内存]]：课程之外的概念梳理与面试向总结
