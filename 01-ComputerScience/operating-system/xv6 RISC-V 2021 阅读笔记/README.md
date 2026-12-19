# xv6：一个类 Unix 的教学操作系统 · 阅读笔记

本专题对应 Russ Cox、Frans Kaashoek 和 Robert Morris 于 2021 年 9 月 6 日编写的 xv6 讲义。书中的 xv6 以 Unix V6 为设计参照，用 C 和少量汇编在多核 RISC-V 上实现。全书共 10 章，前 9 章有 81 个编号小节，第 10 章是独立的全书总结。[打开原书 PDF](../Cox%20%E7%AD%89%20-%20xv6%20a%20simple,%20Unix-like%20teaching%20operating%20system.pdf)

各节页码可点击，源码文件、符号和行号采用这份讲义所引版本。正文以粗体标出核心概念，用等宽字标出代码标识；有原文强调术语的章节在章末附可展开的术语表。练习节保留原题要考察的机制与阅读提示。

| 章节笔记 | 原书章名 | 阅读时可追踪的问题 |
| --- | --- | --- |
| [第01章 操作系统接口](%E7%AC%AC01%E7%AB%A0%20%E6%93%8D%E4%BD%9C%E7%B3%BB%E7%BB%9F%E6%8E%A5%E5%8F%A3.md) | Operating system interfaces | shell 如何用少量系统调用搭出管道与重定向？ |
| [第02章 操作系统的组织](%E7%AC%AC02%E7%AB%A0%20%E6%93%8D%E4%BD%9C%E7%B3%BB%E7%BB%9F%E7%9A%84%E7%BB%84%E7%BB%87.md) | Operating system organization | 处理器启动后，内核如何进入第一个用户进程？ |
| [第03章 页表](%E7%AC%AC03%E7%AB%A0%20%E9%A1%B5%E8%A1%A8.md) | Page tables | 虚拟地址如何落到物理页，访问权限在哪里检查？ |
| [第04章 陷阱与系统调用](%E7%AC%AC04%E7%AB%A0%20%E9%99%B7%E9%98%B1%E4%B8%8E%E7%B3%BB%E7%BB%9F%E8%B0%83%E7%94%A8.md) | Traps and system calls | 用户执行一次系统调用，寄存器和页表何时切换？ |
| [第05章 中断与设备驱动](%E7%AC%AC05%E7%AB%A0%20%E4%B8%AD%E6%96%AD%E4%B8%8E%E8%AE%BE%E5%A4%87%E9%A9%B1%E5%8A%A8.md) | Interrupts and device drivers | 键盘输入和串口输出怎样接到等候的进程？ |
| [第06章 锁](%E7%AC%AC06%E7%AB%A0%20%E9%94%81.md) | Locking | 锁保护什么不变量，关中断和内存顺序各管什么？ |
| [第07章 调度](%E7%AC%AC07%E7%AB%A0%20%E8%B0%83%E5%BA%A6.md) | Scheduling | 进程怎样让出 CPU 并在条件满足后继续？ |
| [第08章 文件系统](%E7%AC%AC08%E7%AB%A0%20%E6%96%87%E4%BB%B6%E7%B3%BB%E7%BB%9F.md) | File system | 一次写入怎样经过 inode、缓冲缓存和日志？ |
| [第09章 再看并发](%E7%AC%AC09%E7%AB%A0%20%E5%86%8D%E7%9C%8B%E5%B9%B6%E5%8F%91.md) | Concurrency revisited | 哪些条件要靠锁、引用计数或独占所有权维持？ |
| [第10章 总结](%E7%AC%AC10%E7%AB%A0%20%E6%80%BB%E7%BB%93.md) | Summary | 哪些机制可以迁移到另一种操作系统设计？ |

[返回操作系统主题页](../../01-ComputerScience.md#操作系统) · [MIT 6.S081 课程笔记](../MIT6.S081/MIT6.S081.md)
