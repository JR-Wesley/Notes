# 第 1 章　GPU 硬件与计算加速

[全书阅读目录](README.md) · Introduction · [本章原文，第 1 页](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=21)

为什么大量晶体管适合用来并行处理数据？从独立显卡和集成 GPU 的系统位置出发，看一条线程的计算落在哪个核心，数据存在哪里，以及执行控制和搬运数据各要付出什么代价。

## 1.1 计算加速器的设计空间（[原书 1](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=21)）

约 2005 年以后，**Dennard 缩放（Dennard scaling）**所预期的晶体管缩小、功耗密度与频率之间的关系难以维持，继续增加单位面积上的晶体管，已不能自然换来以往幅度的时钟提速。另一个机会是减少完成同一计算所付的代价。作者引述的专用化案例中，用向量硬件分摊取指、译码等成本约能获得一个数量级的能效改善；进一步融合多步运算，使中间值不必反复读写大型寄存器阵列，还能继续降低能耗。文中的约 10 倍和最高约 500 倍都来自特定设计比较，不能作为 GPU 对任意 CPU 的加速倍数。

专用加速器可围绕一种计算的数据流布置硬件，适用面取决于这种计算有多普遍；GPU 的位置则由可编程性和吞吐效率共同决定。其编程模型具有**图灵完备性（Turing completeness）**，可表达的算法范围很广，但只有软件能供给足够并行工作、使大量执行通道保持忙碌时，才有机会兑现这种硬件组织的能效收益。

## 1.2 GPU 硬件基础：从主机提交到显存分区（[原书 2](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=22)）

一个计算任务通常从 CPU 开始：程序准备输入，驱动把核函数、线程规模和数据位置写到 GPU 可读取的地方，再通知设备执行。图 1.1 中，独立 GPU 通过 PCIe 等互连与主机相接，系统内存和显存可以分别选择低延迟和高吞吐技术。Pascal 等系统的**统一内存（Unified Memory）**可由运行时与硬件迁移数据，物理内存仍可能分属两侧；集成 GPU 可以与 CPU 共享同一 DRAM，此时关注点转向共享带宽与私有缓存的一致性。

图 1.2 把设备内部画成若干 **SIMT 核心**，NVIDIA 称为 **SM**，AMD 称为 **CU**。核心用片上暂存存储器支持块内交换，以缓存过滤通向下层的流量，以大量驻留线程覆盖缺失等待；多个显存通道与相应的末级缓存分片由片上网络连接到各核心，共同供给计算带宽。图 1.3 的分析模型假设线程间不共享数据、片外带宽无限，仍可能出现性能低谷：线程多到挤出缓存工作集，却还少到无法掩盖片外延迟。在真实设计中还须计入数据移动的能量。表 1.1 的 45 nm 示例中，一次 32 位整数加法约 0.1 pJ，一次 32 位 DRAM 访问约 640 pJ，相差约 6400 倍，说明增加算术单元和减少访存解决的是不同问题。

## 1.3 GPU 的演化：从图形流水线到通用计算（[原书 6](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=26)）

早期显示卡从字符输出发展出二维和三维加速，主要面向实时游戏、动画绘制与计算机辅助设计。关键转折是原先由硬件固定的变换可以交给程序表达：2001 年的 GeForce 3 提供可编程的顶点与像素**着色器（shader）**。研究者把矩阵存为纹理，用绘制操作驱动着色器做线性代数，随后又用编程工具将这种映射隐藏起来。这条路径证明大批元素可以共享一套计算规则，也暴露了图形接口对通用程序的限制。

GeForce 8 系列进一步允许着色器写任意地址，并提供软件管理的片上暂存区，程序可以显式重用数据、减少片外流量。Fermi 加入对可读写数据的缓存，AMD Fusion 把 CPU 和 GPU 放进同一晶片，动态并行让 GPU 能自己启动后续工作。书中以 Volta 的 Tensor Core 收尾：GPU 获得通用编程接口之后，也可为反复出现的矩阵运算再增加专用硬件。这里的代际描述对应本书出版时的历史。

## 1.4 全书的阅读路线（[原书 7](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=27)）

先从软件承诺的行为向下追踪硬件。第 2 章说明程序员如何表达大量线程，以及内核如何经编译变成设备可执行指令；第 3 章沿指令与寄存器的数据流逐步构造 **SIMT core**，解释它怎样用有限的执行单元维持许多线程，又在哪里为分支和带宽付出代价。第 4 章沿访存请求从核内一级缓存追到内存分区，因为增加计算吞吐后，许多程序会转而受片外带宽限制。最后，第 5 章讨论同时牵涉核心、存储和编程模型的问题。顺着这条路线，同一个内核可以先解释“线程要完成什么”，再解释“哪些线程实际同时推进，数据又在哪里等待”。

> [!abstract]- 按小节回查术语与研究方案
>
> | 小节原页 | 英文检索词（粗体为原书正文的加粗概念或方案名） |
> | --- | --- |
> | [1.1](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=21) | hardware specialization · data movement |
> | [1.2](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=22) | streaming multiprocessor (SM) · compute unit (CU) · memory partition |
> | [1.3](../Aamodt%20等%20-%20General-Purpose%20Graphics%20Processor%20Architecture.pdf#page=26) | programmable shader · unified shader architecture · GPGPU |
