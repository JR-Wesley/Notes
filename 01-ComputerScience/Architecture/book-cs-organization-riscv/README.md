# 《计算机组成与设计：硬件／软件接口》RISC-V 版阅读目录

David A. Patterson 与 John L. Hennessy 合著的 *Computer Organization and Design RISC-V Edition: The Hardware/Software Interface*（Morgan Kaufmann，© 2018）从程序员能看到的指令出发，一直追到执行指令的电路、供给数据的存储层次和协作完成任务的多个处理器。以下按本地英文版的原书顺序整理，含正文 6 章、99 个编号小节，以及附录 A–D、49 个编号小节。

[打开原书](../../计算机组成与设计硬件软件接口%28RISC-V版%29%20英文版.pdf#page=1) · [教材与 DDCA 阅读笔记](book-cs-org-riscv.md) · [返回计算机体系结构](../../01-ComputerScience.md#体系结构)

小节标题中的页码沿用书内页标，点击即可定位到本地 PDF 的相应物理页。书中标为在线阅读的内容已有多处嵌入本文件，带有「增补正文」的链接可跳过纸书导语。附录 B–D 位于索引之后。章末折叠表按小节收录原书正文与边栏以蓝色粗体标出的术语，同一概念的缩写和词形尽量合并；附录 C、D 采用普通概念索引；各章黑色粗体强调的机制在正文中说明。

## 正文

| 章节笔记 | 原书章名 | 小节范围 |
| --- | --- | --- |
| [第 1 章　计算机抽象与技术](第01章%20计算机抽象与技术.md) | Computer Abstractions and Technology | 1.1–1.13 |
| [第 2 章　指令：计算机的语言](第02章%20指令与计算机语言.md) | Instructions: Language of the Computer | 2.1–2.22 |
| [第 3 章　计算机算术](第03章%20计算机算术.md) | Arithmetic for Computers | 3.1–3.12 |
| [第 4 章　处理器](第04章%20处理器.md) | The Processor | 4.1–4.17 |
| [第 5 章　利用存储层次兼顾容量与速度](第05章%20利用存储层次兼顾容量与速度.md) | Large and Fast: Exploiting Memory Hierarchy | 5.1–5.19 |
| [第 6 章　从客户端到云端的并行处理器](第06章%20从客户端到云端的并行处理器.md) | Parallel Processors from Client to Cloud | 6.1–6.16 |

## 附录

| 章节笔记 | 原书章名 | 小节范围 |
| --- | --- | --- |
| [附录 A　逻辑设计基础](附录A%20逻辑设计基础.md) | The Basics of Logic Design | A.1–A.14 |
| [附录 B　图形与通用计算 GPU](附录B%20图形与通用计算%20GPU.md) | Graphics and Computing GPUs | B.1–B.11 |
| [附录 C　将控制映射为硬件](附录C%20将控制映射为硬件.md) | Mapping Control to Hardware | C.1–C.7 |
| [附录 D　桌面、服务器与嵌入式 RISC 架构比较](附录D%20桌面、服务器与嵌入式%20RISC%20架构比较.md) | A Survey of RISC Architectures for Desktop, Server, and Embedded Computers | D.1–D.17 |

## 用同一个矩阵乘法读通第 3–6 章

书中连续四章优化同一段双精度矩阵乘加（DGEMM）。第 3.8 节用 AVX 让一条指令并行处理四个双精度数，第 4.12 节展开循环，让多个累加结果独立推进，第 5.15 节把矩阵分块，使调入缓存的数据得到复用，第 6.12 节再把不同输出块分给多个核。比较每一步时要固定矩阵规模和基线。图 6.26 以优化后的单线程版本为基线，较大矩阵用 16 个线程约快 14 倍；图 6.27 中超过 200 倍的数字，则比较了 960 × 960 矩阵的最终并行版本与最初的标量程序。[图 6.26–6.27，原书 547 页](../../计算机组成与设计硬件软件接口%28RISC-V版%29%20英文版.pdf#page=716)

书后另有[索引](../../计算机组成与设计硬件软件接口%28RISC-V版%29%20英文版.pdf#page=832)、[自测题答案](../../计算机组成与设计硬件软件接口%28RISC-V版%29%20英文版.pdf#page=1014)、[术语表](../../计算机组成与设计硬件软件接口%28RISC-V版%29%20英文版.pdf#page=1018)和[延伸阅读书目](../../计算机组成与设计硬件软件接口%28RISC-V版%29%20英文版.pdf#page=1032)，可按主题回查。
