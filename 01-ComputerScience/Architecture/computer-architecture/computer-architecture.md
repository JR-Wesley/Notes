---
category: Book
---

# 计算机体系结构（Computer Architecture）

> 计算机体系结构教材精读索引：Hennessy & Patterson《Computer Architecture: A Quantitative Approach》第 1—7 章与附录 A—G 的阅读笔记，以及 CSAPP 与体系结构课程总结。

两条教材路线并存，定位不同。Hennessy 的书以「量化设计」为主线，每个主题都要求用 benchmark、成本和能耗数据支撑设计选择，适合建立体系结构的研究与工程判断；CSAPP 从程序员视角讲同一台机器，重点是代码如何映射到存储层次、链接、异常控制流与并发，适合补实现直觉。建议先读 CSAPP 建立程序员视角，再用 Hennessy 进入定量分析。

Hennessy 的第 1 章提出定量设计的基本方法与 Amdahl 定律，后面各章都复用它；第 2、3 章（存储层次、指令级并行）是全书的技术核心；第 5、6 章把视角扩展到线程级并行与仓库级计算，正好衔接本库的 AI 系统部分。附录相对独立，可按需查阅，不必顺序通读。

笔记中的性能数字、工艺假设和成本模型属于原书版本语境，不能直接用于当前硬件评估；涉及具体产品时以官方数据为准。

## Hennessy：正文

- [[01-ComputerScience/Architecture/computer-architecture/Hennessy-第1章-Fundamentals-of-Quantitative-Design-and-Analysis-阅读笔记|第 1 章 量化设计与分析基础]]
- [[01-ComputerScience/Architecture/computer-architecture/Hennessy-第2章-Memory-Hierarchy-Design-阅读笔记|第 2 章 存储层次设计]]
- [[01-ComputerScience/Architecture/computer-architecture/Hennessy-第3章-Instruction-Level-Parallelism-阅读笔记|第 3 章 指令级并行]]
- [[01-ComputerScience/Architecture/computer-architecture/Hennessy-第4章-Data-Level-Parallelism-阅读笔记|第 4 章 数据级并行]]
- [[01-ComputerScience/Architecture/computer-architecture/Hennessy-第5章-Thread-Level-Parallelism-阅读笔记|第 5 章 线程级并行]]
- [[01-ComputerScience/Architecture/computer-architecture/Hennessy-第6章-Warehouse-Scale-Computers-阅读笔记|第 6 章 仓库级计算机]]
- [[01-ComputerScience/Architecture/computer-architecture/Hennessy-第7章-Domain-Specific-Architectures-阅读笔记|第 7 章 领域专用体系结构]]

## Hennessy：附录

- [[01-ComputerScience/Architecture/computer-architecture/Hennessy-附录A-Instruction-Set-Principles-阅读笔记|附录 A 指令集原理]]
- [[01-ComputerScience/Architecture/computer-architecture/Hennessy-附录B-Review-of-Memory-Hierarchy-阅读笔记|附录 B 存储层次回顾]]
- [[01-ComputerScience/Architecture/computer-architecture/Hennessy-附录C-Pipelining-阅读笔记|附录 C 流水线]]
- [[01-ComputerScience/Architecture/computer-architecture/Hennessy-附录D-Storage-Systems-阅读笔记|附录 D 存储系统]]
- [[01-ComputerScience/Architecture/computer-architecture/Hennessy-附录E-Embedded-Systems-阅读笔记|附录 E 嵌入式系统]]
- [[01-ComputerScience/Architecture/computer-architecture/Hennessy-附录F-Interconnection-Networks-阅读笔记|附录 F 互连网络]]
- [[01-ComputerScience/Architecture/computer-architecture/Hennessy-附录G-Vector-Processors-阅读笔记|附录 G 向量处理器]]

## 其他教材与总结

- [[01-ComputerScience/Architecture/computer-architecture/CSAPP|CSAPP]]：深入理解计算机系统
- [[01-ComputerScience/Architecture/computer-architecture/Summary|Summary]]：体系结构要点总结

## 相关笔记

- [[01-ComputerScience/01-ComputerScience#体系结构|体系结构]]：上层主题入口
- [[01-ComputerScience/Architecture/book-super-scalar-processor/book-super-scalar-processor|超标量处理器设计]]：微架构实现视角
- [[01-ComputerScience/Architecture/book-cs-organization-riscv/README|计算机组成与设计（RISC-V）]]：更基础的组成原理
- [[01-ComputerScience/system-basics/system-basics|系统基础]]：程序与硬件的接口层
