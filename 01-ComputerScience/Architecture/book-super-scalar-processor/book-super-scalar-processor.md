# 《超标量处理器设计》

> 姚永斌《超标量处理器设计》精读索引：按章记录处理器概览、缓存、虚拟存储器、分支预测、指令集体系、指令解码、寄存器重命名、发射、执行与提交，属于现代处理器微架构的完整流水线视角。

这本书按「取指 → 解码 → 重命名 → 发射 → 执行 → 提交」的顺序组织，章节之间存在强制依赖：读发射与执行前应先掌握指令解码和寄存器重命名的数据流含义，读提交前应先理解 ROB 与异常精确性的关系。建议按章序阅读，`book-高性能超标量处理器` 作为全书总览放在最后回看效果更好。

微架构结论通常绑定具体的实现假设（发射宽度、ROB 大小、缓存层次），笔记中的数字与方案属于教材语境，不能直接外推到某一代商用处理器。

## 总览

- [[01-ComputerScience/Architecture/book-super-scalar-processor/book-高性能超标量处理器|高性能超标量处理器]]：全书结构总览
- [[01-ComputerScience/Architecture/book-super-scalar-processor/book-高性能CPU|高性能 CPU]]：相关整理
- [[01-ComputerScience/Architecture/book-super-scalar-processor/book-总结|总结]]：要点归纳

## 分章

- [[01-ComputerScience/Architecture/book-super-scalar-processor/book-ch1-概览|第 1 章 概览]]
- [[01-ComputerScience/Architecture/book-super-scalar-processor/book-ch2-缓存|第 2 章 缓存]]
- [[01-ComputerScience/Architecture/book-super-scalar-processor/book-ch3-虚拟存储器|第 3 章 虚拟存储器]]
- [[01-ComputerScience/Architecture/book-super-scalar-processor/book-ch4-分支预测|第 4 章 分支预测]]
- [[01-ComputerScience/Architecture/book-super-scalar-processor/book-ch5-指令集体系|第 5 章 指令集体系]]
- [[01-ComputerScience/Architecture/book-super-scalar-processor/book-ch6-指令解码|第 6 章 指令解码]]
- [[01-ComputerScience/Architecture/book-super-scalar-processor/book-ch7-寄存器重命名|第 7 章 寄存器重命名]]
- [[01-ComputerScience/Architecture/book-super-scalar-processor/book-ch8-发射|第 8 章 发射]]
- [[01-ComputerScience/Architecture/book-super-scalar-processor/book-ch9-执行|第 9 章 执行]]
- [[01-ComputerScience/Architecture/book-super-scalar-processor/book-ch10-提交|第 10 章 提交]]

## 相关笔记

- [[01-ComputerScience/01-ComputerScience#体系结构|体系结构]]：上层主题入口
- [[01-ComputerScience/Architecture/computer-architecture/computer-architecture|计算机体系结构]]：Hennessy 与 CSAPP 路线
- [[01-ComputerScience/Architecture/book-cs-organization-riscv/README|计算机组成与设计（RISC-V）]]：更基础的组成原理
