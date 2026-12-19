# Tensor Core

> Tensor Core 原理与编程：MMA 指令、CUDA 张量支持与 CuTe 库。

## 主题地图

| 子主题 | 内容概述 | 进度 |
| --- | --- | --- |
| CuTe 与 CUTLASS | [[02-AISystem/GPU/tensor-core/CuTe/Overview\|CuTe 总览]]、[[02-AISystem/GPU/tensor-core/CuTe/Layout\|布局抽象]]、[[02-AISystem/GPU/tensor-core/CuTe/Lib/Overview\|库概览]]、[[02-AISystem/GPU/tensor-core/CuTe/cutlass概述\|CUTLASS 概述]]、[[02-AISystem/GPU/tensor-core/CuTe/cutlass与GEMM\|CUTLASS 与 GEMM]] | 进行中 |

## 关键笔记

- [[02-AISystem/GPU/tensor-core/MMA|MMA]]：矩阵乘加指令
- [[02-AISystem/GPU/tensor-core/CUDA-tensor-support|CUDA-tensor-support]]：CUDA 张量支持
- 异步访存可从[基础优化与双缓冲](https://zhuanlan.zhihu.com/p/1893610021461402746)读到[cp.async](https://zhuanlan.zhihu.com/p/1904236341904009066)。
