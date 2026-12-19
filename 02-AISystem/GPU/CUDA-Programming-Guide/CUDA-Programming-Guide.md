# CUDA 编程指南

> CUDA C 编程指南精读索引。覆盖执行模型、存储模型、硬件架构、性能优化、异步与流、多 GPU 编程，以及统一内存、计算图、异步屏障、Cluster、Compute Fabric 等高级主题；附性能分析工具（Nsight Compute / NCU）与最佳实践资料。

本目录存在两套并行的成稿，按来源和粒度区分，不要当成互相替代。「新版分章精读」对应较新的 CUDA C++ Programming Guide 逐节整理，编号与官方文档的章—节对应（如 `4.17` 即第 4 章第 17 节），适合按官方目录顺序系统阅读。「早期成稿」是更早按主题聚合的版本，单篇更长、示例更集中，适合按问题查。两套内容在统一内存、异步、多 GPU 等主题上重叠，冲突时以官方文档版本和笔记内的来源说明为准。

阅读建议：先读新版 `1.02-编程模型` 与 `2.03-编写SIMT-Kernel` 建立执行与存储模型，再用早期成稿的 `2-1执行模型`、`2-2存储模型` 加深；性能部分从 `4.01-性能指南` 进入，配合 `NCU-Kernel性能分析方法` 建立测量习惯，不要只看优化结论。

## 新版分章精读

### 前言与基础

- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/00-前言与指南组织|00 前言与指南组织]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/1.01-简介|1.01 简介]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/1.02-编程模型|1.02 编程模型]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/1.03-CUDA平台|1.03 CUDA 平台]]

### 第 2 章 · 编程入门

- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/2.01-CUDA-C++入门|2.01 CUDA C++ 入门]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/2.02-CUDA-Python入门|2.02 CUDA Python 入门]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/2.03-编写SIMT-Kernel|2.03 编写 SIMT Kernel]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/2.04-编写Tile-Kernel|2.04 编写 Tile Kernel]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/2.05-异步执行|2.05 异步执行]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/2.06-统一内存与系统内存|2.06 统一内存与系统内存]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/2.07-NVCC编译器|2.07 NVCC 编译器]]

### 第 3 章 · 高级 API 与能力

- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/3.01-高级CUDA-API与功能|3.01 高级 CUDA API 与功能]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/3.02-高级Kernel编程|3.02 高级 Kernel 编程]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/3.03-CUDA驱动API|3.03 CUDA 驱动 API]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/3.04-多GPU系统编程|3.04 多 GPU 系统编程]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/3.05-CUDA功能概览|3.05 CUDA 功能概览]]

### 第 4 章 · 高级主题

- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.01-统一内存|4.01 统一内存]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.02-CUDA计算图|4.02 CUDA 计算图]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.03-Stream-Ordered内存分配器|4.03 Stream-Ordered 内存分配器]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.04-协作线程组|4.04 协作线程组]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.05-可编程依赖启动与同步|4.05 可编程依赖启动与同步]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.06-绿色上下文|4.06 绿色上下文]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.07-局部性域|4.07 局部性域]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.08-延迟加载|4.08 延迟加载]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.09-错误日志管理|4.09 错误日志管理]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.10-异步屏障|4.10 异步屏障]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.11-流水线|4.11 流水线]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.12-异步数据拷贝|4.12 异步数据拷贝]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.13-工作窃取与Cluster-Launch-Control|4.13 工作窃取与 Cluster Launch Control]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.14-L2-Cache控制|4.14 L2 Cache 控制]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.15-内存同步域|4.15 内存同步域]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.16-进程间通信|4.16 进程间通信]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.17-虚拟内存管理|4.17 虚拟内存管理]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.18-Compute-Fabric传输|4.18 Compute Fabric 传输]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.19-扩展GPU内存|4.19 扩展 GPU 内存]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.20-CUDA动态并行|4.20 CUDA 动态并行]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.22-驱动入口点访问|4.22 驱动入口点访问]]

### 第 5 章 · C++ 语言支持与内存模型

- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/5.04-CUDA-C++语言扩展|5.04 CUDA C++ 语言扩展]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/5.06-设备端可调用API与内建函数|5.06 设备端可调用 API 与内建函数]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/5.07-CUDA-C++内存模型|5.07 CUDA C++ 内存模型]]

## 早期成稿（按主题聚合）

- [[CUDA-basics/0-CUDA|0 CUDA 总览]]
- [[CUDA-basics/1-CUDA简介|1 CUDA 简介]]
- [[CUDA-basics/2-1执行模型|2-1 执行模型]]
- [[CUDA-basics/2-2存储模型|2-2 存储模型]]
- [[硬件架构与算力|3-1 硬件架构]]：含 Hopper 硬件层级、任务映射、驻留资源算例与调度观察
- [[PTX-SASS|3-2 指令集]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/4-实现考量|4 实现考量]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/4-1性能指南|4-1 性能指南]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/4-指令级原语调优|4 指令级原语调优]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/4-性能优化与高级主题|4 性能优化与高级主题]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/最佳实践|4-2 最佳实践]]
- [[NCU-gdb|4-3 分析工具]]
- [[CUDA-basics/3-并发|3 并发与流]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/5-高级主题|5 高级主题]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/7-多GPU编程|7 多 GPU 编程]]
- [[02-AISystem/GPU/CUDA-Programming-Guide/A-编程接口与语言扩展|A 编程接口与语言扩展]]

## 专题与工具

- [[02-AISystem/GPU/CUDA-Programming-Guide/Thread-Block-Cluster|Thread Block Cluster 实践解读]]：启动字段、Cluster 内 DSM 交换示例与规模选择

- [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA线程同步：syncwarp与syncthreads|CUDA 线程同步：syncwarp 与 syncthreads]]：warp 与 block 屏障的原理、区别和用法
- [[02-AISystem/GPU/CUDA-Programming-Guide/NCU-Kernel性能分析方法|NCU Kernel 性能分析方法]]：用 Nsight Compute 定位瓶颈
- [[02-AISystem/GPU/CUDA-Programming-Guide/Nsight-Compute-Profiling-Guide整理|Nsight Compute Profiling Guide 整理]]
- [[cooperative-groups|协作线程组（cooperative groups）]]
- [CUDA 矩阵乘法优化](https://siboehm.com/articles/22/CUDA-MMM)、[优化示例](https://zhuanlan.zhihu.com/p/709427098)、[Triton 示例](https://zhuanlan.zhihu.com/p/5964285807)
- [[02-AISystem/GPU/CUDA-Programming-Guide/best-practices/Professional|Professional 性能实践]]

## 相关笔记

- [[02-AISystem/AI-sys-review#E. 算子、GPU 执行与存储层次|GPU 计算]]：上层主题入口
- [[02-AISystem/GPU/PMPP/PMPP|PMPP]]：并行编程教材路线，可与官方指南对照
- [[02-AISystem/GPU/GPU-arch/GPU-arch|GPU 微架构]]：硬件侧背景
- [[02-AISystem/GPU/Operator/典型算法分析|算子分析]]：把编程模型用于具体算子
