---
tags: 
- AI
---

# AI 系统

> AI 基础设施与系统软件领域：覆盖 GPU/硬件、并行与分布式训练、推理优化、AI 编译器、主流框架（Megatron/PyTorch/vLLM/llama.cpp）及大模型算法基础。以系统视角串联从芯片到模型部署的全栈知识。

## 主题地图

| 子主题 | 内容概述 | 进度 |
| --- | --- | --- |
| AI 编译器 | [[02-AISystem/AI-compiler/ai编译器\|AI 编译器概述]]、[[02-AISystem/AI-compiler/LLVM\|LLVM]]、[[02-AISystem/AI-compiler/TVM\|TVM]] | 起步 |
| [[AI-sys-review\|AISysReview]] | AI 系统综述：openMLsys、Sys4AI、ZOMI infra、LLM 分布式训练系统 | 进行中 |
| [[02-AISystem/algorithm-and-model/algorithm-and-model\|AlgorithmAndModel]] | 算法与模型：机器学习基础、矩阵论、LLM/MoE/RL 模型侧知识 | 进行中 |
| [[02-AISystem/cluster-and-hardware/cluster-and-hardware\|ClusterAndHardware]] | 集群与硬件：AI 芯片、半导体工艺、单机拓扑、集群架构 | 进行中 |
| [[02-AISystem/Distributed/Distributed\|Distributed]] | 分布式：NCCL、NVSHMEM、并行策略、RDMA、分布式训练 | 进行中 |
| [[02-AISystem/AI-sys-review#E. 算子、GPU 执行与存储层次\|GPU]] | GPU 体系：[[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide\|CUDA 编程指南]]、[[02-AISystem/GPU/GPU-arch/GPU-arch\|GPU 架构]]、[[02-AISystem/GPU/ISA/ISA\|ISA]]、[[02-AISystem/GPU/tensor-core/tensor-core\|Tensor Core]]、[[02-AISystem/GPU/PMPP/PMPP\|PMPP]] | 进行中 |
| GPU 算子 | [[02-AISystem/GPU/Operator/典型算法分析\|典型算法分析]]、[[02-AISystem/GPU/Operator/性能分析\|性能分析]] | — |
| [[Acceleration/Acceleration\|Inference]] | 推理：Attention/kv-cache、量化、推理加速方法论、解码 | 进行中 |
| 求职面试 | [[02-AISystem/job-interview/AI-sys-知识体系\|AI 系统知识体系]]、[[02-AISystem/job-interview/行业现状\|行业现状]]、[[02-AISystem/job-interview/面试与八股\|面试与八股]] | 进行中 |

## 关键笔记

- [[02-AISystem/Network/DOCA|DOCA：BlueField、ConnectX 与 GPU 网络编程]]：从 Framework、部署位置与 SDK 模型进入网络加速专题，再衔接 RDMA 和 GPU 通信
- [[02-AISystem/AI-sys-review|AI System 知识体系与项目导航]]：AI 系统知识全景与项目入口
- [[02-AISystem/Review/Machine-Learning-Systems-Vol2/00-全书导读与章节索引|Machine Learning Systems at Scale 全书导读]]：以 Fleet 为对象的规模化系统视角，覆盖计算、网络、存储、训练、推理与运维治理
- [[02-AISystem/cluster-and-hardware/cluster-and-hardware|集群与硬件]]：GPU 服务器从物理硬件到 Linux 设备系统的分级主线
- [[02-AISystem/Distributed/NVSHMEM/NVSHMEM|NVSHMEM]]：GPU 一侧的 RDMA 与 IBGDA 学习体系

## 学习路径

1. [[02-AISystem/AI-sys-review#E. 算子、GPU 执行与存储层次|GPU]] 建立硬件与并行基础
2. [[02-AISystem/Distributed/Distributed|Distributed]]（NCCL/并行策略）
3. [[Acceleration/Acceleration|Inference]] → [[02-AISystem/AI-compiler/ai编译器|AI 编译器]] 覆盖推理与编译优化
4. 配合 [[02-AISystem/algorithm-and-model/algorithm-and-model|AlgorithmAndModel]] 补齐模型侧知识
