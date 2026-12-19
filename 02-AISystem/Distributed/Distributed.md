---
tags:
  - AI
  - HPC
---
re
# 分布式系统

> 分布式训练与高性能计算：并行策略（Parallelism）、通信库（NCCL/NVSHMEM/RDMA）、分布式基础与训练框架（Flux/distributed-training），衔接 GPU 集群实践。

## 主题地图

| 子主题 | 内容概述 | 进度 |
| --- | --- | --- |
| [[../Network/RDMA/RDMA\|RDMA]] | 远程直接内存访问 | 进行中 |
| [[02-AISystem/Distributed/NVSHMEM/NVSHMEM\|NVSHMEM]] | GPU 共享内存编程 | 起步 |
| 分布式训练 | [[02-AISystem/Review/llm-distributed-training/LLM分布式训练系统\|LLM 分布式训练系统]]、[[02-AISystem/Review/llm-distributed-training/202606AI框架与分布式体系结构\|AI 框架与分布式体系结构]] | 进行中 |
| Flux | Flux 通信与计算融合 | 进行中 |
| 互联与通信基础 | [[02-AISystem/Distributed/distributed-basics/分布式互联技术总览\|分布式互联技术总览]]、[[02-AISystem/Distributed/distributed-basics/集合通信\|集合通信]]、[[02-AISystem/Distributed/distributed-basics/通信开销计算\|通信开销计算]]、[[02-AISystem/Distributed/distributed-basics/CUDA-IPC-fabric\|CUDA IPC 与 Fabric]] | 进行中 |

## 并行策略

依次阅读[[02-AISystem/Distributed/Parallelism/LLM并行划分基础|并行划分基础]]、[[02-AISystem/Distributed/Parallelism/LLM并行策略|数据、张量与流水线并行]]、[[02-AISystem/Distributed/Parallelism/LLM并行|LLM 并行综合]]、[[02-AISystem/Distributed/Parallelism/LLM推理并行优化的必备知识|推理并行优化]]。

## NCCL

[[02-AISystem/Distributed/NCCL/NCCL-API-使用详解|NCCL API 使用详解]]、[[02-AISystem/Distributed/NCCL/NCCL解读|NCCL 通信库解读]]分别介绍集合通信接口和实现。

## 关键笔记

- [[02-AISystem/Distributed/通信计算融合|通信计算融合]]：通信与计算重叠优化

## 通信优化参考

[ByteDance Comet 与 MoE 通信优化](https://seed.bytedance.com/zh/blog/comet-has-been-deployed-in-large-scale-clusters-saving-millions-of-gpu-hours-moe-communication-optimization-technology-comet-is-now-open-source)。

分布式与通信的代码解读见仓库 `git@github.com:JR-Wesley/Comm.git`。
