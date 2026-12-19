# NVSHMEM

> NVSHMEM 与 IBGDA 学习体系：从通用 RDMA 模型出发，经 NVSHMEM 编程语义、GPU 网络路径、IBGDA 实现，到应用与性能测量。目录内 A—E 五模块共用一条因果链，正文与实验分开维护。

入口先读 [[02-AISystem/Distributed/NVSHMEM/00-learning-path|学习路径]]，它按 A→B→C→D→E 规定依赖关系、每课要解决的问题和“能否进入下一节”的判据；下面的清单是同一课程体系的文件索引，按模块分组，便于快速定位某一节正文。

## 学习路径与总览

- [[02-AISystem/Distributed/NVSHMEM/00-learning-path|00 learning path]]：模块划分、推荐顺序、依赖分支与逐课产出
- [[02-AISystem/Distributed/NVSHMEM/reference-nvshmem-overview|reference nvshmem overview]]：NVSHMEM 能力与定位的参考总览

## A · RDMA 使用基础

- [[02-AISystem/Distributed/NVSHMEM/a01-rdma-communication-model|A01 RDMA 通信模型]]：SEND/RECV、WRITE、READ、WRITE WITH IMM 的双方动作与时序
- [[02-AISystem/Distributed/NVSHMEM/a02-rdma-resources-and-memory-registration|A02 资源、内存注册与建连]]：PD、MR、key、QP 状态机与 RDMA CM
- [[02-AISystem/Distributed/NVSHMEM/a03-rdma-requests-and-buffer-protocol|A03 请求、完成与缓冲区协议]]：WR/SGE→WQE→CQE 与 buffer 所有权
- [[02-AISystem/Distributed/NVSHMEM/a04-rping-full-rdma-flow|A04 rping 全流程]]：把 CM、控制消息、READ/WRITE、CQ 连成闭环

## B · NVSHMEM 编程

- [[02-AISystem/Distributed/NVSHMEM/b00-nvshmem-programming-model|B00 编程模型]]：PE、PGAS、Team 与 host/on-stream/device API 分域
- [[02-AISystem/Distributed/NVSHMEM/b01-symmetric-objects-and-remote-addressing|B01 对称对象与远端寻址]]：对称约束、collective allocation 与 UVA
- [[02-AISystem/Distributed/NVSHMEM/b02-completeness-ordering-and-visibility|B02 完成、排序与可见性]]：blocking/NBI、fence、quiet、signal 的契约
- [[02-AISystem/Distributed/NVSHMEM/b03-cuda-execution-and-cooperation|B03 CUDA 执行与协作]]：线程组参与、stream 依赖与 forward progress
- [[02-AISystem/Distributed/NVSHMEM/b04-data-publishing-and-buffer-ownership|B04 发布、所有权与有界流水]]：单槽/双槽/K 槽状态机与背压
- [[02-AISystem/Distributed/NVSHMEM/b05-atomic-operations-and-distributed-coordination|B05 原子操作与分布式协调]]：fetching AMO、ticket、allocator 与 ABA
- [[02-AISystem/Distributed/NVSHMEM/b06-teams-and-collective-communication|B06 Team 与集合通信]]：split/destroy 生命周期与 collective 匹配

## C · GPU 网络路径

- [[02-AISystem/Distributed/NVSHMEM/c00-runtime-initialization-and-control-plane|C00 初始化与控制面]]：bootstrap、heap 注册、transport setup 的生命周期
- [[02-AISystem/Distributed/NVSHMEM/c01-host-rdma-to-gpudirect-and-ibgda|C01 Host RDMA、GDR 与 IBGDA]]：API caller、data mover、work submitter 三轴
- [[02-AISystem/Distributed/NVSHMEM/c02-transport-verification-and-topology|C02 Transport 与拓扑核验]]：用五层证据确认实际 transport

## D · IBGDA 实现

- [[02-AISystem/Distributed/NVSHMEM/d00-ibgda-implementation-overview|D00 IBGDA 实现总览]]：固定源码入口与整体结构
- [[02-AISystem/Distributed/NVSHMEM/d01-ibgda-request-lifecycle|D01 IBGDA 请求生命周期]]：从 API 到 NIC work construction
- [[02-AISystem/Distributed/NVSHMEM/d02-ibgda-concurrency-and-queue-management|D02 IBGDA 并发与队列管理]]：reservation、publication、reclamation
- [[02-AISystem/Distributed/NVSHMEM/d03-ibgda-rc-dc-and-resource-management|D03 IBGDA RC/DC 与资源管理]]：endpoint 类型与资源规模
- [[02-AISystem/Distributed/NVSHMEM/d04-ibgda-atomics-signals-and-ordering|D04 IBGDA 原子、signal 与排序]]：AMO 与 signal 的实现收口

## E · 应用与性能

- [[02-AISystem/Distributed/NVSHMEM/e01-performance-measurement-and-tuning|E01 性能测量与调优]]：latency、bandwidth、message rate 的可复现测量
- [[02-AISystem/Distributed/NVSHMEM/e02-halo-and-moe-communication|E02 Halo 与 MoE 通信]]：规则/稀疏数据交换
- [[02-AISystem/Distributed/NVSHMEM/e03-persistent-kernels-graph-and-work-queues|E03 持久化 Kernel、Graph 与工作队列]]：动态任务系统

## 官方文档与实验

- [[02-AISystem/Distributed/NVSHMEM/official-docs/r03-usage-memory-model-and-consistency|官方文档 · 用法、内存模型与一致性]]
- [[02-AISystem/Distributed/NVSHMEM/official-docs/r04-execution-model-and-progress|官方文档 · 执行模型与进度]]
- [[02-AISystem/Distributed/NVSHMEM/official-docs/r05-using-nvshmem|官方文档 · 使用 NVSHMEM]]
- [[02-AISystem/Distributed/NVSHMEM/experiments/experiment-b01-symmetric-addressing-and-put|实验 B01 · 对称寻址与 put]]

## 相关笔记

- [[02-AISystem/Distributed/Distributed|分布式]]：上层主题入口
- [[02-AISystem/Distributed/Distributed#NCCL|NCCL]]：同为 GPU 集合通信，可与 NVSHMEM 的 one-sided 语义对照
- [[02-AISystem/cluster-and-hardware/10-NVLink与NVSwitch、RDMA、NUMA和NCCL：从拓扑到通信路径|NVLink/NVSwitch、RDMA、NUMA 与 NCCL]]：物理拓扑与选路背景
