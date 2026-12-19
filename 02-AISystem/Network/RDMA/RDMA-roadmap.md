
# RDMA 系统知识体系：从服务器数据路径到 GPU 集群通信

RDMA（Remote Direct Memory Access）不应简单理解成一种“更快的网络协议”，而应理解为一套围绕**设备直接访问内存、用户态向硬件提交通信工作，以及跨机器进行远端内存操作**建立起来的通信执行体系。它把服务器硬件、PCIe、DMA、虚拟内存、Linux RDMA 子系统、RNIC、InfiniBand/RoCE，以及 UCX、MPI、NCCL 等上层通信系统连接到了一条统一的数据路径上。

掌握 RDMA 最重要的不是记忆大量 API，而是始终沿着一条主线思考：

**应用定义通信意图 → verbs/通信库构造操作 → QP/WQE 描述硬件工作 → RNIC 通过 DMA 访问注册内存 → InfiniBand/RoCE 跨机传输 → 对端 RNIC 访问目标内存 → CQ 返回完成状态。**

后面的所有概念，实际上都可以放回这条路径中理解。

## 一、RDMA 在完整计算机系统中的位置

RDMA 横跨多个抽象层次。最上层是 NCCL、MPI、NVSHMEM、数据库和分布式存储等应用，它们关心 collective、message passing、RMA 等通信语义；UCX 等通信中间件负责把这些高级语义映射到具体 transport；`libibverbs`、`librdmacm` 和 rdma-core 暴露用户态 RDMA 能力；QP、CQ、MR、WR、WQE 等对象描述真正提交给 RNIC 的资源与工作；底层则是 RNIC、PCIe、DRAM、GPU、NUMA 与 InfiniBand/RoCE Fabric。

| 层次 | 典型组件 | 核心问题 |
|---|---|---|
| 分布式应用 | NCCL、MPI、NVSHMEM、存储系统 | 应用需要什么通信语义 |
| 通信中间件 | UCX/UCP、MPI Runtime、NCCL Network | 如何选择协议与传输路径 |
| 用户态 RDMA | libibverbs、librdmacm、rdma-core | 如何控制 RDMA 设备 |
| RDMA 资源/执行模型 | PD、MR、QP、CQ、WR、WQE、SGE | 如何描述通信资源和工作 |
| Transport | RC、UD、DC/XRC 等 | 可靠性、顺序、连接状态如何保证 |
| 网络承载 | InfiniBand、RoCE、iWARP | RDMA packet 如何跨机器传输 |
| 设备 | RNIC/HCA、driver、firmware | 谁执行 DMA、队列和网络协议 |
| 服务器硬件 | CPU、DRAM、PCIe、GPU、IOMMU、NUMA | 数据到底在哪里、怎样移动 |

因此需要首先建立几个概念边界：**RDMA 是通信执行与远端内存访问机制；InfiniBand、RoCE、iWARP 是承载 RDMA 的网络技术；verbs 是控制 RDMA 资源和操作的编程模型；QP/MR/CQ 是 verbs 中的资源对象；RNIC/HCA 是执行这些操作的硬件；UCX、MPI、NCCL 位于其上，提供更高层通信抽象。**

---

## 二、数据路径基础：DMA、Kernel Bypass、Zero-copy 与 Memory Registration

RDMA 的性能来源不能简单概括为“绕过 CPU”。更准确地说，它重新划分了 CPU、操作系统和设备在通信数据路径中的职责。

传统 socket/TCP 模型中，应用通过 system call 进入内核，数据经过 socket/TCP/IP 协议栈和 NIC；RDMA 则允许应用准备好通信资源以后，从用户态直接向 RNIC 队列提交工作。Linux 官方文档明确区分了 slow path 与 fast path：资源管理等慢路径仍通过 `/dev/infiniband/uverbsN` 进入内核，而高速数据路径通常可以直接访问映射到用户态的硬件寄存器，从而避免每次通信都发生系统调用和 context switch。

这一机制建立在四个相互关联但含义不同的基础之上：

| 机制 | 回答的问题 | 在 RDMA 中的作用 |
|---|---|---|
| DMA | 谁负责搬数据 | RNIC 直接访问 host/GPU memory |
| Kernel bypass | 提交通信是否每次进入内核 | fast path 可直接向硬件队列提交 |
| Zero-copy | 是否需要额外 CPU memcpy | 尽量直接使用应用最终 buffer |
| Memory Registration | RNIC 为什么有权访问该内存 | 建立地址映射、权限和 key |

其中 DMA 是最底层的基础。CPU 使用的是虚拟地址，而 PCIe 设备真正执行 DMA 时使用的是 DMA address；在存在 IOMMU 的系统中，这个 DMA address 还可能需要经过 IOMMU 转换才能映射到真正的物理页。Linux DMA Mapping Guide 对 CPU virtual address、physical address 和 DMA address 之间的关系给出了非常清晰的解释。

RDMA 在此基础上增加了 Memory Registration。普通 `malloc()` 得到的虚拟地址并不能天然交给 RNIC 任意 DMA；应用需要把 buffer 注册成 Memory Region，从而建立设备能够使用的映射和访问权限。MR 通常包含地址范围、访问权限以及 `lkey/rkey`：`lkey` 用于验证本地 DMA，`rkey` 则授权远端 RDMA Read/Write。`ibv_reg_mr()` 正是 libibverbs 中建立 MR 的基本接口。

因此可以把这一层压缩成一条非常重要的地址链：

**Application VA → Memory Registration → pinned/mapped pages → DMA/IOVA → MR → lkey/rkey → RNIC DMA。**

理解这条链以后，MR registration cost、registration cache、IOMMU、GPUDirect RDMA 等概念才能自然连接起来。

---

## 三、verbs 的资源模型与硬件执行模型

verbs 是理解 RDMA 的核心编程模型。它不是网络协议，而是一组用于创建资源、描述通信操作并驱动 RDMA 硬件的用户态接口。Linux 的 `libibverbs` 是主要实现，其官方文档将它描述为用户程序直接访问 RDMA hardware 的设备无关 API。

核心对象可以组织成两个模型。

首先是**资源模型**：

**Device → Context → Protection Domain → {Memory Region, Queue Pair} → Completion Queue。**

Context 表示打开的 RDMA device；PD 提供资源隔离和访问边界；MR 描述能够被设备访问的注册内存；QP 是通信执行上下文，内部包含 Send Queue 和 Receive Queue；CQ 保存操作完成后的 CQE。

其次是**执行模型**：

**Application operation → WR → SGE/opcode/address/key → WQE → SQ/RQ → Doorbell → RNIC → CQE。**

WR（Work Request）是软件 API 看到的请求；WQE（Work Queue Element）更接近 RNIC 实际消费的硬件描述符；SGE 描述 `address + length + lkey` 形式的内存片段，因此一个 WR 可以直接引用多个非连续 buffer，从而实现 scatter/gather；Doorbell 则负责通知 NIC 队列中已经出现新的工作。

QP 不只是两个队列，它还是 RNIC 保存 transport state 的重要上下文。例如典型 RC QP 会经历 `RESET → INIT → RTR → RTS` 状态转换，同时维护 remote QP、packet sequence、path 和 retry 等连接状态。理解 QP 的重点因此不是背状态名称，而是意识到：**QP 是把资源、连接状态和硬件执行队列绑定在一起的基本单位。**

---

## 四、通信语义：Send/Recv 与 RDMA Read/Write

RDMA 最重要的语义边界，是 two-sided message passing 与 one-sided remote memory access。

| 维度 | Send/Recv | RDMA Write | RDMA Read |
|---|---|---|---|
| 模型 | Two-sided | One-sided | One-sided |
| Receive WQE | 需要 | 不需要 | 不需要 |
| remote address/rkey | 应用通常无需直接指定 | 需要 | 需要 |
| 数据方向 | Sender → Receiver | Local → Remote | Remote → Local |
| 控制权 | 接收方预先准备 buffer | 写入方控制 | 读取方控制 |
| 常见用途 | 消息、RPC、通知 | 数据发布、大块传输 | 拉取远端数据 |

Send/Recv 要求接收方提前 post receive buffer，因此接收方决定数据允许进入哪些 buffer；RDMA Write 则允许发送方在已经获得 `remote address + rkey` 后直接写入远端授权内存；RDMA Read 同理，由本地 RNIC 主动读取远端内存。

一次典型 RDMA Write 可以归纳为：远端首先注册 MR，并通过控制面把 address、rkey、length 传给发起方；本地创建包含 local SGE、remote address、rkey 和 opcode 的 WR，提交到 QP Send Queue；RNIC 验证 local lkey 后 DMA Read 本地内存，经网络发送给对端 RNIC；对端验证 rkey/address，再 DMA Write 到远端内存。

这里必须把**数据移动**和**应用同步**分开。普通 RDMA Write 可以完成远端数据写入，但不会自动产生一条让远端软件知道“新数据已经到达”的消息。因此实际系统还需要 Write with Immediate、额外 Send、flag/sequence number、producer/consumer index 等同步协议。

这正是设计 RDMA 系统时非常重要的原则：

**RDMA 提供高效的数据移动原语，但不会替应用设计并发和同步协议。**

---

## 五、Transport 与网络承载：RC、InfiniBand 和 RoCE

verbs operation 必须运行在某种 transport 语义之上。入门阶段最重要的是 RC（Reliable Connected），因为它提供可靠、有序的连接式通信，并支持常见的 RDMA Read/Write。UD 是无连接 datagram 模型，而 XRC、DC 等机制主要解决超大规模通信中 per-QP 状态和连接扩展问题。

这一层又不能与网络承载混淆。InfiniBand 是从体系结构上原生面向高性能计算和 RDMA 的 Fabric；RoCE 则在 Ethernet 上承载 RDMA，其中现代数据中心主要使用可路由的 RoCEv2；iWARP 则建立在 TCP/IP 之上。

对于 AI Infra，RoCE 最重要的问题已经不只是 verbs，而是整个 Ethernet Fabric 的拥塞行为。PFC、ECN、QoS、buffer、ECMP、incast 和拥塞控制都会影响最终通信表现；例如 NVIDIA 的 Cumulus Linux 文档明确把 ECN 与 RoCE 部署结合起来，用交换机标记 congestion，再由端系统响应拥塞。

所以这一层应该形成的模型是：

**RDMA operation → transport reliability/state → IB/RoCE packets → switch fabric → congestion/routing → remote RNIC。**

---

## 六、Linux RDMA 软件栈与控制面

Linux 中真正看到的软件路径可以概括为：

**Application → MPI/NCCL/UCX/custom application → libibverbs/librdmacm → rdma-core/Linux RDMA subsystem → vendor driver → RNIC firmware/hardware。**

`rdma-core` 是 Linux RDMA 用户态基础设施，包含 `libibverbs`、`librdmacm`、provider 和大量相关工具。

其中 verbs 和 RDMA CM 应当明确区分：verbs 负责 PD、MR、QP、CQ 以及数据操作；RDMA CM 负责 address resolution、route resolution、connection establishment 等连接控制问题。`librdmacm` 同时提供部分 verbs 的便利封装，但其核心价值仍然是 connection management。

因此一个真实系统完全可以采用 **TCP/RDMA CM 作为 control plane，而 RDMA 作为 data plane**。理解这一点以后，就不会再把“使用 TCP 建连”和“使用 RDMA 传输数据”错误地看成互斥方案。

---

## 七、从 RDMA 到 GPU、UCX 与 NCCL

进入现代 GPU 集群后，RDMA 数据路径还必须与 GPU memory 和 PCIe topology 结合。

普通路径可能需要 `GPU HBM → Host DRAM → RNIC`，而 GPUDirect RDMA 允许支持的 NIC 通过 PCIe peer-to-peer 能力直接访问 GPU memory，从而形成 `GPU HBM ↔ RNIC ↔ Network ↔ RNIC ↔ GPU HBM` 的数据路径。NVIDIA 官方 GPUDirect RDMA 文档明确说明，该机制利用 PCIe 让 GPU 与第三方设备直接交换数据，而且 GPU 与 NIC 的 PCIe root-complex 关系会直接影响可用性和性能。

因此 GPU-RDMA 性能不能只看 NIC 速率，还必须考虑 GPU/NIC locality、PCIe Switch、Root Complex、NUMA、IOMMU、peer access 等拓扑因素。`nvidia-smi topo -m`、`lspci -tv`、`numactl -H` 和 `ibdev2netdev` 实际上是在观察同一条数据路径的不同部分。

UCX 位于这一底层能力之上。UCX 官方将 UCT 定位为低层 transport abstraction，负责以很低的软件开销暴露 RDMA、shared memory、CUDA 等硬件能力；UCP 则在 UCT 之上实现 tag matching、RMA、Active Message、transport selection、fragmentation 和 multi-rail 等高级协议。

NCCL 又位于更高一层，为 GPU 提供 AllReduce、AllGather、ReduceScatter、Broadcast 以及 point-to-point 等通信 primitive，并根据 GPU、NVLink、PCIe 和网络拓扑选择通信方案。

最终可以形成完整链条：

**PyTorch → NCCL → network/transport layer → UCX/verbs → RDMA → RNIC → InfiniBand/RoCE → remote RNIC → GPU/Host Memory。**

---

## 八、性能工程与调试：把知识体系落回真实机器

RDMA 性能问题必须沿着数据路径逐层排查，而不能看到带宽异常就直接归因于“网络”。应用层可能存在 message size 和同步问题；通信库可能选择了错误 protocol；verbs 层可能受 queue depth、inline、signaled frequency 和 batching 影响；MR 可能存在 registration overhead；PCIe/NUMA 可能限制 RNIC DMA；Fabric 又可能出现 congestion、routing 或 packet loss；GPU 场景还要检查 GPUDirect 和 GPU-NIC affinity。

工具也应该按照观察层次理解，而不是作为命令表背诵：

| 工具 | 观察对象 |
|---|---|
| `lspci -tv` | PCIe topology |
| `numactl -H` | NUMA topology |
| `ibv_devices`、`ibv_devinfo` | verbs device/capabilities |
| `rdma link`、`rdma resource` | RDMA device 与 QP/CQ/MR 资源 |
| `ibstat`、`ibdev2netdev` | HCA port 与 netdev 关系 |
| `ib_write_bw/read_bw/send_bw` | verbs 数据路径性能 |
| `ucx_info -d`、`ucx_perftest` | UCX transport 与协议能力 |
| `nvidia-smi topo -m` | GPU/NIC/CPU topology |
| `NCCL_DEBUG=INFO` | NCCL transport/path selection |

`linux-rdma/perftest` 是这里最重要的实验工具之一，它分别提供 Send、RDMA Read、RDMA Write 和 Atomic 的 latency/bandwidth benchmark，并允许改变 message size、QP 数量、outstanding request、queue depth 等参数。官方项目也特别说明这些结果属于 synthetic benchmark，并不等同于真实应用性能。

至此，整个 RDMA 知识体系可以压缩成三个长期保持的心智模型：

1. **资源模型**：Device → Context → PD → MR/QP → CQ。
2. **执行模型**：Application → WR/WQE → Queue/Doorbell → RNIC → DMA/Network → CQE。
3. **数据路径模型**：CPU/GPU Memory ↔ PCIe ↔ RNIC ↔ Fabric ↔ RNIC ↔ Remote Memory。

今后遇到任何新概念，都先问它属于哪个模型、位于哪一层。例如 `rkey` 属于内存授权与资源模型，Doorbell 属于硬件执行模型，RoCE 属于网络数据路径，GPUDirect RDMA 改变 RNIC 能访问的 memory target，UCT 是底层 transport abstraction，而 NCCL 则使用这些能力实现 GPU collective communication。

# RDMA 学习规划

对于 AI Infra 场景，不建议按照一本书或一份文档从头读到尾。更高效的方法是按照**依赖关系逐层建立数据路径，然后用代码和实验验证**。整个过程可以划分为八个阶段，每个阶段都应该有明确的“理解产物”和“实验产物”。

| 阶段 | 重点 | 必须能够解释 | 实践结果 |
|---|---|---|---|
| 1. 服务器数据路径 | PCIe、DMA、IOMMU、NUMA | PCIe 设备怎样访问 DRAM | 能画 CPU/Memory/PCIe/NIC 数据路径 |
| 2. RDMA 总体模型 | socket vs RDMA、kernel bypass | 为什么 RDMA 降低 CPU/latency | 能解释 slow path 与 fast path |
| 3. Memory Registration | VA、PA、IOVA、MR、lkey/rkey | RNIC 为什么不能随便访问 malloc 内存 | 看懂 `ibv_reg_mr()` |
| 4. verbs 资源模型 | Context、PD、MR、QP、CQ | 每个对象由谁创建、引用谁 | 写最小 verbs 初始化程序 |
| 5. verbs 执行模型 | WR、WQE、SGE、Doorbell、CQE | `ibv_post_send()` 后硬件发生什么 | 跑通 Send/Recv、Write、Read |
| 6. Transport/Fabric | RC、IB、RoCE、PFC、ECN | RDMA operation 如何跨 Fabric | 用 perftest 建性能基线 |
| 7. GPU RDMA | GPUDirect、PCIe topology | GPU memory 如何被 NIC 访问 | 分析 GPU-NIC locality |
| 8. UCX/NCCL | UCT/UCP、NCCL transport | 高层库如何使用 RDMA | 从 UCX/NCCL log 反推真实路径 |

如果以业余学习强度推进，每一阶段可以安排约一周；如果工作中本身就有 RDMA 服务器，则无需严格按周推进，可以把阶段 1–6 集中完成，再把阶段 7–8 与真实 NCCL/UCX 问题结合。

# 官方资料与使用方法

官方资料不需要全部通读。应该把不同资料承担的角色区分开：Linux Kernel 文档用于建立 DMA 与 userspace/kernel 边界，rdma-core 用于学习标准 verbs API，NVIDIA 文档用于 GPU 和 ConnectX/RoCE，UCX/NCCL 文档负责向高层通信系统过渡。

| 优先级 | 官方资料 | 主要学习内容 | 推荐学习方式 |
|---|---|---|---|
| P0 | Linux Kernel **Dynamic DMA Mapping Guide** [DMA Mapping Guide](https://docs.kernel.org/6.2/core-api/dma-api-howto.html?utm_source=chatgpt.com) | VA、PA、DMA address、IOMMU | 重点读地址转换部分，自己重画 VA→DMA→PA |
| P0 | Linux Kernel **Userspace verbs access** [Userspace verbs access](https://docs.kernel.org/7.1/infiniband/user_verbs.html?utm_source=chatgpt.com) | uverbs、kernel bypass、slow/fast path | 篇幅很短，完整阅读 |
| P0 | linux-rdma **rdma-core / libibverbs** [rdma-core](https://github.com/linux-rdma/rdma-core?utm_source=chatgpt.com) | verbs 正式 API 与 Linux 实现 | 以后把它当“字典”，不要线性通读 |
| P0 | `libibverbs` man pages [libibverbs documentation](https://github.com/linux-rdma/rdma-core/blob/master/Documentation/libibverbs.md?utm_source=chatgpt.com) | MR、QP、CQ、WR 等 API | 学一个对象就查对应 man page |
| P1 | NVIDIA **RDMA-aware Networks Programming Guide** [DOCA 文档入口](https://networking-docs.nvidia.com/doca/sdk/rdma-aware-networks-programming-guide) | verbs 对象、RC、典型程序流程 | 用作第一份完整 verbs 教材，不必逐页精读；记录实际文档版本 |
| P1 | linux-rdma **librdmacm** [RDMA CM manual](https://github.com/linux-rdma/rdma-core/blob/master/librdmacm/man/rdma_cm.7?utm_source=chatgpt.com) | address/route/connection management | 在 verbs 程序跑通后再读 |
| P1 | linux-rdma **perftest** [perftest](https://github.com/linux-rdma/perftest?utm_source=chatgpt.com) | Read/Write/Send/Atomic benchmark | 不只是运行命令，要系统改变参数 |
| P1 | NVIDIA **GPUDirect RDMA** [GPUDirect RDMA Documentation](https://docs.nvidia.com/cuda/gpudirect-rdma/?utm_source=chatgpt.com) | GPU memory、PCIe P2P、IOMMU、topology | 结合真实 GPU 服务器拓扑阅读 |
| P2 | OpenUCX 官方文档/源码文档 [OpenUCX documentation](https://github.com/openucx/ucx/blob/master/docs/source/index.rst?utm_source=chatgpt.com) | UCP、UCT、transport selection | 先读 Architecture/FAQ，再查 UCP/UCT API |
| P2 | NVIDIA **NCCL User Guide** [NCCL User Guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/?utm_source=chatgpt.com) | communicator、collectives、transport、buffer registration | 从 Overview/Usage 开始，再进入 network/debug |
| P2 | NVIDIA/Cumulus **RoCE QoS/ECN 文档** [Cumulus QoS and ECN](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux/Layer-1-and-Switch-Ports/Quality-of-Service/?utm_source=chatgpt.com) | ECN、PFC、交换网络拥塞 | 只有进入 RoCE Fabric 调优时深入 |

**手册迁移与版本（2026-11-25 核对）**：[NVIDIA 官方迁移说明](https://networking-docs.nvidia.com/rdmaawareprogramming)将旧版 *RDMA Aware Networks Programming User Manual* 标为 deprecated，并指向 DOCA 的 *RDMA-aware Networks Programming Guide*。该说明页的最后更新时间为 **2026-06-24**，不是已证实的首次迁移日期。后续从上表新入口整理；本次新入口实际重定向至 [DOCA 3.6.0 归档版](https://networking-docs.nvidia.com/doca/archive/3-6-0/rdma-aware-networks-programming-guide)。[旧版 1.7 PDF](https://docs.nvidia.com/rdma-aware-networks-programming-user-manual-1-7.pdf)保留作历史背景和旧笔记来源对照，不再作为默认阅读入口。

这里有一个优先级原则：**不要一开始阅读完整 InfiniBand Architecture Specification。** rdma-core 官方文档确实把 IB Architecture Specification Volume 1 Chapter 11 作为 verbs 的底层规范来源，但它更适合作为高级 reference，而不是第一本教材。

# 如何真正利用这些资料学习

最有效的方法不是“读完文档再实践”，而是采用固定的 **概念 → API → 代码 → 实验 → 系统映射** 循环。

例如学习 MR 时，先回答“设备为什么需要注册内存”，然后读 Linux DMA 文档理解 DMA address，再阅读 `ibv_reg_mr()` man page，接着在程序中打印 `addr/lkey/rkey`，最后用 perftest 或自己的程序观察 registered memory 的真实使用。完成以后，把 MR 放回 `Application Memory → MR → RNIC DMA` 的数据路径中。

学习 QP 时也使用同样方法：先理解 QP 为什么需要保存 transport state，再阅读 `ibv_create_qp()`、`ibv_modify_qp()`，跟踪 `RESET → INIT → RTR → RTS`，最后跑通一对 RC endpoint。学习 UCX 时，则先用 `ucx_info -d` 看当前机器实际有哪些 transport，再阅读 UCT/UCP 文档，而不是先抽象地背 UCT interface。

因此每学习一个技术点，都应该最终留下四个产物：**一张位置图、一条真实数据路径、一组关键对象/API、一个能够验证认知的实验。** 如果某个概念只能解释定义，却无法指出“它属于哪一层、谁创建它、它控制谁、数据是否经过它、什么工具能够观察它”，说明还没有真正掌握。

## 最推荐的实际推进顺序

第一阶段先集中完成 **DMA/IOMMU → Memory Registration → Context/PD/MR/QP/CQ → Send/Recv → RDMA Write/Read → Completion**。这是整个体系的主干，学习期间暂时不要被 DC、XRC、SRQ、ODP、DevX 等高级特性分散注意力。

第二阶段用 `perftest` 做系统实验，把 message size、Read/Write/Send、queue depth、outstanding requests、QP 数量、NUMA binding 等变量逐一改变，建立“参数变化 → 数据路径变化 → 性能结果”的因果关系。

第三阶段再进入 **RoCE/InfiniBand Fabric + GPUDirect RDMA**，把网络拓扑和 PCIe/GPU 拓扑连接起来。

最后才进入 **UCX → NCCL**。到这个阶段，你的学习目标应该已经从“UCX/ NCCL 里有哪些概念”变成“UCX/NCCL 最终选择了哪条底层路径，以及为什么选择这条路径”。这时看 `ucx_info`、UCX debug log、NCCL debug log 和 GPU/NIC topology，才真正具有解释力。

最终目标不是背下一套 RDMA 名词，而是在面对真实 AI 服务器时，可以从 PyTorch/NCCL 一直沿着调用和数据路径向下追踪到 UCX/verbs、QP/MR、RNIC、PCIe、GPU/DRAM 和 Fabric，并且在任何一层发生性能或功能异常时，知道应该观察什么、验证什么以及下一步向哪一层继续定位。
