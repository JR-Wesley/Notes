# DOCA：BlueField、ConnectX 与 GPU 网络编程专题

本专题面向已有 CUDA、RDMA 和服务器数据路径基础的读者，回答 DOCA 管理哪些软件与硬件、应用在哪里执行，以及怎样把它接入现有 GPU/NIC 知识体系。以 NVIDIA **DOCA 3.6.0 归档文档**为基线，核对日期为 **2026-11-25**；用户提供的 Framework 页标注最后更新于 **2026-11-16**，这不等于该版本的发布日期。本文是官方资料驱动的专题总览与选读入口，未安装 DOCA、刷写设备或运行样例。

## 一、DOCA 的范围与部署位置

DOCA 是 NVIDIA 面向网络设备及数据处理加速的软件体系，提供开发库、驱动、工具和平台配套软件。它既服务于 BlueField 上的应用，也提供主机侧管理和使用 BlueField、ConnectX 所需的软件；应分别讨论 Framework 的整体范围、SDK 的编程接口，以及实际安装了什么。[DOCA Overview](https://networking-docs.nvidia.com/doca/archive/3-6-0/doca-overview)

| 名称 | 定位 | 理解时关注什么 |
| --- | --- | --- |
| DOCA Framework | 包含 SDK 与 BlueField Platform Software 的整体软件体系 | 不能把它理解成一个单独的库或安装包 |
| DOCA SDK | 应用开发所需的库、接口与相关组件 | 应用选择哪些库、设备是否提供所需能力 |
| BlueField Platform Software | BlueField 启动与配置所需的固件、bootloader 和系统配套 | 与主机 OS、GPU 驱动分别识别 |
| DOCA-Host | 安装在主机上的软件包，按 profile 选择组件 | Host 上的软件不等于 BlueField Arm 上的软件 |
| BF-Bundle | 安装在 BlueField Arm 侧的完整软件组合 | 包括 SDK、平台软件与 Arm 侧 OS |
| BF-FWBundle | 用于外部 provisioning 的较小固件组合 | 不包含 SDK 和 Arm 侧 OS |

上述范围依据 [DOCA Framework](https://networking-docs.nvidia.com/doca/archive/3-6-0/doca-framework)。在理解 BlueField 时，还需要区分 Arm 通用处理核、报文处理流水线和 DPA（Data-Path Accelerator）；它们承担不同执行工作，不能把“卸载到 BlueField”全部理解成“交给 Arm CPU”。具体资源数量和能力必须按设备型号核查。[Hardware Architecture](https://networking-docs.nvidia.com/doca/archive/3-6-0/hardware-architecture)

安装范围同样影响理解：`doca-all` 面向完整组件，`doca-networking` 面向网络用途，`doca-ofed` 是类似 MLNX_OFED 的驱动与工具配置。Profiles 页还列出 `doca-roce`、`doca-host-basic` 等较小配置；Framework 总览不是完整安装矩阵。**装了更多软件不代表设备获得更多硬件能力**，例如 ConnectX 不会因为安装 `doca-all` 就具备 DPA。具体 profile、OS 与设备支持应查同版本 [DOCA Profiles](https://networking-docs.nvidia.com/doca/archive/3-6-0/doca-profiles)，此处不据此为实际服务器选择安装方案。

## 二、怎样接到已有 CUDA、RDMA 与驱动知识上

以下是便于学习的概念分工，不是所有程序必经的软件调用栈。CUDA 组织 GPU 计算；RDMA 描述远端内存操作与通信机制，verbs 提供相应对象和操作接口；DOCA 将网络平台上的多类能力组织为开发和部署体系。它们可以在同一系统中协作，但并不处于同一抽象层。已有基础分别见 [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide|CUDA 编程指南]]、[[02-AISystem/Network/RDMA/RDMA|RDMA]] 与 [[02-AISystem/cluster-and-hardware/cluster-and-hardware|服务器硬件与设备系统]]。

```mermaid
flowchart TB
    A[应用：网络、存储、安全、GPU 通信] --> B[选择接口与执行位置]
    B --> C[CUDA：GPU 计算]
    B --> D[标准 verbs：RDMA 资源与请求]
    B --> E[DOCA SDK：按所需能力选择库]
    E --> F[Host 或 BlueField 侧的软件与资源管理]
    F --> G[支持的 NIC / DPU 硬件能力]
    C -. GPUNetIO 等协作路径 .-> G
    D --> G
```

旧版 *RDMA Aware Networks Programming User Manual* 已迁入 DOCA 文档，新的 [RDMA-aware Networks Programming Guide](https://networking-docs.nvidia.com/doca/archive/3-6-0/rdma-aware-networks-programming-guide)是通用 RDMA/verbs 学习入口；而 [DOCA RDMA](https://networking-docs.nvidia.com/doca/archive/3-6-0/doca-rdma)是遵循 DOCA Core Context 模型的具体开发库。**文档归属迁移不等于 API 替换**，学习 verbs 不需要因此改写成 DOCA API。迁移说明与旧 PDF 版本背景保留在 [[02-AISystem/Network/RDMA/RDMA-roadmap|RDMA roadmap]]。

DOCA RDMA 可在 Host 或 BlueField 侧运行，使用异步 task/event 表达 RDMA 操作，连接可承载于 InfiniBand 或 RoCE。这里要把“运行应用的处理器”“提交操作的接口”和“执行数据搬运的设备”分开；一次成功完成的本地操作，也不能被直接解释为远端应用已处理数据。[DOCA RDMA](https://networking-docs.nvidia.com/doca/archive/3-6-0/doca-rdma)

## 三、先掌握设备、内存与异步执行模型

DOCA SDK Architecture 将公共基础划为设备发现与能力查询、内存管理和执行模型。应用应先找到支持目标功能的设备，再准备具有正确访问权限的内存，最后提交操作和处理完成；只看到库名或设备名称不足以证明某个执行路径成立。[DOCA SDK Architecture](https://networking-docs.nvidia.com/doca/archive/3-6-0/doca-sdk-architecture)

| 编程要素 | 作用 | 与已有知识对照时要保留的区别 |
| --- | --- | --- |
| Device | 发现、查询和打开设备能力 | BDF 是定位线索，能力仍需查询 |
| `doca_mmap` | 描述设备可访问的注册内存及权限 | 不应仅凭名字把它当成 POSIX `mmap()` |
| `doca_buf` | 描述操作使用的数据缓冲区 | 缓冲区引用与底层内存生命周期需要一起管理 |
| Context、task/event | 表达具体库的运行上下文和异步工作 | 提交与完成是不同阶段 |
| Progress Engine（PE） | 推进和分发异步完成，可通过轮询或通知工作 | 应用必须处理进展与回调，不能假定提交后同步完成 |

这张表只概括 SDK Architecture 给出的公共模型；具体库有自己的接口和约束。阅读示例时建议记录“设备选择、内存权限、提交位置、完成条件、资源释放”五件事，再与已有 [[02-AISystem/Distributed/NVSHMEM/a03-rdma-requests-and-buffer-protocol|RDMA 请求与缓冲区协议]]对照，不强行把 DOCA task 与某一硬件 WQE 逐个等同。

## 四、本仓库值得深入的专题与资料入口

以下顺序是结合已有笔记作出的学习建议，不是官方必修顺序，也不代表这些子专题已经完成。先复用已有 RDMA 和服务器基础，再根据需要进入具体库；暂不为未读材料建立空白文件。

| 顺序 | 官方资料 | 建议整理的问题与产物 |
| --- | --- | --- |
| 1 | [Framework](https://networking-docs.nvidia.com/doca/archive/3-6-0/doca-framework)、[Profiles](https://networking-docs.nvidia.com/doca/archive/3-6-0/doca-profiles) | 标出 Host、BlueField Arm、NIC/DPA 的位置，区分软件分发与硬件能力；本页提供初步地图 |
| 2 | [Programming Overview](https://networking-docs.nvidia.com/doca/archive/3-6-0/doca-programming-overview)、[SDK Architecture](https://networking-docs.nvidia.com/doca/archive/3-6-0/doca-sdk-architecture) | 选一个样例，追踪设备、内存、Context、task、PE 的生命周期 |
| 3 | [RDMA 编程指南](https://networking-docs.nvidia.com/doca/archive/3-6-0/rdma-aware-networks-programming-guide)、[DOCA RDMA](https://networking-docs.nvidia.com/doca/archive/3-6-0/doca-rdma) | 对照标准 verbs 与 DOCA RDMA 的资源、提交和完成接口，复用已有 A01—A04 笔记 |
| 4 | [DOCA GPUNetIO](https://networking-docs.nvidia.com/doca/archive/3-6-0/doca-gpunetio) | 对比 CPU 发起与 GPU 发起网络工作，画出控制路径、数据路径和同步边界 |
| 5 | [DOCA Libraries](https://networking-docs.nvidia.com/doca/archive/3-6-0/doca-libraries) 中的 Flow、PCC、DPA、DMA | 按报文处理、拥塞控制、可编程数据路径或搬运需求选专题；本页仅登记入口，尚未逐库精读 |

其中 **GPUNetIO 最适合连接现有 CUDA 与 NVSHMEM/IBGDA 笔记**。官方说明将 GPUDirect RDMA 的直接数据路径与 GDAKI 的 GPU 发起能力组合起来，使 CUDA kernel 能在支持的配置下控制网络操作；因此应分别问“数据是否经过 Host staging”和“谁提交网络工作”。减少关键路径上的 CPU 参与不等于资源初始化、管理和所有配置下都没有 CPU。[GPUNetIO](https://networking-docs.nvidia.com/doca/archive/3-6-0/doca-gpunetio)

3.6.0 的 GPUNetIO 页面还列出与 NCCL、NVSHMEM 等软件栈的集成关系。这可作为后续核查线索，但本专题没有检查各上层库的 release/commit、构建选项与实际 transport，不能据此把仓库中旧版本 IBGDA 分析改写为统一的新实现。已有路径见 [[02-AISystem/Distributed/NVSHMEM/c01-host-rdma-to-gpudirect-and-ibgda|从 Host RDMA 到 GPUDirect RDMA 与 IBGDA]]。

## 五、阅读边界与后续验证

本次完成的是概念分层、部署位置、编程模型概览和资料入口。DOCA 的兼容性应按 SDK、NIC/DPU、GPU、driver、firmware、OS 和拓扑共同核对，不能从文档归档号或软件安装成功推导可用性。后续若开展实践，先选一个支持条件明确的官方 sample，保存环境、构建方式、操作完成证据与失败情况，再讨论性能；本页没有声称任何样例或硬件路径已经运行验证。

上层入口：[[02-AISystem/02-AISystem|AI 系统]]。相关专题：[[02-AISystem/Network/RDMA/RDMA|RDMA]]、[[02-AISystem/cluster-and-hardware/cluster-and-hardware|集群与硬件]]、[[02-AISystem/AI-sys-review#E. 算子、GPU 执行与存储层次|GPU]]。
