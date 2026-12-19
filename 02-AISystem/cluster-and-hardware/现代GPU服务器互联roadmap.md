# 现代 GPU 服务器互联：系统形态与学习路线

本文以 NVIDIA HGX、DGX 和 NVL72 参考系统为主要样本，说明 GPU 计算域如何从单机扩展到机架，以及如何据此建立学习和性能分析路径。不同厂商、整机供应商及具体配置的拓扑可能不同；文中的设备数量和带宽均以所引用的产品或参考架构为适用范围。

# 一、现代 GPU 服务器形态

## 1. 分析框架：区分计算域与物理边界

现代 GPU 系统同时具有 CPU/NUMA、PCIe、GPU 高速互联和集群网络等拓扑。分析一条通信路径时，需要分别确认发起端与目标端所属的 OS 实例、CPU socket、PCIe root complex、NVLink 域和网络端口。机箱、OS 实例与 GPU 高速互联域在早期 8 GPU 服务器中往往接近重合；在机架级系统中，它们已经是不同的边界。

**Scale-up** 指通过 NVLink、NVSwitch 等高带宽互联扩展紧耦合 GPU 计算域。**Scale-out** 指通过 InfiniBand 或支持 RDMA 的以太网连接多个计算域。前者主要决定域内 GPU 访存与集合通信路径，后者主要决定跨节点、跨机架通信路径。两者可以被同一分布式运行时使用，但其设备、协议、管理方式和瓶颈不同。[NVIDIA DGX GB 网络说明](https://docs.nvidia.com/dgx/dgxgb200-user-guide/networking.html)

| 层次 | 主要组件 | 需要回答的问题 |
| --- | --- | --- |
| 主机与设备 | CPU、NUMA、PCIe root port/switch、GPU、NIC、NVMe | GPU 与 NIC 位于哪个 CPU 和 PCIe 路径之下？ |
| GPU scale-up | NVLink、NVSwitch、NVLink-C2C | GPU 之间，以及 Grace CPU 与 GPU 之间如何互联？ |
| 集群 scale-out | NIC、InfiniBand/RoCE、leaf-spine 网络 | 数据如何离开本地计算域并到达远端 GPU？ |
| 软件与管理 | CUDA、NCCL、NVSHMEM、Fabric Manager、IMEX | 软件发现了什么拓扑，选择了什么传输与算法？ |

下面的比较描述 NVIDIA 参考系统的代表性形态，而非所有第三方整机的统一规格。表中 NVLink 带宽为官方公布的**每 GPU 双向总带宽**，不能直接视为任意两个 GPU 之间的应用实测速率。

| 平台 | 典型 scale-up 形态 | GPU 互联 | 主机与集群连接 |
| --- | --- | --- | --- |
| HGX/DGX H100、H200 | 单机 8 GPU | 第四代 NVLink、第三代 NVSwitch；每 GPU 最高 900 GB/s | 双路 CPU、PCIe 与独立 NIC；通过 IB/以太网扩展集群 |
| HGX B200、B300 | 单机 8 GPU | 第五代 NVLink、第四代 NVSwitch；B200 每 GPU 最高 1.8 TB/s | 仍需分析 CPU、PCIe、GPU 与 NIC 的对应关系 |
| DGX GB200、GB300 NVL72 | 机架内 72 GPU | 第五代 NVLink、机架级 NVSwitch fabric | 多个 compute tray 运行各自 OS；通过 NIC 接入机架外网络 |
| Vera Rubin NVL72 | 已公布的 72 GPU 机架系统 | 第六代 NVLink；官方公布每 GPU 最高 3.6 TB/s | Vera CPU、ConnectX-9、BlueField-4 与外部计算网络协同 |

H100/H200 与 B200 的代际规格见 [HGX 参考架构](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory-h100-h200-b200/latest/components.html)；GB200/GB300 机架配置见 [DGX GB 硬件指南](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html)；Rubin 规格见 [NVIDIA NVLink 技术说明](https://developer.nvidia.com/blog/nvidia-nvlink-the-scale-up-network-for-ai-factories/)和 [Vera Rubin NVL72 公告](https://nvidianews.nvidia.com/news/rubin-platform-ai-supercomputer)。NVLink 与 NVSwitch 的代数分别计数，不应将“第四代 NVLink”误读为“第四代 NVSwitch”。

## 2. HGX 与 DGX：平台级和整机级命名

HGX 与 DGX 描述的是不同层级。HGX 是 NVIDIA 面向系统集成的数据中心计算平台；以 HGX H100、B200 等 8 GPU 形态为例，其 GPU baseboard 和 NVLink/NVSwitch 构成多 GPU 计算核心，OEM/ODM 可围绕它设计完整服务器。NVIDIA 当前的 [HGX 平台介绍](https://www.nvidia.com/en-us/data-center/hgx/)还将 CPU、网络及软件纳入平台能力，因此 HGX 不宜简单等同于一块板卡。DGX 则是 NVIDIA 定义和交付的完整系统产品线，包含整机配置及配套的软件、管理和支持。[NVIDIA DGX 平台介绍](https://www.nvidia.com/en-sg/data-center/dgx-platform/)、[DGX 产品文档](https://docs.nvidia.com/dgx/)

| 比较维度 | HGX | DGX |
| --- | --- | --- |
| 阅读资料时的重点 | 平台组件、GPU 互联及供整机集成的设计范围 | 具体产品的 CPU、内存、GPU、NIC/DPU、存储、供电散热与软件配置 |
| 系统实现 | NVIDIA 定义平台，OEM/ODM 可据此构建不同整机 | NVIDIA 定义具体 DGX 产品及其配置和支持体系 |
| 拓扑适用性 | 可说明同一平台的 GPU fabric，但不足以确定某台整机的全部 PCIe/NUMA/NIC 布线 | 可用于分析相应 DGX 型号的整机拓扑；不直接代表其他厂商的 HGX 服务器 |

例如，阅读“HGX H100 8-GPU”资料时，应先确定其多 GPU 计算平台的连接方式；阅读“DGX H100”资料时，还可以核对 NVIDIA 这款整机的主机、网络、存储和管理配置。分析 OEM 服务器时，则需查该整机的资料或实际设备输出。这个“平台到整机”的关系适用于理解上述 8 GPU 产品，但不能机械套用到所有 DGX 产品；NVL72 等机架级 DGX 系统应按其专门的系统架构分析。

## 3. HGX/DGX H100、H200：单机 8 GPU 计算域

HGX H100/H200 8-GPU baseboard 采用 8 张 GPU 和 4 颗第三代 NVSwitch。GPU 通过第四代 NVLink 接入交换结构；对于经交换结构通信的 GPU 对，逻辑路径可表示为“源 GPU → NVLink → NVSwitch → NVLink → 目标 GPU”。H100/H200 的 NVLink 拓扑适合作为理解单机 GPU fabric 的起点。[NVIDIA Fabric Manager 指南](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/)

这台服务器还同时具有 CPU、PCIe 和 NIC 拓扑。GPU 到 GPU 的 NVLink 路径，与 GPU 到 NIC 的 I/O 路径应分开分析：后者需要查看 GPU、NIC 所在的 PCIe 层级及其 CPU/NUMA 亲和性。`nvidia-smi topo -m` 中的 `NV#` 表示经由一组 NVLink 的连接类别，`PIX`、`PXB`、`PHB`、`NODE`、`SYS` 则用于描述不同的 PCIe/主机路径；这些标记不能单独替代设备布线图或实测路径。[nvidia-smi 文档](https://docs.nvidia.com/deploy/nvidia-smi/)

在这一形态下，单个 Linux 节点与 8 GPU NVLink 域通常对应，因此 OS、PCIe 与 NVLink 边界比较容易一起观察。即便如此，GPU 与 NIC 的距离仍可能因 CPU socket、PCIe switch 或具体整机布线而异，不能仅凭 GPU 编号推断最优网络端口。

## 4. HGX B200、B300：保持 8 GPU 边界，提高域内互联能力

HGX B200/B300 baseboard 仍以单机 8 GPU 为基本形态，但使用第五代 NVLink 和第四代 NVSwitch。B200 参考配置包含 2 颗 NVSwitch，每张 GPU 各有 9 条 NVLink 连接到其中一颗交换芯片、另 9 条连接到另一颗。B200 的官方每 GPU NVLink 双向总带宽为 1.8 TB/s，8 GPU baseboard 的汇总值为 14.4 TB/s；这些是互联规格，不等同于特定通信模式下的有效吞吐量。[NVIDIA Fabric Manager 指南](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/)、[HGX 参考架构](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory-h100-h200-b200/latest/components.html)

因此，从 H100/H200 到 B200/B300，学习重点是在相同的 8 GPU 分析框架下比较 NVLink、NVSwitch 与 PCIe/NIC 的路径和能力。B300 的具体内存、网络和整机配置应以相应产品资料为准，不直接套用 B200 的所有数值。

## 5. GB200、GB300 NVL72：机架级 NVLink 域

DGX GB200/GB300 NVL72 的参考机架包含 18 个 compute tray，每个 tray 配有 2 颗 Grace CPU 和 4 张 Blackwell 系列 GPU；9 个 NVLink switch tray 内共设 18 颗 NVSwitch ASIC。72 张 GPU 通过机架内 NVLink fabric 构成一个计算域。以 GB200 参考设计为例，每张 GPU 的 18 条第五代 NVLink 分别连接到 18 颗交换芯片。[DGX GB 硬件指南](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html)、[DGX GB200 SuperPOD 网络架构](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html)

每个 compute tray 是运行 OS 的计算节点，因此一个 72 GPU NVLink 域跨越多个 OS 实例。此时“同一个 NVLink 域”“同一个节点”“同一个 PCIe 域”不再等价。跨节点共享 GPU 内存还涉及驱动、权限与内存导入/导出机制；NVIDIA IMEX 服务用于管理 NVLink 域中跨 OS 实例的 GPU 内存共享。[IMEX 指南](https://docs.nvidia.com/multi-node-nvlink-systems/imex-guide/overview.html)

主机连接方式也发生变化。HGX x86 系统通常经 PCIe 连接 CPU 与 GPU；GB200 Grace Blackwell Superchip 以 NVLink-C2C 连接 1 颗 Grace CPU 和 2 张 Blackwell GPU，官方给出的该 Superchip CPU–GPU 互联双向带宽为 900 GB/s，并提供一致性内存访问能力。NVLink-C2C 是 CPU–GPU 芯片间连接，应与 GPU–GPU 的 NVLink fabric 分别分析。[GB200 多节点调优指南](https://docs.nvidia.com/multi-node-nvlink-systems/multi-node-tuning-guide/overview.html)

NVL72 机架之外仍需独立的计算网络。DGX GB200 SuperPOD 参考架构分别规划机架内 NVLink fabric、跨机架 InfiniBand compute fabric、存储网络以及带内/带外管理网络。实际部署也可以采用其他以太网/RDMA 方案，具体取决于系统设计；分析跨机架传输时，必须把本地 GPU、主机 I/O、NIC、交换网络和远端设备作为完整路径。[DGX GB200 SuperPOD 网络架构](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html)

## 6. Vera Rubin：延续机架级协同设计

截至 2026 年 9 月，NVIDIA 已公布 Vera Rubin NVL72：72 张 Rubin GPU、36 颗 Vera CPU，通过第六代 NVLink 构成机架级计算域，并配套 ConnectX-9 SuperNIC 与 BlueField-4 DPU。官方公布第六代 NVLink 每 GPU 双向总带宽最高 3.6 TB/s。Rubin CPX 另有已公布的 Vera Rubin NVL144 CPX 配置，应与标准 NVL72 区分；其产品交付状态及具体性能仍以对应配置的正式资料为准。[Vera Rubin NVL72 公告](https://nvidianews.nvidia.com/news/rubin-platform-ai-supercomputer)、[NVLink 技术说明](https://developer.nvidia.com/blog/nvidia-nvlink-the-scale-up-network-for-ai-factories/)、[Rubin CPX 公告](https://nvidianews.nvidia.com/news/nvidia-unveils-rubin-cpx-a-new-class-of-gpu-designed-for-massive-context-inference)

从这些参考系统可以归纳出一条结构演进线：单机 8 GPU NVLink 域扩展为机架内 72 GPU 域，同时由独立的集群网络连接更多计算域。评估现代 GPU 基础设施时，除了 GPU 数量，还必须明确 scale-up 域的范围、跨域网络、OS 边界，以及相关软件能否识别和利用这些边界。

# 二、学习路线

## 1. 能力目标与阶段划分

本路线以一台可访问的 8 GPU 服务器为主案例，最终扩展到跨机通信和 NVL72。完成后，应能识别设备与软件版本、重建主机和 GPU 拓扑、验证链路状态与健康情况、测量通信路径的实际带宽，并将应用性能问题定位到硬件、网络、运行时或具体 kernel。学习过程中始终使用同一台机器的拓扑图和实验记录，避免把不同整机的输出拼成一个不存在的配置。

| 层次 | 你需要理解什么 | 典型工具 | 最终要回答的问题 |
|---|---|---|---|
| L0 Linux / Host | CPU、NUMA、内存、PCIe | `lscpu`、`numactl`、`lspci` | GPU/NIC 插在哪里？ |
| L1 GPU Device | GPU SKU、HBM、driver、firmware | `nvidia-smi`、`deviceQuery` | 这是什么 GPU？当前什么状态？ |
| L2 PCIe | Root Port、Switch、BAR、Link | `lspci -tvv`、`lspci -vv` | GPU 到 CPU/NIC 的 PCIe 路径是什么？ |
| L3 GPU Scale-up | NVLink、NVSwitch | `nvidia-smi topo`、`nvidia-smi nvlink`、DCGM | GPU-GPU 实际怎样连接？ |
| L4 Fabric Management | Fabric Manager、NVLSM、IMEX | FM、DCGM | NVSwitch fabric 是否正常？ |
| L5 数据搬运 | HBM、PCIe、NVLink、C2C | `nvbandwidth` | 每条路径实际多少 GB/s？ |
| L6 Runtime | CUDA、P2P、NCCL、NVSHMEM | NCCL tests、CUDA API | 软件最后选了哪条路径？ |
| L7 Performance | kernel、memory、SM、pipeline | `nsys`、`ncu` | 时间到底花在哪里？ |
| L8 Cluster | NIC、RDMA、IB/RoCE、rail | `ib_*`、NCCL、DCGM | 跨机器路径哪里出现瓶颈？ |

| 阶段 | 主要工作 | 可验收的结果 |
| --- | --- | --- |
| 1. 设备盘点与拓扑重建 | 核对 GPU/NIC 身份、CPU/NUMA、PCIe 和 NVLink 关系 | 两张拓扑图，以及 GPU UUID、PCI BDF、NIC、NUMA 的对应表 |
| 2. 链路与健康检查 | 检查 PCIe、NVLink、NVSwitch fabric、GPU 错误和运行状态 | 区分“拓扑可达”“链路活动”“健康无告警”三种证据 |
| 3. 路径性能基线 | 分别测量 CPU↔GPU、GPU↔GPU、NIC↔NIC 和集合通信 | 按设备对、消息大小与方向保存可重复的带宽/延迟结果 |
| 4. 真实负载分析 | 观察进程、GPU 利用率和系统时间线，必要时分析 kernel | 找出慢的阶段或 kernel，并指出对应的测量证据 |
| 5. 软件路径与跨机通信 | 对照 NCCL/NVSHMEM 的传输选择和 RDMA 路径 | 将日志、调用与实际设备路径对应起来 |
| 6. 机架级系统 | 比较 8 GPU 节点和 NVL72 的 OS、PCIe 与 NVLink 边界 | 解释跨 OS 的 GPU 内存共享和机架内外通信分界 |

## 2. 设备盘点与拓扑重建

首先记录机器型号、GPU 型号与 UUID、驱动和 CUDA 版本，以及 NIC 名称和 PCI 地址。用 `nvidia-smi -L`、`nvidia-smi -q` 建立 GPU 清单，用 `lscpu`、`numactl -H` 核对 CPU 和 NUMA，再用 `lspci -nn`、`lspci -tvv` 与 `lspci -vv -s <BDF>` 检查设备层级及 PCIe 链路的 `LnkCap`、`LnkSta`。标称速率与当前协商速率应分别记录，设备编号不能代替 PCI BDF 或 GPU UUID。

拓扑至少画成两张图：一张表示 CPU/NUMA—PCIe—GPU/NIC/NVMe，另一张表示 GPU—NVLink—NVSwitch。通过 `nvidia-smi topo -m` 与 `nvidia-smi topo -mp` 对比 GPU 最直接的连接类别和 PCIe-only 路径；驱动支持时再查看 `nvidia-smi topo -cpu`、`nvidia-smi topo -gpu`、`nvidia-smi topo -nic` 和 `nvidia-smi topo -all`。对于需要 P2P 的 GPU 对，用 `nvidia-smi topo -p2p r`、`nvidia-smi topo -p2p w` 或 `nvidia-smi topo -p2p n` 单独检查能力：拓扑显示有路径，不等于相应的读、写或 NVLink P2P 一定可用。[nvidia-smi 命令文档](https://docs.nvidia.com/deploy/nvidia-smi/)

这一阶段的验收材料是一份可核对的设备映射表，以及两张带有来源标记的拓扑图。能够解释每张 GPU 到候选 NIC 的路径、`PIX/PXB/PHB/NODE/SYS/NV#` 的含义，并注明哪些连接仅由软件报告推断、尚未通过整机布线图确认。

## 3. 链路状态与健康检查

设备盘点之后，先采集静态状态，再在实际负载期间观察变化。`nvidia-smi -q` 可查看功耗、温度、时钟、PCIe、ECC、页退休、row remapper、固件和 fabric 等信息；`--query-gpu=... --format=csv` 适合保存同一组字段的时间序列。长期监控程序宜使用 NVML 或 DCGM 等管理接口，避免依赖人类可读输出的排版。[nvidia-smi 命令文档](https://docs.nvidia.com/deploy/nvidia-smi/)

NVLink 检查依次关注端口状态、错误和流量：`nvidia-smi nvlink -s` 查看链路是否活动，`nvidia-smi nvlink -e` 查看相应代际支持的错误计数，`nvidia-smi nvlink -gt d` 读取数据载荷计数。比较运行测试前后的计数增量，才能判断指定 GPU 对的负载是否使用了预期链路；“Active”本身不能证明链路无错误或达到预期带宽。计数器名称和可用性随 GPU、驱动及 NVLink 代际变化，应以本机 `--help` 与官方说明核对。[nvidia-smi NVLink 说明](https://docs.nvidia.com/deploy/nvidia-smi/)

对于 NVSwitch 系统，还需核对 Fabric Manager 服务及 `nvidia-smi -q` 中的 fabric 状态。DCGM 的 `dcgmi health` 使用已有遥测进行**被动**健康判断；`dcgmi diag` 会运行**主动**测试，两者不能互相替代。主动诊断会占用 GPU、内存、互联和供电资源，应在可测试的资源窗口执行。阶段产出是一份状态基线，分别列明异常事件、受影响设备、错误计数变化和已经执行的主动测试，避免把“未发现告警”写成“硬件完全正常”。[Fabric Manager 指南](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/)、[DCGM 健康监控](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/health-monitoring.html)、[DCGM 主动诊断](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/dcgm-diagnostics.html)

## 4. 建立端到端性能基线

在拓扑与健康状态明确后，再测量传输性能。以 NVBandWidth 的 `-l` 查看本机支持的测试项，选择 host-to-device、device-to-device 的具体方向、实现方式和 GPU 对；可用 `--pair <GPU-UUID-0> <GPU-UUID-1>` 隔离单个 GPU 对。对照拓扑选取同类与不同类路径，并记录消息大小、迭代次数、并发程度及测试时的 GPU/CPU 亲和性。NVLink 流量计数与基准测试应在同一段负载上采集，不能把某次计数增量归因于另一轮测试。[NVIDIA NVBandWidth](https://github.com/NVIDIA/nvbandwidth)

跨节点时，先用 `ib_write_bw` 等 RDMA 工具测 NIC 间基线，再加入 GPU buffer 与 GPUDirect RDMA 条件；随后以 `nccl-tests` 比较 2、4、8 GPU 及跨节点 AllReduce。比较时要统一消息大小、GPU/NIC 选择、软件版本和通信方向。官方 CUDA Samples 已在 12.9 移除 `bandwidthTest`、在 13.4 移除 `p2pBandwidthLatencyTest`；旧样例仍可用于阅读 CUDA P2P API，但新实验优先使用当前维护的 NVBandWidth。[CUDA Samples 变更记录](https://github.com/NVIDIA/cuda-samples/blob/master/CHANGELOG.md)

每项实验固定记录机器与软件版本、预期路径、命令及参数、原始输出、带宽/延迟、相关错误与流量计数、结果解释和未排除因素。标称互联带宽只作规格背景；应用有效带宽与其差距，需要结合传输方向、消息大小、协议开销和竞争负载分析。

## 5. 从真实负载追到通信软件与 kernel

运行 PyTorch、NCCL 或其他目标负载时，可用 `nvidia-smi dmon` 观察功耗、时钟、利用率与吞吐变化，用 `pmon` 将设备活动关联到进程。发现异常时，先用 Nsight Systems（`nsys`）检查 CPU 线程、CUDA API、内存拷贝、kernel、同步和 NCCL 操作的时间线；只有确认某个 kernel 是主要耗时后，再用 Nsight Compute（`ncu`）分析其计算、访存、occupancy 与 stall。优先收集较小的 section set，增加指标前评估 replay 带来的分析开销。[Nsight Systems 用户指南](https://docs.nvidia.com/nsight-systems/UserGuide/)、[Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

通信性能分析采用相同的证据顺序：先确认 NCCL 或 NVSHMEM 使用的 GPU、NIC 与拓扑，再看 NVLink/PCIe/RDMA 基线，最后阅读 transport、channel 或 collective 算法日志及源码。例如 AllReduce 变慢时，应先判断异常是否只发生于某一 GPU 对、某一 NIC rail、跨节点路径或特定消息大小，再讨论算法与实现。阶段验收是能够为一个真实 workload 指出主要耗时段、实际传输路径及至少一项可复测的瓶颈假设。

## 6. 扩展到 NVL72

单机案例完成后，再将方法用于 GB200/GB300 NVL72：以 compute tray 为 OS 边界、以 72 GPU fabric 为 NVLink 边界，分别画出机架内 NVLink 与机架外计算网络。重点核对 Fabric Manager/IMEX、跨 OS GPU 内存共享以及 NIC 的 scale-out 出口；不要把单机的 PCIe/NUMA 图直接放大成整机架图。最终报告应能比较同 tray、跨 tray 同机架、跨机架三类路径的资源边界、可用机制、预期瓶颈及所需验证工具。
## 7. 术语解释：从器件到集群

以下术语按观察层级排列，供阅读硬件规格、拓扑输出及故障日志时查阅。HGX/DGX 的产品层级、scale-up/scale-out 的计算域，以及 NVLink/NVSwitch 的作用已在第一部分说明，此处只补充尚未展开的概念。同一个词在不同厂商或文档中的范围可能不同，涉及具体设备时应以其技术手册为准。

### 芯片、模块与板级

| 术语 | 含义及辨析 |
| --- | --- |
| Die、Package、Module、Board/PCB | Die 是切割后的硅片；Package 是将一个或多个 die 与其他部件封装后的器件；Module 是可安装到系统中的模块；Board/PCB 是承载模块和电路的板。HBM 可与 GPU die 集成在同一先进封装中，但并非所有 GPU package 都含 HBM。 |
| GPC、TPC、SM、CUDA Core、Tensor Core、HBM | GPC（Graphics Processing Cluster）、TPC（Texture Processing Cluster）和 SM（Streaming Multiprocessor）是 NVIDIA GPU 内部由大到小的计算组织层级；CUDA Core 与 Tensor Core 是不同类型的执行资源；HBM（High Bandwidth Memory）是高带宽显存。它们描述芯片内部结构，不表示服务器中的 GPU 数量。 |
| PCIe AIC、SXM、OAM | AIC（Add-In Card）是通过扩展槽安装的板卡形态，GPU、NIC、DPU 都可能采用；SXM 是 NVIDIA 数据中心 GPU 的模块形态；OAM（OCP Accelerator Module）是 OCP 定义的加速器模块形态。三者是物理实现或安装形态，不是三种 GPU 计算功能。 |
| Motherboard、GPU Baseboard、Carrier Board | Motherboard 是承载 CPU、内存和主机 I/O 的主板；GPU baseboard 侧重承载多 GPU 模块及其互联；carrier board 泛指承载特定模块的板。实际连接与供电结构随平台改变。 |
| Retimer、VRM | Retimer 对高速电信号重新定时与整形；VRM（Voltage Regulator Module）向芯片提供所需电压和电流。它们属于板级实现，不能由 GPU 型号直接推断数量和位置。 |

**MGX** 是 NVIDIA 面向 OEM/ODM 的模块化服务器与机架参考架构，强调可组合的 CPU、GPU、网络、供电和散热设计；它与前文以 GPU 计算平台为重点的 HGX，以及作为完整系统产品线的 DGX，分别回答不同层级的设计问题。[NVIDIA MGX 平台介绍](https://www.nvidia.com/en-eu/data-center/products/mgx/)

### CPU、NUMA 与 PCIe

| 术语 | 含义及辨析 |
| --- | --- |
| Socket、NUMA node、CPU affinity | Socket 通常指物理 CPU 插槽；NUMA node 是具有特定本地内存访问关系的拓扑域，不一定与 socket 一一对应；CPU affinity 是进程或线程可运行 CPU 的绑定/偏好设置。 |
| UPI、Infinity Fabric | 分别是 Intel、AMD 平台中用于处理器或芯片内部/之间连接的技术名称；分析跨 socket 路径时，应核对具体 CPU 平台的互联结构。 |
| Root Complex、Root Port、Endpoint、PCIe Switch | Root Complex 是主机侧 PCIe 层级的根，Root Port 提供向下连接；GPU、NIC、NVMe 通常作为 Endpoint；PCIe Switch 扩展出多个下游端口。`lspci -tv` 显示的是这类层级关系。 |
| BDF、BAR、MMIO | BDF（Bus:Device.Function）标识 PCIe 功能，例如 `0000:61:00.0`；BAR（Base Address Register）声明设备所需的地址窗口；MMIO 是通过内存映射地址访问设备寄存器等资源的方式。 |
| IOMMU、ACS、ATS、PASID、SR-IOV | 分别涉及 I/O 地址转换与隔离、PCIe 访问控制服务、地址转换缓存协作、进程地址空间标识，以及单个 PCIe 设备的虚拟功能划分。它们在 DMA、设备共享与虚拟化中重要，但是否启用及其效果取决于平台配置。 |

### 网络与数据搬运

| 术语 | 含义及辨析 |
| --- | --- |
| NIC、RNIC、HCA、DPU | NIC 泛指网络接口设备；RNIC 强调 RDMA 能力；HCA（Host Channel Adapter）是 InfiniBand 体系常用的主机接口名称。DPU 通常还包含处理器、内存与加速单元，可运行基础设施软件；ConnectX 和 BlueField 分别是 NVIDIA 相关网络适配器与 DPU 产品系列。 |
| IB、RoCE、QP、CQ、WQE、MR | IB 是 InfiniBand；RoCE 是在以太网上承载 RDMA 的技术。QP（Queue Pair）提供 RDMA 工作队列，WQE（Work Queue Element）描述提交的操作，CQ（Completion Queue）报告完成情况，MR（Memory Region）是已注册的可访问内存区域。 |
| GPU P2P、GPUDirect RDMA、GDS | GPU P2P 指 GPU 之间的直接数据访问或传输；GPUDirect RDMA 使支持的第三方 PCIe 设备（常见为 NIC）直接访问 GPU 内存；GDS（GPUDirect Storage）面向存储与 GPU 内存之间的数据路径。三者的通信对象与软件前提不同。[NVIDIA GPUDirect Storage 设计指南](https://docs.nvidia.com/gpudirect-storage/design-guide/) |
| Topology、Fabric、Rail、Leaf/Spine | Topology 描述设备与链路的连接关系；Fabric 指由端点、链路和交换设备组成的互联整体；Rail 是集群中并行网络路径或网络平面的设计概念；Leaf/Spine 是常见的分层交换网络结构。Rail 的具体映射应以系统网络图为准。 |

### 整机、机架与运行维护

| 术语 | 含义及辨析 |
| --- | --- |
| OEM、ODM、SKU、BOM、PN、FRU | OEM 通常以自己的产品品牌集成和销售整机；ODM 通常为客户设计、制造系统，具体分工依商业关系而定。SKU 是可区分的销售/配置型号，BOM 是物料清单，PN 是零部件料号，FRU 是现场可更换单元。比较两台同平台服务器时，这些信息有助于确认实际部件差异。 |
| Rack、U、Chassis、Tray、Node | Rack 是机柜；U 是高度单位，1U 为 1.75 英寸；Chassis 是机箱，Tray 是可装入系统的托盘组件。Node 的含义依上下文变化，可指 compute node、NUMA node 或集群工作节点，不能仅凭名称推断 OS 或 NVLink 边界。 |
| BMC、IPMI、Redfish、BIOS/UEFI | BMC（Baseboard Management Controller）承担带外硬件管理；IPMI 与 Redfish 是管理接口/协议；BIOS/UEFI 负责主机启动与硬件初始化。BMC 在主机 OS 不运行时通常仍可提供电源和传感器管理，具体能力取决于整机。 |
| Firmware、Driver | Firmware 运行在设备控制器等硬件侧；Driver 运行在主机 OS 侧并提供设备接口。排查同一故障时应分别记录固件、驱动及用户态运行库版本。 |
| PSU、TDP/TGP、液冷部件 | PSU（Power Supply Unit）是电源供应单元；TDP（Thermal Design Power）与 TGP（Total Graphics Power）是各自定义下的设计或产品功率指标，不能当作实时功耗读数。Cold plate（冷板）和 CDU（冷却液分配单元）属于液冷系统部件。 |
| RAS、ECC、Xid、AER、SLT | RAS 指可靠性、可用性、可维护性；ECC 是错误检测/纠正机制；Xid 是 NVIDIA GPU 驱动报告的一类错误事件编号；AER 是 PCIe 高级错误报告；SLT 在制造和验收语境中通常指 System Level Test。它们分别对应设计目标、错误机制、日志和测试流程。 |
| CUDA、NVML、NCCL、NVSHMEM、UCX、OFED | CUDA 是 GPU 计算平台；NVML（NVIDIA Management Library）是设备管理接口；NCCL（NVIDIA Collective Communications Library）提供多 GPU 集合通信；NVSHMEM 提供 GPU 发起的分布式共享内存模型；UCX 是通信框架；OFED（OpenFabrics Enterprise Distribution）是与 RDMA/InfiniBand 相关的软件组件集合。阅读性能日志时应区分软件层与实际硬件路径。 |

## 8. 参考资料

以下汇集正文所用资料，并保留原稿相关链接。官方文档用于核对配置与机制；FiberMall 文章作为补充阅读，不作为产品规格依据。

- NVIDIA：[HGX H100/H200/B200 组件与互联规格](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory-h100-h200-b200/latest/components.html)、[HGX H100 技术介绍](https://developer.nvidia.com/blog/?p=46100)、[HGX 网络物理拓扑](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory-h100-h200-b200/latest/networking-physical-topologies.html)、[DGX H100/H200 用户指南 PDF](https://docs.nvidia.com/dgx/dgxh100-user-guide/dgxh100-user-guide.pdf)。
- NVIDIA：[HGX 平台介绍](https://www.nvidia.com/en-us/data-center/hgx/)、[DGX 平台介绍](https://www.nvidia.com/en-sg/data-center/dgx-platform/)、[DGX 产品文档](https://docs.nvidia.com/dgx/)。
- NVIDIA：[MGX 模块化参考架构](https://www.nvidia.com/en-eu/data-center/products/mgx/)、[GPUDirect Storage 设计指南](https://docs.nvidia.com/gpudirect-storage/design-guide/)；OCP：[OAM 说明](https://www.opencompute.org/blog/new-open-accelerator-infrastructure-oai-sub-project-to-launch-within-the-ocp-server-project)。
- NVIDIA：[GB200 NVL72 产品页](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)、[DGX GB 机架硬件指南](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html)、[NVL72 AI Factory 组件](https://docs.nvidia.com/enterprise-reference-architectures/nvl72-ai-factory/latest/components.html)、[GB200 多节点调优指南](https://docs.nvidia.com/multi-node-nvlink-systems/multi-node-tuning-guide/overview.html)、[IMEX 服务指南](https://docs.nvidia.com/multi-node-nvlink-systems/imex-guide/overview.html)。
- NVIDIA：[NVLink 技术概览](https://www.nvidia.com/en-sg/data-center/nvlink/)、[Vera Rubin 平台公告](https://nvidianews.nvidia.com/news/rubin-platform-ai-supercomputer)、[Rubin CPX 与 NVL144 公告](https://nvidianews.nvidia.com/news/nvidia-unveils-rubin-cpx-a-new-class-of-gpu-designed-for-massive-context-inference)。
- NVIDIA 工具文档：[nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/)、[DCGM 健康监控](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/health-monitoring.html)、[DCGM 主动诊断](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/dcgm-diagnostics.html)、[NVBandWidth](https://github.com/NVIDIA/nvbandwidth)、[CUDA Samples 变更记录](https://github.com/NVIDIA/cuda-samples/blob/master/CHANGELOG.md)。
- NVIDIA 性能分析文档：[Nsight Systems 用户指南](https://docs.nvidia.com/nsight-systems/UserGuide/)、[Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)。
- 补充阅读：[FiberMall：NVSwitch 分析](https://www.fibermall.com/blog/analysis-nv-switch.htm)、[FiberMall：NVLink 与 NVSwitch 演进](https://www.fibermall.com/blog/nvidia-nvlink-and-nvswitch-evolution.htm)。

