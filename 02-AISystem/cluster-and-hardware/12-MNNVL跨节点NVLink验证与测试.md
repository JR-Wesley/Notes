---
tags:
  - AI
  - GPU
  - NVLink
  - NCCL
---

# 12 · MNNVL 跨节点 NVLink 验证与测试

本文面向拿到陌生 NVIDIA GPU 服务器、需要判断两台或更多计算节点能否通过 Multi-Node NVLink（MNNVL）共享 GPU 显存并实际通信的场景，承接 [[02-AISystem/cluster-and-hardware/10-NVLink与NVSwitch、RDMA、NUMA和NCCL：从拓扑到通信路径|GPU 通信路径]]。按“平台与设备 → 本机拓扑 → 跨节点 Fabric → IMEX → GPU 实际传输 → NCCL 应用”逐层建立证据；前一层正常只是后一层的前提，不能代替最终传输测试。两台各有 8 张 GPU、各自节点内存在 NVLink，甚至两台间 InfiniBand 正常，都不能据此认定存在 MNNVL；必须核对平台的跨节点 NVLink 布线和 Fabric 管理配置。[NVIDIA MNNVL 系统概述](https://docs.nvidia.com/multi-node-nvlink-systems/mnnvl-user-guide/overview.html)、[IMEX 概述](https://docs.nvidia.com/multi-node-nvlink-systems/imex-guide/overview.html)

以下命令以 Linux、两台节点 `node01` 和 `node02` 为例，仅是操作模板；实际 GPU 数量、节点名、MPI 启动方式、设备权限和工具版本都应按现场替换。只读查询可在业务运行时收集；`nvbandwidth`、`nccl-tests` 和 DCGM 诊断会占用 GPU 与互联资源，应在获得节点使用权、确认参与 GPU 空闲后运行。本文没有在真实 MNNVL 机器上执行这些命令，也没有给出任何实测带宽。

## 1. 机器、NVLink domain 与进程的关系：四机示例

假设现场将四台独立 Linux 主机标记为 701、702、703、704，每台有 8 张 GPU，管理员认为目标是一个 32 GPU NVLink domain。**32 GPU 同域目前只是待核查的前提**：必须按下文检查 Fabric 身份、IMEX 和跨节点传输。即使确认同域，每台主机的 `nvidia-smi -L` 通常仍只列出本机 GPU；远端 GPU 不会自动成为本机 CUDA ordinal。跨机任务需要 MPI 等启动器在各主机分别创建进程，再由 NCCL 等通信库建立通信组。IMEX 的 Node 编号、主机名、MPI global/local rank、CUDA ordinal 和 GPU UUID 分属不同命名空间，应以 UUID 和实测进程映射关联，不能直接按编号相等推断。[NVIDIA IMEX 的 node 定义](https://docs.nvidia.com/multi-node-nvlink-systems/imex-guide/overview.html)、[NVIDIA nccl-tests 进程与 GPU 数量](https://github.com/NVIDIA/nccl-tests)

| 主机标签 | 示例 node rank | 示例 global rank | 各机 local rank | 各机本地 GPU ordinal |
| --- | ---: | --- | --- | --- |
| 701 | 0 | 0–7 | 0–7 | 0–7 |
| 702 | 1 | 8–15 | 0–7 | 0–7 |
| 703 | 2 | 16–23 | 0–7 | 0–7 |
| 704 | 3 | 24–31 | 0–7 | 0–7 |

这是按节点顺序、每节点 8 进程、每进程一 GPU 画出的**示意分配**，`world_size=32`；实际 global rank 顺序与 GPU 绑定应以启动器输出、`CUDA_VISIBLE_DEVICES` 和进程记录为准。`nccl-tests` 的总 GPU 数为“MPI 进程数 × 每进程线程数 × 每线程 GPU 数”，因此 `-np 32`、默认一线程、`-g 1` 对应 32 个参与 GPU；单独在 701 上启动普通 CUDA 程序不会令其他三台主机自动运行它。[NVIDIA nccl-tests README](https://github.com/NVIDIA/nccl-tests)

## 2. 识别平台与节点内连接

分别登录所有目标节点，先记录主机名、GPU UUID、型号、驱动与 CUDA/NCCL 版本，并确认 GPU 是否处于 MIG 模式及是否已有进程占用。平台规格、机架布线和管理员给出的 NVLink domain 范围应与实际节点清单一致；GPU 型号本身不能证明该节点属于跨节点 NVLink 系统。

```bash
hostname
nvidia-smi
nvidia-smi -L
nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,driver_version,mig.mode.current --format=csv
nvidia-smi topo -m
nvidia-smi topo -p2p n
nvidia-smi nvlink --status
```

`topo -m` 的 `NV#` 描述本机可见 GPU 间的 NVLink 拓扑，`PIX/PXB/PHB/NODE/SYS` 描述相应 PCIe/CPU 路径；`topo -p2p n` 查询本机 NVLink P2P 能力。两者都不能单独证明另一台服务器上的 GPU 可达。`nvlink --status` 反映物理链路状态及报告带宽，不是应用有效吞吐量；检查是否存在非预期的 inactive 链路，并与该平台的链路数和标称带宽对照，不把 GB200 NVL72 手册中的 18 条、每条 50 GB/s 套用到其他产品。[NVIDIA nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/)、[MNNVL 健康验证](https://docs.nvidia.com/multi-node-nvlink-systems/mnnvl-user-guide/verifying.html)

## 3. 核对跨节点 Fabric 身份

在每台节点上保存**每张参与 GPU** 的完整 `nvidia-smi -q` 输出，再比较其中的 Fabric 信息。不要只截取第一个 `Fabric` 区块：同一节点的 GPU 可能有不同状态或分区。`State: Completed` 和成功的 `Status` 表示 Fabric 注册完成；有效、相同的跨节点 `Cluster UUID` 与对应的 clique 归属是候选 GPU 属于同一 NVLink 通信集合的重要证据。单节点 NVLink 系统的 Cluster UUID 可以为全零；字段缺失或 `N/A` 时应按驱动和产品能力继续核查，而非直接下结论。新版 `nvidia-smi` 的 Fabric 输出可能改用按类型划分的 `Cliques`，旧的 `Clique ID` 字段已被标记为 deprecated，因此应按当前驱动输出解释分组。[NVIDIA nvidia-smi 的 Fabric 字段](https://docs.nvidia.com/deploy/nvidia-smi/)

```bash
nvidia-smi -q
```

| 观察结果 | 当前能得出的判断 | 下一步 |
| --- | --- | --- |
| 所有目标 GPU 注册成功，跨节点 Cluster UUID 相同且有效，所需 clique 归属兼容 | 具备继续检查跨节点共享的 Fabric 条件 | 查 IMEX 与实际传输 |
| UUID 全零或仅本机拓扑正常 | 尚无跨节点 Fabric 证据 | 核对平台型号、机架布线与管理侧配置 |
| 节点间 UUID 或相关 clique 不一致 | 目标 GPU 可能不在同一可通信分区 | 与管理员核对分区、节点清单和 Fabric 状态 |
| `In Progress`、失败、`Not supported` 或字段缺失 | Fabric 未就绪或证据不足 | 查驱动、平台支持、管理面与链路错误 |

UUID 和 clique 匹配仍不能证明 IMEX 授权或数据路径可用。对于 GB200 NVL72 之类的机架级系统，还应由有权限的管理员检查 NVLink switch tray 的健康状态与 Fabric 管理服务；不能仅凭计算节点上是否有 `nvidia-fabricmanager` 进程作判断。[MNNVL 健康验证](https://docs.nvidia.com/multi-node-nvlink-systems/mnnvl-user-guide/verifying.html)

## 4. 检查 IMEX domain 与 channel 权限

IMEX 负责跨 OS 实例的 GPU 内存导出、导入与访问授权。分别检查参与节点的服务及版本，在其中一台上检查整个 domain，并在各节点确认执行测试的用户或容器可以访问同一个 IMEX channel。`/dev/nvidia-caps-imex-channels/channel0` 的存在并不自动意味着当前进程有权限；容器还需实际透传设备并允许相应设备访问。[NVIDIA IMEX 指南](https://docs.nvidia.com/multi-node-nvlink-systems/imex-guide/overview.html)、[MNNVL 健康验证](https://docs.nvidia.com/multi-node-nvlink-systems/mnnvl-user-guide/verifying.html)

```bash
systemctl status nvidia-imex --no-pager -l
nvidia-imex --version
nvidia-imex-ctl -N
ls -l /dev/nvidia-caps-imex-channels/
id
```

检查 `-N` 输出中所有预期节点是否处于 READY、节点连接矩阵是否表示已连接、Domain State 是否为 UP；节点编号指 IMEX 计算节点而非 GPU 编号。若服务失败，可用 `journalctl -u nvidia-imex -n 100 --no-pager` 收集日志，再与管理员核对各节点的 IMEX 配置、版本、管理网络连通性和 channel 权限。Domain UP 但 CUDA 初始化报权限错误时，优先核对进程两端的 channel 设备访问。不要为了诊断而擅自重启服务、创建 channel 或重置 GPU，因为这些操作会改变运行环境。

四机排障时建议使用 `nvidia-imex-ctl -H -N`，让输出同时列出节点 IP 和主机名，并将其中的 Node 编号对应到 701–704；`-N` 是一次性快照，`-H` 只是增加主机名。健康状态应为预期节点均 `READY`、连接矩阵为 `C`、Domain State 为 `UP`。若出现 `I/N/D/R` 等非连接状态，或版本/节点映射/认证错误标记，先定位具体行列对应的节点，再查两端 IMEX 服务日志；不要把连接矩阵的行列当作 GPU 对。[NVIDIA IMEX 命令服务说明](https://docs.nvidia.com/multi-node-nvlink-systems/imex-guide/cmdservice.html)、[NCCL MNNVL 排障](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/performance_and_tuning.html)

## 5. 用 nvbandwidth 验证跨节点 GPU 显存访问

先确认两台机器安装了兼容的 CUDA、MPI，以及**启用 multinode 构建**的同一版 `nvbandwidth`；官方仓库给出的构建入口为 `cmake -DMULTINODE=1 .` 后执行 `make`。在每台机器上用 `nvbandwidth -l` 核对真实可用 testcase。先单机运行 `device_to_device_memcpy_read_ce`、`device_to_device_memcpy_write_ce` 建立本机基线，再跨节点运行 `multinode_*` 测试。CE 是 Copy Engine 发起的复制，SM testcase 则由 kernel 发起；Read/Write 的方向及矩阵行列含义以工具当次输出的箭头为准。[NVIDIA nvbandwidth README](https://github.com/NVIDIA/nvbandwidth)

下面假设每台有 8 张**属于同一 multinode clique** 的空闲 GPU、`/opt/nvbandwidth/nvbandwidth` 在两台节点都存在、当前账户可通过 MPI 启动远端进程。`--host` 和 `ppr:8:node` 是 Open MPI 示例；若现场使用调度器，应使用其分配的节点和启动方式，保证一 GPU 对应一 rank、总 rank 数不超过参与 GPU 数。

```bash
mpirun --host node01,node02 --map-by ppr:8:node -np 16 \
  /opt/nvbandwidth/nvbandwidth \
  -t multinode_device_to_device_memcpy_read_ce

mpirun --host node01,node02 --map-by ppr:8:node -np 16 \
  /opt/nvbandwidth/nvbandwidth \
  -t multinode_device_to_device_memcpy_write_ce
```

也可用 `-p multinode` 选择该前缀下的所有测试，但仍须由 MPI 跨节点启动；它不是单机执行的 MNNVL 判据。排查单对 GPU 时，先用两端 `nvidia-smi -L` 记录 UUID，再按当前 `nvbandwidth` README 的 `--pair GPU-... GPU-...` 方法用两个 MPI rank 运行一项 `multinode_*` testcase。成对测试与全量矩阵分别适于定位故障和覆盖整个 clique，采样的 `N/A` 不能当成传输失败。记录工具版本、GPU UUID 到 rank 的映射、消息大小、测试方向、矩阵及错误；跨节点目标 GPU 对能实际完成显存传输，才形成比 Fabric 注册更强的可用性证据。带宽应与同平台、同测试条件的正常节点比较，不直接等同于物理链路峰值。[NVIDIA MNNVL Multinode Testing](https://docs.nvidia.com/multi-node-nvlink-systems/mnnvl-user-guide/testing.html)、[nvbandwidth 多节点说明](https://github.com/NVIDIA/nvbandwidth)

## 6. 用 NCCL 验证应用层是否能够启用 MNNVL

使用支持 MPI 的 `nccl-tests`、匹配的 NCCL/驱动版本、相同节点与 GPU 集合，在两台节点各启动 8 个 rank，每 rank 一张 GPU。NCCL 2.32.3 文档规定 `NCCL_MNNVL_ENABLE=0` 禁用、`1` 要求启用且不可用时初始化失败、`2` 自动检测且可回退；MNNVL 还要求 cuMem 支持和正常 IMEX domain。先执行 `1` 的强制启用测试，再以相同 workload 的 `0` 作为非 MNNVL 对照；若需要观察默认选择，再测 `2`。MIG 场景应遵循 NCCL 对 MNNVL 的限制。[NCCL 环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)、[NCCL Communicator 与 MIG](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html)

```bash
export NCCL_MNNVL_ENABLE=1 NCCL_CUMEM_ENABLE=1
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET
mpirun --host node01,node02 --map-by ppr:8:node -np 16 \
  -x NCCL_MNNVL_ENABLE -x NCCL_CUMEM_ENABLE \
  -x NCCL_DEBUG -x NCCL_DEBUG_SUBSYS \
  /opt/nccl-tests/build/all_reduce_perf -b 8M -e 512M -f 2 -g 1
```

`1` 模式初始化成功表明 NCCL 能在当前 GPU 集合上启用 MNNVL，但不能从 AllReduce 的一个带宽数字推断每条 GPU 对路径或所有阶段都只经过 NVLink；结合初始化日志、Fabric/IMEX 证据和 `nvbandwidth` 矩阵判读。若 `0` 成功而 `1` 失败，说明一般跨节点 collective 可运行，但 MNNVL 路径仍需定位；若二者都成功，比较日志与性能时保持 rank 映射、消息大小、算法相关环境和运行负载一致。`all_reduce_perf` 的 bus bandwidth 也不是单条 NVLink 的线速。

## 7. 四机启动与分层日志诊断

若现场确实分配了 701–704 四台各 8 张 GPU、四个主机标签能被 Open MPI 与 SSH 正确解析，且各机测试二进制路径一致，可以从 701 发起一次 32 进程测试；MPI 负责远端进程启动，不需要在其余三台手工重复执行同一条 `mpirun`。使用前先以 `ssh 702 hostname` 等方式验证启动链路，并确认 `nccl-tests` 已按 [官方 README](https://github.com/NVIDIA/nccl-tests) 用 `MPI=1` 构建。下面的 `--host`、`--map-by`、`-x`、`--tag-output` 属于 Open MPI 用法，现场若由调度器分配资源，应按调度器的启动方式改写。

```bash
export NCCL_MNNVL_ENABLE=1 NCCL_CUMEM_ENABLE=1
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,BOOTSTRAP,ENV,GRAPH,NET
export NCCL_DEBUG_FILE=/tmp/nccl-mnnvl.%h.%p.log

mpirun --host 701:8,702:8,703:8,704:8 \
  --map-by ppr:8:node --bind-to none --tag-output -np 32 \
  -x NCCL_MNNVL_ENABLE -x NCCL_CUMEM_ENABLE \
  -x NCCL_DEBUG -x NCCL_DEBUG_SUBSYS -x NCCL_DEBUG_FILE \
  /opt/nccl-tests/build/all_reduce_perf -b 8M -e 512M -f 2 -g 1
```

`%h` 和 `%p` 由 NCCL 分别替换为主机名和 PID，避免 32 个进程写同一日志文件；目录须在所有节点上可写。`NCCL_DEBUG_FILE` 会覆盖同名旧文件，应在每轮对照前另设唯一的文件名前缀或先归档本轮日志。`INIT/BOOTSTRAP/ENV` 用于确定 communicator 初始化、跨节点引导和环境配置，`GRAPH` 用于拓扑及图搜索，`NET` 用于网络后端信息；如需进一步分析某种 collective，再增加 `COLL/TUNING`，不要一开始开启所有 subsystem 淹没关键错误。[NCCL 日志变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)

诊断时先核对测试程序输出的 rank/GPU 总数、错误与完成状态，再按主机和 PID 收集 NCCL 日志，定位**最早**发生异常的 rank 和阶段，而不是只看最终被 MPI 汇总的退出错误。然后在完全相同的节点、GPU 集合和 workload 下将 `NCCL_MNNVL_ENABLE` 改为 `0` 重跑；如需观察自动检测行为，再测 `2`。三轮分别保存日志，检查远端 rank 是否真正启动、环境变量是否已传到所有进程，以及初始化和拓扑日志是否与预期 Fabric/IMEX 证据一致。日志中的 `NET/IB` 或其他 transport 字样需要放在具体阶段和 rank 上解释；单行日志、一次带宽变快或一次 collective 成功，都不足以证明所有通信流量只走跨节点 NVLink。[NCCL 环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)

| 首次失败或异常 | 优先回查的证据 | 判断边界 |
| --- | --- | --- |
| MPI 未在 702–704 启动或 rank 数不足 | 主机名解析、SSH/调度器分配、各机程序路径、MPI 输出 | 尚未进入 MNNVL 数据路径验证 |
| 某节点 Fabric 未完成、UUID/clique 不符或链路异常 | 该节点每张 GPU 的 `nvidia-smi -q`、`nvlink --status`、平台分区 | NCCL 日志不能代替硬件与管理面状态 |
| IMEX Domain 非 UP、节点非 READY 或矩阵非 C | `nvidia-imex-ctl -H -N`，异常两端的 `journalctl -u nvidia-imex` | 先按节点对定位；不要按 GPU 编号解释矩阵 |
| Domain 正常但 CUDA/NCCL 报权限或导入失败 | 两端 channel 文件权限、用户组、容器设备映射、相关进程日志 | Domain 健康不等于进程已获共享权限 |
| `NCCL_MNNVL_ENABLE=0` 成功、`1` 初始化失败 | 强制启用轮的首个 NCCL 错误、Fabric/IMEX/权限和版本 | 说明普通跨节点通信可用，MNNVL 尚未通过 |
| NCCL 成功但跨节点带宽或部分 GPU 对异常 | `nvbandwidth` 指定 GPU 对和全矩阵、rank→UUID 映射、链路健康 | collective 性能不能定位单条物理链路 |

为便于复盘，每轮日志应附上主机名、时间、命令与环境变量、MPI rank→主机→GPU UUID 映射、工具版本、Fabric 与 IMEX 快照，以及 `nvbandwidth` 对应 GPU 对的矩阵。IMEX 服务日志可从 `journalctl` 取得；部分 NVIDIA MNNVL 部署还把日志写入 `/var/log/nvidia-imex.log`，以现场配置为准。若需要 PyTorch 验证，同样应先建立四机各 8 进程的 rank 映射，再在各机用 `torchrun` 等启动器运行应用；应用层 AllReduce 正确只能说明通信组工作，MNNVL 路径仍按上述证据链确认。[NVIDIA MNNVL 故障排查](https://docs.nvidia.com/multi-node-nvlink-systems/mnnvl-user-guide/troubleshooting.html)

## 8. 可选的集群诊断与验收记录

DCGM 4.7 及以后版本提供 `mnnvbandwidth` 多节点诊断，可由管理员在支持的 GB200/GB300 NVL 平台上运行 `dcgmi mndiag --hostList 'node01;node02' --run mnnvbandwidth`。该诊断会占用参与主机上的活跃 GPU，要求 host engine、MPI、SSH 与 IMEX 环境就绪；命令退出码为零仍应检查诊断结果中是否有 `Fail`。平台或 DCGM 版本不适用时，不用此项否定前述直接测试。[DCGM mnnvbandwidth](https://docs.nvidia.com/datacenter/dcgm/latest/reference/multi-node-diagnostics/mnnvbandwidth.html)

最终记录至少保留节点与 GPU UUID 清单、平台/驱动/CUDA/NCCL/nvbandwidth 版本、Fabric 的注册状态和跨节点身份、IMEX 节点与 channel 状态、MPI rank 映射、`nvbandwidth` 跨节点矩阵、NCCL 强制启用与禁用的结果及日志。若只做到只读检查，结论应写“具备/缺少 MNNVL 候选条件”而非“已验证 MNNVL 可用”；若传输测试失败，按首次失败层定位硬件 Fabric、IMEX、权限、MPI 或应用配置。InfiniBand/RoCE 由 `ibstat`、`ibv_devinfo` 等独立检查，其正常与否不能替代 MNNVL 的验证。
