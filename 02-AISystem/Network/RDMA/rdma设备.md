# 日志


```shell
\+ ibv_devices
&#x20;   device               node GUID
&#x20;   \------            ----------------
&#x20;   mlx5_bond_0       c470bd0300720dee
&#x20;   mlx5_bond_1       c470bd0300579b32
&#x20;   mlx5_bond_2       c470bd0300722baa
&#x20;   mlx5_bond_3       c470bd03005e0a6c
\+ ibv_devinfo
hca_id: mlx5_bond_0
&#x20; transport:      InfiniBand (0)
&#x20; fw_ver:       *32.39.3804*
&#x20; node_guid:      c470:bd03:0072:0dee
&#x20; sys_image_guid:     c470:bd03:0072:0dee
&#x20; vendor_id:      0x02c9
&#x20; vendor_part_id:     41692
&#x20; hw_ver:       0x1
&#x20; board_id:     MT_0000001093
&#x20; phys_port_cnt:      1
&#x20;   port: 1
&#x20;     state:      PORT_ACTIVE (4)
&#x20;     max_mtu:    4096 (5)
&#x20;     active_mtu:   4096 (5)
&#x20;     sm_lid:     0
&#x20;     port_lid:   0
&#x20;     port_lmc:   0x00
&#x20;     link_layer:   Ethernet

hca_id: mlx5_bond_1
&#x20; transport:      InfiniBand (0)
&#x20; fw_ver:       *32.39.3804*
&#x20; node_guid:      c470:bd03:0057:9b32
&#x20; sys_image_guid:     c470:bd03:0057:9b32
&#x20; vendor_id:      0x02c9
&#x20; vendor_part_id:     41692
&#x20; hw_ver:       0x1
&#x20; board_id:     MT_0000001093
&#x20; phys_port_cnt:      1
&#x20;   port: 1
&#x20;     state:      PORT_ACTIVE (4)
&#x20;     max_mtu:    4096 (5)
&#x20;     active_mtu:   4096 (5)
&#x20;     sm_lid:     0
&#x20;     port_lid:   0
&#x20;     port_lmc:   0x00
&#x20;     link_layer:   Ethernet

hca_id: mlx5_bond_2
&#x20; transport:      InfiniBand (0)
&#x20; fw_ver:       *32.39.3804*
&#x20; node_guid:      c470:bd03:0072:2baa
&#x20; sys_image_guid:     c470:bd03:0072:2baa
&#x20; vendor_id:      0x02c9
&#x20; vendor_part_id:     41692
&#x20; hw_ver:       0x1
&#x20; board_id:     MT_0000001093
&#x20; phys_port_cnt:      1
&#x20;   port: 1
&#x20;     state:      PORT_ACTIVE (4)
&#x20;     max_mtu:    4096 (5)
&#x20;     active_mtu:   4096 (5)
&#x20;     sm_lid:     0
&#x20;     port_lid:   0
&#x20;     port_lmc:   0x00
&#x20;     link_layer:   Ethernet

hca_id: mlx5_bond_3
&#x20; transport:      InfiniBand (0)
&#x20; fw_ver:       *32.39.3804*
&#x20; node_guid:      c470:bd03:005e:0a6c
&#x20; sys_image_guid:     c470:bd03:005e:0a6c
&#x20; vendor_id:      0x02c9
&#x20; vendor_part_id:     41692
&#x20; hw_ver:       0x1
&#x20; board_id:     MT_0000001093
&#x20; phys_port_cnt:      1
&#x20;   port: 1
&#x20;     state:      PORT_ACTIVE (4)
&#x20;     max_mtu:    4096 (5)
&#x20;     active_mtu:   4096 (5)
&#x20;     sm_lid:     0
&#x20;     port_lid:   0
&#x20;     port_lmc:   0x00
&#x20;     link_layer:   Ethernet

\+ ibdev2netdev -v
cat: /sys/class/infiniband/mlx5_bond_0/device/vpd: Permission denied
0000:7f:00.0 mlx5_bond_0 (MT41692 -            )                 fw *32.39.3804* port 1 (ACTIVE) ==> bond0 (Up)
cat: /sys/class/infiniband/mlx5_bond_1/device/vpd: Permission denied
0000:c7:00.0 mlx5_bond_1 (MT41692 -            )                 fw *32.39.3804* port 1 (ACTIVE) ==> bond1 (Up)
cat: /sys/class/infiniband/mlx5_bond_2/device/vpd: Permission denied
0001:08:00.0 mlx5_bond_2 (MT41692 -            )                 fw *32.39.3804* port 1 (ACTIVE) ==> bond2 (Up)
cat: /sys/class/infiniband/mlx5_bond_3/device/vpd: Permission denied
0001:a2:00.0 mlx5_bond_3 (MT41692 -            )                 fw *32.39.3804* port 1 (ACTIVE) ==> bond3 (Up)
\+ ip -br link
lo               UNKNOWN        *00:00:00*:*00:00:00* \<LOOPBACK,UP,LOWER_UP>&#x20;
eth0             UP             *00:16*:3e:0b:e1:a4 \<BROADCAST,MULTICAST,UP,LOWER_UP>&#x20;
reth0            UP             *00:25*:9d:79:03:b8 \<BROADCAST,MULTICAST,SLAVE,UP,LOWER_UP>&#x20;
reth1            UP             *00:25*:9d:79:03:b8 \<BROADCAST,MULTICAST,SLAVE,UP,LOWER_UP>&#x20;
reth2            UP             *00:25*:9d:5a:37:8a \<BROADCAST,MULTICAST,SLAVE,UP,LOWER_UP>&#x20;
reth3            UP             *00:25*:9d:5a:37:8a \<BROADCAST,MULTICAST,SLAVE,UP,LOWER_UP>&#x20;
reth4            UP             *00:25*:9d:4c:6e:32 \<BROADCAST,MULTICAST,SLAVE,UP,LOWER_UP>&#x20;
reth5            UP             *00:25*:9d:4c:6e:32 \<BROADCAST,MULTICAST,SLAVE,UP,LOWER_UP>&#x20;
reth6            UP             *00:25*:9d:80:a2:c4 \<BROADCAST,MULTICAST,SLAVE,UP,LOWER_UP>&#x20;
reth7            UP             *00:25*:9d:80:a2:c4 \<BROADCAST,MULTICAST,SLAVE,UP,LOWER_UP>&#x20;
bond0            UP             *00:25*:9d:79:03:b8 \<BROADCAST,MULTICAST,MASTER,UP,LOWER_UP>&#x20;
bond1            UP             *00:25*:9d:5a:37:8a \<BROADCAST,MULTICAST,MASTER,UP,LOWER_UP>&#x20;
bond2            UP             *00:25*:9d:4c:6e:32 \<BROADCAST,MULTICAST,MASTER,UP,LOWER_UP>&#x20;
bond3            UP             *00:25*:9d:80:a2:c4 \<BROADCAST,MULTICAST,MASTER,UP,LOWER_UP>&#x20;
br-14ebd09b2456  DOWN           *02:42*:b7:e8:60:2b \<NO-CARRIER,BROADCAST,MULTICAST,UP>&#x20;
docker0          UP             *02:42:65*:ae:a1:20 \<BROADCAST,MULTICAST,UP,LOWER_UP>&#x20;
br-4cd11b53bf2f  DOWN           *02:42:34*:a5:35:bd \<NO-CARRIER,BROADCAST,MULTICAST,UP>&#x20;
br-6104b484a312  DOWN           *02:42*:6e:b2:5e:d5 \<NO-CARRIER,BROADCAST,MULTICAST,UP>&#x20;
tun0             UNKNOWN        \<POINTOPOINT,MULTICAST,NOARP,UP,LOWER_UP>&#x20;
vethf57e461@if23 UP             *16:74*:e7:d8:ee:ba \<BROADCAST,MULTICAST,UP,LOWER_UP>&#x20;
veth90380ac@if25 UP             *22:07:37*:67:9a:dc \<BROADCAST,MULTICAST,UP,LOWER_UP>&#x20;
veth6017778@if51 UP             02:cb:08:ef:e3:a9 \<BROADCAST,MULTICAST,UP,LOWER_UP>&#x20;
veth164c34d@if77 UP             0a:49:7b:e3:6b:44 \<BROADCAST,MULTICAST,UP,LOWER_UP>&#x20;
veth03160bb@if80 UP             4a:eb:1c:31:6b:a8 \<BROADCAST,MULTICAST,UP,LOWER_UP>&#x20;
veth13fe2be@if92 UP             da:14:95:41:95:6e \<BROADCAST,MULTICAST,UP,LOWER_UP>&#x20;
veth9e953a6@if100 UP             d2:d2:17:d5:92:8e \<BROADCAST,MULTICAST,UP,LOWER_UP>&#x20;
veth4f1b546@if125 UP             3e:e7:f4:d8:82:89 \<BROADCAST,MULTICAST,UP,LOWER_UP>&#x20;
veth787d678@if128 UP             f2:b2:95:e1:3a:3d \<BROADCAST,MULTICAST,UP,LOWER_UP>&#x20;
\+ rdma link
8/1: mlx5_bond_0/1: state ACTIVE physical_state LINK_UP netdev reth0&#x20;
9/1: mlx5_bond_1/1: state ACTIVE physical_state LINK_UP netdev reth2&#x20;
10/1: mlx5_bond_2/1: state ACTIVE physical_state LINK_UP netdev reth4&#x20;
11/1: mlx5_bond_3/1: state ACTIVE physical_state LINK_UP netdev reth6&#x20;
\+ lspci -vv -s 0000:7e:00.0
0000:7e:00.0 3D controller: NVIDIA Corporation Device 2329 (rev a1)
&#x20; Subsystem: NVIDIA Corporation Device 198b
&#x20; Physical Slot: 872
&#x20; Control: I/O- Mem+ BusMaster+ SpecCycle- MemWINV- VGASnoop- ParErr+ Stepping- SERR+ FastB2B- DisINTx+
&#x20; Status: Cap+ 66MHz- UDF- FastB2B- ParErr- DEVSEL=fast >TAbort- \<TAbort- \<MAbort- >SERR- \<PERR- INTx-
&#x20; Latency: 0
&#x20; Interrupt: pin A routed to IRQ 16
&#x20; NUMA node: 0
&#x20; Region 0: Memory at 13e042000000 (64-bit, prefetchable) [size=16M]
&#x20; Region 2: Memory at 13a000000000 (64-bit, prefetchable) [size=128G]
&#x20; Region 4: Memory at 13e040000000 (64-bit, prefetchable) [size=32M]
&#x20; Capabilities: \<access denied>
&#x20; Kernel driver in use: nvidia
&#x20; Kernel modules: nouveau, nvidia_drm, nvidia

\+ lspci -vv -s 0000:7f:00.0
0000:7f:00.0 Ethernet controller: Mellanox Technologies MT43244 BlueField-3 integrated ConnectX-7 network controller (rev 01)
&#x20; Subsystem: Mellanox Technologies Device 0031
&#x20; Physical Slot: 835
&#x20; Control: I/O- Mem+ BusMaster+ SpecCycle- MemWINV- VGASnoop- ParErr+ Stepping- SERR+ FastB2B- DisINTx+
&#x20; Status: Cap+ 66MHz- UDF- FastB2B- ParErr- DEVSEL=fast >TAbort- \<TAbort- \<MAbort- >SERR- \<PERR- INTx-
&#x20; Latency: 0
&#x20; Interrupt: pin A routed to IRQ 17
&#x20; NUMA node: 0
&#x20; Region 0: Memory at 13e046000000 (64-bit, prefetchable) [size=32M]
&#x20; Region 2: Memory at 13e048800000 (64-bit, prefetchable) [size=8M]
&#x20; Expansion ROM at c2d00000 [disabled] [size=1M]
&#x20; Capabilities: \<access denied>
&#x20; Kernel driver in use: mlx5_core
&#x20; Kernel modules: mlx5_core
```

# 分析

## 这份快照能确认什么

这份记录来自同一台 Linux 主机的 `ibv_devices`、`ibv_devinfo`、`ibdev2netdev -v`、`ip -br link`、`rdma link` 和两段 `lspci -vv` 输出。四个 `mlx5_bond_*` 均作为 RDMA 设备出现，各自暴露一个处于 `PORT_ACTIVE` 的 RDMA port，`link_layer` 均为 `Ethernet`；`ip -br link` 同时显示四个处于 `MASTER` 状态的 `bond*`，以及八个处于 `SLAVE` 状态的 `reth*`。结合 `ibdev2netdev` 的对应关系，这是一个**与 NVIDIA RoCE LAG 机制相符**的设备视图：多个 Ethernet netdev 通过 Linux bond 组织，而 RDMA 层向应用暴露 `mlx5_bond_*`。NVIDIA 文档描述的典型双口配置会把原有两个 RDMA device 合成一个 `mlx5_bond_0`；是否每一对 `reth` 确实来自同一物理设备、是否满足该模式的全部条件，仍应检查 bond 成员的 PCI 设备路径与驱动状态。[NVIDIA MLNX_EN：RoCE LAG](https://docs.nvidia.com/networking/display/nvidia-mlnx-en-documentation-v24-10-3-2-5-0-lts.0%20LTS.pdf)

| 组别 | `ibdev2netdev` 中的 RDMA device / PCI BDF / 逻辑 netdev | `ip -br link` 中待核对的成员 | `rdma link` 中显示的 netdev |
| --- | --- | --- | --- |
| 0 | `mlx5_bond_0` / `0000:7f:00.0` / `bond0` | `reth0`、`reth1` | `reth0` |
| 1 | `mlx5_bond_1` / `0000:c7:00.0` / `bond1` | `reth2`、`reth3` | `reth2` |
| 2 | `mlx5_bond_2` / `0001:08:00.0` / `bond2` | `reth4`、`reth5` | `reth4` |
| 3 | `mlx5_bond_3` / `0001:a2:00.0` / `bond3` | `reth6`、`reth7` | `reth6` |

表中的成员配对来自接口排列、`SLAVE/MASTER` 标记和每组相同的 MAC，是**待验证的映射**；原始 `ip -br link` 没有直接列出“哪个 slave 属于哪个 bond”。读 `/proc/net/bonding/bond*` 或 sysfs 才能确认实际成员、bond mode、当前活动链路及链路状态。`ibdev2netdev` 在这份输出中把 RDMA 设备关联到 `bond0`，`rdma link` 则显示 `reth0`，两者反映的查询视图不同；这里不能把 `mlx5_bond_0/1` 简化为只对应 `reth0`，也不能仅凭这两行断言每个报文从哪个物理口发出。NVIDIA 对 RoCE LAG 列出的可用 bond mode 包括 active-backup、balance-xor 和 802.3ad，具体采用哪种以及是否负载分担，不能由 `MASTER/SLAVE` 或相同 MAC 推断。[NVIDIA MLNX_EN：RoCE LAG](https://docs.nvidia.com/networking/display/nvidia-mlnx-en-documentation-v24-10-3-2-5-0-lts.0%20LTS.pdf)

## 从 `ibv_devinfo` 读出网络承载与 RDMA 状态

`transport: InfiniBand (0)` 是 verbs 设备层给出的 transport 类型字段，不能单独作为“线缆连接原生 InfiniBand Fabric”的证据。四个 port 明确报告 `link_layer: Ethernet`，而 `sm_lid`、`port_lid` 为 0，这与 RoCE over Ethernet 相符；若要进一步确定 RoCEv1 还是 RoCEv2，应读 GID table 中每个条目的 `type`，而非从 `transport` 字段猜测。`state: PORT_ACTIVE` 与 `rdma link` 的 `physical_state LINK_UP` 表示此时本机 RDMA port 和链路就绪，尚不能证明远端可达、IP/GID 配置正确、QP 能建连或有预期吞吐量。[NVIDIA RoCE GID 说明](https://docs.nvidia.com/networking/display/nvidia-mlnx-en-documentation-v23-10-4-0-9-1-lts-2023-lts-u4.pdf)

| 字段 | 此次输出 | 应怎样解释 |
| --- | --- | --- |
| `hca_id`、`phys_port_cnt` | `mlx5_bond_0` 等，每个为 `1` | libibverbs 当前看见的逻辑 RDMA 设备及其暴露的 RDMA port 数；不等于物理 Ethernet 口数。 |
| `fw_ver`、`vendor_part_id` | `32.39.3804`、`41692` | 当前设备报告的 firmware 与设备标识；`41692` 即十六进制 `0xA2DC`，需结合 PCI ID 和平台资料识别硬件。 |
| `state`、`physical_state` | `PORT_ACTIVE`、`LINK_UP` | 本机端口和链路状态；不是端到端 RDMA 成功的测试结果。 |
| `link_layer`、`sm_lid`、`port_lid` | `Ethernet`、`0`、`0` | 优先按 Ethernet/RoCE 方向解释；IB LID 为零是辅助信息，判断链路层以 `link_layer` 为主。 |
| `max_mtu`、`active_mtu` | 均为 `4096` | verbs/RDMA port 的 MTU 表示；不等于 `ip link show bond0` 中 Ethernet netdev 的 IP MTU。 |
| `node_guid` | 各设备不同 | RDMA node 标识；不应当作 PCI BDF、MAC、IP 或 GPU 编号。 |

`lspci` 明确把 `0000:7f:00.0` 标成 `MT43244 BlueField-3 integrated ConnectX-7 network controller`，驱动为 `mlx5_core`；NVIDIA 文档也使用此 PCI 描述及设备 ID `0xA2DC` 识别 BlueField-3。因此第 0 组至少可确认到 BlueField-3 集成的 ConnectX-7 网络控制器，而其他三组在现有快照中只有 `ibdev2netdev` 的 BDF/型号摘要，最好分别用 `lspci -D -nnk -s <BDF>` 核实。`fw_ver` 是固件版本，不能仅由它推断端口速率或 bond 的有效总带宽。[NVIDIA BlueField-3 设备识别](https://docs.nvidia.com/dgx/dgx-el10-user-guide/installing-doca-steps.html)

## 把 bond、RDMA、PCIe 与 GPU 映射成一条证据链

建议先用只读命令确认 Ethernet 成员关系，再看 RDMA port 和 GID，最后沿 PCIe 父路径检查 GPU–NIC 位置。下列命令是**下一轮检查**，不是这份原始日志中已经取得的结果；不应在没有输出时写成已确认的机器拓扑。

```bash
for b in bond0 bond1 bond2 bond3; do
  echo "[$b]"
  cat "/proc/net/bonding/$b"
  cat "/sys/class/net/$b/bonding/mode"
  cat "/sys/class/net/$b/bonding/slaves"
done
ip -br addr
rdma dev show
rdma link show
ibv_devinfo -v -d mlx5_bond_0
for n in reth0 reth1 bond0; do
  echo "$n -> $(readlink -f "/sys/class/net/$n/device")"
done
lspci -D -t
lspci -D -nnk -s 0000:7f:00.0
nvidia-smi topo -m
```

`/proc/net/bonding/bond0` 应用于核对 mode、slave 名称、MII/链路状态和活动口；`readlink -f` 可把 netdev 追到 PCI 设备或其上层对象，若 bond 本身没有 `device` symlink，则从其 slave 追踪。`rdma dev/link`、`ibv_devinfo -v` 与 `ibdev2netdev` 互相对照 RDMA device、port、netdev；`ip -br addr` 再检查 IP 实际落在哪个接口。对于 RoCE，GID 条目应进一步按**值、类型、关联 netdev** 三个维度读，sysfs 分别位于 `/sys/class/infiniband/<dev>/ports/<port>/gids/`、`gid_attrs/types/` 和 `gid_attrs/ndevs/`；只有找到具体 GID index，才能确认应用选择的是哪一种 RoCE 模式及对应接口。[NVIDIA RoCE GID table](https://docs.nvidia.com/networking/display/nvidia-mlnx-en-documentation-v23-10-4-0-9-1-lts-2023-lts-u4.pdf)

本次 `lspci` 摘录显示 GPU `0000:7e:00.0` 与 BlueField-3 `0000:7f:00.0` 都标为 NUMA node 0，这只说明 Linux 报告了相同 NUMA 归属；相邻的 BDF 数字不能证明二者位于同一 PCIe switch。应结合 `lspci -D -t` 的共同上游 bridge 路径与 `nvidia-smi topo -m` 的 GPU–NIC 关系判断局部拓扑，再用真实 GPUDirect RDMA 或通信测试验证性能。当前输出的 `Capabilities: <access denied>` 和 VPD `Permission denied` 表明这些字段未被当前权限读取，不能据此诊断 capability/VPD 损坏；确需查看 `LnkCap/LnkSta`、ACS 或 AER 时，可在有授权的会话中重新执行 `lspci -vv -s <BDF>`，记录权限与完整输出，而不从现有缺失字段推断 PCIe 速率或宽度。

## 当前结论与待验证项

这份日志已足以把四个 `mlx5_bond_*` 识别为 Ethernet 链路层上的 RDMA 设备，并把它们与四个 Linux bond 对齐；第 0 组的 PCI 控制器可确认为 BlueField-3 integrated ConnectX-7。它尚未给出 bond mode/实际 slave 配置、各物理端口速率、RoCE GID 类型、四组完整 PCIe 父路径、远端交换网络或 GPU–NIC 端到端传输结果。下一轮按“bond 成员 → GID 与 RDMA port → PCIe/NUMA → 远端连接与带宽”的顺序补证，才能进一步判断 NCCL/GPUDirect RDMA 所选的 NIC 和真实路径。
