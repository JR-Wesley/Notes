# 第一阶段路线

|检查点|要回答的问题|工具|
|---|---|---|
|CT-01 CPU|几路 CPU？多少 NUMA node？CPU ID 如何分布？|`lscpu`|
|CT-02 NUMA|每个 NUMA node 有哪些 CPU、多少内存？|`numactl -H`|
|CT-03 PCIe|GPU/NIC 挂在哪个 Root Port / Switch 下？|`lspci -tvv`|
|CT-04 GPU|8 张 H20 的 BDF、NUMA affinity 是什么？|`nvidia-smi`|
|CT-05 综合拓扑|GPU↔GPU、GPU↔NIC 的逻辑距离是什么？|`nvidia-smi topo`|

## Lspci

`lspci` 是 Linux 上用于**枚举和检查 PCI/PCIe 设备及其拓扑、配置空间和驱动绑定情况**的核心工具。在 GPU 服务器上，它主要回答“机器上有哪些 PCIe 设备、它们的 BDF 地址是什么、GPU/NIC/NVMe 挂在哪一级 PCIe Bridge/Switch 下、设备使用什么驱动”等问题。最常用的是 `lspci` 看设备列表，`-D` 显示完整 Domain:BDF，`-nn` 显示 Vendor/Device ID，`-k` 看内核驱动，`-vv` 看 PCIe capability/link 状态，`-t` 看树状拓扑；分析多 GPU 服务器时通常从 `lspci -D` → `lspci -tv` → `lspci -s <BDF> -vv` 逐层深入。

|用法|作用|典型命令|
|---|---|---|
|查看所有 PCI 设备|快速了解机器有哪些 PCI/PCIe 设备|`lspci`|
|`-D`|显示完整 PCI Domain，适合多 Domain 服务器|`lspci -D`|
|`-nn`|同时显示 Vendor ID / Device ID|`lspci -nn`|
|`-k`|查看设备使用/可用的内核驱动|`lspci -k`|
|`-v / -vv / -vvv`|查看越来越详细的 PCIe 配置与 Capability|`lspci -s 0000:08:00.0 -vv`|
|`-t`|以树形结构查看 PCIe 拓扑|`lspci -tv`|
|`-s <BDF>`|精确查看指定设备|`lspci -s 0000:08:00.0 -vv`|
|`-d <vendor:device>`|按 Vendor/Device ID 筛选|`lspci -d 10de:`|
|筛选 GPU|找 NVIDIA GPU 的 BDF|`lspci -D \| grep -i NVIDIA`|
|筛选网卡|找 Ethernet / Mellanox 等设备|`lspci -D \| grep -Ei 'Ethernet\|Mellanox'`|
|**服务器拓扑分析**|看 GPU/NIC → Switch/Bridge → Root Port 层次|`lspci -Dtv`|
|**PCIe 链路分析**|查看链路代际、宽度、当前状态等|`lspci -s <BDF> -vv`|

可以记成一句：**`lspci` 看设备，`-D` 看完整 BDF，`-t` 看拓扑，`-k` 看驱动，`-vv` 看 PCIe 链路细节，`-s` 精确定位某个设备。**

## Numactl

`numactl` 是 Linux 上用于**查看 NUMA 拓扑，以及控制进程的 CPU 亲和性和内存分配策略**的工具。最核心的理解是：`-N` 按 NUMA Node 绑定 CPU，`-C` 精确绑定逻辑 CPU，`-m` 严格绑定内存到指定 NUMA Node，`-p` 只是优先从指定 Node 分配，`-i` 则把内存交错分配到多个 Node。对于 GPU/RDMA 服务器，最常见的目标是让 **CPU 线程 + CPU 内存 + GPU/NIC 所属 NUMA Node 尽可能一致**，减少跨 Socket/NUMA 访问；性能测试中典型用法是 `numactl -C 0-7 -m 0 ./app`。

|用法|作用|典型命令|
|---|---|---|
|查看 NUMA 拓扑|查看 Node、CPU、内存、Node distance|`numactl -H`|
|查看当前策略|查看当前 CPU/Memory binding|`numactl --show`|
|`-N / --cpunodebind`|进程运行在指定 NUMA Node 的 CPU 上|`numactl -N 0 ./app`|
|`-C / --physcpubind`|精确指定逻辑 CPU|`numactl -C 0-7 ./app`|
|`-m / --membind`|内存严格从指定 NUMA Node 分配|`numactl -m 0 ./app`|
|`-p / --preferred`|内存优先从指定 Node 分配，不够可退化|`numactl -p 0 ./app`|
|`-i / --interleave`|内存在多个 Node 间交错分配|`numactl -i 0,1 ./app`|
|**CPU + 内存绑定**|最常见 NUMA 性能控制|`numactl -N 0 -m 0 ./app`|
|**精确性能测试**|固定 CPU 核并固定内存 Node|`numactl -C 0-7 -m 0 ./app`|

可以记成一句：**`-N` 选一组 CPU，`-C` 精确选 CPU，`-m/-p/-i` 决定内存放哪；`-H` 看机器，`--show` 看自己。**

# CPU/NUMA 骨架

## Raw Log

```shell
lscpu
Architecture:        x86_64
CPU op-mode(s):      32-bit, 64-bit
Byte Order:          Little Endian
CPU(s):              192
On-line CPU(s) list: 0-191
Thread(s) per core:  2
Core(s) per socket:  48
Socket(s):           2
NUMA node(s):        2
Vendor ID:           GenuineIntel
CPU family:          6
Model:               143
Model name:          Intel(R) Xeon(R) Platinum 8469C
Stepping:            8
CPU MHz:             3100.000
CPU max MHz:         3800.0000
CPU min MHz:         800.0000
BogoMIPS:            5200.00
Virtualization:      VT-x
L1d cache:           48K
L1i cache:           32K
L2 cache:            2048K
L3 cache:            99840K
NUMA node0 CPU(s):   0-47,96-143
NUMA node1 CPU(s):   48-95,144-191
Flags:               fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc art arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf tsc_known_freq pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16 xtpr pdcm pcid dca sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm abm 3dnowprefetch cpuid_fault epb cat_l3 cat_l2 cdp_l3 invpcid_single intel_ppin cdp_l2 ssbd mba ibrs ibpb stibp ibrs_enhanced tpr_shadow vnmi flexpriority ept vpid ept_ad fsgsbase tsc_adjust bmi1 hle avx2 smep bmi2 erms invpcid rtm cqm rdt_a avx512f avx512dq rdseed adx smap avx512ifma clflushopt clwb intel_pt avx512cd sha_ni avx512bw avx512vl xsaveopt xsavec xgetbv1 xsaves cqm_llc cqm_occup_llc cqm_mbm_total cqm_mbm_local split_lock_detect avx_vnni avx512_bf16 wbnoinvd dtherm ida arat pln pts hwp hwp_notify hwp_act_window hwp_epp hwp_pkg_req hfi avx512vbmi umip pku ospke waitpkg avx512_vbmi2 gfni vaes vpclmulqdq avx512_vnni avx512_bitalg tme avx512_vpopcntdq rdpid bus_lock_detect cldemote movdiri movdir64b enqcmd fsrm uintr md_clear serialize tsxldtrk pconfig arch_lbr amx_bf16 avx512_fp16 amx_tile amx_int8 flush_l1d arch_capabilities

numactl -H
available: 2 nodes (0-1)
node 0 cpus: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135 136 137 138 139 140 141 142 143
node 0 size: 1031241 MB
node 0 free: 830850 MB
node 1 cpus: 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 144 145 146 147 148 149 150 151 152 153 154 155 156 157 158 159 160 161 162 163 164 165 166 167 168 169 170 171 172 173 174 175 176 177 178 179 180 181 182 183 184 185 186 187 188 189 190 191
node 1 size: 1032123 MB
node 1 free: 853006 MB
node distances:
node   0   1 
  0:  10  21 
  1:  21  10
```

## CPU

从这两段输出，你已经可以还原出这台机器最核心的 CPU/NUMA 架构。最重要的是先建立一个模型：

> 这是一台双路 Intel Xeon 服务器：2 个 CPU Socket，每个 Socket 48 个物理 Core，每个 Core 开启 2 路超线程，因此总共 96 个物理核、192 个逻辑 CPU。每个 Socket 基本对应一个 NUMA Node，并连接约 1 TB 本地内存，所以整机约 2 TB 内存。CPU 访问自己 NUMA Node 的内存成本低，访问另一个 Socket 的内存成本高。

可以先把机器抽象成：

```
                        Machine
                           │
              ┌────────────┴────────────┐
              │                         │
          NUMA Node 0               NUMA Node 1
          ≈ 1 TB RAM                ≈ 1 TB RAM
              │                         │
           Socket 0                  Socket 1
        Intel 8469C                Intel 8469C
              │                         │
         48 physical cores          48 physical cores
              │                         │
         SMT / HT × 2               SMT / HT × 2
              │                         │
         96 logical CPUs            96 logical CPUs

 CPUs:
 0-47, 96-143                   48-95, 144-191
```

这张图应该成为你理解后续 `lscpu`、`numactl`、`taskset`、PCIe、GPU、NIC 拓扑的基础。

### 1. 首先理解 CPU 的四个层级

服务器领域最容易混淆的是 CPU、Socket、Core、Thread 这些词。你的机器正好适合建立这个概念。

|层级|这台机器|含义|
|---|---|---|
|Machine|1|整台服务器|
|Socket|2|主板上有两个物理 CPU package|
|Core / Socket|48|每颗 CPU 有 48 个物理核心|
|Physical Core|96|`2 × 48`|
|Thread / Core|2|每个物理核心有两个 SMT/Hyper-Threading 硬件线程|
|Logical CPU|192|Linux 看到 `CPU 0 ~ CPU 191`|

因此：

```
2 Socket
 × 48 Core/Socket
 × 2 Thread/Core
 = 192 Logical CPU
```

这里第一个非常重要的结论是：

> `CPU(s): 192` 并不表示机器有 192 个物理核心。

它表示 Linux scheduler 有 192 个可以调度线程的 logical CPU。

物理核只有：

```
2 × 48 = 96 cores
```

---

### 2. 从 `lscpu` 第一部分理解机器

你的输出：

```
Architecture:        x86_64
CPU op-mode(s):      32-bit, 64-bit
Byte Order:          Little Endian
CPU(s):              192
On-line CPU(s) list: 0-191
Thread(s) per core:  2
Core(s) per socket:  48
Socket(s):           2
NUMA node(s):        2
```

这是整份 `lscpu` 里最重要的一组信息。

#### Architecture: x86_64

表示 CPU 使用 x86-64 ISA，也就是现代 Intel/AMD 服务器的 64 位架构。

它影响的是：

```
程序
 ↓
编译器
 ↓
x86-64 machine instructions
 ↓
CPU
```

例如 C++：

```
c = a + b;
```

最终可能编译为：`add`

或者 AVX：`vaddps`

甚至 AVX-512：

```
vaddps zmm0, zmm1, zmm2
```

这些都是 x86-64 指令体系的一部分。

---

#### CPU op-mode(s): 32-bit, 64-bit

CPU 可以运行：

- 32-bit x86 程序
- 64-bit x86-64 程序

现代服务器基本都运行 64-bit Linux。

---

#### Byte Order: Little Endian

表示一个多字节数字在内存里的排列方式。

例如：

```
uint32_t x = 0x12345678
```

内存地址从低到高：

```
address      value

0x1000       78
0x1001       56
0x1002       34
0x1003       12
```

x86 一直采用 little-endian。

这个概念在网络协议、RDMA、二进制文件、跨架构通信里会经常遇到。

---

### 3. 最重要的一组：Socket / Core / Thread

```
CPU(s):              192
Thread(s) per core:  2
Core(s) per socket:  48
Socket(s):           2
```

可以画成：

```
Socket 0
│
├ Core 0
│  ├ HW Thread A → Linux CPU ?
│  └ HW Thread B → Linux CPU ?
│
├ Core 1
│  ├ HW Thread A
│  └ HW Thread B
│
...
└ Core 47

Socket 1
│
├ Core 0
│  ├ HW Thread A
│  └ HW Thread B
...
└ Core 47
```

这里所谓 `Thread(s) per core = 2`，就是 Intel Hyper-Threading。

一个物理 Core 内部只有一套核心执行资源，但暴露两个 architectural execution context：

```
                 Physical Core
                     │
          ┌──────────┴──────────┐
          │                     │
      HW Thread 0           HW Thread 1
          │                     │
    Linux CPU X           Linux CPU Y
```

两个 thread 会共享相当一部分核心资源，例如 execution units、cache、frontend 等。

因此：

> 两个 logical CPU ≠ 两个独立物理 Core。

这对 HPC/AI infra 性能分析非常重要。

---

### 4. Linux 的 `CPU 0-191` 到底是什么

```
On-line CPU(s) list: 0-191
```

Linux 把每一个 hardware thread 都编号为一个 CPU：

```
CPU 0
CPU 1
CPU 2
...
CPU 191
```

这些编号叫：

```
logical CPU ID
```

Linux scheduler 调度线程时，本质上就是：

```
Thread
  ↓
logical CPU
  ↓
physical Core
  ↓
Socket
```

例如：

```
taskset -c 3 ./program
```

意思是：

> 限制程序只能运行在 Linux logical CPU 3 上。

并不是“物理 Core 3”。

---

### 5. 你的 Logical CPU 编号方式很有规律

NUMA 信息给出了：

```
NUMA node0 CPU(s):
0-47,96-143

NUMA node1 CPU(s):
48-95,144-191
```

因此 Linux CPU 编号很可能采用：

```
              第一组 SMT thread       第二组 SMT thread

Socket 0      CPU 0-47               CPU 96-143
Socket 1      CPU 48-95              CPU 144-191
```

很可能类似：

```
Physical Core        HW thread #0      HW thread #1

Socket0 Core0            CPU0              CPU96
Socket0 Core1            CPU1              CPU97
Socket0 Core2            CPU2              CPU98
...
Socket0 Core47           CPU47             CPU143

Socket1 Core0            CPU48             CPU144
Socket1 Core1            CPU49             CPU145
...
Socket1 Core47           CPU95             CPU191
```

但这一点不要仅凭编号猜，应该直接验证：

```
lscpu -e=CPU,NODE,SOCKET,CORE
```

你会得到类似：

```
CPU NODE SOCKET CORE
  0    0      0    0
  1    0      0    1
...
 96    0      0    0
 97    0      0    1
```

如果是这样，就证明：

```
CPU 0 + CPU 96
```

实际上是同一个 physical Core 的两个 Hyper-Thread。

还可以直接：

```
cat /sys/devices/system/cpu/cpu0/topology/thread_siblings_list
```

如果输出：

```
0,96
```

就完全确认了。

---

### 6. CPU 型号部分怎么看

```
Vendor ID:       GenuineIntel
CPU family:      6
Model:           143
Model name:      Intel(R) Xeon(R) Platinum 8469C
Stepping:        8
```

这些是 CPU 身份信息。

`Model name` 对人最有用：

```
Intel Xeon Platinum 8469C
```

属于 Intel Xeon Scalable 服务器 CPU。

而：

```
Family 6
Model 143
Stepping 8
```

是 CPUID 层面的硬件 identification。

大致可以理解为：

```
Vendor
  ↓
Family
  ↓
Model
  ↓
Stepping
```

其中 stepping 类似芯片 revision。

日常写程序时一般不用关心 stepping，但是下面这些场景会关心：

- kernel workaround
- CPU errata
- microcode
- perf PMU event
- compiler tuning
- 性能异常分析

---

### 7. CPU 频率怎么看

```
CPU MHz:       3100
CPU max MHz:   3800
CPU min MHz:    800
```

大致说明 CPU 的频率可以动态变化：

```
800 MHz
   │
   │ frequency scaling
   │
3100 MHz
   │
   │ turbo
   ▼
3800 MHz
```

但是不要理解成：

```
所有 96 个 Core 都一定可以同时跑 3.8 GHz
```

Turbo frequency 与很多因素有关：

- 当前 active core 数量
- 功耗
- 温度
- AVX/AVX-512 workload
- BIOS 设置
- Intel power management

所以 CPU 性能分析时不能只看 `CPU max MHz`。

实际可以观察：

```
watch -n 1 'grep "cpu MHz" /proc/cpuinfo | head'
```

或者使用：

```
turbostat
```

---

### 8. BogoMIPS 基本可以忽略

```
BogoMIPS: 5200
```

它不是 CPU benchmark，也不能用于比较 CPU 性能。

它主要是 Linux kernel 历史上用于 timing calibration 的数据。

看到：`BogoMIPS`

可以理解成：

> OS 内部信息，正常性能分析基本忽略。

---

### 9. Cache 是理解 CPU 性能的下一层核心

你的机器：

```
L1d cache: 48K
L1i cache: 32K
L2 cache:  2048K
L3 cache:  99840K
```

首先建立 cache hierarchy：

```
              Core
               │
        ┌──────┴──────┐
        │             │
      L1I           L1D
     32 KB          48 KB
                       │
                     L2
                    2 MB
                       │
                     L3
                  ~97.5 MB
                       │
                     DRAM
```

这里：

- L1i = Level 1 Instruction Cache
- L1d = Level 1 Data Cache
- L2 = Level 2 Cache
- L3 = Last Level Cache / LLC

一般规律是：

|层级|大致特点|通常共享关系|
|---|---|---|
|L1I|最快、最小，放 instruction|每 Core|
|L1D|最快、最小，放 data|每 Core|
|L2|较大，仍然非常快|每 Core|
|L3|大很多，但更慢|多 Core 共享|
|DRAM|GB/TB 级|NUMA Node|

最重要的关系是：

```
容量

L1 < L2 < L3 << DRAM


访问延迟

L1 < L2 < L3 << DRAM
```

这里 `lscpu` 的简略输出并没有告诉你 L3 究竟由哪些 CPU 共享。要精确看：

```
cat /sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list
```

还可以：

```
lscpu -C
```

不同 util-linux 版本输出会略有区别。

---

### 10. 然后进入最重要的 NUMA

现在看：

```
NUMA node(s): 2
```

这里要建立另一个非常重要的概念：

> 现代双路服务器并不是“192 个 CPU + 一大块统一内存”。

而是：

```
CPU Socket 0 ───── local memory 0

CPU Socket 1 ───── local memory 1
```

每个 CPU Socket 有自己直接连接的 DRAM。

因此：

```
                     Server

       Socket 0                    Socket 1
          │                           │
        Core                        Core
          │                           │
          │                           │
        IMC                         IMC
   Memory Controller          Memory Controller
          │                           │
      DRAM Node 0                DRAM Node 1
          │                           │
          └──────── UPI ──────────────┘
```

这就是：

**NUMA — Non-Uniform Memory Access**

所谓：`Non-Uniform`

就是说：

> CPU 访问不同内存地址的成本不是一样的。

---

### 11. `numactl -H` 正是在告诉你这个关系

你得到：

```
available: 2 nodes (0-1)
```

表示：

```
NUMA node 0
NUMA node 1
```

两个 node。

继续：

```
node 0 cpus:
0 ... 47
96 ... 143
```

表示这些 logical CPU 属于 NUMA Node 0。

而：

```
node 1 cpus:
48 ... 95
144 ... 191
```

属于 NUMA Node 1。

所以可以建立：

|NUMA Node|Socket|Physical Core|Logical CPU|
|---|---|---|---|
|Node 0|Socket 0|48|`0-47,96-143`|
|Node 1|Socket 1|48|`48-95,144-191`|

这里最关键的结论是：

```
NUMA node ≈ CPU Socket
```

在这台机器上基本是一一对应。

但注意，这不是 NUMA 的普遍定义。某些 AMD EPYC、Intel SNC 模式或特殊服务器可能：

```
1 Socket → 多个 NUMA Node
```

所以永远应该看实际 topology，而不是假定 Socket=NUMA。

---

### 12. 每个 NUMA Node 大约有 1 TB 内存

```
node 0 size: 1031241 MB
node 1 size: 1032123 MB
```

也就是大致：

```
Node 0 ≈ 1 TB
Node 1 ≈ 1 TB

整机 ≈ 2 TB
```

所以机器实际上不是：

```
CPU
 │
 └── 2 TB RAM
```

而更准确地说：

```
Socket 0 ── ~1 TB local RAM

Socket 1 ── ~1 TB local RAM
```

这两块内存组成 Linux 的统一 virtual address space，但硬件访问成本不同。

---

### 13. `free` 表示当前各 Node 剩余多少内存

例如：

```
node 0 free: 830850 MB
node 1 free: 853006 MB
```

说明目前两个 NUMA node 的内存使用比较均衡。

这一项是动态数据。

你过几分钟重新：

```
numactl -H
```

free 数值可能就会变化。

---

### 14. NUMA Distance 是最需要理解的一项

```
node distances:

node   0   1
0:    10  21
1:    21  10
```

矩阵表示：

```
source CPU node
        ↓

           target memory node
             0     1
          ┌─────┬─────┐
node 0    │ 10  │ 21  │
          ├─────┼─────┤
node 1    │ 21  │ 10  │
          └─────┴─────┘
```

也就是：

```
Node0 CPU → Node0 memory = 10
Node0 CPU → Node1 memory = 21

Node1 CPU → Node1 memory = 10
Node1 CPU → Node0 memory = 21
```

所以：

```
Local memory  = distance 10
Remote memory = distance 21
```

注意：

> 10 和 21 并不是 10 ns 和 21 ns。

它只是 Linux/firmware 提供的 relative distance / relative cost。

但关系非常明确：

```
local < remote
```

---

### 15. 为什么 Remote NUMA Access 会更慢

Node 0 上的 Core 访问 Node 0 的内存：

```
Core
 ↓
L1
 ↓
L2
 ↓
L3
 ↓
Memory Controller
 ↓
Node0 DRAM
```

这是 local memory access。

但如果 Node 0 Core 去访问 Node 1 内存：

```
Socket0 Core
     │
     ↓
 Socket0 fabric
     │
     ↓
    UPI
     │
     ↓
 Socket1 fabric
     │
     ↓
Socket1 Memory Controller
     │
     ↓
 Node1 DRAM
```

多经过了一条 socket-to-socket interconnect。

因此通常：

```
Remote NUMA

latency ↑
available bandwidth ↓
inter-socket traffic ↑
```

具体性能差距需要 benchmark，而不能根据 `10 / 21` 直接算出。

---

### 16. 这对程序性能意味着什么

假设线程：

```
Thread A
```

被 scheduler 放在：

```
CPU 3
```

而 CPU3 属于：

```
NUMA Node 0
```

最理想是：

```
Thread A
   │
 CPU3
   │
Node0 Core
   │
Node0 memory
```

也就是：

```
CPU locality
+
Memory locality
```

如果它的数据却在 Node1：

```
Thread A
   │
 CPU3
   │
Node0
   │
 UPI
   │
Node1 memory
```

就发生：

```
remote NUMA memory access
```

对于 memory-bandwidth-bound 的程序，这可能产生非常明显的性能损失。

---

### 17. Linux 默认的 First-touch 是理解 NUMA 的关键

假设：

```
char *p = malloc(100ULL << 30);
```

申请 100 GB。

`malloc()` 并不意味着这一刻物理内存就已经全部放到某个 NUMA Node。

Linux 通常采用：

```
first-touch allocation
```

即：

> 哪个 CPU 第一次真正写某个 page，这个 page 往往就在这个 CPU 所在 NUMA Node 分配。

比如：

```
CPU 0
 ↓
初始化整个 100 GB
```

那么大量页面可能被放在：

```
NUMA Node 0
```

之后你启动：

```
Node0: 48 threads
Node1: 48 threads
```

Node1 上的 48 个线程可能大量远程访问 Node0 memory。

所以 HPC 中经常强调：

```
thread placement
+
memory placement
```

必须一起考虑。

---

### 18. `numactl` 就是在控制这两件事

例如：

```
numactl --cpunodebind=0 --membind=0 ./app
```

意思是：

```
CPU:
只使用 NUMA Node 0 的 CPU

Memory:
只从 NUMA Node 0 分配
```

于是：

```
             Node 0

        CPU ─────── Memory
        local access
```

类似：

```
numactl --cpunodebind=1 --membind=1 ./app
```

则完全运行在 Node1。

还可以：

```
numactl --interleave=all ./app
```

让物理内存 page 尽量在两个 NUMA Node 之间交错分配：

```
page 0 → node0
page 1 → node1
page 2 → node0
page 3 → node1
...
```

它有时可以利用两个 Socket 的总内存带宽，但并不意味着一定性能更高，需要根据访问模式判断。

---

### 19. Hyper-Threading 和 NUMA 是两个完全不同的维度

现在你应该把 CPU topology 分成两类关系。

第一类是 Core 内部：

```
Physical Core
├ CPU0
└ CPU96
```

这是：

```
SMT / Hyper-Threading
```

第二类是 Socket：

```
Socket0
├ Core0
├ Core1
...
└ local DRAM
```

这是：`NUMA`

因此完整 hierarchy 是：

```
Machine
 │
 ├─ NUMA Node 0 / Socket 0
 │    │
 │    ├─ Core 0
 │    │    ├─ logical CPU
 │    │    └─ logical CPU
 │    │
 │    ├─ Core 1
 │    │    ├─ logical CPU
 │    │    └─ logical CPU
 │    │
 │    └─ ...
 │
 │    local memory
 │
 └─ NUMA Node 1 / Socket 1
      │
      ├─ 48 cores
      │    └─ 2 threads/core
      │
      └─ local memory
```

这就是你以后看 Linux CPU topology 最基本的树。

---

### 20. Flags 不应该一个个背，而应该分类看

你这里：

```
Flags:
fpu ... sse sse2 ...
avx avx2 ...
avx512f ...
avx512_bf16
avx512_fp16
amx_bf16
amx_tile
amx_int8
...
vmx
ept
...
arch_perfmon
pebs
...
cat_l3
mba
...
```

实际上是在说：

> Linux/CPU 暴露了哪些 ISA 和硬件能力。

不需要记住全部几百项。

重点按类别理解。

|类别|代表 Flags|意义|
|---|---|---|
|SIMD|`sse`, `sse2`, `avx`, `avx2`|CPU vector computing|
|AVX-512|`avx512f`, `avx512bw`, `avx512vl` 等|512-bit SIMD|
|AI/低精度|`avx512_bf16`, `avx_vnni`|BF16 / INT8 等计算|
|AMX|`amx_tile`, `amx_bf16`, `amx_int8`|Intel matrix acceleration|
|Virtualization|`vmx`, `ept`, `vpid`|Intel VT-x|
|Performance|`arch_perfmon`, `pebs`, `arch_lbr`|perf/PMU profiling|
|Cache/QoS|`cat_l2`, `cat_l3`, `mba`|Intel RDT|
|Memory/page|`pdpe1gb`|1 GB huge pages|
|Security|`nx`, `smep`, `smap`, `ibrs` 等|CPU security mechanisms|
|Power|`hwp`, `hfi`|hardware power/frequency control|

你做 AI Infra 时尤其应该注意：

```
avx2

avx512*

avx_vnni
avx512_vnni

avx512_bf16

amx_tile
amx_int8
amx_bf16
```

因为它们直接关系 CPU tensor/quantization/kernel 性能。

但 flag 存在并不意味着：

```
程序自动使用它
```

还要看：

```
CPU support
+
OS support
+
compiler
+
compile flags
+
library implementation
```

例如 oneDNN、MKL、PyTorch CPU kernel 可能针对这些 ISA 做不同 dispatch。

---

### 21. `Virtualization: VT-x` 是什么

```
Virtualization: VT-x
```

表示支持 Intel hardware virtualization。

对应 flags 里：

```
vmx
ept
vpid
```

这类功能主要用于：

```
KVM
VMware
QEMU
Virtual Machine
```

如果这是裸机 AI/HPC server，对你的 CUDA/RDMA 程序不是最主要的信息。

---

### 22. 从这两条命令，我们现在能确定什么

到这里，你实际上已经可以给这台机器建立一张基础“身份证”：

|维度|你的机器|
|---|---|
|ISA|x86-64|
|CPU|Intel Xeon Platinum 8469C|
|Socket|2|
|Physical Cores|96|
|SMT|2 threads/core|
|Logical CPUs|192|
|CPU IDs|`0-191`|
|NUMA Nodes|2|
|Node0 CPUs|`0-47,96-143`|
|Node1 CPUs|`48-95,144-191`|
|Node0 Memory|≈ 1 TB|
|Node1 Memory|≈ 1 TB|
|Total Memory|≈ 2 TB|
|Local NUMA distance|10|
|Remote NUMA distance|21|
|L1D|48 KB/core|
|L1I|32 KB/core|
|L2|2 MB/core|
|L3|~100 MB 量级|
|SIMD|AVX2 + AVX-512|
|AI CPU ISA|BF16/VNNI/AMX|

所以只看 `lscpu + numactl -H`，你已经知道了机器的：

```
CPU architecture
       │
       ├── socket topology
       ├── core topology
       ├── SMT topology
       ├── cache hierarchy
       ├── NUMA topology
       ├── memory capacity
       └── CPU ISA capabilities
```

但还不知道另一半非常重要的信息：

```
PCIe topology
GPU topology
NIC topology
DIMM / memory-channel topology
UPI topology
```

---

### 23. 下一步最值得执行的不是更多随机命令，而是把这张拓扑补完整

首先执行：

```
lscpu -e=CPU,NODE,SOCKET,CORE,CACHE,ONLINE
```

它会把：

```
logical CPU
→ physical Core
→ Socket
→ NUMA Node
```

一一展开。

然后：

```
for cpu in 0 1 48 96 144; do
    echo "=== CPU $cpu ==="
    cat /sys/devices/system/cpu/cpu${cpu}/topology/{physical_package_id,core_id,thread_siblings_list}
done
```

你会真正看到：

```
CPU0
 ↓
Socket ?
Core ?
Sibling ?
```

然后看 NUMA：

```
numactl -H
numactl --show
numastat
```

如果有一个运行中的程序：

```
numastat -p <PID>
```

这一步开始把“机器拓扑”和“实际程序”联系起来。

最后如果安装了 hwloc，我非常推荐：

```
lstopo-no-graphics
```

它会直接构建类似：

```
Machine
├ Package L#0
│  ├ NUMANode L#0
│  ├ L3
│  ├ Core
│  │  ├ PU
│  │  └ PU
│  ...
│
└ Package L#1
   ├ NUMANode L#1
   ├ L3
   └ ...
```

这里的 `PU` 就是 Processing Unit，也就是 Linux logical CPU。

---

### 24. 最终应该形成这样的“机器观”

不要把服务器理解成：

```
192 CPU + 2 TB RAM
```

这种模型对于性能分析过于粗糙。

应该理解成：

```
                          Dual-Socket Server
                                  │
                 ┌────────────────┴────────────────┐
                 │                                 │
              Socket 0                          Socket 1
                 │                                 │
          48 physical cores                48 physical cores
                 │                                 │
          2 SMT threads/core                2 SMT threads/core
                 │                                 │
          96 logical CPUs                   96 logical CPUs
                 │                                 │
             shared LLC                        shared LLC
                 │                                 │
          Memory Controller                 Memory Controller
                 │                                 │
            ~1 TB DRAM                        ~1 TB DRAM
                 │                                 │
                 └──────────── UPI ────────────────┘
```

而一个程序真正运行时要考虑的是：

```
Software Thread
      ↓
Logical CPU
      ↓
Physical Core
      ↓
Socket / NUMA Node
      ↓
Cache hierarchy
      ↓
Local / Remote memory
```

这也是为什么服务器性能分析中会不断遇到 `CPU affinity`、`NUMA affinity`、`first touch`、`local memory`、`remote memory`、`thread pinning`、`memory binding` 这些概念。

如果只从你给出的这两段输出开始学习，我建议暂时不要继续向 GPU/PCIe 扩散；先把 `CPU → Core → SMT → Socket → NUMA → Memory` 这一条链彻底搞清楚。等这一层清楚以后，再把 `PCIe Root Complex → GPU/NIC` 接到两个 Socket 下面，整台 AI 服务器的硬件拓扑就会开始变得非常直观。

### 下一步应该怎么继续看

现在先不要急着看 GPU。最合理的下一步是把「192 个 logical CPU 到 physical socket/core」的映射彻底看清楚。

运行：

```
lscpu -e=CPU,NODE,SOCKET,CORE
```

和 lscpu -e 类似。

如果没有 `lstopo`，也可以先用：

```shell
lscpu -e

```

👀 这份输出本质上是在把 Linux 看到的 **192 个逻辑 CPU（logical CPU）逐个展开**，告诉你每个逻辑 CPU 属于哪个 NUMA node、哪个物理 socket、哪个物理 core，以及它共享哪些 cache。它非常适合用来把之前抽象的 `2 Socket × 48 Core × 2 Threads = 192 CPU` 真正落实到具体编号上。

先抓住最重要的结论：

> 你的机器有 **2 个物理 CPU Socket，每个 Socket 48 个物理 Core，每个 Core 开启 2 路 SMT/Hyper-Threading，因此 Linux 一共看到 192 个逻辑 CPU。**

文件中的映射进一步告诉我们：

|物理结构|第一条硬件线程|第二条硬件线程|NUMA|Socket|
|---|---|---|---|---|
|Core 0|CPU 0|CPU 96|0|0|
|Core 1|CPU 1|CPU 97|0|0|
|...|...|...|...|...|
|Core 47|CPU 47|CPU 143|0|0|
|Core 48|CPU 48|CPU 144|1|1|
|Core 49|CPU 49|CPU 145|1|1|
|...|...|...|...|...|
|Core 95|CPU 95|CPU 191|1|1|

也就是说，**CPU 0 和 CPU 96 并不是两个独立的物理 Core，而是同一个物理 Core 0 上的两个硬件线程。** 文件里 CPU 0 映射到 `NODE=0, SOCKET=0, CORE=0`，而 CPU 96 同样映射到 `NODE=0, SOCKET=0, CORE=0`。 粘贴的 Markdown (1) 粘贴的 Markdown (1)

#### 1. 先理解每一列

你的表头是：

```
CPU NODE SOCKET CORE L1d:L1i:L2:L3 ONLINE MAXMHZ MINMHZ
```

可以理解成：

```
Linux logical CPU
        ↓
      CPU
       │
       ├── 属于哪个 NUMA NODE
       ├── 属于哪个物理 SOCKET
       ├── 属于哪个物理 CORE
       │
       └── 使用哪些 Cache
```

例如这一行：

```
10  0  0  10  10:10:10:0  yes  3800  800
```

表示 **Linux logical CPU 10** 位于 NUMA node 0、Socket 0，对应物理 Core 10；它使用编号 10 的 L1d、L1i、L2，而 L3 编号为 0。 粘贴的 Markdown (1)

这里最容易混淆的是：

> `CPU 10` ≠ `Core 10` 这个概念本身。

CPU 这一列是 Linux 调度器看到的 **logical CPU ID**；CORE 才表示物理 core。恰好 CPU 0~95 的编号与 core 编号相同，所以第一眼容易误以为二者是一回事。

#### 2. Hyper-Threading 在这张表里是怎么体现的

真正关键的是比较 CPU 10 和 CPU 106：

```
CPU 10   NODE 0  SOCKET 0  CORE 10
CPU 106  NODE 0  SOCKET 0  CORE 10
```

它们的 `CORE` 完全相同。CPU 10 的记录明确对应 Core 10，CPU 106 后面再次对应同一个 Core 10。 粘贴的 Markdown (1) 粘贴的 Markdown (1)

所以物理关系其实是：

```
Physical Core 10
├── logical CPU 10
└── logical CPU 106
```

这就是 `Thread(s) per core: 2` 的具体含义。

因此：

```
taskset -c 10 ./app
```

表示只允许程序运行在 **Core 10 的一个 hardware thread（logical CPU 10）** 上。

而：

```
taskset -c 10,106 ./app
```

则允许程序运行在**同一个物理 Core 10 的两个 SMT hardware threads** 上。

这两个 logical CPU 会共享很多 core 内部资源，因此绝对不能简单理解成“两颗完整 CPU”。

#### 3. 为什么编号看起来这么奇怪

你的编号方式实际上非常规律。

Socket 0 / NUMA 0 的物理 core 是 Core 0~47。它们对应：

```
第一组 SMT thread：CPU   0 ~ 47
第二组 SMT thread：CPU  96 ~ 143
```

例如文件里 CPU 47 是 `NODE 0 / SOCKET 0 / CORE 47`，而 CPU 143 又回到了 `NODE 0 / SOCKET 0 / CORE 47`。 粘贴的 Markdown (1) 粘贴的 Markdown (1)

Socket 1 / NUMA 1 则是 Core 48~95：

```
第一组 SMT thread：CPU  48 ~ 95
第二组 SMT thread：CPU 144 ~ 191
```

例如 CPU 48 属于 `NODE 1 / SOCKET 1 / CORE 48`，CPU 144 同样属于这个物理 Core 48。 粘贴的 Markdown (1) 粘贴的 Markdown (1)

所以你的完整拓扑可以画成：

```
Machine
│
├── NUMA Node 0 = Socket 0
│   │
│   ├── Physical Core 0
│   │   ├── logical CPU 0
│   │   └── logical CPU 96
│   │
│   ├── Physical Core 1
│   │   ├── logical CPU 1
│   │   └── logical CPU 97
│   │
│   ├── ...
│   │
│   └── Physical Core 47
│       ├── logical CPU 47
│       └── logical CPU 143
│
└── NUMA Node 1 = Socket 1
    │
    ├── Physical Core 48
    │   ├── logical CPU 48
    │   └── logical CPU 144
    │
    ├── ...
    │
    └── Physical Core 95
        ├── logical CPU 95
        └── logical CPU 191
```

所以之前看到：

```
NUMA node0 CPU(s): 0-47,96-143
NUMA node1 CPU(s): 48-95,144-191
```

现在应该就完全能对应上了。

#### 4. Cache 那一列尤其值得看

再看：

```
CPU 10   CORE 10   10:10:10:0
CPU 106  CORE 10   10:10:10:0
```

`L1d:L1i:L2:L3` 完全一样。 粘贴的 Markdown (1) 粘贴的 Markdown (1)

这实际上又从 cache topology 的角度证明：

```
logical CPU 10 ──┐
                 ├── Physical Core 10
logical CPU 106 ─┘
                       │
                       ├── L1D 10
                       ├── L1I 10
                       ├── L2  10
                       │
                       └── L3 0
```

也就是说，两个 SMT sibling 不仅 CORE ID 相同，而且 L1/L2 cache ID 也相同。

再比较 Socket 1，例如 CPU 48：

```
48  1  1  48  48:48:48:1
```

这里最后的 `L3=1`。 粘贴的 Markdown (1)

所以从这份 Linux topology 输出的表示来看：

```
Socket 0 → L3 cache ID 0
Socket 1 → L3 cache ID 1
```

不过这里要注意一个技术细节：**不要把这个 `L3 ID=0/1` 直接理解成处理器内部只有一个简单、单体的物理 L3 cache block。** 对现代 Xeon 来说，实际 LLC 实现比这个 Linux topology ID 抽象复杂得多。这里首先把它理解为 Linux 暴露出来的 cache-sharing topology 即可。

#### 5. 这对绑核有什么实际意义

现在你已经可以真正理解为什么 HPC/AI Infra 场景里不能随便写 CPU affinity。

例如：

```
taskset -c 0-47 ./app
```

你选择的是：

> NUMA 0 / Socket 0 上 48 个不同物理 Core 的第一条 SMT thread。

这是 48 个真正不同的 physical cores。

但：

```
taskset -c 0-23,96-119 ./app
```

虽然也是 **48 logical CPUs**，实际上只有：

> 24 physical cores × 2 SMT threads。

所以：

```
0-47
```

和

```
0-23,96-119
```

Linux 看起来都是 48 logical CPUs，但对于 compute-heavy workload，两者的物理资源结构完全不同。

这也是以后做 NCCL、RDMA、CPU proxy thread、NIC polling thread、DataLoader worker、MPI rank affinity 时必须理解 CPU topology 的原因。

#### 6. 把你目前看到的几个命令统一起来

现在可以把 `lscpu`、`numactl` 和这张表放在同一个模型里：

|工具|主要回答的问题|
|---|---|
|`lscpu`|整台机器有多少 Socket/Core/Thread/NUMA|
|`lscpu -e` / 当前这张表|每个 logical CPU 到底属于哪个 Core/Socket/NUMA/cache|
|`numactl --hardware`|NUMA node 有哪些 CPU、多少内存、node 间距离|
|`taskset`|限制进程可以在哪些 logical CPU 上运行|
|`numactl --cpunodebind`|限制进程在哪个 NUMA node 的 CPU 上运行|
|`numactl --membind`|限制内存从哪个 NUMA node 分配|

因此现在最重要的认知应该从：

> “我的机器有 192 个 CPU。”

升级成：

> **我的机器有 2 个 Socket；每 Socket 48 个 physical cores，共 96 physical cores；每 core 有 2 个 SMT hardware threads，因此 Linux 暴露 192 个 logical CPUs。Socket 0 对应 NUMA 0，Socket 1 对应 NUMA 1；logical CPU `{N, N+96}` 是同一个 physical core 的两个 SMT siblings。**

掌握这一层之后，下一步最值得继续看的就不是更多 CPU 命令了，而是把这张 **CPU/NUMA topology** 和你的 **PCIe → GPU → NIC topology** 接起来。那时就能开始回答 AI Infra 中真正重要的问题：**GPU0 附近是哪颗 CPU、哪个 NUMA node、哪张 NIC；NCCL/RDMA proxy thread 应该绑在哪里；为什么跨 NUMA 的 CPU→GPU/NIC 数据路径可能更差。**

# lspci/nvidiatopo

## Rawlog

```shell
lspci -D | grep -i NVIDIA
0000:08:00.0 3D controller: NVIDIA Corporation Device 2329 (rev a1)
0000:7e:00.0 3D controller: NVIDIA Corporation Device 2329 (rev a1)
0000:a2:00.0 3D controller: NVIDIA Corporation Device 2329 (rev a1)
0000:c6:00.0 3D controller: NVIDIA Corporation Device 2329 (rev a1)
0001:09:00.0 3D controller: NVIDIA Corporation Device 2329 (rev a1)
0001:7f:00.0 3D controller: NVIDIA Corporation Device 2329 (rev a1)
0001:a3:00.0 3D controller: NVIDIA Corporation Device 2329 (rev a1)
0001:c7:00.0 3D controller: NVIDIA Corporation Device 2329 (rev a1)
0001:cb:00.0 Bridge: NVIDIA Corporation Device 22a3 (rev a1)
0001:cc:00.0 Bridge: NVIDIA Corporation Device 22a3 (rev a1)
0001:cd:00.0 Bridge: NVIDIA Corporation Device 22a3 (rev a1)
0001:ce:00.0 Bridge: NVIDIA Corporation Device 22a3 (rev a1)

lspci -D | grep -Ei 'Ethernet|Network|InfiniBand'
0000:2c:00.0 Ethernet controller: Red Hat, Inc. Virtio network device (rev 01)
0000:2d:00.0 Ethernet controller: Red Hat, Inc. Virtio network device (rev 01)
0000:7f:00.0 Ethernet controller: Mellanox Technologies MT43244 BlueField-3 integrated ConnectX-7 network controller (rev 01)
0000:7f:00.1 Ethernet controller: Mellanox Technologies MT43244 BlueField-3 integrated ConnectX-7 network controller (rev 01)
0000:c7:00.0 Ethernet controller: Mellanox Technologies MT43244 BlueField-3 integrated ConnectX-7 network controller (rev 01)
0000:c7:00.1 Ethernet controller: Mellanox Technologies MT43244 BlueField-3 integrated ConnectX-7 network controller (rev 01)
0001:08:00.0 Ethernet controller: Mellanox Technologies MT43244 BlueField-3 integrated ConnectX-7 network controller (rev 01)
0001:08:00.1 Ethernet controller: Mellanox Technologies MT43244 BlueField-3 integrated ConnectX-7 network controller (rev 01)
0001:a2:00.0 Ethernet controller: Mellanox Technologies MT43244 BlueField-3 integrated ConnectX-7 network controller (rev 01)
0001:a2:00.1 Ethernet controller: Mellanox Technologies MT43244 BlueField-3 integrated ConnectX-7 network controller (rev 01)

nvidia-smi \
  --query-gpu=index,name,uuid,pci.bus_id \
  --format=csv
index, name, uuid, pci.bus_id
0, NVIDIA H20, GPU-6de193f4-4dfd-a94a-6743-b7cb78e03ef3, 00000000:08:00.0
1, NVIDIA H20, GPU-60f57f52-f102-4705-231c-92ccba298841, 00000000:7E:00.0
2, NVIDIA H20, GPU-6925f419-1fed-2341-c9a5-29a85bef6ac4, 00000000:A2:00.0
3, NVIDIA H20, GPU-72421f81-3b4d-2e77-0e2b-51d2216be574, 00000000:C6:00.0
4, NVIDIA H20, GPU-13d5871d-5ad4-7d6b-bfcb-106e80c2ffb8, 00000001:09:00.0
5, NVIDIA H20, GPU-45b4cff6-1dfb-5e15-7080-e80d9a4136a0, 00000001:7F:00.0
6, NVIDIA H20, GPU-09cbf23c-8a77-5325-b45c-c2fa69f826e1, 00000001:A3:00.0
7, NVIDIA H20, GPU-1adc18a1-09e6-1bcb-81c3-47df5fdee08a, 00000001:C7:00.0

lspci -tvv; for d in \
> 0000:08:00.0 \
> 0000:7e:00.0 \
> 0000:a2:00.0 \
> 0000:c6:00.0 \
> 0001:09:00.0 \
> 0001:7f:00.0 \
> 0001:a3:00.0 \
> 0001:c7:00.0 \
> 0000:7f:00.0 \
> 0000:c7:00.0 \
> 0001:08:00.0 \
> 0001:a2:00.0
> do
>     echo -n "$d NUMA="
>     cat /sys/bus/pci/devices/$d/numa_node
> done
0000:08:00.0 NUMA=0
0000:7e:00.0 NUMA=0
0000:a2:00.0 NUMA=0
0000:c6:00.0 NUMA=0
0001:09:00.0 NUMA=1
0001:7f:00.0 NUMA=1
0001:a3:00.0 NUMA=1
0001:c7:00.0 NUMA=1
0000:7f:00.0 NUMA=0
0000:c7:00.0 NUMA=0
0001:08:00.0 NUMA=1
0001:a2:00.0 NUMA=1

nvidia-smi topo -m
	[4mGPU0	GPU1	GPU2	GPU3	GPU4	GPU5	GPU6	GPU7	NIC0	NIC1	NIC2	NIC3	CPU Affinity	NUMA Affinity	GPU NUMA ID[0m
GPU0	 X 	NV18	NV18	NV18	NV18	NV18	NV18	NV18	NODE	NODE	SYS	SYS	0-47,96-143	0		N/A
GPU1	NV18	 X 	NV18	NV18	NV18	NV18	NV18	NV18	PIX	NODE	SYS	SYS	0-47,96-143	0		N/A
GPU2	NV18	NV18	 X 	NV18	NV18	NV18	NV18	NV18	NODE	NODE	SYS	SYS	0-47,96-143	0		N/A
GPU3	NV18	NV18	NV18	 X 	NV18	NV18	NV18	NV18	NODE	PIX	SYS	SYS	0-47,96-143	0		N/A
GPU4	NV18	NV18	NV18	NV18	 X 	NV18	NV18	NV18	SYS	SYS	PIX	NODE	48-95,144-191	1		N/A
GPU5	NV18	NV18	NV18	NV18	NV18	 X 	NV18	NV18	SYS	SYS	NODE	NODE	48-95,144-191	1		N/A
GPU6	NV18	NV18	NV18	NV18	NV18	NV18	 X 	NV18	SYS	SYS	NODE	PIX	48-95,144-191	1		N/A
GPU7	NV18	NV18	NV18	NV18	NV18	NV18	NV18	 X 	SYS	SYS	NODE	NODE	48-95,144-191	1		N/A
NIC0	NODE	PIX	NODE	NODE	SYS	SYS	SYS	SYS	 X 	NODE	SYS	SYS				
NIC1	NODE	NODE	NODE	PIX	SYS	SYS	SYS	SYS	NODE	 X 	SYS	SYS				
NIC2	SYS	SYS	SYS	SYS	PIX	NODE	NODE	NODE	SYS	SYS	 X 	NODE				
NIC3	SYS	SYS	SYS	SYS	NODE	NODE	PIX	NODE	SYS	SYS	NODE	 X 				

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  NV#  = Connection traversing a bonded set of # NVLinks

NIC Legend:

  NIC0: mlx5_bond_0
  NIC1: mlx5_bond_1
  NIC2: mlx5_bond_2
  NIC3: mlx5_bond_3

nvidia-smi topo -mp
        GPU0    GPU1    GPU2    GPU3    GPU4    GPU5    GPU6    GPU7    NIC0    NIC1    NIC2    NIC3    CPU Affinity    NUMA Affinity      GPU NUMA ID
GPU0     X      NODE    NODE    NODE    SYS     SYS     SYS     SYS     NODE    NODE    SYS     SYS     0-47,96-143     0         N/A
GPU1    NODE     X      NODE    NODE    SYS     SYS     SYS     SYS     PIX     NODE    SYS     SYS     0-47,96-143     0         N/A
GPU2    NODE    NODE     X      NODE    SYS     SYS     SYS     SYS     NODE    NODE    SYS     SYS     0-47,96-143     0         N/A
GPU3    NODE    NODE    NODE     X      SYS     SYS     SYS     SYS     NODE    PIX     SYS     SYS     0-47,96-143     0         N/A
GPU4    SYS     SYS     SYS     SYS      X      NODE    NODE    NODE    SYS     SYS     PIX     NODE    48-95,144-191   1         N/A
GPU5    SYS     SYS     SYS     SYS     NODE     X      NODE    NODE    SYS     SYS     NODE    NODE    48-95,144-191   1         N/A
GPU6    SYS     SYS     SYS     SYS     NODE    NODE     X      NODE    SYS     SYS     NODE    PIX     48-95,144-191   1         N/A
GPU7    SYS     SYS     SYS     SYS     NODE    NODE    NODE     X      SYS     SYS     NODE    NODE    48-95,144-191   1         N/A
NIC0    NODE    PIX     NODE    NODE    SYS     SYS     SYS     SYS      X      NODE    SYS     SYS
NIC1    NODE    NODE    NODE    PIX     SYS     SYS     SYS     SYS     NODE     X      SYS     SYS
NIC2    SYS     SYS     SYS     SYS     PIX     NODE    NODE    NODE    SYS     SYS      X      NODE
NIC3    SYS     SYS     SYS     SYS     NODE    NODE    PIX     NODE    SYS     SYS     NODE     X 

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge

NIC Legend:

  NIC0: mlx5_bond_0
  NIC1: mlx5_bond_1
  NIC2: mlx5_bond_2
  NIC3: mlx5_bond_3
  
lspci -tvv
-+-[0001:ff]-+-00.0  Intel Corporation Device 324c
 |           +-00.1  Intel Corporation Device 324c
 |           +-00.2  Intel Corporation Device 324c
 |           +-00.3  Intel Corporation Device 324c
 |           +-00.4  Intel Corporation Device 324c
 |           +-00.5  Intel Corporation Device 324c
 |           +-00.6  Intel Corporation Device 324c
 |           +-00.7  Intel Corporation Device 324c
 |           +-01.0  Intel Corporation Device 324c
 |           +-01.1  Intel Corporation Device 324c
 |           +-01.2  Intel Corporation Device 324c
 |           +-01.3  Intel Corporation Device 324c
 |           +-01.4  Intel Corporation Device 324c
 |           +-01.5  Intel Corporation Device 324c
 |           +-01.6  Intel Corporation Device 324c
 |           +-01.7  Intel Corporation Device 324c
 |           +-02.0  Intel Corporation Device 324c
 |           +-02.1  Intel Corporation Device 324c
 |           +-02.2  Intel Corporation Device 324c
 |           +-02.3  Intel Corporation Device 324c
 |           +-02.4  Intel Corporation Device 324c
 |           +-02.5  Intel Corporation Device 324c
 |           +-02.6  Intel Corporation Device 324c
 |           +-02.7  Intel Corporation Device 324c
 |           +-03.0  Intel Corporation Device 324c
 |           +-03.1  Intel Corporation Device 324c
 |           +-03.2  Intel Corporation Device 324c
 |           +-03.3  Intel Corporation Device 324c
 |           +-03.4  Intel Corporation Device 324c
 |           +-03.5  Intel Corporation Device 324c
 |           +-03.6  Intel Corporation Device 324c
 |           +-03.7  Intel Corporation Device 324c
 |           +-04.0  Intel Corporation Device 324c
 |           +-04.1  Intel Corporation Device 324c
 |           +-04.2  Intel Corporation Device 324c
 |           +-04.3  Intel Corporation Device 324c
 |           +-04.4  Intel Corporation Device 324c
 |           +-04.5  Intel Corporation Device 324c
 |           +-04.6  Intel Corporation Device 324c
 |           +-04.7  Intel Corporation Device 324c
 |           +-05.0  Intel Corporation Device 324c
 |           +-05.1  Intel Corporation Device 324c
 |           +-05.2  Intel Corporation Device 324c
 |           +-05.3  Intel Corporation Device 324c
 |           +-05.4  Intel Corporation Device 324c
 |           +-05.5  Intel Corporation Device 324c
 |           +-05.6  Intel Corporation Device 324c
 |           +-05.7  Intel Corporation Device 324c
 |           +-06.0  Intel Corporation Device 324c
 |           +-06.1  Intel Corporation Device 324c
 |           +-06.2  Intel Corporation Device 324c
 |           +-06.3  Intel Corporation Device 324c
 |           +-0a.0  Intel Corporation Device 324d
 |           +-0a.1  Intel Corporation Device 324d
 |           +-0a.2  Intel Corporation Device 324d
 |           +-0a.3  Intel Corporation Device 324d
 |           +-0a.4  Intel Corporation Device 324d
 |           +-0a.5  Intel Corporation Device 324d
 |           +-0a.6  Intel Corporation Device 324d
 |           +-0a.7  Intel Corporation Device 324d
 |           +-0b.0  Intel Corporation Device 324d
 |           +-0b.1  Intel Corporation Device 324d
 |           +-0b.2  Intel Corporation Device 324d
 |           +-0b.3  Intel Corporation Device 324d
 |           +-0b.4  Intel Corporation Device 324d
 |           +-0b.5  Intel Corporation Device 324d
 |           +-0b.6  Intel Corporation Device 324d
 |           +-0b.7  Intel Corporation Device 324d
 |           +-0c.0  Intel Corporation Device 324d
 |           +-0c.1  Intel Corporation Device 324d
 |           +-0c.2  Intel Corporation Device 324d
 |           +-0c.3  Intel Corporation Device 324d
 |           +-0c.4  Intel Corporation Device 324d
 |           +-0c.5  Intel Corporation Device 324d
 |           +-0c.6  Intel Corporation Device 324d
 |           +-0c.7  Intel Corporation Device 324d
 |           +-0d.0  Intel Corporation Device 324d
 |           +-0d.1  Intel Corporation Device 324d
 |           +-0d.2  Intel Corporation Device 324d
 |           +-0d.3  Intel Corporation Device 324d
 |           +-0d.4  Intel Corporation Device 324d
 |           +-0d.5  Intel Corporation Device 324d
 |           +-0d.6  Intel Corporation Device 324d
 |           +-0d.7  Intel Corporation Device 324d
 |           +-0e.0  Intel Corporation Device 324d
 |           +-0e.1  Intel Corporation Device 324d
 |           +-0e.2  Intel Corporation Device 324d
 |           +-0e.3  Intel Corporation Device 324d
 |           +-0e.4  Intel Corporation Device 324d
 |           +-0e.5  Intel Corporation Device 324d
 |           +-0e.6  Intel Corporation Device 324d
 |           +-0e.7  Intel Corporation Device 324d
 |           +-0f.0  Intel Corporation Device 324d
 |           +-0f.1  Intel Corporation Device 324d
 |           +-0f.2  Intel Corporation Device 324d
 |           +-0f.3  Intel Corporation Device 324d
 |           +-0f.4  Intel Corporation Device 324d
 |           +-0f.5  Intel Corporation Device 324d
 |           +-0f.6  Intel Corporation Device 324d
 |           +-0f.7  Intel Corporation Device 324d
 |           +-10.0  Intel Corporation Device 324d
 |           +-10.1  Intel Corporation Device 324d
 |           +-10.2  Intel Corporation Device 324d
 |           +-10.3  Intel Corporation Device 324d
 |           +-1d.0  Intel Corporation Device 344f
 |           +-1d.1  Intel Corporation Device 3457
 |           +-1e.0  Intel Corporation Device 3258
 |           +-1e.1  Intel Corporation Device 3259
 |           +-1e.2  Intel Corporation Device 325a
 |           +-1e.3  Intel Corporation Device 325b
 |           +-1e.4  Intel Corporation Device 325c
 |           +-1e.5  Intel Corporation Device 325d
 |           +-1e.6  Intel Corporation Device 325e
 |           \-1e.7  Intel Corporation Device 325f
 +-[0001:fe]-+-00.0  Intel Corporation Device 3250
 |           +-00.1  Intel Corporation Device 3251
 |           +-00.2  Intel Corporation Device 3252
 |           +-00.3  Intel Corporation Ice Lake IEH
 |           +-00.5  Intel Corporation Device 3255
 |           +-01.0  Intel Corporation Device 3240
 |           +-01.1  Intel Corporation Device 3241
 |           +-01.2  Intel Corporation Device 3242
 |           +-02.0  Intel Corporation Device 3240
 |           +-02.1  Intel Corporation Device 3241
 |           +-02.2  Intel Corporation Device 3242
 |           +-03.0  Intel Corporation Device 3240
 |           +-03.1  Intel Corporation Device 3241
 |           +-03.2  Intel Corporation Device 3242
 |           +-04.0  Intel Corporation Device 3240
 |           +-04.1  Intel Corporation Device 3241
 |           +-04.2  Intel Corporation Device 3242
 |           +-05.0  Intel Corporation Device 3245
 |           +-05.1  Intel Corporation Device 3246
 |           +-05.2  Intel Corporation Device 3247
 |           +-06.0  Intel Corporation Device 3245
 |           +-06.1  Intel Corporation Device 3246
 |           +-06.2  Intel Corporation Device 3247
 |           +-07.0  Intel Corporation Device 3245
 |           +-07.1  Intel Corporation Device 3246
 |           +-07.2  Intel Corporation Device 3247
 |           +-08.0  Intel Corporation Device 3245
 |           +-08.1  Intel Corporation Device 3246
 |           +-08.2  Intel Corporation Device 3247
 |           +-0c.0  Intel Corporation Device 324a
 |           +-0d.0  Intel Corporation Device 324a
 |           +-0e.0  Intel Corporation Device 324a
 |           +-0f.0  Intel Corporation Device 324a
 |           +-1a.0  Intel Corporation Device 2880
 |           +-1b.0  Intel Corporation Device 2880
 |           +-1c.0  Intel Corporation Device 2880
 |           \-1d.0  Intel Corporation Device 2880
 +-[0001:f6]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           +-01.0  Intel Corporation Device 0b25
 |           \-02.0  Intel Corporation Device 0cfe
 +-[0001:f1]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           +-01.0  Intel Corporation Device 0b25
 |           \-02.0  Intel Corporation Device 0cfe
 +-[0001:ec]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           +-01.0  Intel Corporation Device 0b25
 |           \-02.0  Intel Corporation Device 0cfe
 +-[0001:ea]---00.0  Intel Corporation Device 2710
 +-[0001:e8]---00.0  Intel Corporation Device 4940
 +-[0001:e7]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           +-01.0  Intel Corporation Device 0b25
 |           +-02.0  Intel Corporation Device 0cfe
 |           +-03.0  Intel Corporation Ice Lake MSM
 |           \-03.1  Intel Corporation Ice Lake PMON MSM
 +-[0001:c3]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           \-01.0-[c4-cf]----00.0-[c5-cf]--+-00.0-[c6]----00.0  Broadcom / LSI Virtual PCIe Placeholder Endpoint
 |                                           +-01.0-[c7]----00.0  NVIDIA Corporation Device 2329
 |                                           +-02.0-[c8]----00.0  Intel Corporation NVMe DC SSD [3DNAND, Sentinel Rock Controller]
 |                                           +-03.0-[c9-ce]--+-00.0-[ca-ce]--+-00.0-[cb]----00.0  NVIDIA Corporation Device 22a3
 |                                           |               |               +-01.0-[cc]----00.0  NVIDIA Corporation Device 22a3
 |                                           |               |               +-02.0-[cd]----00.0  NVIDIA Corporation Device 22a3
 |                                           |               |               \-03.0-[ce]----00.0  NVIDIA Corporation Device 22a3
 |                                           |               \-00.1  PMC-Sierra Inc. Device 4128
 |                                           \-1f.0-[cf]----00.0  Broadcom / LSI PCIe Switch management endpoint
 +-[0001:9f]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           \-01.0-[a0-a4]----00.0-[a1-a4]--+-00.0-[a2]--+-00.0  Mellanox Technologies MT43244 BlueField-3 integrated ConnectX-7 network controller
 |                                           |            \-00.1  Mellanox Technologies MT43244 BlueField-3 integrated ConnectX-7 network controller
 |                                           +-01.0-[a3]----00.0  NVIDIA Corporation Device 2329
 |                                           \-02.0-[a4]----00.0  Broadcom / LSI Virtual PCIe Placeholder Endpoint
 +-[0001:7b]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           \-01.0-[7c-81]----00.0-[7d-81]--+-00.0-[7e]----00.0  Broadcom / LSI Virtual PCIe Placeholder Endpoint
 |                                           +-01.0-[7f]----00.0  NVIDIA Corporation Device 2329
 |                                           +-02.0-[80]----00.0  Intel Corporation NVMe DC SSD [3DNAND, Sentinel Rock Controller]
 |                                           \-1f.0-[81]----00.0  Broadcom / LSI PCIe Switch management endpoint
 +-[0001:29]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           \-01.0-[2a]--
 +-[0001:05]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           \-01.0-[06-0a]----00.0-[07-0a]--+-00.0-[08]--+-00.0  Mellanox Technologies MT43244 BlueField-3 integrated ConnectX-7 network controller
 |                                           |            \-00.1  Mellanox Technologies MT43244 BlueField-3 integrated ConnectX-7 network controller
 |                                           +-01.0-[09]----00.0  NVIDIA Corporation Device 2329
 |                                           \-02.0-[0a]----00.0  Broadcom / LSI Virtual PCIe Placeholder Endpoint
 +-[0001:00]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           \-00.4  Intel Corporation Device 0b23
 +-[0000:ff]-+-00.0  Intel Corporation Device 324c
 |           +-00.1  Intel Corporation Device 324c
 |           +-00.2  Intel Corporation Device 324c
 |           +-00.3  Intel Corporation Device 324c
 |           +-00.4  Intel Corporation Device 324c
 |           +-00.5  Intel Corporation Device 324c
 |           +-00.6  Intel Corporation Device 324c
 |           +-00.7  Intel Corporation Device 324c
 |           +-01.0  Intel Corporation Device 324c
 |           +-01.1  Intel Corporation Device 324c
 |           +-01.2  Intel Corporation Device 324c
 |           +-01.3  Intel Corporation Device 324c
 |           +-01.4  Intel Corporation Device 324c
 |           +-01.5  Intel Corporation Device 324c
 |           +-01.6  Intel Corporation Device 324c
 |           +-01.7  Intel Corporation Device 324c
 |           +-02.0  Intel Corporation Device 324c
 |           +-02.1  Intel Corporation Device 324c
 |           +-02.2  Intel Corporation Device 324c
 |           +-02.3  Intel Corporation Device 324c
 |           +-02.4  Intel Corporation Device 324c
 |           +-02.5  Intel Corporation Device 324c
 |           +-02.6  Intel Corporation Device 324c
 |           +-02.7  Intel Corporation Device 324c
 |           +-03.0  Intel Corporation Device 324c
 |           +-03.1  Intel Corporation Device 324c
 |           +-03.2  Intel Corporation Device 324c
 |           +-03.3  Intel Corporation Device 324c
 |           +-03.4  Intel Corporation Device 324c
 |           +-03.5  Intel Corporation Device 324c
 |           +-03.6  Intel Corporation Device 324c
 |           +-03.7  Intel Corporation Device 324c
 |           +-04.0  Intel Corporation Device 324c
 |           +-04.1  Intel Corporation Device 324c
 |           +-04.2  Intel Corporation Device 324c
 |           +-04.3  Intel Corporation Device 324c
 |           +-04.4  Intel Corporation Device 324c
 |           +-04.5  Intel Corporation Device 324c
 |           +-04.6  Intel Corporation Device 324c
 |           +-04.7  Intel Corporation Device 324c
 |           +-05.0  Intel Corporation Device 324c
 |           +-05.1  Intel Corporation Device 324c
 |           +-05.2  Intel Corporation Device 324c
 |           +-05.3  Intel Corporation Device 324c
 |           +-05.4  Intel Corporation Device 324c
 |           +-05.5  Intel Corporation Device 324c
 |           +-05.6  Intel Corporation Device 324c
 |           +-05.7  Intel Corporation Device 324c
 |           +-06.0  Intel Corporation Device 324c
 |           +-06.1  Intel Corporation Device 324c
 |           +-06.2  Intel Corporation Device 324c
 |           +-06.3  Intel Corporation Device 324c
 |           +-0a.0  Intel Corporation Device 324d
 |           +-0a.1  Intel Corporation Device 324d
 |           +-0a.2  Intel Corporation Device 324d
 |           +-0a.3  Intel Corporation Device 324d
 |           +-0a.4  Intel Corporation Device 324d
 |           +-0a.5  Intel Corporation Device 324d
 |           +-0a.6  Intel Corporation Device 324d
 |           +-0a.7  Intel Corporation Device 324d
 |           +-0b.0  Intel Corporation Device 324d
 |           +-0b.1  Intel Corporation Device 324d
 |           +-0b.2  Intel Corporation Device 324d
 |           +-0b.3  Intel Corporation Device 324d
 |           +-0b.4  Intel Corporation Device 324d
 |           +-0b.5  Intel Corporation Device 324d
 |           +-0b.6  Intel Corporation Device 324d
 |           +-0b.7  Intel Corporation Device 324d
 |           +-0c.0  Intel Corporation Device 324d
 |           +-0c.1  Intel Corporation Device 324d
 |           +-0c.2  Intel Corporation Device 324d
 |           +-0c.3  Intel Corporation Device 324d
 |           +-0c.4  Intel Corporation Device 324d
 |           +-0c.5  Intel Corporation Device 324d
 |           +-0c.6  Intel Corporation Device 324d
 |           +-0c.7  Intel Corporation Device 324d
 |           +-0d.0  Intel Corporation Device 324d
 |           +-0d.1  Intel Corporation Device 324d
 |           +-0d.2  Intel Corporation Device 324d
 |           +-0d.3  Intel Corporation Device 324d
 |           +-0d.4  Intel Corporation Device 324d
 |           +-0d.5  Intel Corporation Device 324d
 |           +-0d.6  Intel Corporation Device 324d
 |           +-0d.7  Intel Corporation Device 324d
 |           +-0e.0  Intel Corporation Device 324d
 |           +-0e.1  Intel Corporation Device 324d
 |           +-0e.2  Intel Corporation Device 324d
 |           +-0e.3  Intel Corporation Device 324d
 |           +-0e.4  Intel Corporation Device 324d
 |           +-0e.5  Intel Corporation Device 324d
 |           +-0e.6  Intel Corporation Device 324d
 |           +-0e.7  Intel Corporation Device 324d
 |           +-0f.0  Intel Corporation Device 324d
 |           +-0f.1  Intel Corporation Device 324d
 |           +-0f.2  Intel Corporation Device 324d
 |           +-0f.3  Intel Corporation Device 324d
 |           +-0f.4  Intel Corporation Device 324d
 |           +-0f.5  Intel Corporation Device 324d
 |           +-0f.6  Intel Corporation Device 324d
 |           +-0f.7  Intel Corporation Device 324d
 |           +-10.0  Intel Corporation Device 324d
 |           +-10.1  Intel Corporation Device 324d
 |           +-10.2  Intel Corporation Device 324d
 |           +-10.3  Intel Corporation Device 324d
 |           +-1d.0  Intel Corporation Device 344f
 |           +-1d.1  Intel Corporation Device 3457
 |           +-1e.0  Intel Corporation Device 3258
 |           +-1e.1  Intel Corporation Device 3259
 |           +-1e.2  Intel Corporation Device 325a
 |           +-1e.3  Intel Corporation Device 325b
 |           +-1e.4  Intel Corporation Device 325c
 |           +-1e.5  Intel Corporation Device 325d
 |           +-1e.6  Intel Corporation Device 325e
 |           \-1e.7  Intel Corporation Device 325f
 +-[0000:fe]-+-00.0  Intel Corporation Device 3250
 |           +-00.1  Intel Corporation Device 3251
 |           +-00.2  Intel Corporation Device 3252
 |           +-00.3  Intel Corporation Ice Lake IEH
 |           +-00.5  Intel Corporation Device 3255
 |           +-01.0  Intel Corporation Device 3240
 |           +-01.1  Intel Corporation Device 3241
 |           +-01.2  Intel Corporation Device 3242
 |           +-02.0  Intel Corporation Device 3240
 |           +-02.1  Intel Corporation Device 3241
 |           +-02.2  Intel Corporation Device 3242
 |           +-03.0  Intel Corporation Device 3240
 |           +-03.1  Intel Corporation Device 3241
 |           +-03.2  Intel Corporation Device 3242
 |           +-04.0  Intel Corporation Device 3240
 |           +-04.1  Intel Corporation Device 3241
 |           +-04.2  Intel Corporation Device 3242
 |           +-05.0  Intel Corporation Device 3245
 |           +-05.1  Intel Corporation Device 3246
 |           +-05.2  Intel Corporation Device 3247
 |           +-06.0  Intel Corporation Device 3245
 |           +-06.1  Intel Corporation Device 3246
 |           +-06.2  Intel Corporation Device 3247
 |           +-07.0  Intel Corporation Device 3245
 |           +-07.1  Intel Corporation Device 3246
 |           +-07.2  Intel Corporation Device 3247
 |           +-08.0  Intel Corporation Device 3245
 |           +-08.1  Intel Corporation Device 3246
 |           +-08.2  Intel Corporation Device 3247
 |           +-0c.0  Intel Corporation Device 324a
 |           +-0d.0  Intel Corporation Device 324a
 |           +-0e.0  Intel Corporation Device 324a
 |           +-0f.0  Intel Corporation Device 324a
 |           +-1a.0  Intel Corporation Device 2880
 |           +-1b.0  Intel Corporation Device 2880
 |           +-1c.0  Intel Corporation Device 2880
 |           \-1d.0  Intel Corporation Device 2880
 +-[0000:f6]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           +-01.0  Intel Corporation Device 0b25
 |           \-02.0  Intel Corporation Device 0cfe
 +-[0000:f1]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           +-01.0  Intel Corporation Device 0b25
 |           \-02.0  Intel Corporation Device 0cfe
 +-[0000:ec]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           +-01.0  Intel Corporation Device 0b25
 |           \-02.0  Intel Corporation Device 0cfe
 +-[0000:ea]---00.0  Intel Corporation Device 2710
 +-[0000:e8]---00.0  Intel Corporation Device 4940
 +-[0000:e7]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           +-01.0  Intel Corporation Device 0b25
 |           +-02.0  Intel Corporation Device 0cfe
 |           +-03.0  Intel Corporation Ice Lake MSM
 |           \-03.1  Intel Corporation Ice Lake PMON MSM
 +-[0000:c3]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           \-01.0-[c4-c9]----00.0-[c5-c9]--+-00.0-[c6]----00.0  NVIDIA Corporation Device 2329
 |                                           +-01.0-[c7]--+-00.0  Mellanox Technologies MT43244 BlueField-3 integrated ConnectX-7 network controller
 |                                           |            \-00.1  Mellanox Technologies MT43244 BlueField-3 integrated ConnectX-7 network controller
 |                                           +-02.0-[c8]----00.0  Intel Corporation NVMe DC SSD [3DNAND, Sentinel Rock Controller]
 |                                           \-1f.0-[c9]----00.0  Broadcom / LSI PCIe Switch management endpoint
 +-[0000:9f]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           \-01.0-[a0-a4]----00.0-[a1-a4]--+-00.0-[a2]----00.0  NVIDIA Corporation Device 2329
 |                                           +-01.0-[a3]----00.0  Broadcom / LSI Virtual PCIe Placeholder Endpoint
 |                                           \-02.0-[a4]----00.0  Broadcom / LSI Virtual PCIe Placeholder Endpoint
 +-[0000:7b]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           \-01.0-[7c-81]----00.0-[7d-81]--+-00.0-[7e]----00.0  NVIDIA Corporation Device 2329
 |                                           +-01.0-[7f]--+-00.0  Mellanox Technologies MT43244 BlueField-3 integrated ConnectX-7 network controller
 |                                           |            \-00.1  Mellanox Technologies MT43244 BlueField-3 integrated ConnectX-7 network controller
 |                                           +-02.0-[80]----00.0  Intel Corporation NVMe DC SSD [3DNAND, Sentinel Rock Controller]
 |                                           \-1f.0-[81]----00.0  Broadcom / LSI PCIe Switch management endpoint
 +-[0000:29]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           \-01.0-[2a-4b]----00.0-[2b-4b]--+-00.0-[2c]--+-00.0  Red Hat, Inc. Virtio network device
 |                                           |            \-00.1  Red Hat, Inc. Virtio block device
 |                                           +-01.0-[2d]----00.0  Red Hat, Inc. Virtio network device
 |                                           +-02.0-[2e]--
 |                                           +-03.0-[2f]--
 |                                           +-04.0-[30]--
 |                                           +-05.0-[31]--
 |                                           +-06.0-[32]--
 |                                           +-07.0-[33]--
 |                                           +-08.0-[34]--
 |                                           +-09.0-[35]--
 |                                           +-0a.0-[36]--
 |                                           +-0b.0-[37]--
 |                                           +-0c.0-[38]--
 |                                           +-0d.0-[39]--
 |                                           +-0e.0-[3a]--
 |                                           +-0f.0-[3b]--
 |                                           +-10.0-[3c]--
 |                                           +-11.0-[3d]--
 |                                           +-12.0-[3e]--
 |                                           +-13.0-[3f]--
 |                                           +-14.0-[40]--
 |                                           +-15.0-[41]--
 |                                           +-16.0-[42]--
 |                                           +-17.0-[43]--
 |                                           +-18.0-[44]--
 |                                           +-19.0-[45]--
 |                                           +-1a.0-[46]--
 |                                           +-1b.0-[47]--
 |                                           +-1c.0-[48]--
 |                                           +-1d.0-[49]--
 |                                           +-1e.0-[4a]--
 |                                           \-1f.0-[4b]--
 +-[0000:05]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
 |           +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
 |           +-00.2  Intel Corporation Ice Lake RAS
 |           +-00.4  Intel Corporation Device 0b23
 |           \-01.0-[06-0a]----00.0-[07-0a]--+-00.0-[08]----00.0  NVIDIA Corporation Device 2329
 |                                           +-01.0-[09]----00.0  Broadcom / LSI Virtual PCIe Placeholder Endpoint
 |                                           \-02.0-[0a]----00.0  Broadcom / LSI Virtual PCIe Placeholder Endpoint
 \-[0000:00]-+-00.0  Intel Corporation Ice Lake Memory Map/VT-d
             +-00.1  Intel Corporation Ice Lake Mesh 2 PCIe
             +-00.2  Intel Corporation Ice Lake RAS
             +-00.4  Intel Corporation Device 0b23
             +-0f.0-[01-02]----00.0-[02]----00.0  ASPEED Technology, Inc. ASPEED Graphics Family
             +-14.0  Intel Corporation Device 1bcd
             +-14.2  Intel Corporation Device 1bce
             +-14.4  Intel Corporation Device 1bfe
             +-15.0  Intel Corporation Device 1bff
             +-16.0  Intel Corporation Device 1be0
             +-16.1  Intel Corporation Device 1be1
             +-16.4  Intel Corporation Device 1be4
             +-17.0  Intel Corporation Device 1ba2
             +-18.0  Intel Corporation Device 1bf2
             +-19.0  Intel Corporation Device 1bd2
             +-1f.0  Intel Corporation Device 1b81
             +-1f.3  Intel Corporation Device 1bc8
             +-1f.4  Intel Corporation Device 1bc9
             \-1f.5  Intel Corporation Device 1bca
```

## Lspci

把这几组输出合起来看，你现在已经得到了这台 8×H20 机器非常重要的一张“骨架图”：**8 张 GPU 被平均分布到两个 PCIe/NUMA 域；4 组 BlueField-3 / ConnectX-7 网络设备也按 2+2 分布在两个 NUMA 域；与此同时存在 4 个 NVIDIA NVSwitch PCIe 管理设备。**

先建立最核心的对应关系：

|NUMA|PCI Domain|GPU|GPU PCI BDF|高速网络设备|
|---|---|---|---|---|
|NUMA 0|`0000`|GPU0|`0000:08:00.0`|`0000:7f:00.[0,1]`|
|NUMA 0|`0000`|GPU1|`0000:7e:00.0`|`0000:c7:00.[0,1]`|
|NUMA 0|`0000`|GPU2|`0000:a2:00.0`||
|NUMA 0|`0000`|GPU3|`0000:c6:00.0`||
|NUMA 1|`0001`|GPU4|`0001:09:00.0`|`0001:08:00.[0,1]`|
|NUMA 1|`0001`|GPU5|`0001:7f:00.0`|`0001:a2:00.[0,1]`|
|NUMA 1|`0001`|GPU6|`0001:a3:00.0`||
|NUMA 1|`0001`|GPU7|`0001:c7:00.0`||

因此从宏观上，你可以先把机器想象成：

```
                         8 × NVIDIA H20
                              │
                    NVLink / NVSwitch Fabric
                              │
             ┌────────────────┴────────────────┐
             │                                 │
        NUMA Node 0                       NUMA Node 1
        PCI domain 0000                   PCI domain 0001
             │                                 │
     ┌───────┼────────┐                ┌───────┼────────┐
     │       │        │                │       │        │
   GPU0    GPU1     GPU2 GPU3         GPU4    GPU5     GPU6 GPU7
   08      7e       a2  c6           09      7f       a3  c7
     │                                 │
     ├─ BF3/CX7 @ 7f                   ├─ BF3/CX7 @ 08
     └─ BF3/CX7 @ c7                   └─ BF3/CX7 @ a2
```

这张图还没有精确到“哪个 GPU 与哪个 NIC 共用 PCIe switch/root port”，因为那一步必须结合完整的 `lspci -tvv` 和 `nvidia-smi topo -m/-mp`。但**CPU/NUMA/PCI segment 的一级结构已经非常清晰**。

### 1. `0000:08:00.0` 到底是什么？

PCIe 地址的完整格式是：

```
Domain:Bus:Device.Function
0000  :08 :00    .0
```

也就是通常说的 BDF，再加一个 PCI domain：

|字段|`0000:08:00.0`|含义|
|---|---|---|
|Domain / Segment|`0000`|PCI segment/domain|
|Bus|`08`|PCI bus number|
|Device|`00`|该 bus 上的 device number|
|Function|`0`|device 内的 PCI function|

`lspci -D` 中的 `-D` 就是强制显示 domain。否则很多机器上 `0000:` 会被省略，于是你只看到 `08:00.0`。

这里有一个非常重要的概念：

> **PCI domain 不是 NUMA node。**

两者属于不同层次。

PCI domain 是 PCIe 地址空间的划分；NUMA node 是 CPU/内存/IO locality 的划分。

但是你的机器恰好表现出非常整齐的关系：

```
PCI domain 0000  → NUMA 0
PCI domain 0001  → NUMA 1
```

这是你通过 `/sys/bus/pci/devices/.../numa_node` 实测出来的，而不是因为“0000 天生代表 NUMA0”。

换另一台机器完全可能不是这种映射。

因此正确的理解应该是：

```
PCI domain
    ↓
PCIe hierarchy
    ↓
Root Port / PCIe Switch / Endpoint
    ↓
这个 PCIe hierarchy 挂在哪个 CPU/NUMA node
```

而不是：

```
domain 0000 = NUMA0
domain 0001 = NUMA1
```

后者只是**这台机器上的具体实现**。

---

### 2. 你的 GPU PCIe 分布非常规则

`nvidia-smi` 已经帮你把 Linux PCI endpoint 与 CUDA GPU index 联系起来了：

```
GPU0 → 0000:08:00.0 → NUMA0
GPU1 → 0000:7e:00.0 → NUMA0
GPU2 → 0000:a2:00.0 → NUMA0
GPU3 → 0000:c6:00.0 → NUMA0

GPU4 → 0001:09:00.0 → NUMA1
GPU5 → 0001:7f:00.0 → NUMA1
GPU6 → 0001:a3:00.0 → NUMA1
GPU7 → 0001:c7:00.0 → NUMA1
```

这说明从 CPU PCIe/NUMA 视角看，这是一种很典型的：

```
Socket / NUMA0
    └── 4 GPUs

Socket / NUMA1
    └── 4 GPUs
```

结构。

这会直接影响 CPU→GPU DMA、host memory→GPU、GPU Direct RDMA 等路径。

例如，如果进程使用 GPU0，但是 CPU thread 和 host buffer 都落在 NUMA1，那么可能出现：

```
CPU NUMA1 memory
      │
      │ 跨 NUMA / CPU interconnect
      ↓
NUMA0 PCIe Root Complex
      │
      ↓
GPU0
```

而比较理想的是：

```
CPU NUMA0 memory
      ↓
NUMA0 PCIe Root Complex
      ↓
GPU0
```

这也是为什么做 GPU/HPC 性能测试时，经常会看到：

```
numactl --cpunodebind=0 --membind=0 ...
```

这种操作。

---

### 3. 网络设备呈现相同的 2+2 NUMA 分布

你有这些 BlueField-3 integrated ConnectX-7：

```
NUMA0:

0000:7f:00.0
0000:7f:00.1

0000:c7:00.0
0000:c7:00.1


NUMA1:

0001:08:00.0
0001:08:00.1

0001:a2:00.0
0001:a2:00.1
```

所以从大的拓扑上可以理解成：

```
NUMA0
 ├── GPU0
 ├── GPU1
 ├── GPU2
 ├── GPU3
 ├── BF3/CX7 #?
 └── BF3/CX7 #?

NUMA1
 ├── GPU4
 ├── GPU5
 ├── GPU6
 ├── GPU7
 ├── BF3/CX7 #?
 └── BF3/CX7 #?
```

这里 `.0` 和 `.1` 是**PCI function**。

不要马上理解成：

```
.0 = port 0
.1 = port 1
```

因为 PCI function、physical port、RDMA device、netdev 之间不一定是一一对应关系。要继续通过：

```
lspci -s 0000:7f:00 -vv
ibdev2netdev
rdma link
devlink dev show
ls /sys/class/infiniband
```

把下面几层对应起来：

```
PCI function
    ↓
mlx5_x device
    ↓
RDMA device
    ↓
RDMA port
    ↓
netdev
    ↓
physical BF3/CX7 port
```

这一步对以后研究 NCCL、GPUDirect RDMA、NVSHMEM、IBGDA 非常重要。

---

### 4. 一个非常有意思的现象：GPU1 与 NIC、GPU7 与 NIC 的 BDF 很接近，但不要直接认为它们“接在一起”

比如：

```
GPU1 = 0000:7e:00.0
NIC  = 0000:7f:00.0

GPU3 = 0000:c6:00.0
NIC  = 0000:c7:00.0
```

以及：

```
NIC  = 0001:08:00.0
GPU4 = 0001:09:00.0
```

从 bus number 看，它们非常接近。

这很可能反映了 PCIe 拓扑布局，但：

> **Bus number 接近并不等于 PCIe topology 接近。**

真正决定：

```
GPU
 ↓
PCIe Switch
 ↓
NIC
```

是否共享 switch/root port 的，是 PCI bridge hierarchy。

因此必须看：

```
lspci -tv
```

或者更直接地：

```
nvidia-smi topo -m
```

你之前的 `nvidia-smi topo -m` 中已经出现了 `PIX / NODE / SYS`，实际上那比单纯比较 BDF bus number 可靠得多。

例如如果：

```
GPU1 ↔ NIC0 = PIX
```

意味着它们之间只经过一个 PCIe switch 级别，属于很近的 PCIe peer。

而：

```
GPU1 ↔ NIC2 = SYS
```

则意味着要跨 NUMA/system interconnect。

因此，对于 GDR：

```
GPU1 → NIC0
```

与：

```
GPU1 → NIC2
```

虽然都能工作，路径性质却完全不同。

这也是 NCCL 做 NIC selection 和 topology detection 时非常关心的事情。

---

### 5. `NVIDIA Device 2329` 为什么 Lspci 没显示“H20”？

你看到：

```
3D controller: NVIDIA Corporation Device 2329
```

而不是：

```
NVIDIA H20
```

只是因为当前系统里的 `pci.ids` 数据库没有足够新的名字映射。

`2329` 就是 H20 的 PCI Device ID。NVIDIA 自己的支持列表中也明确列出 H20 对应 PCI device ID `2329`。[NVIDIA 下载](https://download.nvidia.com/solaris/590.48.01/README/supportedchips.html?utm_source=chatgpt.com)

所以：

```
10de = NVIDIA vendor ID
2329 = H20 device ID
```

`nvidia-smi` 使用 NVIDIA driver 自己掌握的设备信息，因此它能直接输出：

```
NVIDIA H20
```

而 `lspci` 很大程度上依赖用户空间 `pci.ids`。

你可以执行：

```
lspci -nn -s 0000:08:00.0
```

大概率会得到类似：

```
3D controller [0302]:
NVIDIA Corporation Device [10de:2329]
```

`[10de:2329]` 比文字名称更可靠。

---

### 6. 那四个 `Device 22a3 Bridge` 非常重要：它们是 NVSwitch

你还有：

```
0001:cb:00.0 Bridge: NVIDIA Corporation Device 22a3
0001:cc:00.0 Bridge: NVIDIA Corporation Device 22a3
0001:cd:00.0 Bridge: NVIDIA Corporation Device 22a3
0001:ce:00.0 Bridge: NVIDIA Corporation Device 22a3
```

这里的 `22a3` 不是普通 PCIe switch。

在 NVIDIA HGX Hopper 平台文档里，`10de:22a3` 对应 **NVSwitch PCIe device**。HGX H100 的典型配置正好是：

```
8 GPUs
4 NVSwitches
```

NVIDIA Fabric Manager 文档也明确给出了：

```
Bridge: NVIDIA Corporation Device 22a3
```

作为 HGX H100 NVSwitch 的 PCIe 枚举形式。[NVIDIA Docs](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/?utm_source=chatgpt.com)

甚至实际系统中它的 kernel driver 会显示：

````
Kernel driver in use: nvidia-nvswitch
``` :chatgpt-content-reference{index="2"}


你可以自己验证：

```bash
lspci -nnk -s 0001:cb:00.0
````

重点看：

```
Kernel driver in use: nvidia-nvswitch
```

因此现在你的机器可以更完整地画成两张不同意义的网络。

一张是 PCIe/CPU topology：

```
                         CPU / Host
              ┌────────────┴────────────┐
              │                         │
           NUMA0                     NUMA1
              │                         │
       PCI domain 0000           PCI domain 0001
          │        │                 │        │
       GPU0-3    NICs             GPU4-7    NICs
```

另一张则是 GPU 数据面的 NVLink topology：

```
                 GPU0   GPU1   GPU2   GPU3
                    \    |     |    /
                     \   |     |   /
                    ┌───────────────┐
                    │               │
                    │  4 × NVSwitch │
                    │               │
                    └───────────────┘
                     /   |     |   \
                    /    |     |    \
                 GPU4   GPU5   GPU6   GPU7
```

这两个 topology **不能混为一谈**。

---

### 7. 为什么四个 NVSwitch 的 PCI BDF 都在 `0001`，但不能说“NVSwitch 属于 NUMA1，所以 GPU0-3 访问 NVSwitch 要跨 NUMA”

这是理解 HGX 最容易踩的一个坑。

NVSwitch 出现在：

```
0001:cb:00.0
0001:cc:00.0
0001:cd:00.0
0001:ce:00.0
```

只说明它们的**PCIe 管理/控制接口**从这一侧被 CPU 枚举。

并不意味着：

```
GPU0 → NVSwitch → GPU4
```

数据经过 NUMA1 的 PCIe。

完全不是这么回事。

GPU-GPU 通信的数据平面主要是：

```
GPU
 ↓
NVLink
 ↓
NVSwitch
 ↓
NVLink
 ↓
GPU
```

而不是：

```
GPU
 ↓
PCIe
 ↓
CPU NUMA
 ↓
NVSwitch
```

PCIe 上暴露出来的 NVSwitch endpoint 主要承担管理、控制、监控等 host-visible 功能。

这就是为什么：

```
lspci topology
```

和：

```
NVLink/NVSwitch topology
```

必须作为两套 topology 理解。

你的 `nvidia-smi topo -m` 之前 GPU0～GPU7 之间全部显示类似：`NV18`

正是在描述后一套 GPU fabric，而不是 PCIe 路径。

---

### 8. 现在可以形成一个更准确的三层模型

这台机器不要只想成“8 张卡插在 PCIe 上”，而应该分成三个层次。

|层次|你关心的问题|当前已经知道的信息|
|---|---|---|
|CPU / NUMA|CPU、memory 离哪个 GPU/NIC 最近|GPU0-3 + 两组 BF3 在 NUMA0；GPU4-7 + 两组 BF3 在 NUMA1|
|PCIe fabric|GPU 与 NIC 是否共享 switch/root port|目前部分未知，需要 `lspci -tvv` / `nvidia-smi topo -m`|
|NVLink fabric|GPU↔GPU 如何高速互联|8×H20 + 4×NVSwitch，GPU 间走 NVLink/NVSwitch|

这三个层次分别影响不同的数据路径：

```
CPU memory → GPU
    看 NUMA + PCIe

GPU → NIC
    看 PCIe topology + NUMA
    → GPUDirect RDMA

GPU → GPU
    优先看 NVLink/NVSwitch topology

NIC → remote NIC
    看 CX7/BF3 + IB/RoCE network
```

对你以后学习 GPU 通信，这是一个非常关键的划分。

---

### 9. 从你当前数据已经可以推导出的 GPU/NIC Affinity

目前我们能确定“一级 affinity”，即 NUMA affinity：

```
GPU0 GPU1 GPU2 GPU3
        ↓
NUMA0
        ↓
0000:7f / 0000:c7 NICs
```

以及：

```
GPU4 GPU5 GPU6 GPU7
        ↓
NUMA1
        ↓
0001:08 / 0001:a2 NICs
```

因此，如果暂时不知道更细 PCIe topology，那么最基本的 GDR 原则就是：

```
GPU0-3
    优先使用 NUMA0 NIC

GPU4-7
    优先使用 NUMA1 NIC
```

但是这仍然只是一级选择。

真正进一步优化时，要得到：

```
GPU0 → NIC ?
GPU1 → NIC ?
GPU2 → NIC ?
GPU3 → NIC ?

GPU4 → NIC ?
...
```

也就是每张 GPU 的 **closest HCA**。

你之前的 `nvidia-smi topo -m` 已经出现例如某些 GPU↔NIC 是 `PIX`，这正是接下来应该挖的东西：

```
NUMA locality
       ↓
PCIe root locality
       ↓
PCIe switch locality
       ↓
GPU ↔ HCA affinity
```

---

### 10. 你现在最值得继续执行的几组命令

针对 GPU1、NIC 等设备：

```
lspci -vv -s 0000:7e:00.0
lspci -vv -s 0000:7f:00.0

lspci -vv -s 0000:c6:00.0
lspci -vv -s 0000:c7:00.0
```

不过更重要的是找它们的父设备：

```
readlink -f /sys/bus/pci/devices/0000:7e:00.0
readlink -f /sys/bus/pci/devices/0000:7f:00.0
```

比如可能看到类似：

```
/sys/devices/pci0000:00/0000:00:xx.x/0000:xx:yy.z/0000:7e:00.0
```

如果 GPU 和 NIC 的路径存在很长的公共前缀：

```
.../0000:xx:yy.z/
              ├── GPU
              └── NIC
```

你就找到了它们的 common ancestor PCIe switch/root port。

第三组，把 PCI NIC 映射到 Linux/RDMA：

```
ibdev2netdev
rdma link
ls -l /sys/class/infiniband/*/device
```

## Topo

这份输出已经足够把这台 8×H20 机器的 PCIe、NUMA、GPU↔NIC affinity，以及 NVLink/NVSwitch 与 PCIe 两套互联关系基本还原出来了。最重要的结论是：**机器是两个 NUMA/PCI domain，每侧 4 张 H20；4 个逻辑 HCA 分成 2+2；其中 GPU1/GPU3/GPU4/GPU6 各有一个 `PIX` 级别的本地 HCA，而另外四张 GPU 通过同 NUMA 内的其他 PCIe Host Bridge 到 HCA。**

### 1. 先看最终物理结构

你的 `nvidia-smi topo -m` 给出的 CPU affinity 很规整：

- GPU0–GPU3：NUMA 0，CPU `0-47,96-143`
- GPU4–GPU7：NUMA 1，CPU `48-95,144-191`
- GPU-GPU 全部是 `NV18`

与此同时，NIC0/1 位于 NUMA0 一侧，NIC2/3 位于 NUMA1 一侧；跨 NUMA 的 GPU↔NIC 都是 `SYS`。 粘贴的文本 (1)

可以先画成：

```
                              Host

              NUMA 0                           NUMA 1
        PCI domain 0000                  PCI domain 0001
      CPU 0-47,96-143                  CPU 48-95,144-191
             │                                │
     ┌───────┼────────┐               ┌───────┼────────┐
     │       │        │               │       │        │
   GPU0    GPU1     GPU2 GPU3        GPU4    GPU5     GPU6 GPU7
            │             │            │                │
           NIC0          NIC1         NIC2             NIC3
           PIX           PIX          PIX              PIX


             GPU0 ─┐
             GPU1 ─┤
             GPU2 ─┤
             GPU3 ─┤
                   ├── NVLink / NVSwitch Fabric ── NV18
             GPU4 ─┤
             GPU5 ─┤
             GPU6 ─┤
             GPU7 ─┘
```

这里一定要区分两个概念：

```
GPU ↔ GPU
    主要看 NVLink / NVSwitch fabric

GPU ↔ NIC / CPU memory
    主要看 PCIe / NUMA topology
```

这就是为什么同一台机器上：

```
nvidia-smi topo -m
GPU0 ↔ GPU4 = NV18
```

但：

```
nvidia-smi topo -mp
GPU0 ↔ GPU4 = SYS
```

你的 `-mp` 输出实际上把 GPU 的 PCIe 路径暴露得非常清楚：同 NUMA GPU 之间是 `NODE`，跨 NUMA GPU 之间是 `SYS`。 粘贴的文本 (1) NVIDIA 官方也将 PCIe topology 与 NVLink relationship 视为不同的拓扑维度；拓扑关系本身描述 connectivity，而不是实际带宽测试。[NVIDIA Docs](https://docs.nvidia.com/datacenter/dcgm/latest/learn/core-services/topology-and-links.html?utm_source=chatgpt.com)

---

### 2. `lspci -tvv` 已经把 GPU↔NIC 的 PIX 关系证明出来了

这是这次输出里最有价值的部分。

以 GPU1 为例：

```
0000:7b
  │
  └─01.0-[7c-81]
       │
       └─00.0-[7d-81]
            │
            ├─00.0-[7e]----00.0 NVIDIA H20
            │                       ↑
            │                     GPU1
            │
            ├─01.0-[7f]
            │    ├─00.0 BlueField-3 / ConnectX-7
            │    └─00.1 BlueField-3 / ConnectX-7
            │
            ├─02.0-[80] NVMe
            └─1f.0-[81] PCIe Switch management
```

原始 PCIe tree 确实显示 `0000:7e:00.0` GPU 与 `0000:7f:00.[0,1]` BlueField-3 位于同一个 switch complex 下。 粘贴的文本 (1)

这正好对应：

```
GPU1 ↔ NIC0 = PIX
```

而 NVIDIA 对 `PIX` 的定义就是：

> 路径最多跨一个 PCIe bridge。 粘贴的文本 (1)

因此这里现在可以非常有把握地建立：

```
GPU1
0000:7e:00.0
    │
    │ same PCIe switch complex
    │
NIC0 = mlx5_bond_0
0000:7f:00.[0,1]
```

同样的模式又出现了三次。

#### NUMA0

`GPU3 = 0000:c6:00.0` 与 BlueField `0000:c7:00.[0,1]` 同属于 `0000:c3` 下的 switch complex： 粘贴的文本 (1)

```
0000:c3
   │
   └─ PCIe switch
        ├── c6:00.0       GPU3
        ├── c7:00.[0,1]   BF3/CX7
        ├── c8:00.0       NVMe
        └── c9:00.0       switch management
```

于是：

```
GPU3 ↔ NIC1 = PIX
```

正好匹配 topology matrix。 粘贴的文本 (1)

#### NUMA1

GPU4：

```
0001:05
   │
   └─ PCIe switch
        ├── 08:00.[0,1]   BF3/CX7
        ├── 09:00.0       GPU4
        └── 0a:00.0       placeholder
```

这部分在 PCI tree 中也是明确的。 粘贴的文本 (1)

因此：

```
GPU4 ↔ NIC2 = PIX
```

GPU6 同理：

```
0001:9f
   │
   └─ PCIe switch
        ├── a2:00.[0,1]   BF3/CX7
        ├── a3:00.0       GPU6
        └── a4:00.0       placeholder
```

粘贴的文本 (1)

因此：

```
GPU6 ↔ NIC3 = PIX
```

---

### 3. 现在可以反推出 NIC 名称、BDF、GPU 的完整映射

`nvidia-smi` 明确给出：

```
NIC0 = mlx5_bond_0
NIC1 = mlx5_bond_1
NIC2 = mlx5_bond_2
NIC3 = mlx5_bond_3
```

粘贴的文本 (1)

把它和 `PIX` 关系、PCI tree 合并，就可以得到：

|GPU|GPU PCI BDF|NUMA|最近 HCA|HCA PCI BDF|距离|
|---|---|---|---|---|---|
|GPU0|`0000:08:00.0`|0|NIC0/NIC1|`0000:7f` / `0000:c7`|NODE|
|GPU1|`0000:7e:00.0`|0|**NIC0 / mlx5_bond_0**|**`0000:7f:00.[0,1]`**|**PIX**|
|GPU2|`0000:a2:00.0`|0|NIC0/NIC1|`0000:7f` / `0000:c7`|NODE|
|GPU3|`0000:c6:00.0`|0|**NIC1 / mlx5_bond_1**|**`0000:c7:00.[0,1]`**|**PIX**|
|GPU4|`0001:09:00.0`|1|**NIC2 / mlx5_bond_2**|**`0001:08:00.[0,1]`**|**PIX**|
|GPU5|`0001:7f:00.0`|1|NIC2/NIC3|`0001:08` / `0001:a2`|NODE|
|GPU6|`0001:a3:00.0`|1|**NIC3 / mlx5_bond_3**|**`0001:a2:00.[0,1]`**|**PIX**|
|GPU7|`0001:c7:00.0`|1|NIC2/NIC3|`0001:08` / `0001:a2`|NODE|

这里有个重要细节：

**GPU0、GPU2、GPU5、GPU7 没有唯一的“最近 NIC”。**

比如 GPU0：

```
GPU0 → NIC0 = NODE
GPU0 → NIC1 = NODE
```

GPU2 也一样。 粘贴的文本 (1)

因此，仅凭 topology class，不能进一步宣称：

```
GPU0 最佳 NIC 一定是 NIC0
```

因为 NVIDIA 给出的路径等级完全相同。

对于这些 GPU，真正比较哪个 HCA 更合适，就已经从“静态拓扑问题”进入：

```
PCIe topology
      +
PCIe link bandwidth
      +
NIC rail / fabric topology
      +
实际 GDR bandwidth / latency
      +
NCCL routing
```

需要 benchmark，而不是继续猜 BDF。

---

### 4. 为什么 GPU0/GPU2 没有 NIC 与其共享 switch？

PCI tree 非常直观。

GPU0：

```
0000:05
  │
  └─ PCIe switch
       ├── 08:00.0 GPU0
       ├── 09:00.0 placeholder
       └── 0a:00.0 placeholder
```

粘贴的文本 (1)

GPU2：

```
0000:9f
  │
  └─ PCIe switch
       ├── a2:00.0 GPU2
       ├── a3:00.0 placeholder
       └── a4:00.0 placeholder
```

粘贴的文本 (1)

所以它们必须走：

```
GPU0
 ↓
PCIe switch
 ↓
Host Bridge A
 ↓
NUMA0 内部 IO/mesh
 ↓
Host Bridge B
 ↓
PCIe switch
 ↓
NIC0
```

因此 NVIDIA 把它归类成：`NODE`

而不是：`PIX`

你的 legend 正好说明：

```
NODE =
PCIe +
NUMA node 内不同 PCIe Host Bridge 之间的 interconnect
```

粘贴的文本 (1)

这也是理解 Intel 多 PCIe root/host bridge 系统非常好的实际案例：

> **“同一个 NUMA node”并不意味着“共享 PCIe root”。**

NUMA locality 只是一层 locality；下面还要继续区分 PCIe Host Bridge 和 PCIe Switch locality。

所以可以建立这样一个距离层次：

```
GPU1 → NIC0
    PIX
    同 PCIe switch complex
    ↓
    最近

GPU0 → NIC0
    NODE
    同 NUMA
    不同 PCIe Host Bridge
    ↓
    更远

GPU0 → NIC2
    SYS
    跨 NUMA / CPU system interconnect
    ↓
    最远
```

这比简单说“同 NUMA / 跨 NUMA”精细了一层。

---

### 5. GPU-GPU 有两张完全不同的拓扑图

你的两个命令特别适合作为教材。

`nvidia-smi topo -m`：

```
GPU0 GPU1 GPU2 ... GPU7
GPU0 X    NV18 NV18 ... NV18
GPU1 NV18 X    NV18 ... NV18
...
```

也就是说八张 GPU 通过 NVLink/NVSwitch fabric 全互联。 粘贴的文本 (1)

但是 `nvidia-smi topo -mp` 中：

```
GPU0 GPU1 GPU2 GPU3 = NODE
GPU0 GPU4...GPU7   = SYS
```

粘贴的文本 (1)

这恰好告诉你：

```
                        GPU1
                       /   \
                      /     \
              PCIe path     NVLink path
                  │              │
                NODE            NV18
                  │              │
                      GPU0
```

换句话说，同一对 GPU 同时存在：

```
PCIe connectivity
NVLink connectivity
```

应用真正通信时走哪一条数据路径，取决于 CUDA P2P、NCCL、NVLink fabric 状态以及软件选择。

所以以后不要说：

> GPU0 和 GPU1 是 NODE 连接。

更准确的是：

> **GPU0 与 GPU1 的 PCIe topology relationship 是 NODE，但它们同时通过 NVLink/NVSwitch fabric 存在 NV18 connectivity。**

这个表述层级就准确很多。

---

### 6. NVSwitch 的 PCIe 位置现在也能解释得更精确

四个 NVSwitch：

```
cb:00.0
cc:00.0
cd:00.0
ce:00.0
```

全部出现在：

```
0001:c3
 │
 └─ root port
      │
      └─ PCIe switch
           │
           ├── c7 GPU7
           │
           ├── c8 NVMe
           │
           │
           └── c9...
                │
                └── another PCIe switch
                     ├── cb NVSwitch
                     ├── cc NVSwitch
                     ├── cd NVSwitch
                     └── ce NVSwitch
```

PCI tree 对这个结构展示得非常明确。 粘贴的文本 (1)

但这里仍然必须坚持之前的区分：

```
这只是 NVSwitch 的 PCIe host/control connectivity
```

并不代表 GPU 数据经过：

```
GPU → PCIe → NVSwitch → PCIe → GPU
```

GPU 数据面的核心关系仍然是：

```
GPU
 │
 NVLink
 │
 NVSwitch fabric
 │
 NVLink
 │
GPU
```

所以：

```
cb/cc/cd/ce 的 BDF
```

主要帮助我们理解 host 如何枚举、管理 NVSwitch；而不是 NVLink data path 的物理 BDF。

---

### 7. 现在可以把整台机器还原到这个层次

把无关设备省略：

```
                         Dual-NUMA Host
              ┌──────────────────────────────┐
              │                              │
           NUMA 0                         NUMA 1
        PCI domain 0000                PCI domain 0001
              │                              │
 ┌────────────┼────────────┐    ┌────────────┼────────────┐
 │            │            │    │            │            │

HB 05       HB 7b        HB 9f ...         HB 05
 │            │            │                 │
Switch       Switch       Switch            Switch
 │            │            │                 │
GPU0         GPU1         GPU2              GPU4
              │                              │
             NIC0                           NIC2
             PIX                            PIX


HB c3                                      HB 7b
 │                                           │
Switch                                      Switch
 ├ GPU3                                     GPU5
 ├ NIC1
 ├ NVMe
 └ mgmt


                                            HB 9f
                                              │
                                            Switch
                                             ├ NIC3
                                             └ GPU6
                                               PIX


                                            HB c3
                                              │
                                            Switch
                                             ├ GPU7
                                             ├ NVMe
                                             │
                                             └ Switch
                                                ├ NVSwitch0
                                                ├ NVSwitch1
                                                ├ NVSwitch2
                                                └ NVSwitch3
```

同时整个 PCIe 图之上/之外，还存在：

```
            GPU0  GPU1  GPU2  GPU3
              \    |     |    /
               \   |     |   /
              =================
                  NVSwitch
                    Fabric
              =================
               /   |     |   \
              /    |     |    \
            GPU4  GPU5  GPU6  GPU7
```

于是你现在已经可以用一个非常实用的四层模型理解这台机器：

|层|拓扑单位|当前机器中的例子|主要影响|
|---|---|---|---|
|NUMA|CPU/Memory locality|NUMA0 vs NUMA1|CPU→GPU、host memory locality|
|PCIe Host Bridge|CPU IO locality|`05 / 7b / 9f / c3` 等|`NODE` 与 `SYS`|
|PCIe Switch|endpoint locality|GPU1 + NIC0|`PIX`、GDR locality|
|NVLink/NVSwitch|GPU fabric|所有 GPU `NV18`|GPU↔GPU collective/P2P|

这是比“GPU0-3 属于 NUMA0”更有用的心智模型。

---

### 8. 下一步已经不应该继续单纯看 `lspci`

这一步静态拓扑基本已经摸清了。现在继续探索，最有价值的是进入**“拓扑 → 实际数据路径 → 性能”**阶段。

我建议接下来依次验证三件事情：

```
# 1. 完整确定 RDMA device ↔ PCI BDF ↔ netdev ↔ bond
ibdev2netdev -v
rdma link show
ibv_devices
ibv_devinfo

# 2. 看每张 GPU / NIC 的真实 PCIe link 状态
lspci -vv -s 0000:7e:00.0 | grep -E 'LnkCap|LnkSta'
lspci -vv -s 0000:7f:00.0 | grep -E 'LnkCap|LnkSta'

# 3. 开始验证 GPUDirect RDMA 的真实 locality 差异
# GPU1 + NIC0: PIX
# GPU1 + NIC1: NODE
# GPU1 + NIC2: SYS
```

第三步尤其关键。你现在拥有一个几乎完美的对照实验：

```
同一张 GPU1

GPU1 ↔ NIC0 = PIX
GPU1 ↔ NIC1 = NODE
GPU1 ↔ NIC2 = SYS
```

可以实际测：

```
latency
bandwidth
GPU read/write bandwidth
message-size scaling
PCIe throughput
CPU involvement
```

这会把你现在学到的：

```
PIX / NODE / SYS
```

从 `nvidia-smi` 里的三个字符串，真正变成：

**PCIe transaction 到底走了哪些硬件、为什么 latency/bandwidth 不一样，以及 NCCL/NVSHMEM 为什么要做 topology-aware NIC selection。**

这应该是这台 H20 机器作为 GPU 通信学习入口的下一阶段。[NVIDIA Docs](https://docs.nvidia.com/gpudirect-storage/configuration-guide/?utm_source=chatgpt.com)

# Nic

## Raw Log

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

## 解读

从这组输出已经可以确定：你的机器上不是“4 张普通独立 RDMA NIC”，而是 **4 组 BlueField-3/ConnectX-7 双口 Ethernet NIC，通过 Linux bonding + mlx5 RoCE LAG，在 RDMA 层聚合成 4 个 `mlx5_bond_*` HCA**。而且当前跑的是 **RoCE over Ethernet**，不是原生 InfiniBand fabric。NVIDIA 官方对 RoCE LAG 的描述正是：双口 NIC 的两个 Ethernet 口组成 bond 后，原来的两个 RDMA device 会合并成一个 `mlx5_bond_0`。[NVIDIA Networking](https://networking-docs.nvidia.com/mlnxenswum/23070512/rdma-over-converged-ethernet-roce?utm_source=chatgpt.com)

### 1. 先把你看到的四层名字对应起来

这台机器至少可以先建立这样的心智模型：

|硬件 / 软件层|第 0 组|第 1 组|第 2 组|第 3 组|
|---|---|---|---|---|
|PCIe BF3/CX7|`0000:7f:00.x`|`0000:c7:00.x`|`0001:08:00.x`|`0001:a2:00.x`|
|Ethernet ports|`reth0/reth1`|`reth2/reth3`|`reth4/reth5`|`reth6/reth7`|
|Linux bond|`bond0`|`bond1`|`bond2`|`bond3`|
|RDMA HCA|`mlx5_bond_0`|`mlx5_bond_1`|`mlx5_bond_2`|`mlx5_bond_3`|
|RDMA port|`/1`|`/1`|`/1`|`/1`|

也就是：

```
BlueField-3 / ConnectX-7 #0
        │
        ├── PCI function/port ── reth0 ──┐
        │                                ├── bond0
        └── PCI function/port ── reth1 ──┘
                                          │
                                          └── mlx5_bond_0
                                                │
                                                └── RDMA / RoCE
```

后面三组完全同构。

你的 `ip -br link` 也给了一个很强的佐证：

```
reth0  SLAVE
reth1  SLAVE
bond0  MASTER

reth2  SLAVE
reth3  SLAVE
bond1  MASTER
...
```

并且每一对 `reth` 的 MAC 相同于对应 bond：

```
reth0  00:25:9d:79:03:b8
reth1  00:25:9d:79:03:b8
bond0  00:25:9d:79:03:b8
```

这就是典型的 bond 结构，而不是 8 条相互独立的业务网络链路。

NVIDIA 文档说明，RoCE LAG 可以工作在 Linux bonding 的 `active-backup`、`balance-xor`、`802.3ad/LACP` 等模式；启用以后，两个底层 mlx5 RDMA device 会合并成一个 `mlx5_bond_0`。[NVIDIA Docs](https://docs.nvidia.com/networking/display/mlnxenv23102131201lts/rdma-over-converged-ethernet-roce.pdf?utm_source=chatgpt.com)

---

### 2. 为什么 `ibv_devinfo` 写着 InfiniBand，但你实际是 Ethernet / RoCE？

这是这里最容易误解的一点：

```
transport:      InfiniBand (0)

...

link_layer:     Ethernet
```

真正判断 wire/link layer 时，重点看：

```
link_layer: Ethernet
```

所以这是：

```
libibverbs / RDMA API
        ↓
mlx5 RDMA device
        ↓
RoCE
        ↓
Ethernet
```

而不是：

```
RDMA
 ↓
InfiniBand fabric
```

`transport: InfiniBand` 很容易让第一次看 verbs 的人误判。这里更接近“这个 verbs device 使用 IB verbs/RDMA transport abstraction”，不能据此判断物理网络就是 InfiniBand。

真正具有决定性的几个字段是：

```
link_layer: Ethernet
sm_lid:     0
port_lid:   0
```

如果是传统 InfiniBand fabric，你通常会看到 Subnet Manager 分配的 LID，例如：

```
link_layer: InfiniBand
sm_lid:     1
port_lid:   23
```

而你这里 LID 全部为 0，同时 `link_layer=Ethernet`，正符合 RoCE。

NVIDIA 当前支持矩阵也明确区分了 IB RDMA 和 RoCE；BlueField-3 的 Ethernet 配置运行 RoCE。[NVIDIA Docs](https://docs.nvidia.com/networking/display/kubernetes2540/platform-support.html?utm_source=chatgpt.com)

因此以后看到：

```
ibv_devinfo
transport: InfiniBand
link_layer: Ethernet
```

首先应该想到：

> **这是 verbs/RDMA device，但其链路层是 Ethernet，因此大概率是 RoCE。**

---

### 3. `mlx5_bond_0` 到底是什么？

这个名字非常有信息量。

普通 Mellanox/NVIDIA NIC 一般可能看到：

```
mlx5_0
mlx5_1
mlx5_2
...
```

你的机器却只有：

```
mlx5_bond_0
mlx5_bond_1
mlx5_bond_2
mlx5_bond_3
```

说明 mlx5 driver 已经识别 Linux Ethernet bond，并启用了 **RoCE LAG**。

NVIDIA 对其设计目的的描述是：RoCE LAG 在 RDMA 世界中模拟 Ethernet bonding。原来双口卡对应两个 RDMA device：

```
mlx5_0
mlx5_1
```

在两个 Ethernet port 组成符合条件的 bond 后，RDMA 层变成：

````
mlx5_bond_0
``` :chatgpt-content-reference{index="3"}


所以不要简单理解成：

```text
mlx5_bond_0 == 某一个物理口
````

而应该理解成：

```
mlx5_bond_0
    │
    └── RoCE LAG logical RDMA device
          │
          └── Linux bond0
                ├── reth0
                └── reth1
```

这对后面学习 NCCL、GPUDirect RDMA、NVSHMEM 非常重要。应用很可能看到的是：`mlx5_bond_0`

而不是直接看到两个底层物理 Ethernet port。

---

### 4. `ibdev2netdev` 与 `rdma link` 为什么看起来不一样？

你这里有一个很值得研究的现象。

`ibdev2netdev -v`：

```
0000:7f:00.0 mlx5_bond_0 ... ==> bond0 (Up)
```

但：

```
rdma link
8/1: mlx5_bond_0/1 ... netdev reth0
```

两者并不矛盾。

前者主要是在回答：

> “这个 RDMA device 对应哪个 Linux 网络逻辑接口？”

因此显示：

```
mlx5_bond_0 → bond0
```

这也是应用层比较自然的视图。

而 `rdma link` 展示的是 RDMA core 所维护的 RDMA port 与 netdev 的关联，因此这里出现：

```
mlx5_bond_0/1 → reth0
```

`rdma link` 本身定义的 `netdev` 字段就是 RDMA link 所绑定/关联的 network device。[man7.org](https://www.man7.org/linux/man-pages/man8/rdma-link.8.html?utm_source=chatgpt.com)

在 RoCE LAG 情况下，你同时存在：

```
逻辑网络视图：

bond0
 ├─ reth0
 └─ reth1

逻辑 RDMA 视图：

mlx5_bond_0
```

所以不要试图要求：

```
RDMA device ↔ netdev
```

永远是简单的一对一。

这里恰恰是学习 **Linux netdev / bonding / mlx5 / RDMA core** 层次关系的很好例子。

---

### 5. `reth*` 和 `bond*` 分别是什么角色

`ip -br link` 中：

```
reth0 ... SLAVE
reth1 ... SLAVE
...
bond0 ... MASTER
```

Linux bonding 的语义就是：

```
bond0              ← logical/master device
 ├── reth0         ← slave
 └── reth1         ← slave
```

业务 IP 通常配置在：`bond0`

而不是分别配置在：

```
reth0
reth1
```

究竟是 failover 还是 load balancing，则不能仅凭当前输出确定。

最值得你下一步执行的是：

```
cat /proc/net/bonding/bond0
cat /proc/net/bonding/bond1
cat /proc/net/bonding/bond2
cat /proc/net/bonding/bond3
```

或者：

```
cat /sys/class/net/bond0/bonding/mode
cat /sys/class/net/bond0/bonding/slaves
cat /sys/class/net/bond0/bonding/active_slave
```

这样就会知道它究竟是：

```
active-backup
balance-xor
802.3ad
...
```

这一点直接影响“两个 400G port 是怎样被使用的”。

---

### 6. 你的 NIC 实际是什么硬件

`lspci`：

```
Mellanox Technologies MT43244
BlueField-3 integrated ConnectX-7 network controller
```

这不是普通 ConnectX-7 PCIe 卡，而是 **BlueField-3 中集成的 ConnectX-7 networking subsystem**。

NVIDIA 官方文档明确使用：

```
MT43244 BlueField-3 integrated ConnectX-7 network controller
```

来识别 BlueField-3。[NVIDIA Docs](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/install_guide/installing_tools_gh.html?utm_source=chatgpt.com)

同时：

```
vendor_id:        0x02c9
vendor_part_id:   41692
```

这里的 `41692 = 0xA2DC`，也正是 NVIDIA 文档给出的 BlueField-3 device ID。[NVIDIA Docs](https://docs.nvidia.com/dgx/dgx-el10-user-guide/installing-doca-steps.html?utm_source=chatgpt.com)

所以你的网络硬件这一层可以确认到：

```
BlueField-3
    │
    └── integrated ConnectX-7 networking engine
            │
            ├── Ethernet
            └── RoCE RDMA
```

而不是单纯把它理解成“mlx5 网卡”。

---

### 7. `ibv_devinfo` 剩下这些字段该怎么理解

你现在可以这样读：

|字段|当前值|含义|
|---|---|---|
|`hca_id`|`mlx5_bond_0`|libibverbs/RDMA 设备名称|
|`fw_ver`|`32.39.3804`|BlueField networking firmware|
|`phys_port_cnt`|`1`|这个逻辑 RDMA device 对外暴露 1 个 RDMA port|
|`state`|`PORT_ACTIVE`|RDMA port 已工作|
|`physical_state`|`LINK_UP`|`rdma link` 中说明物理链路 Up|
|`max_mtu`|4096|verbs/RDMA port 最大 MTU|
|`active_mtu`|4096|当前 verbs MTU|
|`sm_lid`|0|没有 IB Subnet Manager LID|
|`port_lid`|0|没有 IB LID|
|`link_layer`|Ethernet|最关键：这是 RoCE/Ethernet|
|`node_guid`|`c470:...`|RDMA node identifier|

有一个细节特别值得注意：

```
active_mtu: 4096
```

这里**不是说 Ethernet interface 的普通 IP MTU 一定是 4096**。

RoCE/verbs 这里的 MTU 与：

```
ip link show bond0
```

看到的 Ethernet MTU 是不同层面的参数。

因此你下一步可以比较：

```
ip link show bond0
ibv_devinfo -d mlx5_bond_0
```

你很可能会看到 Ethernet MTU 和 RDMA active MTU 并不采用完全相同的表示方式。

---

### 8. `7e:00.0 GPU` 和 `7f:00.0 NIC` 说明了什么？

这是你现在最值得继续深挖的部分。

你有：

```
0000:7e:00.0  GPU
0000:7f:00.0  BlueField-3
```

两者：

```
NUMA node: 0
```

所以我们至少已经知道：

```
GPU 7e:00.0
NIC 7f:00.0

→ 都属于 NUMA node 0
```

这对 GPUDirect RDMA 是好信号，因为 GPU 和 NIC 至少位于同一 NUMA domain。

但这里需要非常严格地区分：

> **`7e` 和 `7f` BDF 很接近，并不能证明 GPU 和 NIC 在同一个 PCIe switch 下。**

BDF 数值本身不是物理距离。

例如：

```
7e:00.0
7f:00.0
```

可能是：

```
CPU Root Port
 └─ PCIe Switch
      ├─ GPU 7e
      └─ NIC 7f
```

也可能是另一种树。

你真正需要的是：

```
sudo lspci -tv
```

或者：

```
sudo lspci -t
```

然后沿 upstream bridge 一层层追。

如果最终看到：

```
PCIe Switch
├── 7e:00.0 NVIDIA GPU
└── 7f:00.0 BlueField-3
```

那么才能说它们是非常理想的 local GPU-NIC pair。

如果 `nvidia-smi topo -m` 对这一对同时给出：`PIX`

那证据就更强：NVIDIA 定义的 `PIX` 表示路径最多经过一个 PCIe switch。

---

### 9. `Capabilities: <access denied>` 和 VPD Permission Denied 不是什么硬件异常

你看到：

```
Capabilities: <access denied>
```

以及：

```
cat: /sys/class/infiniband/.../device/vpd: Permission denied
```

原因很简单：权限不足。

并不是 PCIe capability 或 VPD 损坏。

用：

```
sudo lspci -vvv -s 0000:7f:00.0
sudo lspci -vvv -s 0000:7e:00.0
```

之后你会看到非常有价值的 PCIe 信息，例如：

```
LnkCap
LnkSta
DevCap
DevCtl
ACSCap
ACSCtl
AER
Resizable BAR
```

其中尤其应该关注：

```
LnkSta:
    Speed ...
    Width ...
```

这可以确认实际 PCIe link 是不是跑到了预期的：

```
PCIe Gen x × lane width
```

这比现在仅看 BAR 地址重要得多。

---

### 10. 现在最值得继续执行的检查

你的这组数据已经从“有哪些设备”进入到“设备之间怎样连接”的阶段了。下一轮我建议直接跑下面这一组：

```
echo "========== PCI TREE =========="
sudo lspci -tv

echo "========== BOND0 =========="
cat /proc/net/bonding/bond0

echo "========== BOND1 =========="
cat /proc/net/bonding/bond1

echo "========== BOND2 =========="
cat /proc/net/bonding/bond2

echo "========== BOND3 =========="
cat /proc/net/bonding/bond3

echo "========== IP =========="
ip -br addr

echo "========== RDMA =========="
rdma dev
rdma link

echo "========== GID =========="
ibv_devinfo -v -d mlx5_bond_0

echo "========== GPU =========="
sudo lspci -vvv -s 0000:7e:00.0

echo "========== NIC =========="
sudo lspci -vvv -s 0000:7f:00.0

echo "========== NVIDIA TOPO =========="
nvidia-smi topo -mp
```

其中 `ibv_devinfo -v` 特别重要。下一阶段你要开始看 **GID table**，因为从“这是 RoCE”继续向下学习，核心链路就变成：

```
bond IP
   ↓
GID
   ↓
RoCE v1 / RoCE v2
   ↓
QP
   ↓
mlx5_bond_*
   ↓
RoCE LAG
   ↓
reth*
   ↓
BlueField-3
   ↓
Ethernet fabric
```

等你把这几条输出拿出来后，就可以把现在零散的命令结果真正拼成一张完整的 **H20 → PCIe Switch → BlueField-3 → RoCE fabric 拓扑图**，并进一步判断每张 GPU 对应哪一组 `mlx5_bond_*`，这一步会直接连接到后面 NCCL 的 `NET/IB` 选卡以及 GPUDirect RDMA 数据路径。

# 理解 PCI

![[assets/NVH20单机拓扑分析.assets/file-20260925183228817.png]]

![[assets/NVH20单机拓扑分析.assets/file-20260925183120928.png]]

理解 PCIe 拓扑，最有效的方法不是从 `lspci` 的树形输出开始背，而是先建立一个对应关系：

> 一台服务器里的物理模块，会在 PCIe 体系里被抽象成 Root Complex、Root Port、PCIe Switch、Bridge、Endpoint 等对象；`lspci -t` 看到的树，本质上就是这些对象之间的父子连接关系。

可以先把最典型的服务器 PCIe 结构压缩成下面这张图：

```
                         CPU / Socket
                             │
                    ┌────────┴────────┐
                    │   Root Complex  │
                    │  PCIe Host侧逻辑 │
                    └────────┬────────┘
                             │
                        Root Port
                             │
                    PCIe x16 / x8 Link
                             │
                    ┌────────┴────────┐
                    │   PCIe Switch   │
                    │                │
                    └───┬────┬────┬──┘
                        │    │    │
                      GPU   NIC  NVMe
                       EP    EP    EP
```

这里最核心的三个角色是：

```
Root Complex → PCIe Switch → Endpoint
```

而实际大型服务器会有多个 Root Complex/Root Port、多个 Switch、很多 Endpoint，于是变成一棵甚至多棵 PCIe 树。

---

## 1. 先从整台机器的硬件组成看

一台现代双路 GPU 服务器，从硬件上大致可以分成这些模块：

|物理模块|作用|PCIe 中通常对应什么|
|---|---|---|
|CPU / Socket|计算、内存控制、提供 PCIe 通道|Root Complex / Host Bridge|
|CPU 内部 PCIe Controller|发起/接收 PCIe transaction|Root Complex|
|PCIe Root Port|CPU PCIe 控制器对外的端口|PCI Bridge / Root Port|
|主板 PCIe Link|物理连线|PCIe Link|
|PCIe Switch|把一个上游链路扩成多个下游链路|多个 PCI-to-PCI Bridge|
|GPU|加速器|PCIe Endpoint|
|NIC / HCA|网络设备|PCIe Endpoint|
|NVMe SSD|存储设备|PCIe Endpoint|
|DPU / BlueField|网络/DPU|PCIe Endpoint，可能多 Function|
|NVSwitch 管理接口|NVSwitch 的 host-visible 接口|PCIe Endpoint / Bridge-like device|
|BMC|带外管理|通常不一定在主 PCIe 数据路径上|
|Retimer|信号完整性增强|通常对软件透明，不出现在 `lspci`|
|NUMA Node|CPU/内存/IO locality|不是 PCIe 设备，但决定 PCIe 树属于哪个 CPU|

所以首先要注意：

> **物理模块和 PCIe 对象不是一一对应。**

例如一个 PCIe Switch 在 `lspci -t` 中通常不会只显示成一个节点，而会显示成多个 bridge function。

---

## 2. Root Complex 是整棵 PCIe 树的根

Root Complex 可以理解成：

> CPU/SoC 与 PCIe 世界之间的桥梁。

例如：

```
CPU
 ├── Memory Controller → DDR
 ├── UPI → another CPU
 └── PCIe Controller
        │
        └── Root Complex
```

CPU 发出的：

```
Load / Store
DMA coordination
MMIO access
configuration access
```

最终通过 Root Complex 进入 PCIe fabric。

可以把它理解为：

```
CPU世界
   ↓
Root Complex
   ↓
PCIe世界
```

在 x86 服务器里，Root Complex 很多时候是集成在 CPU 里面的，而不是一块独立芯片。

---

## 3. Root Port 是 CPU 向外的一条 PCIe 分支

一个 CPU 通常不会只有一个 PCIe 口，而是多个 Root Port，例如：

```
CPU
 │
 Root Complex
 │
 ├── Root Port 0 → GPU
 ├── Root Port 1 → NIC
 ├── Root Port 2 → PCIe Switch
 └── Root Port 3 → NVMe
```

所以：

```
Root Complex
```

更像“整个 PCIe Host 控制器体系”，而：

```
Root Port
```

是其中某一条具体向外的 PCIe 分支。

在 `lspci` 中 Root Port 通常表现为：

```
PCI bridge
```

例如你的机器里这种：

```
0000:7b:01.0-[7c-81]
```

它的含义就是：

```
某个 Host Bridge / Root Port
        │
        ↓
管理 bus 7c ~ 81
```

---

## 4. PCIe Switch 是拓扑里最重要的“分叉器”

PCIe 本身不是 Ethernet 那种共享总线，它是 point-to-point。

也就是说，一条 PCIe Link 通常就是：

```
A <────────> B
```

如果 CPU 想通过一条上行链路连接多个设备，就需要 PCIe Switch：

```
                 CPU
                  │
              Root Port
                  │
             x16 Upstream
                  │
            PCIe Switch
         ┌────────┼────────┐
         │        │        │
       x16      x16      x4
         │        │        │
        GPU      NIC      NVMe
```

所以 PCIe Switch 的作用非常像网络交换机，但协议和语义完全不同。

它做的是：

```
PCIe packet routing
```

例如根据 PCIe address / bus routing 等，把 transaction 转发到正确 downstream port。

---

## 5. 为什么一个 PCIe Switch 在 `lspci` 里会出现很多 Bridge

这是理解 `lspci -t` 最关键的一点。

物理上可能只有一颗 Broadcom PCIe Switch：

```
          Physical PCIe Switch
       ┌────────┬────────┬────────┐
       │        │        │        │
 upstream     port1    port2    port3
```

但在 PCIe 配置空间里，它会暴露成：

```
upstream port
downstream port 1
downstream port 2
downstream port 3
```

每一个 port 在 PCIe 软件模型里都可能表现为：

```
PCI-to-PCI Bridge
```

所以 `lspci -t` 里经常看到：

```
00.0-[7d-81]
 ├─00.0-[7e]----GPU
 ├─01.0-[7f]----NIC
 ├─02.0-[80]----NVMe
 └─1f.0-[81]----management
```

物理上可以理解成：

```
                 PCIe Switch
                /    |     \
               /     |      \
             GPU    NIC     NVMe
```

而不是四颗独立 switch。

---

## 6. Endpoint 就是真正“干活”的设备

PCIe topology 最底层通常是 Endpoint：

```
GPU
NIC
NVMe
FPGA
DPU
```

Endpoint 不再把 PCIe 继续向下转发。

例如：

```
0000:7e:00.0 NVIDIA H20
```

就是一个典型 Endpoint。

它前面可能有：

```
CPU
 ↓
Root Port
 ↓
Switch upstream port
 ↓
Switch downstream port
 ↓
GPU endpoint
```

所以完整路径不是简单：

```
CPU → GPU
```

而更准确是：

```
CPU
 ↓
Root Complex
 ↓
Root Port
 ↓
PCIe Link
 ↓
Switch Upstream Port
 ↓
Switch internal fabric
 ↓
Switch Downstream Port
 ↓
PCIe Link
 ↓
GPU Endpoint
```

---

## 7. Bus 到底是什么

这里开始进入软件枚举层。

PCIe 给设备分配：

```
Domain:Bus:Device.Function
```

例如：

```
0000:7e:00.0
```

拆开：

|字段|值|含义|
|---|---|---|
|Domain|`0000`|PCI segment|
|Bus|`7e`|PCI bus|
|Device|`00`|bus 上设备号|
|Function|`0`|function|

Bus 不是“物理总线线缆”。

它更像：

> PCIe 枚举过程中为了标识一段拓扑层级而建立的逻辑编号空间。

例如：

```
Root Port
   │
 bus 7c
   │
Switch
   │
   ├── bus 7e → GPU
   ├── bus 7f → NIC
   └── bus 80 → NVMe
```

所以 bus number 很大程度反映 topology hierarchy，但：

> Bus number 本身不能可靠判断设备距离。

这也是为什么：

```
7e
7f
```

接近并不自动意味着设备接近。

真正要看共同父 bridge。

---

## 8. Bridge 为什么会创造新的 Bus

PCI bridge 有一个非常重要的作用：

> 把一个 PCI bus 层级连接到另一个 PCI bus 层级。

例如：

```
Bus 00
  │
  └── 00:01.0 PCI Bridge
           │
           ↓
         Bus 01
           │
           └── GPU
```

可以理解成：

```
parent bus
   ↓
bridge
   ↓
child bus
```

所以 PCIe tree 本质上就是反复：

```
Bus
 ↓
Bridge
 ↓
Bus
 ↓
Bridge
 ↓
Bus
 ↓
Endpoint
```

这就是为什么 `lspci -t` 看起来是一棵树。

---

## 9. 读 `lspci -tv` 的正确方法

拿你机器里的真实结构：

```
+-[0000:7b]-+-00.0 ...
|           \-01.0-[7c-81]----00.0-[7d-81]--+-00.0-[7e]----00.0 NVIDIA
|                                            +-01.0-[7f]--+-00.0 Mellanox
|                                            |            \-00.1 Mellanox
|                                            +-02.0-[80]----00.0 NVMe
|                                            \-1f.0-[81]----00.0 PCIe Switch mgmt
```

不要逐字符看。

应该先压缩成：

```
Host Bridge / Root Port
        │
        ↓
PCIe Switch
   ├── GPU
   ├── NIC
   ├── NVMe
   └── Switch management
```

更具体地：

```
CPU / Root Complex
        │
     7b:01.0
     Root Port
        │
        ↓
     PCIe Switch
   ┌────┼──────┬──────┐
   │    │      │      │
 GPU1  NIC0   NVMe   Mgmt
 7e     7f     80     81
```

这才是应该形成的心智模型。

---

## 10. Host Bridge 和 Root Port 的区别

这两个概念经常混。

粗略来说：

```
Host Bridge
```

强调：

> CPU / Host 与 PCI bus 的接口。

而：

```
Root Port
```

强调：

> Root Complex 中向外的一条 PCIe Port。

现代系统里经常会看到：

```
CPU
 ↓
PCIe Host Bridge
 ↓
Root Port
 ↓
PCIe device
```

但 Linux `lspci` 的命名不一定严格直接写：

```
Root Complex
Root Port
```

尤其服务器 CPU 内部有很多 integrated IO stack 时，你会看到大量 Intel：

```
Memory Map / VT-d
Mesh 2 PCIe
PCI bridge
```

这些共同组成 CPU 内部的 PCIe Host/IO infrastructure。

所以不要要求：

```
一个 CPU = 一个 Root Complex = 一个 Root Port
```

现代服务器远比这个复杂。

更准确是：

```
Socket
  │
  ├── IIO stack / PCIe Host Bridge
  │       ├── Root Port
  │       ├── Root Port
  │       └── Root Port
  │
  ├── IIO stack
  │       ├── Root Port
  │       └── Root Port
  │
  └── ...
```

---

## 11. NUMA 和 PCIe Topology 是怎么对应的

这是服务器里非常重要的一层。

例如双路服务器：

```
Socket 0
 ├── CPU cores
 ├── Memory
 └── PCIe Root Complex
      ├── GPU0
      ├── GPU1
      └── NIC0

Socket 1
 ├── CPU cores
 ├── Memory
 └── PCIe Root Complex
      ├── GPU4
      ├── GPU5
      └── NIC2
```

那么通常：

```
Socket0 / Memory0 / PCIe devices → NUMA0
Socket1 / Memory1 / PCIe devices → NUMA1
```

于是：

```
CPU0 → GPU0
```

是本地路径，而：

```
CPU1 → GPU0
```

可能变成：

```
CPU1
 ↓
UPI
 ↓
CPU0
 ↓
PCIe
 ↓
GPU0
```

所以 NUMA 是比 PCIe 更上一层的 locality。

可以理解成：

```
机器
 ├── NUMA0
 │    ├── CPU
 │    ├── Memory
 │    └── PCIe Tree
 │
 └── NUMA1
      ├── CPU
      ├── Memory
      └── PCIe Tree
```

---

## 12. 为什么 NVIDIA Topology 里会出现 PIX / PXB / PHB / NODE / SYS

现在就很好理解了。

假设两个 endpoint：

```
GPU ↔ NIC
```

它们之间路径不同，就会得到不同距离。

## PIX

```
          PCIe Switch
          /         \
       GPU           NIC
```

只经过一个 switch 层级。

这是你机器 GPU1↔NIC0 的情况。

---

## PXB

例如：

```
GPU
 ↓
Switch A
 ↓
Switch B
 ↓
NIC
```

经过多个 PCIe bridge/switch，但还没到 CPU Host Bridge。

---

## PHB

```
GPU
 ↓
Root Port
 ↓
CPU PCIe Host Bridge
 ↓
Root Port
 ↓
NIC
```

需要经过 PCIe Host Bridge。

---

## NODE

```
GPU
 ↓
PCIe Host Bridge A
 ↓
CPU 内部 IO fabric
 ↓
PCIe Host Bridge B
 ↓
NIC
```

但仍在同一个 NUMA node。

你机器 GPU0↔NIC0 就属于这种情况。

---

## SYS

```
GPU
 ↓
Socket0 PCIe
 ↓
Socket0
 ↓
UPI
 ↓
Socket1
 ↓
Socket1 PCIe
 ↓
NIC
```

跨 NUMA / socket。

例如：

```
GPU0 ↔ NIC2
```

---

因此可以形成非常有用的距离层次：

```
PIX
 ↓
PXB
 ↓
PHB
 ↓
NODE
 ↓
SYS
```

它不是严格的“性能排名公式”，但很好地表达 topology distance。

---

## 13. Domain 又是什么

你的机器：

```
0000:...
0001:...
```

这里的：

```
0000
0001
```

是 PCI Domain / Segment。

在大型服务器里，一个 PCI segment 只能有：

```
256 buses
```

即：

```
00 ~ ff
```

当系统 PCIe topology 很复杂时，一个 segment 不够，就会使用多个 PCI domain：

```
0000
0001
...
```

你的机器恰好：

```
0000 → NUMA0
0001 → NUMA1
```

但一定记住：

> PCI domain 和 NUMA node 是两个独立概念，只是这台机器恰好高度对应。

---

## 14. Function 是什么

比如 BlueField：

```
0000:7f:00.0
0000:7f:00.1
```

这里：

```
Device = 00
Function = 0 / 1
```

意味着：

```
同一个 PCI device
 ├── function 0
 └── function 1
```

一个物理设备可以暴露多个 PCI Function。

典型例子：

```
NIC
 ├── Ethernet function
 ├── RDMA function
 └── management function
```

或者多个 PF/VF。

所以：

```
device.function
```

不能简单理解成：

```
物理设备.物理端口
```

两者不是同一个概念。

---

## 15. Retimer、Riser、Backplane 为什么 Lspci 里看不到

服务器物理结构中经常还有：

```
PCIe Retimer
Riser card
Backplane
Cable
Connector
```

例如：

```
CPU
 ↓
Root Port
 ↓
Retimer
 ↓
Cable
 ↓
PCIe Switch
 ↓
GPU
```

但是 `lspci` 可能只显示：

```
Root Port
 ↓
PCIe Switch
 ↓
GPU
```

因为 Retimer 通常工作在 PHY 层：

```
Physical Layer
```

它负责信号重定时，不参与 PCIe transaction routing，因此不会作为普通 PCIe Device 枚举。

这是非常重要的一点：

> `lspci` 展示的是 PCIe logical topology，不是完整 PCB/cable physical topology。

---

## 16. PCIe Topology 最终应该建立三张图

学习 PCIe 时，建议脑子里不要只有一张图，而是三张。

第一张：**物理硬件图**

```
CPU
 ↓
Mainboard
 ↓
Retimer
 ↓
Cable
 ↓
PCIe Switch
 ↓
GPU
```

第二张：**PCIe logical topology**

```
Root Complex
 ↓
Root Port
 ↓
Bridge
 ↓
Switch
 ↓
Endpoint
```

第三张：**Linux enumeration**

```
0000:7b:01.0
 ↓
0000:7d:00.0
 ↓
0000:7e:00.0
```

它们之间关系是：

|视角|看什么|
|---|---|
|物理硬件|芯片、插槽、线缆、retimer|
|PCIe architecture|RC、RP、Switch、EP|
|Linux|Domain:Bus:Device.Function|

---

## 17. 把你的 H20 机器代入这个模型

现在你机器的一个局部：

```
0000:7b
 └── 01.0-[7c-81]
      └── 00.0-[7d-81]
           ├── 00.0-[7e] → GPU1
           ├── 01.0-[7f] → BF3/CX7
           ├── 02.0-[80] → NVMe
           └── 1f.0-[81] → switch mgmt
```

你现在应该把它翻译成：

```
NUMA0 / CPU0
    │
PCIe Host Bridge
    │
Root Port
    │
PCIe Switch
 ┌──┼─────────┐
 │  │         │
GPU NIC      NVMe
```

而不是死记：

```
7b → 7c → 7d → 7e
```

前者是体系结构，后者只是枚举结果。

---

## 18. 最终可以用这一套层次理解任何 PCIe 机器

以后面对任何 GPU 服务器，可以从上往下问：

```
1. 有几个 Socket / NUMA node？
        ↓
2. 每个 Socket 有几个 PCIe Host Bridge / IIO stack？
        ↓
3. 每个 Host Bridge 有哪些 Root Port？
        ↓
4. Root Port 后有没有 PCIe Switch？
        ↓
5. Switch 下挂了哪些 Endpoint？
        ↓
6. Endpoint 是 GPU / NIC / NVMe / DPU 哪一种？
        ↓
7. GPU 和 NIC 最近的共同祖先是谁？
        ↓
8. 是否跨 Root Port / Host Bridge / NUMA？
```

最终你看到一条：

```
GPU → NIC
```

真正应该在脑子里转换成：

```
GPU Endpoint
 ↓
Downstream Port
 ↓
PCIe Switch
 ↓
Upstream Port
 ↓
Root Port
 ↓
Root Complex / Host Bridge
 ↓
CPU / NUMA
```

或者如果两个设备共用 switch：

```
       PCIe Switch
       /         \
     GPU         NIC
```

这就是 PCIe 拓扑的核心。

如果只记一句话，可以记成：

> **PCIe topology 就是一棵以 CPU/Root Complex 为根、以 Bridge/Switch 为中间节点、以 GPU/NIC/NVMe 等 Endpoint 为叶子的树；NUMA 决定这棵树属于哪个 CPU locality，而 BDF 是 Linux 给这棵树上的节点分配的逻辑地址。**

# NCCL XML 单机互联分析

```
<system version="1">
  <cpu numaid="0" affinity="000000ff,ffff0000,00ffffff" arch="x86_64" vendor="GenuineIntel" familyid="6" modelid="143">
    <pci busid="0000:17:00.0" class="0x060400" vendor="0x1000" device="0xc030" subsystem_vendor="0x1000" subsystem_device="0x100b" link_speed="32.0 GT/s PCIe" link_width="16">
      <pci busid="0000:19:00.0" class="0x030200" vendor="0x1ee0" device="0x0007" subsystem_vendor="0x1ee0" subsystem_device="0x0007" link_speed="32.0 GT/s PCIe" link_width="8">
        <gpu dev="0" sm="10" rank="0" gdr="1">
          <blink target="00000000:2f:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:9b:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:2c:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:1c:00.0" count="1" tclass="0x030200"/>
        </gpu>
      </pci>
      <pci busid="0000:1c:00.0" class="0x030200" vendor="0x1ee0" device="0x0007" subsystem_vendor="0x1ee0" subsystem_device="0x0007" link_speed="32.0 GT/s PCIe" link_width="8">
        <gpu dev="1" sm="10" rank="1" gdr="1">
          <blink target="00000000:2c:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:9c:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:2f:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:19:00.0" count="1" tclass="0x030200"/>
        </gpu>
      </pci>
      <pci busid="0000:1a:00.0" class="0x020000" vendor="0x15b3" device="0x1021" subsystem_vendor="0x15b3" subsystem_device="0x0022" link_speed="32.0 GT/s PCIe" link_width="16">
        <nic>
          <net name="mlx5_0" dev="0" speed="200000" port="1" guid="0x2e67700003c288a0" maxconn="131072" gdr="1"/>
          <net name="mlx5_1" dev="1" speed="200000" port="2" guid="0x2e67700003c288a0" maxconn="131072" gdr="1"/>
        </nic>
      </pci>
    </pci>
    <pci busid="0000:2a:00.0" class="0x060400" vendor="0x1000" device="0xc030" subsystem_vendor="0x1000" subsystem_device="0x100b" link_speed="32.0 GT/s PCIe" link_width="16">
      <pci busid="0000:2c:00.0" class="0x030200" vendor="0x1ee0" device="0x0007" subsystem_vendor="0x1ee0" subsystem_device="0x0007" link_speed="32.0 GT/s PCIe" link_width="8">
        <gpu dev="2" sm="10" rank="2" gdr="1">
          <blink target="00000000:1c:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:2f:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:19:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:ad:00.0" count="1" tclass="0x030200"/>
        </gpu>
      </pci>
      <pci busid="0000:2f:00.0" class="0x030200" vendor="0x1ee0" device="0x0007" subsystem_vendor="0x1ee0" subsystem_device="0x0007" link_speed="32.0 GT/s PCIe" link_width="8">
        <gpu dev="3" sm="10" rank="3" gdr="1">
          <blink target="00000000:19:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:2c:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:ae:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:1c:00.0" count="1" tclass="0x030200"/>
        </gpu>
      </pci>
      <pci busid="0000:2d:00.0" class="0x020000" vendor="0x15b3" device="0x1021" subsystem_vendor="0x15b3" subsystem_device="0x0022" link_speed="32.0 GT/s PCIe" link_width="16">
        <nic>
          <net name="mlx5_2" dev="2" speed="200000" port="1" guid="0x5e75700003c288a0" maxconn="131072" gdr="1"/>
          <net name="mlx5_3" dev="3" speed="200000" port="2" guid="0x5e75700003c288a0" maxconn="131072" gdr="1"/>
        </nic>
      </pci>
    </pci>
  </cpu>
  <cpu numaid="1" affinity="ffffff00,0000ffff,ff000000" arch="x86_64" vendor="GenuineIntel" familyid="6" modelid="143">
    <pci busid="0000:99:00.0" class="0x060400" vendor="0x1000" device="0xc030" subsystem_vendor="0x1000" subsystem_device="0x100b" link_speed="32.0 GT/s PCIe" link_width="16">
      <pci busid="0000:9b:00.0" class="0x030200" vendor="0x1ee0" device="0x0007" subsystem_vendor="0x1ee0" subsystem_device="0x0007" link_speed="32.0 GT/s PCIe" link_width="8">
        <gpu dev="4" sm="10" rank="4" gdr="1">
          <blink target="00000000:ae:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:19:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:ad:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:9c:00.0" count="1" tclass="0x030200"/>
        </gpu>
      </pci>
      <pci busid="0000:9c:00.0" class="0x030200" vendor="0x1ee0" device="0x0007" subsystem_vendor="0x1ee0" subsystem_device="0x0007" link_speed="32.0 GT/s PCIe" link_width="8">
        <gpu dev="5" sm="10" rank="5" gdr="1">
          <blink target="00000000:ad:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:1c:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:ae:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:9b:00.0" count="1" tclass="0x030200"/>
        </gpu>
      </pci>
      <pci busid="0000:9d:00.0" class="0x020000" vendor="0x15b3" device="0x1021" subsystem_vendor="0x15b3" subsystem_device="0x0022" link_speed="32.0 GT/s PCIe" link_width="16">
        <nic>
          <net name="mlx5_8" dev="4" speed="200000" port="1" guid="0x6646b0003c288a0" maxconn="131072" gdr="1"/>
          <net name="mlx5_9" dev="5" speed="200000" port="2" guid="0x6646b0003c288a0" maxconn="131072" gdr="1"/>
        </nic>
      </pci>
    </pci>
    <pci busid="0000:ab:00.0" class="0x060400" vendor="0x1000" device="0xc030" subsystem_vendor="0x1000" subsystem_device="0x100b" link_speed="32.0 GT/s PCIe" link_width="16">
      <pci busid="0000:ad:00.0" class="0x030200" vendor="0x1ee0" device="0x0007" subsystem_vendor="0x1ee0" subsystem_device="0x0007" link_speed="32.0 GT/s PCIe" link_width="8">
        <gpu dev="6" sm="10" rank="6" gdr="1">
          <blink target="00000000:9c:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:ae:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:9b:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:2c:00.0" count="1" tclass="0x030200"/>
        </gpu>
      </pci>
      <pci busid="0000:ae:00.0" class="0x030200" vendor="0x1ee0" device="0x0007" subsystem_vendor="0x1ee0" subsystem_device="0x0007" link_speed="32.0 GT/s PCIe" link_width="8">
        <gpu dev="7" sm="10" rank="7" gdr="1">
          <blink target="00000000:9b:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:ad:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:2f:00.0" count="1" tclass="0x030200"/>
          <blink target="00000000:9c:00.0" count="1" tclass="0x030200"/>
        </gpu>
      </pci>
      <pci busid="0000:af:00.0" class="0x020000" vendor="0x15b3" device="0x1021" subsystem_vendor="0x15b3" subsystem_device="0x0022" link_speed="32.0 GT/s PCIe" link_width="16">
        <nic>
          <net name="mlx5_10" dev="6" speed="200000" port="1" guid="0x3e75700003c288a0" maxconn="131072" gdr="1"/>
          <net name="mlx5_11" dev="7" speed="200000" port="2" guid="0x3e75700003c288a0" maxconn="131072" gdr="1"/>
        </nic>
      </pci>
    </pci>
    <pci busid="0000:cf:00.0" class="0x020000" vendor="0x15b3" device="0x101d" subsystem_vendor="0x15b3" subsystem_device="0x0018" link_speed="16.0 GT/s PCIe" link_width="16">
      <nic>
        <net name="mlx5_12" dev="8" speed="100000" port="1" guid="0xa414090003fd7010" maxconn="131072" gdr="1"/>
      </nic>
    </pci>
  </cpu>
</system>
```

## 拓扑图

### 一、拓扑结构核心解读

该硬件设计采用**双 CPU NUMA 架构**，是典型的高性能计算（HPC）配置，主要特点如下：

#### 1. 层级架构设计

- **顶层（CPU 层）**：2 个 CPU 节点（numaid=0 和 numaid=1），Intel x86_64 架构，实现负载分担
- **第二层（PCIe 交换机层）**：4 个 PCIe 交换机，每个 CPU 连接 2 个，采用 32.0 GT/s PCIe 链路（x16 宽度）
- **第三层（设备层）**：8 个 GPU + 5 个 NIC，GPU 通过 32.0 GT/s PCIe x8 链路连接交换机，NIC 通过 32.0 GT/s PCIe x16 链路连接
- **底层（端口层）**：9 个网络端口，以 200G 为主，1 个 100G 备用

#### 2. 关键硬件配置

|组件类型|数量|关键参数|连接方式|
|---|---|---|---|
|CPU|2|Intel x86_64，numaid=0/1|每个连接 2 个 PCIe 交换机|
|PCIe 交换机|4|1000:c030 型号，32GT/s|每个连接 2 个 GPU + 1 个 NIC|
|GPU|8|1ee0:0007 型号，SM=10，支持 GDR|32GT/s PCIe x8 链路|
|NIC|5|Mellanox 15b3 系列，支持 GDR|4 个 200G，1 个 100G|
|网络端口|9|mlx5 系列|8 个 200G，1 个 100G|

#### 3. 互联特性

- **GPU 间 BLINK 互联**：所有 GPU 之间支持直接通信，无需经过 CPU，大幅提升多 GPU 协同计算效率
- **GDR 支持**：GPU 和 NIC 均支持 GPU Direct RDMA，实现数据直接传输，减少 CPU 干预
- **高带宽链路**：全系统采用 32GT/s PCIe 链路（除 1 个 NIC 为 16GT/s），确保数据传输无瓶颈

### 二、设计优势与适用场景

#### 1. 设计优势

1. **负载均衡**：双 CPU + 多交换机架构，避免单点负载过高
2. **高扩展性**：模块化设计，支持后续硬件扩容
3. **低延迟**：GPU 间直连和 GDR 技术，降低数据传输延迟
4. **高带宽**：200G 网络端口和 32GT/s PCIe 链路，满足海量数据传输需求

#### 2. 适用场景

- 大规模深度学习训练
- 科学计算与数值模拟
- 人工智能推理任务
- 大数据处理与分析
- 分布式计算应用

### 三、关键注意事项

1. **NUMA 亲和性**：应用部署时需注意 CPU 与设备的 NUMA 节点对应关系，避免跨节点访问导致性能损失
2. **GPU 互联优化**：充分利用 BLINK 技术，在多 GPU 任务中配置合理的通信策略
3. **网络配置**：根据业务需求选择合适的网络端口，200G 端口适合高性能场景，100G 端口可作为备用或管理端口

要不要我帮你整理一份**详细的硬件拓扑配置表**？包含每个组件的完整参数、连接关系和性能指标，方便你进行文档存档或后续系统优化参考。

## 设备拓扑

```
如何解读： lspci -vvt | grep -C5 1ee0
 |           \-01.0-[bd]--
 +-[0000:aa]-+-00.0  Intel Corporation Device 09a2
 |           +-00.1  Intel Corporation Device 09a4
 |           +-00.2  Intel Corporation Device 09a3
 |           +-00.4  Intel Corporation Device 0b23
 |           \-01.0-[ab-b3]----00.0-[ac-b3]--+-00.0-[ad]----00.0  Device 1ee0:0007
 |                                           +-01.0-[ae]----00.0  Device 1ee0:0007
 |                                           +-02.0-[af]--+-00.0  Mellanox Technologies MT2910 Family [ConnectX-7]
 |                                           |            \-00.1  Mellanox Technologies MT2910 Family [ConnectX-7]
 |                                           +-03.0-[b0]--
 |                                           +-04.0-[b1]--
 |                                           +-05.0-[b2]----00.0  Samsung Electronics Co Ltd Device a80a
 |                                           \-1f.0-[b3]----00.0  Broadcom / LSI Device 00b2
 +-[0000:98]-+-00.0  Intel Corporation Device 09a2
 |           +-00.1  Intel Corporation Device 09a4
 |           +-00.2  Intel Corporation Device 09a3
 |           +-00.4  Intel Corporation Device 0b23
 |           \-01.0-[99-a1]----00.0-[9a-a1]--+-00.0-[9b]----00.0  Device 1ee0:0007
 |                                           +-01.0-[9c]----00.0  Device 1ee0:0007
 |                                           +-02.0-[9d]--+-00.0  Mellanox Technologies MT2910 Family [ConnectX-7]
 |                                           |            \-00.1  Mellanox Technologies MT2910 Family [ConnectX-7]
 |                                           +-03.0-[9e]--
 |                                           +-04.0-[9f]--
 |                                           +-05.0-[a0]--
--
 |                        \-00.1  Mellanox Technologies MT27710 Family [ConnectX-4 Lx]
 +-[0000:29]-+-00.0  Intel Corporation Device 09a2
 |           +-00.1  Intel Corporation Device 09a4
 |           +-00.2  Intel Corporation Device 09a3
 |           +-00.4  Intel Corporation Device 0b23
 |           \-01.0-[2a-32]----00.0-[2b-32]--+-00.0-[2c]----00.0  Device 1ee0:0007
 |                                           +-01.0-[2d]--+-00.0  Mellanox Technologies MT2910 Family [ConnectX-7]
 |                                           |            \-00.1  Mellanox Technologies MT2910 Family [ConnectX-7]
 |                                           +-02.0-[2e]--
 |                                           +-03.0-[2f]----00.0  Device 1ee0:0007
 |                                           +-04.0-[30]--
 |                                           +-05.0-[31]--
 |                                           \-1f.0-[32]----00.0  Broadcom / LSI Device 00b2
 +-[0000:16]-+-00.0  Intel Corporation Device 09a2
 |           +-00.1  Intel Corporation Device 09a4
 |           +-00.2  Intel Corporation Device 09a3
 |           +-00.4  Intel Corporation Device 0b23
 |           \-01.0-[17-1f]----00.0-[18-1f]--+-00.0-[19]----00.0  Device 1ee0:0007
 |                                           +-01.0-[1a]--+-00.0  Mellanox Technologies MT2910 Family [ConnectX-7]
 |                                           |            \-00.1  Mellanox Technologies MT2910 Family [ConnectX-7]
 |                                           +-02.0-[1b]--
 |                                           +-03.0-[1c]----00.0  Device 1ee0:0007
 |                                           +-04.0-[1d]--
 |                                           +-05.0-[1e]--
 |                                           \-1f.0-[1f]----00.0  Broadcom / LSI Device 00b2
 \-[0000:00]-+-00.0  Intel Corporation Device 09a2
             +-00.1  Intel Corporation Device 09a4
```

这段 `lspci -vvt | grep -C5 1ee0` 命令的输出展示了系统中与 `1ee0` 厂商 ID 相关设备（即 GPU）的 PCIe 总线拓扑结构。我们可以从以下几个方面进行解读：

### 1. 基本结构理解

- `lspci -vvt` 以树形结构展示 PCIe 设备的层级关系，`-C5` 表示显示匹配行前后各 5 行内容
- `1ee0` 是 GPU 设备的厂商 ID（与之前硬件拓扑中的 GPU 型号一致）
- 输出采用缩进表示 PCIe 设备的层级关系，`+-` 和 `\-` 表示分支结构

### 2. GPU 设备分布

从输出可见，系统中有**6 个 1ee0 厂商的 GPU 设备**，分布在 4 个 PCIe 根复合体下：

```
0000:ad:00.0  Device 1ee0:0007
0000:ae:00.0  Device 1ee0:0007
0000:9b:00.0  Device 1ee0:0007
0000:9c:00.0  Device 1ee0:0007
0000:2c:00.0  Device 1ee0:0007
0000:2f:00.0  Device 1ee0:0007
0000:19:00.0  Device 1ee0:0007
0000:1c:00.0  Device 1ee0:0007
```

### 3. 拓扑结构分析

每个 GPU 都通过 PCIe 交换机连接到 CPU，以其中一组为例：

```
+-[0000:16]-+-...
|           \-01.0-[17-1f]----00.0-[18-1f]--+-00.0-[19]----00.0  Device 1ee0:0007  # GPU
|                                           +-01.0-[1a]--+-00.0  Mellanox Technologies MT2910 Family [ConnectX-7]  # NIC
|                                           |            \-00.1  Mellanox Technologies MT2910 Family [ConnectX-7]
|                                           +-03.0-[1c]----00.0  Device 1ee0:0007  # GPU
```

- `0000:16` 是 CPU 的 PCIe 根端口
- `0000:17` 是 PCIe 交换机
- 交换机下连接了 2 个 GPU（19:00.0 和 1c:00.0）和 1 个 Mellanox ConnectX-7 网卡

### 4. 硬件布局特点

- 每个 PCIe 交换机采用 "2 个 GPU + 1 个 NIC" 的配置模式，与之前的硬件拓扑图一致
- GPU 和高性能 NIC（Mellanox ConnectX-7）共享 PCIe 交换机带宽
- 所有 GPU 设备都位于较深的 PCIe 层级（通常是 3-4 级），符合高性能计算平台的典型设计

### 5. 与前序拓扑的对应关系

这段输出进一步验证了之前的硬件拓扑分析：

- 系统采用多 CPU+ 多 PCIe 交换机架构
- GPU 与 NIC 的配比为 2:1，资源配置均衡
- 网络设备以 Mellanox ConnectX-7 为主，支持高速网络通信

通过这种树形结构，我们可以清晰了解每个 GPU 在 PCIe 总线上的位置、带宽路径以及与其他设备的关系，这对系统性能优化和应用部署具有重要参考价值。
