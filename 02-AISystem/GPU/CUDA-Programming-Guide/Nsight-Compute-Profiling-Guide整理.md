# NVIDIA Nsight Compute Profiling Guide 整理

**来源**：[NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)  
**整理日期**：2026-09-26

本文面向需要分析 CUDA kernel 性能的读者，按“选择采集范围 → 读懂指标 → 验证结论”的顺序重组官方指南。具体指标和功能是否可用，仍需以所用 Nsight Compute（NCU）版本、GPU 架构及本机查询结果为准。本文是分析路线与主要概念的摘要；完整指标定义、兼容性矩阵和特殊平台限制应回到官方指南核对。

## 1. 先确定要测量什么

Nsight Compute（命令行工具为 `ncu`）以 CUDA kernel 或指定 workload 为对象收集性能数据。一次采集可能需要多个 *pass*：GPU 无法同时采集所有硬件计数器，而部分指令级指标还需要对 SASS 做软件插桩。因此，指标越多，采集通常越慢，也越可能改变被测程序的执行条件。[官方指南：Metric Collection](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

`ncu` 用 **set → section → metric** 组织采集范围。未指定 `--set`、`--section`、`--metrics` 时使用 `basic` set；`--set full` 收集全部预定义 sections，适合深入排查，但不宜作为每次测量的起点。

| 分析问题 | 优先查看的 section | 主要判断 |
| --- | --- | --- |
| kernel 是否充分使用计算或内存资源？ | `SpeedOfLight` | 各资源达到持续峰值的比例，以及哪个子指标贡献最高 |
| 启动配置是否限制并行度？ | `LaunchStats`、`Occupancy` | grid/block 规模、资源占用、理论与实际 occupancy |
| 计算流水线是否饱和？ | `ComputeWorkloadAnalysis`、`InstructionStats` | IPC、流水线利用率和 SASS 指令构成 |
| 内存访问哪里受限？ | `MemoryWorkloadAnalysis`、`MemoryWorkloadAnalysis_Tables` | 内存单元、链路和访存指令的压力 |
| 调度器为何不能持续发射指令？ | `SchedulerStats`、`WarpStateStats`、`SourceCounters` | eligible warp、空闲发射槽和 stall 原因 |

不要仅凭一个百分比判定瓶颈。例如，高 occupancy 不保证高性能；stall 样本很多也不一定拖慢执行。官方指南建议先确认调度器是否无法持续发射指令，再分析 stall 原因。[官方指南：Sections and Rules](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

可从以下命令开始；`./app` 代表待测程序。这些示例命令未在本工作区执行。

```bash
ncu --list-sets
ncu --list-sections
ncu --set basic ./app
ncu --section SpeedOfLight --section MemoryWorkloadAnalysis ./app
ncu --query-metrics
```

## 2. 理解 replay，才能理解测量结果

| 模式 | 采集方式 | 适用情形与代价 |
| --- | --- | --- |
| **Kernel Replay** | 对目标 kernel 重复执行；多 pass 时保存并恢复其可访问内存中被写入的部分 | 适合独立分析单个 kernel。访存范围大、写入多时，保存与恢复成本可能很高；依赖运行中主机响应的 kernel 可能无法正常 replay。 |
| **Application Replay** | 每个 pass 重新运行整个应用，再匹配同一次逻辑上的 kernel 启动 | 保留应用自身的前置执行和主机交互；要求各次运行的 kernel、设备、context、stream 等足够确定。应用初始化昂贵时成本高。 |
| **Range Replay** | 捕获并重放一段 CUDA API 调用及 kernel | 适合必须并发执行的 workload；结果归属于整个 range，而非逐个 kernel。范围内 API 有支持限制，应尽量缩小范围。 |
| **Application Range Replay** | 每个 pass 重启应用，采集选定 range | 保留并发 workload，且无需由工具重放范围内每个 API；同样依赖应用跨次运行的可重复性。 |

CUDA Graph 也可作为整体 workload 分析，但这会影响部分指标的可用性。选择 replay 模式之前，应核对指南中的 **workload、replay mode、metric group 兼容表**。[官方指南：Replay 与 Compatibility](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

## 3. 指标名称与内存数据怎么读

常见指标名由硬件单元、测量量、聚合方式和派生量组成。例如，`sm__inst_executed.sum` 中的 `.sum` 是跨单元实例求和；同类聚合还包括 `.avg`、`.min`、`.max`。`.per_second` 表示每秒速率，`.pct_of_peak_sustained_active` 与 `.pct_of_peak_sustained_elapsed` 分别以单元活跃周期和经过周期计算持续峰值占比。比较两个百分比前，必须先确认分母相同。指标后缀和可用性可用 `--query-metrics` 查询。[官方指南：Metrics Structure](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

分析内存表时，要区分以下计数对象：

| 术语 | 含义 | 分析用途 |
| --- | --- | --- |
| **Instruction** | 执行的 SASS 指令 | 判断发生了多少次访存操作 |
| **Request** | 指令发给内存单元的请求 | 观察请求数量 |
| **Sector** | 32 字节的数据片段 | 观察实际涉及的数据范围；L1/L2 的一条 128 字节 cache line 含四个 sector |
| **Wavefront** | 内存流水线一次可处理的工作包 | 一个 request 需要多个 wavefront 时，处理可能被串行化 |

例如，在参与线程和访问大小相同的条件下，`Sectors/Req` 升高通常意味着访问更分散、产生了更多内存流量；`Wavefronts` 则揭示请求需要多少批处理。读表时还应结合 L1、L2、DRAM 的 hit rate、bytes、throughput 与 `% Peak`，定位压力出现在哪一层。高 `% Peak` 说明资源使用接近上限，并不自动说明访问高效。[官方指南：Quantities 与 Memory Tables](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

Roofline 图把运算强度（每字节数据对应的运算量）与实际计算吞吐放在一起，显示内存带宽斜线和计算峰值水平线。它适合判断优化方向，但应选对精度及 Tensor Core 对应的 roofline section；若 FLOP 数与预期不符，再用运算计数器及源码或 SASS 核对实际执行路径。[官方指南：Roofline Charts](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

## 4. 控制测量扰动与可重复性

Nsight Compute 为了让不同 pass 可比较，会影响执行环境：通常序列化被测 kernel、尝试控制 GPU 时钟，并在 kernel replay 的各 pass 前清空 GPU cache。因而，报告回答的是当前采集条件下的性能问题；当应用依赖前序 kernel 预热 cache，或依赖多个 kernel 并发时，默认结果可能与实际应用表现不同。[官方指南：Reproducibility](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

比较优化前后时，保持 workload、同步边界、replay 模式、cache/clock 设置和指标集合一致。需要观察应用形成的 cache 状态时，可评估 `--replay-mode application --cache-control none`；需要保留并发执行时，考虑 range 类模式。最终性能改进应以相同工作范围的实际耗时验证，不能只看利用率百分比。`ncu` 与 Nsight Systems 的耗时还可能因时钟、cache、序列化和计时方法不同而不一致。[官方指南：Range and Precision](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

采集成本主要来自多 pass、内存保存与恢复、软件插桩，以及被选中的 kernel 数量。实际排查宜先用少量 sections 确定方向，再只对目标 kernel 增加细节。PM Sampling 提供随时间变化的 GPU 指标；Warp Sampling 采样程序计数器和 warp 状态，可关联指令，但不提供时间分辨率。[官方指南：Overhead 与 Sampling](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

## 5. 常见异常与特殊环境

| 现象 | 优先检查 |
| --- | --- |
| 指标为 `n/a` | 名称或后缀是否正确，以及该 GPU 架构是否提供此指标；用 `--query-metrics` 核对。 |
| 百分比超过 100% 或出现异常值 | 多 pass 之间工作分布是否变化、kernel 是否太短、是否有其他 GPU 引擎访问共享资源。工具不会一律把超界结果截断。 |
| `ERR_NVGPUCTRPERM` | 当前用户是否获准访问 GPU performance counters；WSL 还需检查 Windows 主机侧设置。 |
| 找不到目标进程的 CUDA 活动 | 程序是否从正确目录以正确参数启动、是否提前退出；若 CUDA 工作由子进程执行，检查 `--target-processes all`。 |
| MIG、Green Context 或 MPS 下指标异常 | 检查资源归属与指标兼容性。共享 MIG 资源的部分指标不可采；MPS 分析通常反映多个 client 的共同活动，难以隔离单个 client。 |

这些情况及更多错误信息见[官方 FAQ](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)。若需大规模采集，指南还提供 **Metric Distributor**，将指标分给多个架构相同的 GPU 并合并部分报告；这是针对多 GPU 环境的专门方案，普通单 kernel 排查通常无需使用。[官方指南：Special Configurations 与 Metric Distributor](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

实际使用时，先用 `basic` 和高层 section 找到值得分析的 kernel，再沿“计算流水线、调度、内存层级”逐层缩小问题；每次调整后以相同条件复测耗时，并记录 GPU、NCU 版本及采集设置。
