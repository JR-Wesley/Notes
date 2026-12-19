# 使用 Nsight Compute 分析 Kernel 性能

本文面向已经了解 CUDA 基本执行模型、希望系统使用 Nsight Compute（命令行工具 `ncu`、图形界面 `ncu-ui`）分析 kernel 性能的读者。文档同时覆盖独立 `.cu` 测试、完整 Python/PyTorch 应用的采集入口、参数设置和 GUI 阅读流程，建立从采集、解读到验证优化的知识地图：看到一组指标后，能够提出有证据支持的瓶颈假设，定位相关代码，并设计一次验证实验。

默认场景是单 GPU 上的 CUDA kernel，主体命令示例使用 Linux shell，覆盖独立 CUDA C++ 程序和 PyTorch/Python 程序，并补充 Windows PowerShell 入口。CUDA C++、Triton 和框架生成的 kernel 可以沿用分析逻辑，但源码映射、编译信息和可用指标需要分别确认。本文依据本次整理时（2026-09-22）查阅的 NVIDIA 在线文档编写，未绑定某一 ncu 版本；实际 section、metric 和功能支持以本机版本与 GPU 为准。本次仅执行本机 ncu 的版本和帮助查询，未编译或运行示例 workload，也未进行 GPU 性能采集；案例为说明方法的假设情境，不是实测结果。

已有工具摘录、截图与调试材料见 [[NCU-gdb|4-3分析工具]]；执行和存储基础可分别参阅 [[CUDA-basics/2-1执行模型|执行模型]]、[[CUDA-basics/2-2存储模型|存储模型]]。

阅读时可先用第 3 节选择工具入口，再按程序类型阅读第 4 节（独立 `.cu`）或第 5 节（Python/PyTorch）；第 6 节查参数，第 7 节按 GUI 操作阅读报告，第 8 节建立执行时间的归因框架，第 9–11 节诊断瓶颈并验证优化。若当前疑问是“时间究竟由什么决定”，可先读第 8 节，再回到报告中寻找证据。

## 1. 分析主线：从性能结果追溯实现原因

使用 ncu 的核心是建立“现象 → 硬件机制 → 代码位置 → 优化实验”的证据链。先判断限制来自哪里，再选择指标验证，最后用执行时间确认收益。如果尚不清楚哪个 kernel 值得优化，先通过 Nsight Systems 或应用 benchmark 定位热点；目标明确时，可以直接进入 ncu。[NVIDIA 分析与优化案例](https://developer.nvidia.com/blog/?p=23184)

```mermaid
flowchart TD
    A["应用性能：时间花在哪里？<br/>Nsight Systems / benchmark"] --> B["选择目标 kernel 与代表性输入"]
    B --> C["确认测量条件<br/>预热、replay、cache、时钟"]
    C --> D["ncu 总览<br/>耗时、launch 配置、计算与访存吞吐"]
    D --> E["并行度不足<br/>grid、occupancy、负载不均"]
    D --> F["吞吐受限<br/>计算 pipeline、DRAM、L2、L1"]
    D --> G["延迟暴露<br/>依赖、同步、可发射 warp 不足"]
    E --> H["关联 Source / SASS<br/>找到具体代码与指令"]
    F --> H
    G --> H
    H --> I["提出一个假设并修改"]
    I --> J["验证正确性、kernel 耗时与端到端收益"]
    J --> D
```

图中的分支是分析方向，可能相互影响。例如资源使用限制了驻留 warp 数量，进而使访存延迟暴露；增加复用又可能同时减少访存流量并增加寄存器需求。每次优化后都要重新判断主要限制。

| 层次 | 回答的问题 | 典型内容 |
| --- | --- | --- |
| 性能结果 | 到底有没有变快？ | kernel duration、应用吞吐、端到端延迟 |
| 硬件行为 | GPU 为什么没有更快？ | pipeline 利用率、访存流量、eligible warps、stall |
| 实现原因 | 哪段实现造成了这些行为？ | 数据布局、线程映射、依赖链、同步、寄存器与 shared memory 使用 |

指标是证据，瓶颈是对证据的解释，代码修改是验证解释的实验。单个百分比通常不足以完成从硬件行为到实现原因的推断。

## 2. 报告结构：先按问题读 Section

初学时先理解 section 的职责，再深入单个 metric。下面的顺序从总体表现逐步收敛到硬件机制与代码位置，避免在尚未分类瓶颈时就逐项浏览所有计数器。

| 分析问题 | ncu section / 页面 | 重点观察 |
| --- | --- | --- |
| 整体受什么限制？ | `SpeedOfLight` | duration、计算与访存吞吐概况 |
| 是否给 GPU 足够的工作？ | `LaunchStats` | grid/block 大小、资源使用、waves |
| 能同时驻留多少 warp？ | `Occupancy` | theoretical 与 achieved occupancy、限制资源 |
| 驻留的 warp 是否能执行？ | `SchedulerStats` | active、eligible、issued warps |
| warp 在等待什么？ | `WarpStateStats` | 依赖、同步、执行管线或队列压力 |
| 内存系统哪里受限？ | `MemoryWorkloadAnalysis` | 各层流量、吞吐、访存效率 |
| 哪类计算指令受限？ | `ComputeWorkloadAnalysis`、`InstructionStats` | pipeline 利用率、指令组成 |
| 原因落在哪些指令？ | `SourceCounters` 与 Source 页面 | 源码/SASS 对应的执行和采样信息 |

Section 是否可用及其内容与 GPU、ncu 版本有关，以 `ncu --list-sections` 为准；section 标识、显示名称与具体 metric 名也属于不同层次。[Section 官方说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#sections-and-rules)

调度分析中需要区分三个状态：active warp 已经驻留，eligible warp 已经准备好发射，issued warp 才实际获得发射机会。Occupancy 描述驻留情况，不能直接代表有用工作吞吐。较多 warp 如果都卡在同一类依赖或同步上，仍可能让执行资源空闲。

## 3. 工具入口：选择怎样启动和怎样查看

`ncu` 负责启动应用、筛选 workload 并采集报告，`ncu-ui` 提供图形化采集和分析界面。`.cu` 源文件需要先编译成可执行程序或 Python 扩展；对 Python 应用，被 ncu 启动的是 Python 解释器，脚本是解释器的参数。推荐从“CLI 精确采集，GUI 阅读报告”开始，再按需要使用交互式采集。

| 使用方式 | 启动方式 | 适合场景与边界 |
| --- | --- | --- |
| CLI 启动并采集 | `ncu [采集参数] ./bench [程序参数]` | 独立 CUDA 程序，可重复执行 |
| CLI 包装 Python | `ncu [采集参数] python train.py [脚本参数]` | 保留框架、输入和调用上下文 |
| CLI 采集，GUI 离线查看 | `ncu-ui report.ncu-rep` | 服务器采集后在本机阅读；看报告无需目标程序继续运行 |
| GUI 的 Profile activity | 填写 executable、arguments、filters、sections 后 Launch | 预先配置并完成一次批量采集 |
| GUI 的 Interactive Profile | 启动或连接已插桩进程，再选择 kernel | 逐个检查 CUDA API 与 kernel launch |
| CLI 等待 GUI 连接 | `ncu --mode launch ./bench` | 需要保留终端启动环境，再由 GUI Attach |
| GUI 远程连接 | 选择远程目标及其 executable | 有 SSH 等连接条件时远程采集；也可直接传回报告离线查看 |

这里的 Attach 连接的是经 Nsight Compute 插桩启动的进程，不能理解为随时附加到任意已经运行的 Python PID。Interactive Profile 还有子进程支持限制，多进程启动器优先使用 CLI 或非交互 Profile。[运行模式与多进程说明](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#modes)、[GUI Quickstart](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html#quickstart)

先确认程序能在 profiler 外正常运行，再核对工具：

```bash
ncu --version
ncu --help
ncu --list-sets
ncu --list-sections
```

本次在本机只执行了版本与帮助查询，确认安装的是 **Nsight Compute 2025.3.1.0**。下文核心 CLI 选项已与该版本帮助交叉核对，示例 workload 未实际运行。一个具体的版本差异是：本机帮助中 `--clock-control` 默认值为 `base`，查阅的滚动在线文档则显示 `boost`；复现实验应保存实际版本和参数，不依赖其他版本的默认值。

## 4. 独立 .cu 测试：建立最小可控的 Kernel Harness

### 4.1 测试程序应该包含什么

单独测试需要 host 端准备输入、分配显存、预热、发起目标 launch、同步和校验结果。抽取 kernel 时保留实际 shape、dtype、stride、对齐、launch 配置和必要的数据分布，否则得到的是另一个 workload 的报告。下面的 `bench.cu` 是独立示例，用 `cudaProfilerStart/Stop` 明确圈定一次调用；它展示采集结构，不代表实际应用应优化的算法。

```cpp
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void affine_kernel(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 2.0f * x[i] + 1.0f;
}

int main() {
    const int n = 1 << 22;
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    std::vector<float> host(n, 1.0f);
    float *x = nullptr, *y = nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&x), bytes));
    check(cudaMalloc(reinterpret_cast<void**>(&y), bytes));
    check(cudaMemcpy(x, host.data(), bytes, cudaMemcpyHostToDevice));

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    for (int i = 0; i < 10; ++i)
        affine_kernel<<<blocks, threads>>>(x, y, n);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    check(cudaProfilerStart());
    affine_kernel<<<blocks, threads>>>(x, y, n);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaProfilerStop());

    check(cudaMemcpy(host.data(), y, bytes, cudaMemcpyDeviceToHost));
    bool ok = std::all_of(host.begin(), host.end(),
                         [](float value) { return value == 3.0f; });
    check(cudaFree(x));
    check(cudaFree(y));
    std::puts(ok ? "PASS" : "FAIL");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
```

这里的校验使用可精确表示的固定值，只适用于这个示例；实际浮点算法应按数值需求设置参考结果和容差。Profiler start/stop API 的作用是控制采集窗口，实际指标仍由外部 profiler 决定。[CUDA Profiling API](https://docs.nvidia.com/cuda/profiler-users-guide/index.html)

### 4.2 编译和采集

保留项目正常优化配置，并增加 `-lineinfo`。下面省略架构参数以避免假定 GPU 型号；实际使用时应加入与目标 GPU 对应的 `-arch` 或 `-gencode` 设置，避免依赖编译器默认目标。`-G` 是设备调试选项，不适合用于正常性能基线。

```bash
nvcc -O3 -lineinfo bench.cu -o bench

# profiler start/stop 控制窗口，预热不会被采集。
ncu --profile-from-start off --set basic -o affine-basic.ncu-rep ./bench

# 窗口内只有一个目标 launch，再采集完整信息与可用源码。
ncu --profile-from-start off --set full --import-source on -o affine-full.ncu-rep ./bench

ncu-ui affine-full.ncu-rep
```

如果不能修改 host 程序，改用 kernel 名和调用次数筛选。以下命令针对一个没有 start/stop 标记、先预热十次再发起目标调用的程序：

```bash
ncu --kernel-name-base demangled -k "regex:affine_kernel" --launch-skip 10 --launch-count 1 --set detailed -o affine-selected.ncu-rep ./bench_without_markers
```

两种方式选一种即可。对上面的带 start/stop 示例，使用 `--profile-from-start off` 后不要再机械叠加 `--launch-skip 10`，因为采集窗口已经排除了预热，额外筛选可能把唯一目标也排除。`--launch-skip` 数的是匹配 kernel 过滤条件的调用，不是循环迭代或训练 step。[CLI 筛选选项](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#command-line-options)

Windows 中可编译为 `bench.exe` 并以 `.\bench.exe` 启动。若 ncu 不在 PATH，可在 PowerShell 中使用实际安装路径：

```powershell
& 'C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.3.1\ncu.bat' --profile-from-start off --set basic -o affine-basic.ncu-rep .\bench.exe
```

## 5. 完整 PyTorch / Python 程序：从调用阶段筛到具体 Kernel

### 5.1 首先确定 Python 环境与目标阶段

通用形式是 `ncu [ncu 参数] Python解释器 脚本 [脚本参数]`。所有 ncu 参数放在解释器之前，训练脚本参数放在脚本之后；最稳妥的是使用目标虚拟环境中 Python 的绝对路径。`ncu` 不需要安装在同一个 Python 虚拟环境里，但被启动的解释器必须能够导入正确的 PyTorch 和扩展。

```bash
# 确认实际解释器，再在后续命令中使用输出的路径。
python -c "import sys; print(sys.executable)"

# 仅用于查看开头少量 kernel 的命名和启动链，不代表稳态性能。
ncu --target-processes application-only --set basic --launch-count 5 -o discovery.ncu-rep python train.py --batch-size 32
```

末行的 `train.py` 和 `--batch-size` 是调用格式示例，应替换为已有程序与其支持的参数。框架初始化、随机数生成和首次编译可能产生额外 kernel，第一次运行出现的 kernel 不一定是目标算子。一个 Python op 可能启动多个 CUDA kernel，多个 Python op 也可能被融合成一个 kernel，不能把 `--launch-count 1` 当作“一次完整算子或一个训练 step”。

### 5.2 推荐方式：用 NVTX 标记预热后的一次目标调用

下面是可独立保存为 `profile_torch.py` 的示例。实际训练程序可沿用相同结构：保留模型、数据与预热逻辑，只在某个代表性 step 的目标 forward、backward 或算子调用外加 range。不要为分析训练阶段而随意改成 `inference_mode`，应保持原有运行语义。

```python
import torch

assert torch.cuda.is_available()
torch.manual_seed(0)
x = torch.randn(1024, 1024, device="cuda")
w = torch.randn(1024, 1024, device="cuda")

def target_op(x, w):
    return torch.relu(x @ w)

# 预热覆盖实际目标路径；torch.compile 场景还需完成编译与必要 autotuning。
for _ in range(10):
    y = target_op(x, w)
torch.cuda.synchronize()

# 这个名称只标记一次，避免采集所有训练迭代。
with torch.cuda.nvtx.range("ncu_target"):
    y = target_op(x, w)
torch.cuda.synchronize()

# 放在 range 外，不把正确性检查本身采入目标报告。
assert torch.isfinite(y).all().item()
```

`torch.cuda.nvtx.range` 是 push/pop context manager，所以这里的 ncu 筛选名称带末尾 `/`。它按 host 端发起 launch 时所在的 range 筛选，不是 Python CPU 区间计时；GPU 异步完成晚于 range 退出，并不使已经匹配的 launch 失效。边界同步让这个示例便于隔离和检查，但完整应用的并发性能仍需另外测量。[PyTorch NVTX 实现](https://github.com/pytorch/pytorch/blob/main/torch/cuda/nvtx.py)、[NVTX 筛选语法](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#nvtx-filtering)

```bash
# 第一轮保留 range 内全部 kernel，了解该 Python 调用实际展开成什么。
ncu --target-processes application-only --nvtx --nvtx-include "ncu_target/" --set basic -o torch-basic.ncu-rep python profile_torch.py

# 小型目标区域可直接采完整报告，增加 Python 调用栈。
ncu --target-processes application-only --nvtx --nvtx-include "ncu_target/" --call-stack-type python --set full --import-source on -o torch-full.ncu-rep python profile_torch.py

ncu-ui torch-full.ncu-rep
```

如果区域内 kernel 很多，先从第一份报告复制目标名字，再同时使用 NVTX 与 kernel 名过滤。下例的 `REPLACE_WITH_KERNEL_NAME` 必须替换；名字含正则特殊字符时注意转义，或选择具有辨识度的稳定子串。

```bash
ncu --nvtx --nvtx-include "ncu_target/" --kernel-name-base demangled -k "regex:REPLACE_WITH_KERNEL_NAME" --launch-count 1 --set full --import-source on --call-stack-type python -o torch-one-kernel.ncu-rep python profile_torch.py
```

NVTX 选择业务阶段，kernel 名选择实现，调用次数选择实例。逐层收窄比一开始叠加全部过滤器更容易排查漏采。嵌套 range 或不同 domain 的程序应按实际 NVTX 层次调整表达式。

### 5.3 另一种方式：用 CUDA Profiler API 开关窗口

当目标是整个 step 或多个相邻操作，可在现有 Python 程序的预热之后加入如下片段。`target_op`、`x` 和 `w` 沿用前面的定义，这不是独立脚本。

```python
torch.cuda.synchronize()
torch.cuda.profiler.start()
try:
    y = target_op(x, w)
    torch.cuda.synchronize()
finally:
    torch.cuda.profiler.stop()
```

```bash
ncu --profile-from-start off --set detailed -o torch-window.ncu-rep python profile_with_window.py
```

将标记写入 `profile_with_window.py` 后再执行该命令。`torch.cuda.profiler.start/stop` 调用 CUDA 的 profiler API，它本身不会生成 ncu 报告；需要由 ncu 包装启动。它也不同于 `torch.profiler.profile`：后者适合框架级事件与时间分析，不能替代 ncu 的硬件指标报告。两类分析可分开运行，避免同时启用相互竞争的 profiler。[PyTorch CUDA profiler 实现](https://github.com/pytorch/pytorch/blob/main/torch/cuda/profiler.py)

### 5.4 定位 Python 发起位置与设备源码

在支持的 ncu 版本中，`--call-stack-type python` 可采集 Python 调用栈，GUI 的 Context 页面显示 kernel 发起时的调用位置。若无法插入 NVTX，可尝试按 Python 栈筛选：

```bash
ncu --call-stack-type python --python-include "profile_torch.py@target_op" --launch-count 1 --set detailed -o torch-stack.ncu-rep python profile_torch.py
```

这个例子也会匹配预热中的 `target_op`，因此它演示的是函数筛选，不能替代稳态窗口控制。调用栈回答“谁启动了 kernel”，Source 页面回答“设备指令对应什么代码”；Python 栈不会自动为 cuBLAS/cuDNN 或已编译扩展补上 CUDA 源码。编译融合、后台线程和图执行也可能使发起栈不同于直观的 Python 调用路径。[CPU/Python 调用栈筛选](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#cpu-call-stack-filtering)

自定义 CUDA 扩展应在 nvcc 编译参数中加入 `-lineinfo`。例如已有 `bindings.cpp` 与 `kernel.cu` 时：

```python
from torch.utils.cpp_extension import load

extension = load(
    name="my_extension",
    sources=["bindings.cpp", "kernel.cu"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-lineinfo"],
    verbose=True,
)
```

该片段依赖实际扩展源文件。构建完成后，在 Python 中预热扩展，再标记其调用并运行 ncu。`--import-source on` 只导入已经可关联、可找到的源码，不能生成缺失的行信息。Triton / torch.compile 的映射取决于生成代码携带的调试信息，应保存对应编译产物并按其版本配置。[PyTorch C++/CUDA extension 参数](https://docs.pytorch.org/docs/main/cpp_extension.html)

### 5.5 子进程、torchrun 与远程服务器

GPU 工作发生在子进程时，显式使用 `--target-processes all`。下面以单 worker 的 launcher 演示入口；`train.py` 需要自行支持该启动方式，并在 worker 的目标位置插入 NVTX。

```bash
ncu --target-processes all --nvtx --nvtx-include "ncu_target/" --set basic -o worker.ncu-rep torchrun --standalone --nnodes=1 --nproc-per-node=1 train.py
```

`all` 控制进程跟踪，不保证多 GPU collective 在默认 replay 下安全推进。NCCL/NVSHMEM 等需要并发参与者的通信 kernel，可能因序列化和 replay 停滞；多 rank 场景需按安装版本查阅 mandatory concurrent kernels、communicator 和 replay 支持，不能简单把 worker 数改大后照搬单进程流程。分析普通计算 kernel 时，优先限定明确的计算区域。[多进程与强制并发 kernel](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#multi-process-support)

服务器上采集完成后可传回 `.ncu-rep`，在本机 ncu-ui 打开。GUI 优先使用与采集端相同版本；旧 GUI 无法打开新报告时先核对版本。需要源码时一并保存采集时的源码版本，或在采集时导入源码。

## 6. 参数整理：分别控制范围、信息量和运行条件

### 6.1 先区分三类参数

| 控制对象 | 常用参数 | 使用原则 |
| --- | --- | --- |
| 被启动的进程 | `--target-processes application-only/all` | 明确 GPU 工作是否在子进程中 |
| 程序阶段 | `--nvtx --nvtx-include "name/"`；`--profile-from-start off` | 前者依赖 NVTX，后者依赖 start/stop API |
| kernel 名 | `--kernel-name-base demangled -k "regex:..."` | 从实际报告确认名字，不猜框架底层实现 |
| 调用实例 | `--launch-skip N`、`--launch-count N` | 计数单位是 kernel launch，不是 Python step |
| 全局跳过 | `--launch-skip-before-match N` | 与按 kernel 名匹配后计数的 skip 区分 |
| 指标范围 | `--set basic/detailed/full` | 先总览，再详细；full 不代表每种可选分析都已启用 |
| 指定分析主题 | 重复 `--section ID` | 按疑点组合，不必每次 full |
| 原始指标 | `--metrics name1,name2` | 确认当前 GPU 支持以及完整后缀 |
| 源码与调用者 | `--import-source on`、`--call-stack-type python` | 分别解决设备源码与 host 发起位置 |
| 报告与文本输出 | `-o report.ncu-rep`、`--page details/raw/source` | 保存报告供 GUI 重看；按需导出文本 |

当仅指定 `--section` 或 `--metrics` 而没有 `--set` 时，不要假定 basic 的所有内容仍会自动收集。`--set full` 也不保证包含所有扩展 Roofline 等可选 sections，以 `--list-sets` 和 `--list-sections` 为准。[参数定义](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#command-line-options)

```bash
# 显式组合总览、访存、调度与源码信息。
ncu --nvtx --nvtx-include "ncu_target/" --section SpeedOfLight --section LaunchStats --section Occupancy --section MemoryWorkloadAnalysis --section SchedulerStats --section WarpStateStats --section SourceCounters -o focused.ncu-rep python profile_torch.py

# 查看某组指标在当前设备上的完整名称。
ncu --query-metrics-mode suffix --metrics sm__throughput

# 已有报告可在不重新执行程序的情况下输出文本或 CSV。
ncu --import torch-full.ncu-rep --page details
ncu --import torch-full.ncu-rep --page raw --csv --log-file torch-metrics.csv
```

指标名称中的硬件域、聚合方式和归一化后缀共同决定含义。例如 `avg` 与 `sum`、按 active cycles 与按 elapsed cycles 归一化的值不能直接混用；在 GUI 中通过 Metric Details 查看完整定义后再比较。

### 6.2 Replay、Cache 和 Clock 决定测量条件

| 参数 | 适合解决的问题 | 需要保留的边界 |
| --- | --- | --- |
| `--replay-mode kernel` | 常规单 kernel 的多轮指标采集 | kernel 隔离、状态保存恢复和并发变化会影响解释 |
| `--replay-mode application` | 每轮重跑程序，重建目标之前的执行路径 | 程序需可重复，启动、编译和数据准备成本会重复发生 |
| `--replay-mode range/app-range` | 分析多个操作组成的 range | 依赖版本、API 与指标支持；报告不等同于单 kernel 报告 |
| `--cache-control all/none` | 控制工具是否清理缓存 | none 不保证每轮缓存状态都与真实运行一致 |
| `--clock-control base/none` | 固定支持的基准时钟或不干预时钟 | 不同版本默认值不同；none 时频率仍可自行变化 |

如果研究的是前序操作预热缓存后的行为，可在可重复的小程序上尝试下面的组合，并与默认条件分开记录：

```bash
ncu --replay-mode application --cache-control none --nvtx --nvtx-include "ncu_target/" --set detailed -o warm-context.ncu-rep python profile_torch.py
```

NVTX 过滤与 range replay 是两件事：使用 `--nvtx-include` 并不会自动把整个 range 聚合成一个测量对象；默认 kernel replay 下，仍逐个分析选中的 kernel。[Replay 与可重复性](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#replay)

## 7. GUI 实操：从打开报告到得到优化假设

### 7.1 离线报告与 GUI 直接启动

最容易复现的入口是 `ncu-ui report.ncu-rep`，也可以在 GUI 中用 File → Open 或拖入报告。服务器只需完成采集，本地 GUI 不需要保持目标程序运行。缺少某个 section 或源码计数器时，需要重新采集；打开报告不会补采硬件信息。

希望直接从 GUI 启动时，打开 Start Activity / Connect（名称随版本变化），选择目标机器和 **Profile** activity，按以下对应关系填写：

| GUI 字段 | 独立 CUDA 程序 | Python / PyTorch 程序 |
| --- | --- | --- |
| Application Executable | 编译后的 bench 绝对路径 | 虚拟环境内 python 的绝对路径 |
| Command Line Arguments | bench 的参数 | 脚本路径及其参数，例如 `train.py --batch-size 32` |
| Working Directory | 测试程序工作目录 | 包含脚本、配置和相对数据路径的项目目录 |
| Environment | 实际运行所需变量 | 同终端运行的库路径、设备选择等变量 |
| Filter | kernel 名、skip、count | 优先 NVTX 区域，再限制 kernel |
| Sections | basic/detailed 或指定 sections | 同左，先限制 workload 再增加指标 |
| Output File | 独立报告文件名 | 按输入、阶段与版本区分报告 |

不要把整条 `ncu ... python ...` 命令填进 Application Executable。对 `python -m package.module`，Executable 仍是 python，Arguments 填 `-m package.module ...`。某些选项在 Other、Activity 或附加参数区域；核对设置含义比照搬某个版本的标签位置更可靠。[GUI 启动配置](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html#start-activity-dialog)

### 7.2 Interactive Profile 何时有用

需要人工选择 launch 时，可从 GUI 启动 Interactive Profile，或先执行 `ncu --mode launch ./bench` / `ncu --mode launch python profile_torch.py`，再在 GUI 的 Attach 页连接。程序在早期被插桩的 API 处等待连接，不能把这个等待直接当成程序卡死。

连接后使用 API Stream 查看调用，通过 Run to Next Kernel 前进到目标，再用 Profile 采集；Metric Selection 控制采集内容，Auto Profile 可自动处理后续匹配项。这种“步进”主要围绕被插桩 API 和 workload，不是 CUDA 源码调试器的逐线程单步。面对大量框架调用时，优先使用标记好的非交互采集。[Interactive Profile 操作](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html#interactive-profile-activity)

### 7.3 报告页面各自回答什么

| 页面 / 窗口 | 使用时机 | 分析结果应是什么 |
| --- | --- | --- |
| Summary | 报告含多个 launch 时先读 | 确认选中了哪个 kernel、哪个实例，再比较耗时 |
| Details | 阅读某个实例的 sections 与 Rules | 将总体症状归入并行度、吞吐或延迟方向 |
| Source | 检查源码、PTX/SASS 与指令相关指标 | 找到与假设有关的 load、计算、同步或依赖 |
| Context（旧版可能为 Call Stack / NVTX） | 回到 Python/C++ 发起位置 | 确认 range、调用函数和阶段 |
| Raw | 查看完整 metric 名称与数值 | 核对单位、分母、计数口径，便于导出 |
| Session | 检查报告环境 | 确认设备与采集环境是否可比 |
| Metric Details | 某个指标含义不清楚时 | 读定义、单位、原始值与可用实例信息 |
| Baselines | 比较改动前后 | 对齐相同 workload，比较时间和机制变化 |

多结果报告常从 Summary 开始，单结果报告可能直接显示 Details；通过报告页选择器切换即可。Summary 的 Rules 是线索，其预估收益不是实际测量；筛选后少量 kernel 的耗时之和，也不能直接代表整个应用的真实耗时。[报告页面](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html#report-pages)

### 7.4 一次实际阅读的顺序

1. **确认实例。** 在 Summary 或当前 launch 选择器中核对 kernel 名、device、grid/block 和调用实例。Python 报告再看 Context 中的 NVTX / Python 栈，确认是预热后的目标阶段。shape/dtype 不一定直接显示在报告中，应与实验记录对应。
2. **读总览并检查工作规模。** 在 Details 看 Duration、Speed Of Light 和 Launch Statistics，先排查小 grid、过少 waves 或异常输入；不要立即从某个 stall 排名开始改代码。
3. **展开最相关的 section。** section 标题旁的展开按钮显示图表和详细表格；某些 section 有多个视图，需要切换其下拉选项。结合第 8 节的归因框架，根据第 9 节的分类选择访存、计算或调度分支。
4. **把现象定位到代码。** 通过 Source Counters 的热点位置链接跳到 Source，或手动选择 Source + SASS 对照视图；按与假设有关的列查看热点，而不是把所有计数最高的行都当成根因。
5. **记下一个假设和预期变化。** 例如“减少重复 global load 应使实际字节数与时间同时下降”。先明确验证标准，再修改。
6. **重新采集并设 Baseline。** 在旧报告选中对应实例并 Add Baseline，再查看新报告的相同 workload。先比较 Duration，再检查流量、指令、资源使用等是否按假设变化；最后在 profiler 外确认收益。

GUI 提供选择、关联和比较的操作界面；具体判断仍依赖证据组合。操作步骤与机制章节应一起使用。[报告导航与 Baseline](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html#navigate-the-report)

### 7.5 Details 中重点看哪些图和表

| 视图 | 具体阅读方法 | 常见误判 |
| --- | --- | --- |
| Speed Of Light / Roofline | 先看时间，再确认 roof 对应的精度与内存层级 | 将离 roof 较远直接判成某一种瓶颈 |
| Memory Workload Analysis | 沿 L1/L2/DRAM 数据路径查看流量、吞吐和命中情况，再看访问效率 | 将 Memory 总吞吐当作 DRAM 吞吐；只追求命中率 |
| Launch Statistics / Occupancy | 对照资源限制与 achieved/theoretical；结合 grid 和尾波 | 将更高 occupancy 当作必然更快 |
| Scheduler Statistics | 联合看 active、eligible、发射活动 | 驻留 warp 很多，就认为延迟已被隐藏 |
| Warp State Statistics | 在发射受限时找主要等待方向，并去 Source 验证 | stall 占比就是可以消除的时间比例 |
| Compute Workload / Instructions | 确认忙的是哪个 pipeline、哪些指令占用它 | 总体 compute 指标掩盖单一管线饱和 |

Metric Details 可从 Profile 菜单或相应工具按钮打开，点击指标后查看完整名称、单位和解释。对百分比尤其要看分母；不同归一化方式的指标不可直接横向比较。[Metric Details](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html#metric-details)

### 7.6 Source、Python 栈和 Baseline 的操作边界

Source 页面中优先打开高层源码与 SASS 并排视图，点击源代码行观察对应指令。访存假设看相关访问或采样列，计算假设看指令执行情况，延迟假设看相应 stall 采样。等待 load 的采样可能记在消费结果的计算指令上，需沿依赖寻找真正的 producer。

看不到源码时，先区分三种情况：编译时没有行信息、源码文件路径无法找到、所需 source metrics 没有采集。路径问题可在 Source Lookup → Program Source Locations 添加采集时源码所在目录；文件版本不一致应找回正确版本，而不是随意忽略 mismatch。只有 SASS 可用时仍可分析指令，但不能强行推断它与某行 Python 代码一一对应。[Source 与路径查找](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html#source-page)

Baseline 对比要锁定同一输入和同一逻辑阶段。旧结果 Add Baseline 后，打开新结果查看绝对时间和指标差异；只比较两个版本时清掉不相关 baseline，避免多个 baseline 的平均值混入比较。需要跨会话保存比较配置时，另存 baseline 文件；源码改动可使用支持版本中的 Source Comparison。[Baselines](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html#baselines)

### 7.7 常见使用问题

| 现象 | 优先检查 |
| --- | --- |
| No kernels were profiled | 去掉部分过滤器逐层验证；检查 start/stop 是否调用、NVTX 类型与末尾斜杠、skip 是否过大、GPU 工作是否在子进程 |
| 有报告但没有目标计算 | Context 是否对应预热或初始化；一个 Python op 是否展开成多个 kernel；是否选错实例 |
| GUI 没有 Memory / Roofline / Source 指标 | 采集时是否选择对应 section；GUI 不能补采未收集的指标 |
| Python 栈存在，但没有 CUDA-C 源码 | host 调用栈与设备源码是不同信息；核对扩展的 `-lineinfo` 与源码可用性 |
| 采集非常慢 | full 是否覆盖太多 launch；replay passes、内存保存恢复或 application 重启是否开销很大 |
| 与真实运行耗时差很多 | cache、clock、replay、并发和输入是否一致；不要把整个 ncu 命令运行时间当作 kernel 时间 |
| `ERR_NVGPUCTRPERM` | GPU 性能计数器访问权限，按平台由管理员配置；这不是 PyTorch 导入错误 |
| GUI 不认识报告或某个选项 | 采集与查看版本、平台支持、本机 `--help`；不要套用滚动文档的所有新选项 |

权限错误的具体平台处理见 [NVIDIA ERR_NVGPUCTRPERM 说明](https://developer.nvidia.com/ERR_NVGPUCTRPERM)。完成采集后回到后续瓶颈分类与实验验证章节，按“实例正确、测量可信、解释有证据、时间有改善”的顺序推进。

## 8. 执行时间归因：工作量、资源能力与关键路径

最终执行时间由实际工作量、资源处理能力、依赖关系，以及执行过程中的并行与等待共同决定。计算量和数据搬运量决定需要做多少事，计算吞吐和带宽决定资源处理这些工作的速度，依赖、调度和同步则决定资源能否持续工作，以及不同活动能否重叠。

因此，不能直接把“计算时间、访存时间、同步时间”相加作为总时间。这些活动可能重叠，同步等待也可能已经包含前面的计算或访存尚未完成的时间。本节先建立因果框架，第 9 节再用报告中的证据分类瓶颈。

### 8.1 先确定时间口径

| 时间口径 | 包含什么 | 主要分析工具 |
| --- | --- | --- |
| 单个 kernel 的 GPU 执行时间 | kernel 在设备上的计算、访存、指令依赖、同步、调度和收尾 | ncu |
| 一个算子或 GPU 阶段的时间 | 多个 kernel、必要的数据搬运、它们之间的依赖和间隙 | Nsight Systems 配合 ncu |
| 完整 PyTorch step 或请求时间 | CPU 准备、框架调度、GPU 执行、通信、数据处理及结果等待 | 应用 benchmark、Nsight Systems |
| 首次运行时间 | 上述过程加上初始化、JIT 编译、autotuning 等 | 冷启动单独测量 |

Python 发起 CUDA 操作通常是异步的，函数返回时间不一定包含 GPU 完成时间；等待 GPU 完成的同步调用，也不意味着产生了同样长的额外同步工作。单 kernel 时间通常不包含其 host 端调用之前的准备和排队时间，不能用它解释全部端到端开销。[CUDA 计时与性能测量](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#performance-metrics)

### 8.2 七类影响因素及其因果位置

| 因素 | 核心问题 | 典型影响项 | 对时间的作用 |
| --- | --- | --- | --- |
| 实际工作量 | 到底执行了多少操作？ | 算法复杂度、重复计算、地址计算、类型转换、padding、无效线程 | 增加需要处理的指令或操作 |
| 实际数据流量 | 每个层级搬了多少数据？ | 数据类型、复用、布局、coalescing、cache、spill、中间结果 | 增加存储系统或互连的负担 |
| 资源处理能力 | 每秒最多能处理多少？ | 各计算 pipeline 吞吐、各级带宽、指令发射能力、频率 | 决定各资源的处理下界 |
| 依赖与单次延迟 | 下一步必须等多久？ | 串行累加、间接寻址、load-use 依赖、同步、原子操作 | 形成不能任意并行的执行链 |
| 并行度与供给能力 | 有多少独立工作可以同时推进？ | grid 大小、驻留 warps、ILP、在途访存、任务调度 | 决定能否隐藏延迟、填满资源 |
| 执行组织与负载分布 | 工作如何安排，能否重叠？ | tiling、流水线、fusion、streams、block 不均衡、尾波 | 改变重叠程度、资源分配和收尾时间 |
| 外部开销与运行状态 | GPU 之外或环境增加了什么？ | CPU launch、Python 调度、数据加载、通信、其他进程竞争、功耗温度 | 增加空闲、排队，或降低可用能力 |

这些因素相互影响，不能视为七个独立旋钮。例如增加 tile 可以减少显存流量，但同时增加寄存器使用，减少驻留 blocks。Occupancy、cache hit rate、eligible warps、stall 等多数是这些因素的观测指标或中间状态，不是可以独立相加的时间组成部分。[NVIDIA 性能诊断流程](https://docs.nvidia.com/nsight-compute/ComputeTriage/index.html)

### 8.3 用资源处理下界与依赖链理解 Kernel 时间

下面是用于归因的简化模型，而不是对任意 kernel 的精确预测公式：

$$
T_{\text{kernel}}
\geq
\max\left(
\max_r \frac{W_r}{C_r},
L_{\text{dependency}}
\right)
$$

$W_r$ 表示落在资源 $r$ 上的实际工作量，$C_r$ 表示该资源在对应运行条件下的处理能力上界；两者必须使用匹配的单位，例如字节与字节每秒、某类操作数与该类操作每秒。$L_{\text{dependency}}$ 表示在给定操作延迟假设下，依赖链无法绕过的时间下界。

这个模型同时约束“资源处理完工作至少需要多久”和“依赖链走完至少需要多久”。不同工作可能共享资源或不能完全重叠，实际执行还可能因供给不足、负载不均、调度和竞争而更慢。模型中的 $C_r$ 不应直接替换成由本次 $W_r/T$ 反推的有效速率，否则公式只是复述测量结果，失去解释意义。

计算量还需要区分算法的有用工作与实际执行工作。FLOPs 统计通常不能完整表达地址生成、整数索引、循环控制、类型转换和特殊指令的负担。

| 相同算法 FLOPs 下的差异 | 为什么仍可能改变耗时？ |
| --- | --- |
| 重复计算地址或中间值 | 指令数量增加，但算法 FLOPs 可能没有体现 |
| padding 或 masked lanes | 部分执行槽位没有贡献有效结果 |
| 不同数据类型或指令 | 对应的执行 pipeline 和吞吐不同 |
| Tensor Core 与普通算术路径 | 数学任务相同，指令组织与可用硬件能力不同 |
| 大量除法、特殊函数或整数运算 | 无法用一个统一的浮点峰值解释全部工作 |
| 分支发散 | 不同线程路径可能分别执行，降低有效 lane 利用 |

因此，“计算性能”需要进一步拆成资源能力与有效产出：前者描述某类 pipeline 的处理能力，后者描述有多少处理转化成有用结果。直接用“计算量÷实测有效算力”虽然可以还原时间，却不能单独解释为什么慢。

### 8.4 数据搬运：区分层级、流量、带宽和延迟

数据流量不是 tensor 大小的简单同义词。同一数据可能被重复加载，也可能在缓存中复用；布局不佳可能增加实际事务，spill 或中间结果可能增加算法描述中没有显式列出的流量。

| 数据路径 | 需要关注的量 | 典型原因 |
| --- | --- | --- |
| GPU DRAM 与片上缓存之间 | 实际 DRAM 读写字节与带宽 | 重复读取、中间结果、cache miss |
| L2 与 SM 侧之间 | L2 流量、吞吐和请求压力 | 数据虽命中 L2，但访问仍然很多 |
| L1/shared memory 相关路径 | 请求、事务、bank conflicts、吞吐 | 不合适的访问模式或局部处理瓶颈 |
| CPU 与 GPU 之间 | H2D/D2H 字节、传输延迟、能否重叠 | 输入上传、结果回传、反复搬移 |
| GPU 与其他 GPU/节点之间 | 通信量、链路能力、参与者等待 | collective、跨设备依赖、拓扑 |

同一份数据可能经过多个层级，不能把各层字节量不加区分地相加，再除以某一个带宽。缓存命中率提高，只有在降低关键资源的负担或关键路径上的等待时，才会缩短执行时间。[CUDA 内存优化](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#memory-optimizations)

带宽描述单位时间可以完成多少传输，单次访问延迟描述一个请求需要多久返回。GPU 常通过让大量独立请求同时在途来利用带宽并隐藏延迟。对一个简化的稳态模型，可以写成：

$$
B_{\text{achievable}}
\lesssim
\min\left(
B_{\text{resource}},
\frac{Q_{\text{in-flight}}}{L}
\right)
$$

$Q_{\text{in-flight}}$ 表示同一资源路径上的平均有效在途数据量，$L$ 表示匹配口径的平均请求延迟。该关系用于解释并发需求；延迟本身可能随排队和竞争变化，不能当作固定硬件常数机械代入。

独立数组访问可以同时发起许多请求，而指针追逐必须等上一次读取返回才能知道下一次地址。两者即使读取相同数量的数据，后者也可能耗时很长、DRAM 带宽利用率却很低。此时依赖限制了请求并发，需要调查延迟暴露，而不是仅归因于带宽不足。[访存延迟与吞吐诊断](https://docs.nvidia.com/nsight-compute/ComputeTriage/index.html)

### 8.5 并行度、Occupancy、同步与负载均衡

| 概念 | 在因果链中的位置 | 需要避免的误判 |
| --- | --- | --- |
| grid 并行度 | 是否有足够 blocks 分配给不同 SM | 增大 block 不等于增加全 GPU 并行度 |
| occupancy | 资源约束下实际驻留了多少 warp | 驻留多不代表可发射的 warp 多 |
| ILP | 一个线程/warp 内有多少独立指令可推进 | unroll 不一定消除真实依赖 |
| memory-level parallelism | 有多少独立访存可以同时在途 | 发出很多 load 不一定具有独立性 |
| 同步 | 建立必要顺序，等待参与者或数据 | 等待时间不能与被等待的工作重复相加 |
| 流水线与异步操作 | 让不同阶段在条件允许时重叠 | 使用 async API 不代表实际发生重叠 |
| 负载均衡 | 工作是否均匀分布到 blocks、warps、设备 | 平均利用率可能掩盖少数慢任务决定的尾部 |

寄存器使用影响耗时，需要经过具体的因果链，不能只凭数量判断：

```mermaid
flowchart TD
    A["寄存器使用增加"] --> B["驻留 blocks / warps 可能减少"]
    B --> C["可用于隐藏延迟的独立工作可能减少"]
    C --> D["eligible warps 不足，发射出现空隙"]
    D --> E["执行时间增加"]
    A --> F["也可能保留更多中间值，改善复用或 ILP"]
    F --> G["减少访存或依赖等待"]
    G --> H["执行时间减少"]
```

两条路径可能同时存在，要结合原先的瓶颈判断净效果。同样，stall 表示等待状态；如果其他 warp 能持续发射，这些等待未必以同等比例暴露到最终时间中。[调度与 Warp 状态说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

### 8.6 重叠和关键路径：为什么时间不能直接相加

假设某个分块任务在两类资源上分别需要约 $4\,\mu s$ 的计算服务时间与 $6\,\mu s$ 的传输服务时间。以下是理想化示例，不是实测结果：

| 执行组织 | 理想化时间关系 |
| --- | --- |
| 两阶段完全串行 | 每块约 $4+6=10\,\mu s$ |
| 多个分块形成充分流水线 | 稳态每块完成间隔可接近 $\max(4,6)=6\,\mu s$ |
| 存在依赖、资源竞争或不充分重叠 | 按实际执行安排判断，不能直接使用前两种结果 |

这里的 $6\,\mu s$ 是稳态吞吐对应的每块完成间隔，不表示单个分块的端到端延迟必然降到 $6\,\mu s$。在各块相互独立、两阶段使用独立资源且无额外开销的理想条件下，$N$ 块任务的流水线总时间约为：

$$
T_N \approx 6 + 4 + (N-1)\max(6,4)\quad \mu s
$$

该表达式显式保留首块经历两阶段的时间以及后续稳态间隔。实际程序还有流水线填充、排空、尾部、资源争用和调度开销，必须通过时间线验证是否形成预期重叠。

端到端程序中，CPU 准备下一批、GPU 计算当前批、传输另一批可能部分重叠，也可能因同步、数据依赖或资源限制而串行。最终应追踪实际执行安排中从输入可用到输出完成的关键路径；移除路径之外的少量工作，不一定改变完成时间。[异步传输与重叠执行](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-and-overlapping-transfers-with-computation)

### 8.7 将归因映射到报告证据

| 想验证的原因 | 需要组合观察的证据 |
| --- | --- |
| 实际计算工作过多 | 指令组成和数量、相关 pipeline 利用率、Source/SASS 中的重复工作 |
| 计算资源吞吐受限 | 特定 pipeline 接近上限，减少其工作后时间降低 |
| 实际搬运量过大 | 分层字节量、访问效率、重复读取及中间结果 |
| 存储层级带宽受限 | 对应层级吞吐接近能力上限，减少该层流量后时间改善 |
| 访存延迟没有隐藏 | eligible warps 少、发射不足、相关依赖等待；带宽可能并不高 |
| 并行度或资源不足 | grid/waves、资源使用、theoretical/achieved occupancy |
| 同步或负载不均 | 同步等待、各任务工作量、尾部行为；必要时结合时间线 |
| CPU 供给或 kernel 间隙 | Nsight Systems 中的 GPU 空闲、CPU 发起延迟、同步与依赖关系 |
| 环境或测量条件变化 | 频率、竞争负载、输入、cache/replay 设置与真实 benchmark 的差异 |

一份有效的归因应说明：某种实现或运行条件增加了哪类工作、降低了哪项能力，或暴露了哪段等待；它如何延长关键路径；修改是否改变了这一机制，并使实际时间改善。例如“tile 太大”只是实现特征，而“tile 增大导致寄存器限制驻留、独立访存减少、等待暴露，最终变慢”才是可验证的性能假设，仍需指标和对照实验支持。

## 9. 瓶颈分类：先工作规模，再吞吐，最后等待原因

首先确认 grid 是否有足够工作分配给 GPU，再比较计算与访存资源的使用情况，最后深入调度和 stall。下面的表格提供调查方向，不是可以脱离其他证据直接应用的判定规则。

| 观察到的证据组合 | 优先调查的假设 | 下一步验证 |
| --- | --- | --- |
| grid 很小，计算和访存吞吐都低 | 可分配给 SM 的工作不足 | 是否能增加独立 blocks；是否受输入规模限制 |
| 某个计算 pipeline 接近上限 | 该类指令吞吐受限 | 哪些指令占用它，是否存在冗余工作 |
| DRAM 吞吐高、传输字节多 | 显存带宽可能受限 | 流量是否必要，是否存在重复读取 |
| DRAM 吞吐低，但 L2/L1 相关资源很忙 | 限制发生在片上存储层级 | 分层查看 throughput 与访问行为 |
| 各资源吞吐都低，eligible warps 少 | 延迟未被有效隐藏 | 依赖、同步、并行度、在途请求数量 |
| achieved occupancy 明显低于 theoretical | 实际驻留情况未达到资源允许值 | 小 grid、尾波、block 工作量不均 |

特别要区分 memory-bandwidth-bound 与 memory-latency-bound：前者强调单位时间可传输的数据量接近限制，后者强调数据等待未被隐藏。SOL 中的 Memory Throughput 不能直接等同于 HBM 带宽利用率，应展开到具体存储层级。[官方瓶颈诊断流程](https://docs.nvidia.com/nsight-compute/ComputeTriage/index.html#triage-workflow)

### Roofline 提供算法与硬件上界的视角

Roofline 将算术强度与计算、访存能力联系起来：

$$
I = \frac{\text{FLOPs}}{\text{Bytes}}, \qquad
P \leq \min\left(P_{\text{compute peak}},\ B_{\text{memory}} \times I\right)
$$

其中 $I$ 是算术强度，$P$ 是计算吞吐，$B_{\text{memory}}$ 是所选内存层级的带宽。比较时必须匹配数据精度、计算单元和内存层级，分母也应对应同一层级的流量口径。Roofline 回答“给定算术强度，上界大致在哪里”；性能点远低于 roof 时，还需要其他指标解释差距。[Roofline 分析示例](https://developer.nvidia.com/blog/accelerating-hpc-applications-with-nsight-compute-roofline-analysis/)

分层 Roofline 进一步区分 L1、L2 与设备内存的限制。因此，显存带宽没有饱和，仍可能存在缓存层级的瓶颈。[分层 Roofline 与 Occupancy](https://developer.nvidia.com/blog/optimizing-gpu-utilization-with-nsight-compute-2021-3/)

## 10. 机制分析：访存、计算与资源使用之间的关系

访存分析要依次回答三个问题：线程地址是否有利于 coalescing，传输的数据是否被有效使用，是否存在足够多的独立请求来隐藏等待。访问方式决定实际流量，数据复用决定这些流量是否必要，而请求并发度影响延迟是否暴露。Shared memory 还应检查 bank conflicts；local memory 流量则需要结合代码与编译结果判断是否来自 register spilling，不能直接等同于 spill。

计算分析关注算法工作量、指令组成与依赖关系。减少重复地址计算属于减少工作；使用适当的专用计算单元属于改变执行方式；打断串行累加链属于增加 instruction-level parallelism（ILP）。这些改变影响的机制不同，需要选择对应指标验证。

资源分析连接前两条线：更多寄存器或 shared memory 可能改善复用与 ILP，同时减少可驻留 blocks。因此 tile、unroll 与 block size 都是权衡变量。追求更高 occupancy 可能造成 spilling，提高单线程工作量也可能因寄存器压力而抵消收益。最终判断依据仍然是执行时间。[CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)

### 从 Stall 线索追到 Source / SASS

先确认等待限制了执行，再把 stall 分布作为主要诊断线索。若主要资源已经接近吞吐上限，仅降低某类 stall 的占比，不一定缩短 kernel 时间。

| Stall 类别 | 它提供的线索 | 不能直接得出的结论 |
| --- | --- | --- |
| `long_scoreboard` | 等待 L1TEX 路径操作的数据依赖 | 不等于 DRAM 带宽已经饱和 |
| `short_scoreboard` | 等待非 L1TEX 的相关操作，常涉及 shared memory | 不等于一定发生 bank conflict |
| `barrier` | warp 在等待同步条件满足 | 不等于可以直接删除同步 |
| `math_pipe_throttle` | 所需数学执行管线暂时不可用 | 不等于所有计算单元都已满载 |
| `lg_throttle` / `mio_throttle` | 相应指令队列存在压力 | 不等于传输字节一定很多 |

在 Source/SASS 页面，stall 采样可能落在等待结果的消费指令上，需要沿寄存器依赖回看产生结果的指令。例如 FFMA 上出现 `long_scoreboard`，原因可能是前面的 load。采样位置是定位线索，不代表该行本身就是根因。[Warp stall 指标定义](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#metrics-reference)

## 11. 优化验证：将诊断写成可证伪的实验

以下是假设案例，不是实测结论：某 kernel 的 DRAM 吞吐不高，eligible warps 很少，`long_scoreboard` 明显；源码显示循环中下一次 load 依赖上一次 load 返回的结果。此时“带宽不足”缺少证据，更有针对性的假设是：串行访存依赖限制了在途请求数量，使延迟暴露。

如果算法存在多个可独立处理的数据项，可以尝试交错处理它们，使请求重叠；如果没有这种独立性，则需要重新考虑数据结构或算法，不能通过机械展开循环消除真实的数据依赖。

| 实验环节 | 应记录的内容 |
| --- | --- |
| 假设 | 多个独立请求能否重叠，减少等待 |
| 修改 | 每次仅调整一类实现因素 |
| 预期变化 | eligible warps 或发射活动改善，耗时下降 |
| 可能代价 | 寄存器增加、occupancy 降低、额外指令 |
| 判断标准 | 正确性通过，代表性输入下时间稳定改善 |

在 ncu UI 中将旧结果设为 Baseline，可以比较新旧报告。比较时同时观察耗时和解释机制的指标；某个利用率百分比下降，也可能是因为工作量减少、kernel 更快完成，不能仅按百分比高低判断优劣。[Baseline 使用案例](https://developer.nvidia.com/blog/analysis-driven-optimization-analyzing-and-improving-performance-with-nvidia-nsight-compute-part-2/)

### 控制测量条件，复核真实运行收益

ncu 可能通过多次 replay 收集指标，并默认在 replay 前清理缓存。Profiler 下的缓存状态和并发行为可能不同于实际应用；依赖前序 kernel 预热缓存的场景，需要考虑 application replay 与相应 cache 设置。前后实验应保持采集策略一致，并在 profiler 外用 CUDA events 或应用 benchmark 复核收益。[Replay 与缓存控制](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#cache-control)

记录实验时至少保留 GPU、驱动与工具版本、输入 shape/dtype、launch 配置、编译选项、预热方式以及采集参数。比较相同工作负载，并将 kernel 耗时改善与端到端收益分别记录：局部加速是否有价值，仍取决于它在应用中的占比和执行关系。

## 12. 学习依赖与完成标准

学习顺序沿概念依赖推进：先理解 grid/block/warp/SM 与存储层级，再掌握筛选采集和报告阅读，随后区分吞吐、occupancy 与调度，最后进入 stall、Source/SASS 和优化实验。完成基础部分后，访存与计算两条机制线可以分别深入，再通过资源使用的权衡联系起来。

| 阶段 | 需要掌握的内容 | 可检验的产出 |
| --- | --- | --- |
| 执行与存储基础 | 线程到硬件的映射、寄存器/shared memory/cache/DRAM | 能解释工作如何分布，数据经过哪些层级 |
| 可重复采集 | kernel 筛选、预热、section、报告保存 | 获得一个对应明确输入和阶段的报告 |
| 时间归因 | 时间口径、实际工作量、资源能力、依赖、并行与重叠 | 区分直接因素与观测指标，建立可验证的因果链 |
| 瓶颈分类 | 工作规模、吞吐、延迟、occupancy 与调度 | 用组合证据支持一个主要瓶颈假设 |
| 代码定位 | stall、指令组成、Source/SASS 关联 | 指出与假设对应的代码和依赖关系 |
| 优化验证 | 单因素修改、正确性、基线对比、真实计时 | 说明假设得到支持还是被否定，以及实际收益 |

第一阶段的达标标准是：针对一个具体 kernel，说明最有证据支持的瓶颈、指出相关代码，并设计一次能验证判断的修改。进阶分析再追求更细的指标和架构差异，避免以记住大量 metric 名称代替建立因果解释。
