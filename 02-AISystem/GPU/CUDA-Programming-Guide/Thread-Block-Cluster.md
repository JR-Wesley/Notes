# Thread Block Cluster：启动配置、DSM 协作与规模选择

本文整理用户提供的 Cluster 分析，适合已经了解 thread block、shared memory 和 CUDA kernel 启动的读者；重点回答 `clusterDim=(1,1,1)` 的含义、Cluster 内如何协作，以及怎样选择和检查 Cluster 大小。官方接口于 2026-11-05 核对，示例和命令仅经过静态检查，未编译、运行或测量性能。

## 现有 CUDA Guide 内容索引

本仓库已有对应章节，下面按阅读顺序连接；本篇集中补充启动字段的数量关系和一个可独立保存的 DSM 示例。表中的编号沿用本地文件名，在线指南章节编号可能随版本变化。

| 阅读问题 | 已有笔记与位置 | 本篇补充重点 |
| --- | --- | --- |
| Cluster 的执行层级与启动方式 | [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/2.01-CUDA-C++入门\|2.01 CUDA C++ 入门]]，2.1.10 | 分清 grid、block 与 cluster 的计数单位 |
| DSM 的可访问范围与生命周期 | [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/2.03-编写SIMT-Kernel\|2.03 编写 SIMT Kernel]]，2.3.3.8 | 两个 block 交换 shared 数据的完整例子 |
| 运行时 Cluster 属性 | [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/3.01-高级CUDA-API与功能\|3.01 高级 CUDA API 与功能]]，Cluster launch 属性 | 逐项解释 `cudaLaunchConfig_t` 和 `cudaLaunchAttribute` |
| Cluster group 与同步 | [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/4.04-协作线程组\|4.04 协作线程组]] | rank、三维坐标、维度及同步参与条件 |
| 设备端 API 查阅 | [[02-AISystem/GPU/CUDA-Programming-Guide/CUDA-Programming-Guide/5.06-设备端可调用API与内建函数\|5.06 设备端 API]] | `cluster_group` 的接口对照 |

## 1. Cluster 大小描述 Block 的分组方式

Thread Block Cluster 是从 Compute Capability 9.0 开始提供的可选执行层级。同一 Cluster 内的 block 在单个 GPC 上共同调度；Cluster 是逻辑协作单元，维度的单位是 block，不能据此推导“一块 block 对应一个 SM”或“一簇占满一个 GPC”。其内线程可以进行 Cluster 同步并访问参与 block 的 Distributed Shared Memory（DSM）。[官方：Thread Block Clusters](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html#thread-block-clusters)

对于仅设置固定 `cudaLaunchAttributeClusterDimension`、未设置 preferred dimension 的启动，记 Grid 维度为 `(Gx,Gy,Gz)`、Cluster 维度为 `(Cx,Cy,Cz)`、Block 维度为 `(Tx,Ty,Tz)`；Grid 每个维度都必须被对应的 Cluster 维度整除。由定义直接得到：

$$
N_{blocks}=G_xG_yG_z,\qquad
B_{cluster}=C_xC_yC_z,\qquad
N_{clusters}=\frac{G_x}{C_x}\frac{G_y}{C_y}\frac{G_z}{C_z}.
$$

$$
N_{threads}=N_{blocks}T_xT_yT_z.
$$

这些是启动线程的数量关系，不表示全部线程同时驻留。下面固定 Grid 为 `(64,1,1)`、Block 为 `(128,1,1)`；总线程数始终为 8192，改变的是协作组织。

| Cluster 维度 | 每 Cluster 的 Block 数 | Cluster 数量 | 每 Cluster 的线程数 |
| --- | ---: | ---: | ---: |
| `(1,1,1)` | 1 | 64 | 128 |
| `(2,1,1)` | 2 | 32 | 256 |
| `(4,1,1)` | 4 | 16 | 512 |
| `(8,1,1)` | 8 | 8 | 1024 |

因此，原始配置 `clusterDim=(1,1,1)` 的含义是一个 Cluster 包含一个 block；它没有其他 block 可供簇内远程访问，但整个 kernel 仍可启动很多 block，使用多个 SM。8 blocks/cluster 是可移植上限的描述，较小 GPU/MIG 配置可能支持更少；实际可行尺寸还受 kernel 资源和目标设备约束，不应直接由表格推断所有行都能启动。

## 2. 启动字段与固定尺寸

```cpp
cudaLaunchConfig_t config = {};
config.gridDim = dim3(8, 1, 1);
config.blockDim = dim3(128, 1, 1);
config.dynamicSmemBytes = 0;
config.stream = 0;

cudaLaunchAttribute attrs[1] = {};
attrs[0].id = cudaLaunchAttributeClusterDimension;
attrs[0].val.clusterDim.x = 2;
attrs[0].val.clusterDim.y = 1;
attrs[0].val.clusterDim.z = 1;
config.attrs = attrs;
config.numAttrs = 1;
// 使用 cudaLaunchKernelEx(&config, kernel, args...) 启动。
```

| 字段 | 含义及单位 | 此例 |
| --- | --- | --- |
| `gridDim` | 整个 Grid 的 block 维度 | 8 个 block |
| `blockDim` | 每个 block 的 thread 维度 | 每 block 128 个线程 |
| `dynamicSmemBytes` | 每个 block 的动态 shared memory 字节数 | 0；不排除 kernel 自身使用静态 shared memory |
| `stream` | 执行流 | 0，按应用的默认流模式解释 |
| `attrs[0].id` | 这一项属性的种类 | Cluster Dimension |
| `clusterDim` | 每个 Cluster 的 block 维度 | 2 个 block/cluster |
| `attrs` / `numAttrs` | 属性数组及其元素数 | 一项属性，不是一个 Cluster |

此例共有 4 个 Cluster、1024 个线程。将 `clusterDim.x` 改为 1，仅使 Cluster 数变为 8，总 block 数和线程数保持不变。注意 `(Gx,Gy,Gz)` 必须逐维整除，不能只检查 block 总数能否被 Cluster 大小整除；例如 Grid 为 `(8,1,1)` 时不能配置 `(2,2,1)`。

固定协作形态也可用 `__global__ void __cluster_dims__(2,1,1) kernel(...)` 声明，再通过 `kernel<<<8,128>>>(...)` 启动。已经用 `__cluster_dims__` 固定的维度不能在 launch 时任意修改；需要实验多个大小时，使用没有固定维度的 kernel 配合运行时属性。较新架构的 minimum/preferred Cluster 维度语义已经在本地 3.01 说明；本篇示例只使用一种固定大小。

## 3. Cluster 内访问与两次同步

每个 block 仍分别拥有自己的 shared memory。DSM 扩大的是同一 Cluster 内的可寻址范围，不把对象变成独立于所属 block 生命周期的全局存储，也不增加 GPU 的物理 shared memory 容量。静态与动态 shared memory 仍按每个 block 配置；各 block 使用相同容量时，Cluster 的分区总容量是单 block 容量乘以 block 数。[官方：Distributed Shared Memory](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#distributed-shared-memory)

| API | 含义 |
| --- | --- |
| `cg::this_cluster()` | 获取当前 Cluster group |
| `cluster.num_blocks()` | 当前 Cluster 的 block 总数 |
| `cluster.block_rank()` | 当前 block 在 Cluster 内的线性编号 |
| `cluster.block_index()` | 当前 block 在 Cluster 内的三维坐标 |
| `cluster.dim_blocks()` | Cluster 的三维 block 维度，不是当前 block 的 rank |
| `cluster.sync()` | Cluster 内成员线程共同参与的屏障 |
| `cluster.map_shared_rank(ptr, rank)` | 得到同一 Cluster 中指定 rank 的对应 shared 变量地址 |

API 语义参见 [官方 `cluster_group` 接口](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/device-callable-apis.html#class-cluster-group)。`rank` 不是 Grid 的 `blockIdx.x`；映射地址本身不负责初始化数据或完成同步。下面示例仅在线程 0 中读写标量，却让每个线程都执行两个 `cluster.sync()`：第一个保证参与 block 已运行且初始化可见，第二个保证远程读取结束后所属 block 才退出。不能把屏障也包进 `if (threadIdx.x == 0)`，也不能让部分成员提前返回。

### 两个 Block 交换数据的完整示例

将下面程序保存为 `cluster_demo.cu`。它使用 8 个 block，每 2 个为一簇，所有 block 的 shared 变量布局一致；`peer` 指向同簇另一个 block。代码源自用户提供的分析，保留错误检查，预期行为由索引关系推导，尚无实机运行结果。需要支持 Cluster 的 CUDA 工具链和目标设备；设备/MIG 配置也须允许该启动。

```cpp
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>

namespace cg = cooperative_groups;

#define CUDA_CHECK(call) do {                         \
    cudaError_t err = (call);                         \
    if (err != cudaSuccess) {                         \
        fprintf(stderr, "%s:%d: %s\n",                \
                __FILE__, __LINE__,                   \
                cudaGetErrorString(err));             \
        std::exit(EXIT_FAILURE);                      \
    }                                                 \
} while (0)

__global__ void cluster_kernel(int* output) {
    cg::cluster_group cluster = cg::this_cluster();

    // 每个 Block 独立拥有一份 Shared Memory
    __shared__ int local_data;

    if (threadIdx.x == 0) {
        local_data = blockIdx.x;
    }

    // 保证 Cluster 内所有 Block 已初始化数据
    cluster.sync();

    if (threadIdx.x == 0) {
        // 选择 Cluster 内下一个 Block
        unsigned peer =
            (cluster.block_rank() + 1) % cluster.num_blocks();

        // 将本 Block 的 shared 地址映射到目标 Block
        int* remote = cluster.map_shared_rank(
            &local_data, peer
        );

        // 读取另一个 Block 的 Shared Memory
        output[blockIdx.x] = *remote;
    }

    // 确保所有远程访问结束，才能退出 Block
    cluster.sync();
}

int main() {
    constexpr int num_blocks = 8;
    int* d_output = nullptr;
    int h_output[num_blocks];

    CUDA_CHECK(cudaMalloc(
        &d_output, sizeof(h_output)
    ));

    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(num_blocks, 1, 1);
    config.blockDim = dim3(128, 1, 1);

    cudaLaunchAttribute attrs[1] = {};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = 2;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;

    config.attrs = attrs;
    config.numAttrs = 1;

    CUDA_CHECK(cudaLaunchKernelEx(
        &config, cluster_kernel, d_output
    ));
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        h_output, d_output,
        sizeof(h_output),
        cudaMemcpyDeviceToHost
    ));

    for (int i = 0; i < num_blocks; ++i) {
        printf("block %d read %d\n", i, h_output[i]);
    }

    CUDA_CHECK(cudaFree(d_output));
    return 0;
}
```

在配置好的 CUDA 编译环境中，针对 `sm_90` 的示例命令为：

```powershell
nvcc -O2 -std=c++17 -arch=sm_90 cluster_demo.cu -o cluster_demo.exe
.\cluster_demo.exe
```

预期 `h_output` 依次为 `[1, 0, 3, 2, 5, 4, 7, 6]`，程序按 block 编号打印；这是理论预期，未运行验证。以第一个 Cluster 为例，block 0 的 `peer=1` 指向 block 1；block 1 的 `peer=0` 指向 block 0。在第二个 Cluster 中，rank 又从 0 开始，对应 Grid 中的 block 2 和 3。`map_shared_rank` 不能用来访问另一个 Cluster 的 block。

## 4. Cluster 大小与可驻留数量

规模扩大可能减少某些算法的跨簇数据交换，却会改变共同调度条件、寄存器和 shared memory 资源占用，以及屏障等待的代价。因此最大可启动 Cluster 大小不是最佳性能配置，Cluster 数也不等于实际并发数；要在工作量与算法语义一致的情况下测量延迟、资源占用和同步等待。

下面片段可放在完整示例的启动之前，复用它的 `CUDA_CHECK`、`cluster_kernel` 和 `config`：

```cpp
int max_cluster_size = 0;
CUDA_CHECK(cudaOccupancyMaxPotentialClusterSize(
    &max_cluster_size, cluster_kernel, &config));
int active_clusters = 0;
CUDA_CHECK(cudaOccupancyMaxActiveClusters(
    &active_clusters, cluster_kernel, &config));
printf("potential cluster size=%d, active clusters=%d\n",
       max_cluster_size, active_clusters);
```

两者都必须检查返回码：`MaxPotentialClusterSize` 查询 kernel 与配置条件下的潜在最大 Cluster 大小，会忽略 `config` 中的 Cluster 维度；若 kernel 有 required cluster size，结果反映该要求。默认返回可移植尺寸，非可移植更大尺寸需 kernel 允许。`MaxActiveClusters` 则计算指定启动配置下整个目标设备最多可共存的 Cluster 数，不是每 SM 的数量。它们是资源模型结果，不是实测并发或吞吐。[官方：Occupancy API](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__OCCUPANCY.html)

实验时先确认结果正确及远程 shared memory 生命周期，再比较 `(1,1,1)`、`(2,1,1)` 等有效尺寸；改变大小还可能改变 peer 关系和算法结果，所以不能直接拿不同语义的交换任务宣称加速。记录 GPU/MIG 配置、工具链、Grid/Block/Cluster 维度、每 block shared memory、寄存器用量以及重复测量的 kernel latency，再判断簇内协作收益是否抵消调度和同步成本。
