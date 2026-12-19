# CUDA 线程同步：`__syncwarp()` 与 `__syncthreads()`

这两个 CUDA C++ 设备端原语都是**屏障同步**：参与线程在同步点等待彼此，且同步点前的内存访问相对于这些线程在同步点后的访问建立顺序。选择依据是数据依赖涉及哪些线程，而不是数据位于 shared memory 还是 global memory。它们只协调同一个 kernel 中相应范围的线程，不能作为跨 block 或 CPU 与 GPU 之间的通用同步手段。

## 原理与区别

| 维度 | `__syncwarp(mask)` | `__syncthreads()` |
| --- | --- | --- |
| 参与范围 | 同一 warp 内由 `mask` 指定的 lane；默认 `0xffffffff` | 同一 thread block 内的线程 |
| 等待条件 | `mask` 指定的、尚未退出的线程到达同一个调用点，并使用相同的 `mask` | block 内尚未退出的线程到达同一个调用点 |
| 内存效果 | 在参与的 warp 线程之间建立同步点前后的内存顺序 | 在参与的 block 线程之间建立同步点前后的内存顺序 |
| 典型用途 | 同一 warp 的线程经 shared/global memory 交换数据；显式同步依赖 warp 同步执行的旧代码 | 不同 warp 的线程经 shared/global memory 交换数据；共享缓冲区填充后供整个 block 消费 |
| 不能覆盖 | 同一 block 的其他 warp、其他 block | 其他 block、host |

屏障同时解决两个问题：等待生产者完成，以及让其先前的写入按正确顺序被参与线程后续读取。仅有 `__threadfence*()` 一类内存栅栏，不会代替线程彼此等待。反过来，即使线程通常以 warp 为单位执行，也不能把这种执行习惯当成显式内存同步保证；Volta（compute capability 7.0）及后续架构的 Independent Thread Scheduling 尤其会暴露旧式 warp-synchronous 代码的错误。

## 使用方式

若**整个 warp** 都会到达同一同步点，可直接调用 `__syncwarp()`。对于部分 lane 参与的情形，所有调用者的自身 lane 位必须包含在 `mask` 内；`mask` 中所有尚未退出的 lane 必须在同一程序调用点使用相同 `mask` 到达。不要在发生分支后随手用 `__activemask()` 推断“应该参与的线程”：它只反映调用瞬间的活跃 lane，不保证覆盖整个逻辑分组。下面示例采用完整 warp，block 大小固定为 64，故 shared memory 的每个读取都由同一 warp 中的线程先写入。

```cuda
__global__ void warp_neighbor(const int* in, int* out) {
    __shared__ int tile[64];
    int tid = threadIdx.x;
    int warp_base = (tid / warpSize) * warpSize;
    int lane = tid % warpSize;

    tile[tid] = in[blockIdx.x * blockDim.x + tid];
    __syncwarp();  // 同一 warp 全部写完，才读取邻居写入的 shared memory
    out[blockIdx.x * blockDim.x + tid] = tile[warp_base + ((lane + 1) % warpSize)];
}
// 启动时使用每 block 64 个线程，并保证输入、输出长度覆盖 gridDim.x * 64。
```

若读者可能依赖**其他 warp** 的写入，就使用 `__syncthreads()`。它要求整个 block 到达同一个屏障，所以不能放在只有部分线程进入的分支或提前返回之后。可以让部分线程只负责写入，再让全体线程执行屏障和后续读取；越界线程也应按代码约定参与屏障。

```cuda
__global__ void block_neighbor(const int* in, int* out) {
    __shared__ int tile[64];
    int tid = threadIdx.x;

    tile[tid] = in[blockIdx.x * blockDim.x + tid];
    __syncthreads();  // 全 block 写完；tid=31 可读取 tid=32 写入的数据
    out[blockIdx.x * blockDim.x + tid] = tile[(tid + 1) % blockDim.x];
}
// 同样以每 block 64 个线程启动，并保证数据长度足够。
```

错误示例是 `if (threadIdx.x < 32) __syncthreads();`：同一 block 的其他线程没有到达屏障，行为可能挂起或产生未预期结果。若协作仅发生在一个 warp 内，可改用满足 mask 参与条件的 `__syncwarp()`；若确需整个 block 协作，应让整个 block 执行同一 `__syncthreads()`。两个原语都不是跨 block 同步；跨 block 依赖要使用适合该场景的 kernel 边界或明确支持的跨 block 协作机制。

## 来源与关联

- [NVIDIA CUDA Programming Guide：Synchronization Primitives](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#synchronization-primitives)：两种原语的签名、屏障与内存顺序语义，以及 warp mask 约束。
- [NVIDIA CUDA Programming Guide：Advanced Kernel Programming](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html)：Independent Thread Scheduling 与显式 warp 同步。
- [NVIDIA CUDA Programming Guide：Writing SIMT Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)：block 内经 shared memory 通信时的同步示例。
- 相关本地笔记：[[CUDA-basics/2-1执行模型]]、[[CUDA-basics/2-2存储模型]]、[[CUDA-Programming-Guide/3.02-高级Kernel编程|高级 Kernel 编程]]。

以上代码用于说明同步语义，本次未编译或运行。
