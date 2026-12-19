# 附录 A：D·A·M 单机性能诊断基础

本笔记面向学习大规模机器学习系统的工程读者，依据 Machine Learning Systems at Scale, Volume II 原书 整理，版本日期为 2026-07-03，原文内部路径为 `EPUB/text/ch031.xhtml`。正文是章节解读与综合总结，精选重要英文与紧邻中文翻译用于核对术语和论证，并非逐字全译；硬件、价格和性能数字均属于原书案例及假设，不表示当前产品保证。


## 从症状到可证伪的瓶颈假设

Data、Algorithm、Machine 分别描述信息供给、数学工作量与物理执行能力，它们构成定位单机瓶颈的三个观察方向。用户可见的“慢”既可能来自输入缺失，也可能来自模型本身工作太多，或来自硬件没有有效执行工作；只有把症状映射到可测量项，优化才有依据。本附录作为正文的速查基础，建议先记录 step time、数据等待、实际算子和硬件 counters，再决定深入哪条轴，不先凭经验选择优化技术。

Data 包括读取、转换、搬运和内存复用，不限于磁盘；Algorithm 包括模型结构、激活参数、FLOP 数与近似方法；Machine 包括可用吞吐、存储层级、内核执行和实际利用率。这三个集合并不严格互斥，例如量化同时改变字节量、算术模式和数值误差，operator fusion 同时减少搬运和启动。原书脚注也提醒 D·A·M 是诊断分类而非严格 MECE，实际优化经常落在交集。

## Iron Law 与从 sum 到 max 的条件

原书用串行分解表达执行时间：

$$
T=\frac{D_{\rm vol}}{B}+\frac{O}{R_{\rm peak}\eta_{\rm hw}}+L_{\rm lat}.
$$

$D_{\rm vol}$ 为所分析路径上的字节，$B$ 为有效带宽，$O$ 为操作数，$R_{\rm peak}$ 为匹配精度和条件的算术峰值，$\eta_{\rm hw}$ 为有效执行比例，$L_{\rm lat}$ 为尚未计入的启动和其他固定开销。Algorithm 通过减少 $O$ 作用于计算项，Machine 通过改变 $R_{\rm peak}$ 或 $\eta_{\rm hw}$ 作用于同一项，因此两者共享一个分母结构却对应不同决策。若数据移动已包含在内核实际执行时间中，又额外将全部内存时间相加，会重复计时。

当数据准备和计算能够独立流水，稳态步时可以接近：

$$
T_{\rm pipe}\approx\max\left(\frac{D_{\rm vol}}B,\frac O{R_{\rm peak}\eta_{\rm hw}}\right)+L_{\rm exposed}.
$$

这里是理想稳态上界模型的转化，不代表任意单次请求都能从 sum 变 max。必须先满足数据依赖、独立执行资源和足够 buffer；第一批填充、最后一批排空和 I/O 尾部仍可能暴露。Prefetch、double buffering、独立 CUDA stream 与异步梯度同步都围绕这个条件工作，stream 分开只是实现手段，实际是否覆盖成本需要 timeline 证据。

## Arithmetic Intensity 与三个性能区域

算术强度 $I=O/D$ 用单位字节能支持多少 FLOP 描述工作负载，ridge point 为 $I_{\rm ridge}=R_{\rm peak}/B$。它必须绑定某个内存层级和实现：相同数学算子经 tiling、缓存复用或融合后，实际 HBM 字节可能改变，强度也会改变。因此“强度是工作负载属性”不能被误读成与实现完全无关，理论最小流量与 profiler 测出的流量还需区分。

| 区域 | 主要限制 | 有针对性的动作 | 需要确认的前提 |
| --- | --- | --- | --- |
| Memory-bound | 字节交付不足 | 减少流量、提高复用、量化、适当 batching | 瓶颈层级与实际带宽利用率 |
| Compute-bound | 算术执行能力 | 高效内核、矩阵单元、合理精度、减少 FLOP | Tensor Core 是否真正使用、形状是否合适 |
| Latency-bound | 启动、调度和串行依赖 | 融合、批处理、减少 dispatch、异步组织 | 是否存在可并行工作及可接受批等待 |

原书 H100 参考 ridge 约 295.2 FLOP/byte，依据 BF16/FP16 989 TFLOP/s 与 3.35 TB/s；它不是所有型号、频率或精度的固定数值。Batch=1 decode 常受权重和 KV movement 限制，但小模型也可能由 launch 主导，需要看 trace，而不能仅凭 batch 大小定性。低 GPU utilization 可以来自 CPU、数据、launch 或通信；高 utilization 也可能只是 GPU 在持续访问内存，不能直接证明算术饱和。

原书诊断表在 compute-bound 行把“更多内存带宽无效”的括注写作 already saturated，容易造成混淆：真正意图应是算术成为限制、额外内存带宽不足以移动该限制，不能用“内存带宽已饱和”证明 compute-bound。应同时观察计算与内存 roofline、stall 和时间线，避免依赖单个利用率读数。

## 工具、Scorecard 与实际操作

初步工具用于发现问题范围，深入工具用于确认机制。迭代速度告诉我们整体有多慢，却不能把 loader 时间与模型时间分开；nvidia-smi 的利用率和功耗可看异常趋势，但不能代替 SM occupancy 或 Tensor Core counters。PyTorch Profiler 帮助建立算子与 CPU/GPU 时序，Nsight Systems 看跨流和 host/device 依赖，Nsight Compute 深入具体 kernel 的内存、计算与 occupancy；选择工具应由待验证假设驱动。

I/O overhead 可定义为暴露的数据等待除以总 step time，Algorithm 的 active/dense parameter ratio 描述结构变化，MFU 则以 useful model FLOP/s 除以峰值。三者的分母必须一致且公开：MoE active 参数比例并不自动等价于 FLOP 节省，稀疏硬件是否能执行该稀疏模式也会决定收益。MFU 通常不把重算、通信等额外工作当作模型有用 FLOP，因此提高 raw GPU activity 不一定提高 MFU。

附录给出 I/O 等待小于 1%、MFU 大于 50% 等参考分级，适用于原书描述的大模型训练场景，不能作为所有推理、微批训练或不规则模型的验收线。表中“及格”也不意味着再无优化空间，“不及格”首先是调查提示而非执行失败。正确的实验比较应保持质量、batch、精度和输入分布一致，再改变一个关键变量，记录预测和实测是否一致。

例如假定每批数据准备 8 ms、GPU 计算 20 ms、其他开销 2 ms，串行估算是 30 ms，理想流水后是 22 ms；这只是解释公式的算例，并非本次 benchmark。若观察到 27 ms，应检查预取没有达到稳态、数据抖动、PCIe 与计算争用或依赖尚未解除，而非立即判定“重叠无效”。如果准备平均已经 30 ms，即使无限加 buffer 也不能长期支持每 20 ms 一批，最终需要提高平均生产率。

## 从节点诊断过渡到 Fleet

单机 Data 问题在集群中增加网络切面与远程数据路径，Algorithm 增加 TP/PP/DP 切分方式，Machine 增加机架电热与跨组件失效。C³ 把计算、通信和协调提升为集群级观察轴，而不是取代节点分析：全局很慢可能仍只是每卡同样的低效 kernel 被复制到几千设备。相反，单卡 MFU 很好也不能证明集群有效，因为同步、尾延迟和重启会消耗完整运行窗口。

Coordination 不是单机绝对没有的现象，单机也有线程同步、stream 依赖和 checkpoint；原书强调的是规模扩大后其成本足以成为独立主导项。使用两个框架时，先区分局部执行效率与全局执行比例，然后检查彼此交集，避免一边提高本地 batch 获得更好 GEMM，另一边却因全局 batch 过大降低收敛效率。诊断的完成条件是证据支持某个约束主导，并且相应改动改善了目标指标，不能停留在给系统贴上 D、A 或 M 标签。


## 重要原文与中英对照

原文定位：**How to Use This Appendix**，`#how-to-use-this-appendix`。

> Start with the scorecard-style metrics, form a hypothesis about which axis dominates, and then pick the tool that can confirm (or falsify) that hypothesis.

先从计分卡式指标出发，形成哪一条轴占主导的假设，然后选择能够确认或证伪该假设的工具。

原文定位：**Iron Law Mapping**，`#sec-appdx-dam-taxonomy-iron-law-mapping`。

> Algorithm and Machine share the compute term and are separated by which variable the engineer controls.

Algorithm 与 Machine 共用计算项，区别在于工程师控制哪个变量。

原文定位：**Arithmetic Intensity Boundary**，`#sec-appdx-dam-taxonomy-arithmetic-intensity-boundary`。

> The symptoms below are screening signals, not diagnoses.

下面的症状只是筛查信号，并不是诊断结论。

## 章节覆盖映射与证据边界

下表将原书全部主要节映射到本笔记的解释位置；原章中的图表与计算案例按机制归纳，练习题不逐题复制。

| 原书节名（及定位） | 笔记对应主题 |
| --- | --- |
| Purpose（`#purpose-17`） | 从症状到瓶颈假设 |
| How to Use This Appendix（`#how-to-use-this-appendix`） | 从症状到瓶颈假设 |
| Diagnostic Summary（`#sec-appdx-dam-taxonomy-diagnostic-summary`） | 从症状到瓶颈假设 |
| Iron Law Mapping（`#sec-appdx-dam-taxonomy-iron-law-mapping`） | Iron Law 与重叠 |
| D·A·M coordination: From sum to max（`#sec-appdx-dam-taxonomy-dam-coordination-sum-max`） | Iron Law 与重叠 |
| Arithmetic Intensity Boundary（`#sec-appdx-dam-taxonomy-arithmetic-intensity-boundary`） | Arithmetic Intensity |
| Bottleneck diagnostic（`#sec-appdx-dam-taxonomy-bottleneck-diagnostic`） | Arithmetic Intensity |
| Tooling Map（`#sec-appdx-dam-taxonomy-tooling-map`） | 工具与 Scorecard |
| D·A·M Scorecard（`#sec-appdx-dam-taxonomy-dam-scorecard`） | 工具与 Scorecard |
| Scaling the Taxonomy: From Node to Fleet（`#sec-appdx-dam-taxonomy-scaling`） | 从节点到 Fleet |
| The evolution of constraints（`#the-evolution-of-constraints`） | 从节点到 Fleet |
| Bridging to C3C^3（`#bridging-to-c3`） | 从节点到 Fleet |
| Summary（`#sec-appdx-dam-taxonomy-summary`） | 从节点到 Fleet |

本笔记以本地 EPUB 为事实来源，解释性推导及工程判断已在上下文说明，未运行原书代码、训练作业、硬件基准或故障实验，也未将原书标为 measured 的数据当作本次测量。公式是用于预算和诊断的简化模型，不能替代指定设备、软件版本、输入形状、拓扑及数值精度下的验证；引用中的绝对化表述应连同正文给出的边界阅读。
