# 第 10 章：Inference at Scale｜大规模推理服务

本章面向需要把模型部署为持续在线服务的读者，讨论如何在流量、请求长度、模型状态和硬件异构同时变化时，维持可接受的尾延迟与每请求成本。来源为 Machine Learning Systems, Volume II 的 `EPUB/text/ch021.xhtml`，原章 **Inference at Scale**。摘录按原节名定位，并在后面给出中文翻译。所有案例、价格、带宽、容量和速度比均保留为原书 2026-07-03 版本的例证，未经本次独立实测；企业案例应理解为书中的架构说明，不能据此声称了解其当前内部实现。

## 1. 推理是持续支付成本的服务系统

> Inference costs are directly tied to user traffic and revenue.

推理成本直接与用户流量和收入相联系。——原节：The Economics and Architecture of Inference。

训练可以围绕一次作业的完成时间优化，推理则要在每个请求上支付计算、内存、路由和运营成本。生命周期成本可分为训练与持续服务两部分，高流量长生命周期模型可能由服务成本主导，但具体比例取决于流量与再训练频率，不能把“推理总比训练贵”作为普遍定律。单机扩展到多机的理由包括权重或 embedding 放不下、KV cache 无法容纳所需并发、吞吐不足、单请求延迟超标，以及可用性和地域需求。

分布式服务引入 serving tax，包括网络、序列化、路由、排队、协调和跨 shard 通信。它应被放进端到端延迟预算，而不是只在 GPU kernel 时间上优化。原书用约 10%—30% 的预算占比作示例，其实际大小随请求粒度和部署拓扑而变；对廉价小模型，固定网络开销可能特别显著。优化边界分成 request、replica、service 和 platform 四层，分别处理请求路径、单副本资源、跨副本协调和多租户治理，这样可以避免用局部指标代替用户体验。

LLM 不是推理的全部。视觉模型多为固定形状批处理，推荐系统常受 sparse embedding lookup 和特征服务限制，语音和实时感知具有流式时限。相同“QPS”在这些系统中代表的工作量不同，LLM 还要区分 prompt tokens、output tokens、active sequences 与上下文长度。容量规划必须使用足以预测实际资源消耗的工作量单位。

## 2. 架构选择是五个相互作用的维度

> The most consequential architectural decision in a serving system is how it forms batches from incoming requests.

服务系统中影响最深的架构决策，是如何把到达的请求组成 batch。——原节：Serving Architecture Dimensions / Batching strategy: The throughput-latency trade-off。

Batching 决定用多少等待时间交换硬件效率，memory management 决定同一显存能容纳多少请求，scheduling 决定哪个请求先获得执行机会，deployment topology 决定模型映射到哪些设备，statefulness 决定请求能否被随意迁移。这些维度相互作用：动态请求长度需要动态分配 cache，paging 支持更灵活的 continuous batching，抢占则需要处理缓存迁移或重计算。选框架前应先确定工作负载处于这些维度的哪个位置。

| 维度 | 简单方案 | 扩展方案与代价 |
| --- | --- | --- |
| Batch | 固定 batch 或短窗口动态 batch | Iteration-level continuous batching，提高利用但增加调度和内存管理复杂度 |
| KV 内存 | 按最大长度连续预分配 | 分块分页分配、共享前缀，降低浪费但需 block table 和生命周期管理 |
| 请求调度 | FCFS | 优先级、抢占、长度感知，需兼顾公平和饥饿 |
| 部署 | 单 GPU 完整副本 | TP/PP/EP、分离 prefill/decode，引入通信与状态协调 |
| 状态 | 无会话计算 | 自回归 cache、adapter 与 prefix 亲和，需要迁移或重新计算策略 |

无状态不意味着完全没有缓存，而是请求正确执行通常不依赖某个服务器上不可替代的会话状态；LLM 在多轮生成中维护的 KV cache 则使重路由具有额外成本。服务是否有状态主要由模型执行方式和产品语义决定，不能仅通过换框架消除。

## 3. 从动态 batch 到 continuous batching

对于固定形状模型，可以把 batch 执行时间近似为 $T_{\mathrm{fixed}}+BT_{\mathrm{variable}}$，吞吐为 $B/(T_{\mathrm{fixed}}+BT_{\mathrm{variable}})$。增大 batch 摊薄固定成本，但必须再计入形成 batch 的等待、实际排队和返回路径。这个简化表达给出趋于饱和的吞吐曲线，并不单凭自身推出超线性加速；真实 kernel 效率随形状变化时可以出现额外非线性收益。目标是在端到端 SLO 内选择 batch，而非无条件最大化 B。

Little's law $L=\lambda W$ 把稳定系统中的平均在途请求数、到达率和平均逗留时间关联起来，但不能直接从平均值推出 p99。服务率接近到达率时，等待会增加；请求长度的高变异性还可能让平均负载不高的系统出现严重尾延迟。因此需要与真实请求 trace 或适当排队模型结合，保留容量余量。

传统 LLM 静态 batch 中，短序列结束后仍可能等待最长序列，槽位无法及时补入。Continuous batching 在每个迭代边界移除完成请求并加入新请求，将 batch 从固定的一组用户改为动态的 active sequences。原书示例四个请求总共需要 500 个有效 sequence-iterations，但以最长长度 200 运行四个槽位要占 800，浪费 300；这个差值说明长度变异产生的机会，而非任何实现都能消除全部开销。

> The systems pattern is straightforward: continuous batching is most valuable when output lengths are unpredictable, mixed workload types share the same cluster, request volume is high enough to refill vacated slots, and latency SLOs make early completion valuable.

系统层面的规律很明确：当输出长度不可预测、不同类型请求共享集群、请求量足以补满空出的槽位，而且延迟 SLO 使提前完成具有价值时，continuous batching 最有帮助。——原节：Batching Strategies at Scale / Quantitative analysis: Traditional vs. continuous batching。

没有足够新请求、输出长度接近或 batch 本来就很小，收益会缩小。动态执行还需要处理 GPU 图形状、block allocation、请求公平以及 prefill 插入对 decode 的干扰。视觉动态 batching 常围绕等待窗口与张量形状；推荐系统的 feature-parallel batching 围绕不同 embedding 或特征组并行；流式推理则需要在时间窗口内处理增量输入，不能无限等待凑 batch。Adaptive batching 应以实际队列和 SLO 余量反馈调整，而不是只观察 GPU 忙碌程度。

Test-time compute 增加推理链长度、候选数或验证次数时，还会碰到 logic wall：串行的推理步骤不能全部通过更多并行设备消除。原书以多步顺序调用说明总延迟的累积，因此系统必须区分“每步更快”和“需要多少串行步”，并评估质量收益是否值得更高时延和成本。

## 4. KV cache 是并发容量与状态管理的核心

对标准保存 K、V 的 attention，未考虑分片和布局额外开销时，每请求 cache 大小可写为：

$$
M_{\mathrm{KV}}=2L H_{\mathrm{KV}}S d_{\mathrm{head}}s_{\mathrm{elem}}.
$$

这里 $L$ 为层数，$H_{\mathrm{KV}}$ 为 KV head 数，$S$ 为已缓存 token 数，$d_{\mathrm{head}}$ 为 head dimension，$s_{\mathrm{elem}}$ 为每元素字节数，前面的 2 来自 K 与 V。GQA/MQA 应使用实际 KV head 数而非 query head 数；分片后的每卡容量还要按真正的 cache layout 计算，不能总是假定完美除以 TP 度。可用并发受剩余显存除以各请求 cache 大小限制，还要为 runtime、临时 activation、block 尾部浪费及安全余量留空间。

> The virtual-memory shift changes the allocation problem: capacity no longer has to be reserved as one contiguous block before the request starts.

转向类似虚拟内存的方式改变了分配问题：请求开始之前，不再需要预留一整块连续容量。——原节：Memory and Decode-Time Management / PagedAttention。

PagedAttention 将逻辑 token 序列映射到固定大小的物理 block，以 block table 访问非连续 cache。它减少按最大长度预留造成的内部浪费与连续大块分配困难，并支持共享前缀及 copy-on-write 等机制；仍然存在最后一个 block 的内部碎片、元数据与间接寻址成本。书中的并发倍数是特定基线下的结果，分页不会凭空减少实际必须保存的 K/V 元素。

Prefix caching 复用相同前缀的 prefill 结果，其有效性取决于 prompt 重复程度、模型版本、tokenization、adapter 和 cache 驱逐策略。缓存身份必须包含影响数值结果的配置，且不能跨越不允许共享的租户边界。KV quantization 通过降低元素字节数节省状态，GQA 通过减少 head 数降低状态，二者不是相同机制；精度、scale 元数据和 kernel 支持都要进入评估。

Speculative decoding 在服务层需要考虑 draft 权重、draft cache、接受率和当前负载。若每个候选在简化独立同分布假设下以概率 $\alpha$ 被接受，提议 $K$ 个 token 并包括修正 token 的期望输出为 $\sum_{i=0}^{K}\alpha^i=(1-\alpha^{K+1})/(1-\alpha)$；实际 token 接受具有相关性，应用实测平均。低负载下减少 ITL 的策略，可能因额外显存减少峰值并发，因此应按 endpoint 的延迟或吞吐目标动态启停。

Prefill/decode disaggregation 让计算密集的 prompt 处理与带宽敏感的生成分别使用资源池，减少长 prompt 对已有 decode 的干扰，但需要传输 KV cache，支付网络、缓冲和协调成本。不能认为分离“彻底消除”所有相互影响，因为共享网络和全局调度仍可能形成瓶颈。Chunked prefill 是另一条路径，把长 prompt 分成块与 decode 交错，目标是在同池内限制 decode stall。Adapter locality 还要求路由考虑 LoRA 等状态是否已经驻留，热点 adapter 与请求分布会改变缓存和批处理策略。

## 5. 分片策略对应不同通信结构

权重容量 $Pb/8$ 只是最低显存预算，还要叠加 KV、activation 和 runtime。能装入一张卡并不说明单卡可满足并发或延迟；反之，更多分片也不保证更快。Tensor parallelism 分割层内矩阵，在层间进行 collective，通常适合高带宽互连上的低延迟服务；pipeline parallelism 把层划分成 stage，单请求仍按顺序经过所有 stage，主要依靠多个请求同时填满流水线获得吞吐。

> The economics of MoE serving create a paradox: total parameter count determines the minimum hardware count (for memory), while active parameter count determines the compute cost per token.

MoE 服务的经济性存在一种张力：总参数量决定存储所需的最低硬件规模，而激活参数量决定每 token 的计算成本。——原节：Model Sharding for Inference / Expert parallelism for MoE models。

Expert parallelism 将专家分配到不同设备，token dispatch/combine 形成 All-to-All 类通信，热点专家与小消息可能限制实际性能。原书用 dense 与 MoE 权重读取对比说明 active compute 的优势，但真实批处理中许多 token 会覆盖更多专家，不能把单 token 的 active 参数量当成整个 batch 总权重流量。Embedding sharding 则围绕表、行或列切分，row-wise 保留完整向量但需要收集分散 lookup，column-wise 分割向量，需要组装结果；热点复制、缓存及 hybrid 方案平衡容量、局部性与负载。

组合 TP、PP 或 EP 时，先确定容量下限，再评估通信拓扑、单请求延迟和可填充的并发。原书某些关于节点内 NVLink、跨节点 InfiniBand 和 Ethernet 的判断是典型条件下的经验，不能代替实际 payload、latency 和 bisection bandwidth 测量。GPU 间通信成本包括启动、同步与协议，不只是字节数除以链路峰值带宽。

## 6. 路由、隔离与扩缩共同保护尾延迟

Round-robin 和随机分配在同质请求下简单有效，但长短不一的 LLM 请求需要负载信号反映剩余工作。Two choices 只探测两个随机副本并选择较空闲者，协调成本为常数；queue length、active tokens、预计剩余 decode 和 KV 压力各有适用场景，不能把 connection count 直接当真实负载。Weighted routing 处理异构容量，consistent hashing 保护 prefix、会话和 adapter locality，但强亲和也可能形成热点。

> The two probes and the one state update per request are $\mathcal{O}(1)$ coordination rather than an all-replica scan, and the tail-latency win materializes only when the load signal reflects true work: in LLM serving, request count alone can hide a 10-token request behind a 500-token one, while active-token and KV-cache signals expose the risk.

每请求进行两次探测和一次状态更新，只需要 $\mathcal{O}(1)$ 的协调，而不用扫描全部副本；尾延迟收益只有在负载信号反映真实工作时才会出现：LLM 服务若只数请求，就可能把 10-token 与 500-token 请求当成等价，而 active-token 和 KV-cache 信号能揭示这种风险。——原节：Load Balancing and Request Routing / The power of two choices。

对于分片模型，外部路由通常把 shard group 当成一个逻辑副本，组内由并行运行时协调。增加 replica group 主要扩展吞吐，增加组内 GPU 可能降低部分计算延迟，却增加同步成本；“线性扩展”只是一种理想情况。健康检查应覆盖 liveness、readiness 与模型级 deep health，失效转移还要处理 cache 丢失、请求重试与去重。Circuit breaker 在失败或过载时及时开放并 fail fast，backpressure 和 admission control 防止无限队列把局部拥塞扩散成系统级崩溃。

> The invariant is deny before interference.

这里的不变量是：在产生干扰之前拒绝超额请求。——原节：Multi-Tenancy and Isolation / Resource quotas and fair sharing。

多租户配额应覆盖请求率、token、并发、KV 内存和优先级，而不只是 API 次数。高优先级流量可以先执行，但需要防止低优先级饥饿；bulkhead 将租户或等级分隔到独立资源池，牺牲部分复用换取隔离。Noisy neighbor 不仅争抢计算，还争抢显存、CPU、网络和 cache。观测指标应按租户区分 SLO、排队、cache 命中和资源消耗，同时保护租户数据与缓存状态。

Autoscaling 有 batch 调整、增加副本、改变分片或改变硬件等不同维度。冷启动包括资源获得、镜像与权重加载、初始化和 warmup，反应式扩容必须支付这些延迟；预测性扩容及分层 warm pool 用保留容量换取更短响应。缩容时需要停止接入新会话、完成或迁移已有状态再回收，避免把正常容量调整变成故障。Spot 适合明确允许中断的部分流量，不宜仅凭折扣把严格 SLO 服务全部迁移过去。

Global infrastructure 在用户距离、区域容量、数据驻留、状态复制和故障域之间取舍。边缘缓存只对可安全复用的结果有效，开放式生成不一定具有足够重复性。跨区域 fallback 即使维持可用，也可能增加网络和重建上下文时间，因此可用性与延迟要分别验收。

## 7. 量化服务契约与案例的可迁移结论

本章在性能工程基础上补充 GPTQ、AWQ、SmoothQuant 及 rotation-based quantization。旋转通过改变坐标基分散 outlier，但需要相邻运算作相容变换并具备支持的 runtime；量化后的权重只是交付物的一部分，运行契约还包括 scale/zero-point、布局、kernel、accumulation、cache 精度、校准分布和质量基线。硬件支持低 bit 格式不表示所有层、所有形状都能使用最快路径，也不能按标称 bit-width 比例预估端到端收益。

原章案例以 Meta 推荐服务强调 sparse embedding 与 dense ranking 的分离，以 OpenAI API 架构说明请求方差、continuous batching 和 admission control，以 Google ranking cascade 说明把昂贵模型只用于逐步缩小的候选集，以 TikTok 多模态推荐说明离线 item embedding 与在线用户路径分离及新鲜度控制。这里保留案例传达的架构原则，不把教材叙述转为未经核实的当前企业系统事实。

四类案例共同说明，最有效的优化往往减少无效工作、限制方差、复用状态或改变计算放置，而不仅是选择更快 GPU。部署验收应明确质量、TTFT、ITL、p99、吞吐、每单位输出成本和恢复行为，同时说明请求长度、并发与缓存命中率；缺少这些条件的“几倍加速”无法用于容量规划。本笔记未运行服务框架、压测或验证原书代码，后续落地需要以目标负载的 trace 和实际硬件测量补齐证据。

## 原章节覆盖映射

| 原章主要节 | 本笔记对应内容 |
| --- | --- |
| The Economics and Architecture of Inference | 第 1 节：生命周期成本、serving tax 与层次 |
| Serving Architecture Dimensions | 第 2 节：batch、内存、调度、拓扑与状态 |
| Batching Strategies at Scale | 第 3 节：各模型 batching、continuous、adaptive 与 logic wall |
| Memory and Decode-Time Management | 第 4 节：KV、paging、prefix、压缩、speculation、分离及 adapter |
| Model Sharding for Inference | 第 5 节：TP、PP、EP、embedding 和混合策略 |
| Load Balancing and Request Routing | 第 6 节：路由、健康检查、failover 与 backpressure |
| Multi-Tenancy and Isolation；Autoscaling and Global Infrastructure | 第 6 节：隔离、配额、warm pool、spot 与地域 |
| Weight Quantization for Serving | 第 7 节：方法与 runtime contract |
| Case Studies；Fallacies and Pitfalls；Summary | 第 7 节及全篇适用边界 |
