# 数据存储：训练供给、检查点与检索的分层设计

本笔记面向学习大规模机器学习系统的工程读者，依据 Machine Learning Systems at Scale, Volume II 原书 整理，版本日期为 2026-07-03，原文内部路径为 `EPUB/text/ch013.xhtml`。正文是章节解读与综合总结，精选重要英文与紧邻中文翻译用于核对术语和论证，并非逐字全译；硬件、价格和性能数字均属于原书案例及假设，不表示当前产品保证。


## 存储为何是计算系统的一部分

训练数据、模型状态和检查点虽然都表现为字节，却具有不同的访问频率、寿命和可靠性要求。GPU 计算再快，输入批次没有及时到达也只能等待；模型权重能从对象存储完整恢复，不代表冷启动能满足服务时限。原书用 fuel line 强调存储是持续供给有效数据的管道，而不只是存放文件的容器，评价指标应包含数据交付时间和由等待造成的 GPU 机会成本。

传统事务系统偏重小块随机访问、局部热点和频繁小写；大规模训练往往按打乱顺序反复扫描数据集，并周期性集中写入大检查点。这里的“扫描”不意味着每个样本必须直接作为随机小文件读取，工程上可以先按 shard 顺序读取，再在内存中打乱。缓存是否有效取决于复用周期与工作集大小，不能仅凭最近最常使用策略假定多 PB 数据在小缓存上命中；同样，推荐系统在线特征与 RAG 索引又不是顺序训练管道，应单独分析。

## 六层存储：容量、带宽与耐久性分别预算

本章层级从 HBM、host DRAM、local NVMe 到 parallel file system、object storage 与 archive。它们构成成本和性能折衷，不是每个字节必须无条件经过六层的固定流水线；例如已缓存 shard 可直接从本地读取，GDS 可绕过部分 host staging，归档数据不参与正常训练。层级的目的，是让频繁且延迟敏感的数据靠近计算，让容量大、长期保存的数据留在低成本位置。

| 层级 | 主要状态与职责 | 容易忽略的限制 |
| --- | --- | --- |
| HBM | 活跃权重、梯度、激活、算子工作区 | 峰值容量、分片和重算策略 |
| Host DRAM | 预取、解码、组批、pinned buffers、offload | NUMA、CPU 时间、锁页内存压力 |
| Local NVMe | 热 shard 缓存、checkpoint burst buffer | SSD 写放大、容量、节点故障 |
| Parallel file system | 共享命名空间、并行读写和全局 checkpoint | 数据服务器与 metadata server 的不同瓶颈 |
| Object storage | 大规模数据源、版本与长期副本 | 请求延迟、API 语义、流量与请求费用 |
| Archive | 低频审计、历史恢复 | 取回时间和取回费用，不适合即时恢复 |

HBM 与下一层存在巨大带宽差，但不能把 HBM 3.35 TB/s 直接当成输入数据集需求：大部分 HBM 流量来自权重和激活的反复读写，同一个输入 batch 会产生很多内部计算。外部存储应按每步新输入字节与目标吞吐估算，checkpoint 另行按状态写入算峰值。原书部分 bandwidth-cliff 表述将这两类流量并列，适合解释层级差异，不适合逐层等量灌满的容量规划。

Host DRAM 为解码、增广、拼接与传输提供缓冲，pinned memory 可以减少传输路径上的额外处理，但锁页过多会压缩系统可用内存。NVMe 的高顺序吞吐依赖大块访问、合适队列深度和设备并行度，多个盘的理论总数还受 PCIe 和控制器限制；RAID-0 可提高吞吐但不提供冗余，适合作为可重建缓存时也必须明确源数据在哪一层保持耐久。

PFS 通过把文件条带分布到多个存储服务器提供聚合吞吐，metadata 操作和数据读写由不同组件承担，文件多时先饱和的可能是 metadata 而不是磁盘。Object storage 用 key 指向对象，便于扩展和版本管理，但并不是 POSIX 文件系统的无差别替代，rename、并发更新和提交协议需要依服务语义设计。耐久性数字不覆盖用户误删、错误覆盖或凭据误用，因此版本、访问控制和恢复演练仍然必要；archive 的低成本只有在允许较长取回窗口时才有意义。

## 数据格式：把逐样本开销变成可摊薄的块访问

百万级单独 JPEG 文件让每次 open、stat、close 的固定成本累计成显著 CPU 和 metadata 压力，即便图像本身很小也无法逃避。WebDataset/TFRecord 一类 shard 格式将多个样本组合，适合顺序读取与分布式分片；Parquet/Arrow 更适合列选择、结构化处理和批式分析，格式选择应跟随访问模式而非流行程度。CSV、JSON Lines 便于调试，但 JSON Lines 不等于每样本一个文件，原书将可读行格式与小文件问题并置时必须区分格式解析成本与文件数量成本。

Shard 太小会留下 metadata 和请求开销，太大则降低调度粒度、增加失败重读成本并影响随机性。Shuffle 可以在 shard 顺序、worker 分配和内存缓冲内联合实现，但要检查样本分布是否受文件原始排序影响。压缩减少 I/O 字节，却增加 CPU/GPU 解码时间，是否有利由当前瓶颈决定；字节吞吐最高的格式不一定交付最多训练样本，解码和增广必须在同一端到端基准内计算。

数据 schema、序列化精度和 token ID 宽度也影响预算。原书 3 TB 压缩源语料变为 6 TB 序列化训练 shard 的案例说明“原始下载大小”不等于训练态占用，模型训练 token/s 也不能直接乘一个默认字节数就算出完整存储需求。应分别记录压缩态、解码态、打包态及 GPU tensor 的尺寸，使每一层的缓存容量和搬运量有可追溯依据。

## 管道方程、预取与多 worker

原书的数据供给预算是：

$$
B_{\rm required}=N_{\rm GPU}\eta_{\rm target}\frac{D_{\rm batch}}{T_{\rm iteration}}.
$$

$D_{\rm batch}$ 为每 GPU 每步需要交付的数据字节，$T_{\rm iteration}$ 必须说明是理想或目标步时，$\eta_{\rm target}$ 是该定义下的目标工作比例；若已经使用实测有效吞吐，就不应再次乘利用率导致重复折减。各级传输前后的压缩与转换会改变字节量，应分别计算，而非把同一数值复制到所有层。集群聚合量还要分解到每节点、每 NIC、每 storage server，避免平均容量掩盖局部热点。

串行执行时，I/O、解码、传输与计算时间相加；稳定流水线且各资源独立时，吞吐由最慢阶段决定，理想步时接近各阶段时间的最大值。预取让 batch $i+1$ 与 batch $i$ 的计算重叠，但不能修复长期平均供给率低于消费率的问题。缓冲深度应覆盖尾部延迟而不是只覆盖平均延迟，近似需要可消耗数据率乘可容忍停顿时长；缓冲越深还会增加内存、无效预取和重启时状态处理成本。

图像和视频数据的 CPU 解码、增广常比读盘更慢，多 worker 能利用多核，但扩到一定数量后会受 CPU、DRAM、PCIe、存储或进程调度限制。过多 worker 可能争抢内存带宽和 metadata，反而减速。应记录 loader queue、CPU 利用、decode 时间、H2D 时间和 GPU idle，逐步改变 worker 数、预取深度和 batch 格式，确认瓶颈确实移动。训练进程独立配置线程池时，还要防止 worker 内部库多线程形成过度订阅。

数据 locality 决定同一 shard 是否反复跨网络。静态分片预先把每节点所需数据放入 NVMe，获得稳定吞吐但降低弹性；动态缓存适合变化的工作集，却要管理 miss 和重分配。节点故障或 elastic training 改变 worker 数时，sampler 与 shard ownership 应重新计算，既保证足够随机性，也避免遗漏和意外重复。数据管道不是纯性能组件，其状态必须参与训练可复现性与恢复语义。

## 版本、编排与 GPUDirect Storage

可复现训练不仅需要文件内容，还要固定预处理代码、schema、过滤规则、shuffle seed、样本索引和版本 manifest。推荐系统还需要 point-in-time correctness：训练特征只能包含当时已经可见的信息，不能用事后更新数据泄漏未来。数据版本应优先用内容寻址、不可变 shard 和 manifest 组合，避免每次快照都完整复制整个数据集；但引用去重必须有保留策略，否则删除底层对象会破坏历史版本。

传统路径常经 storage、kernel/host buffer、用户空间 staging 与 GPU DMA，GDS 在受支持的路径上让存储到 GPU 的数据传输避开不必要 host bounce，降低 CPU 搬运负担。它不自动执行解码、解压、tokenization 或增广，也不保证每次 read 都达到磁盘理论带宽。若数据尚未处于 GPU 可消费格式，转换工作仍需安排在 CPU、GPU 或存储侧；对小块请求、网络挂载或不匹配拓扑，收益也必须实测。

原书完整路径将 job-start staging、训练稳态读取与周期性 checkpoint 分开，便于发现资源争用。GDS 主要减少路径上的中间开销，不能消除 NIC、PCIe 或 NVMe 与训练通信共享的瓶颈。验证时应比较相同数据格式、相同块大小和相同训练质量下的端到端时间，同时记录 CPU 是否释放给更有用的解码任务，不能仅用“CPU bypass”口号推断训练必然更快。

## 分层经济性与推理冷启动

存储总成本包括容量租赁或折旧、请求、传输/egress、运维和加速器等待。看似便宜的对象存储如果每个 epoch 都跨区域下载，可能比保留一份本地缓存更贵。热层放当前活跃数据，温层提供共享工作集，冷层保存可追溯副本；策略需要按复用次数和恢复需求调整，而不是把所有数据永久放在最快层。

Prestaging 在开跑前支付复制成本，适合长任务和多 epoch；lazy staging 缩短启动却让首个 epoch 承担 miss；流式预取在容量不足时提供折中，但需保证平均速率和尾延迟。比较方案要把 startup time 加回总作业时间，不能只展示缓存完全预热后的稳态速度。CXL 扩展内存可弥补 DRAM 与 NVMe 之间的容量层级，computational storage 可下移过滤/解压，但它们分别引入远程访问与编程生态代价，不构成通用替换。

推理存储常重在模型冷启动：350 GB 权重除以单路径 14 GB/s 得到约 25 秒纯读取下界，还未计反序列化、GPU 传输和初始化；实际可通过分片并行、缓存和预热池改善。原书“推理启动后无存储 I/O”针对权重常驻的简化服务，RAG、长上下文外置 KV、adapter 动态加载与日志都可能继续访问存储，因此服务架构需要明确工作集边界。

## Checkpoint：吞吐、提交与可恢复性

检查点是大规模同步写负载，与训练输入的小批持续读截然不同。原书 175B 案例保存 FP16 权重 350 GB 与两个 FP32 Adam 矩 1,400 GB，得到约 1.75 TB；这是一种选定状态定义，不一定包含梯度、FP32 master weights 或全部 runtime buffer。真正可恢复的快照还需要 optimizer/scheduler、RNG、step、sampler/data-loader 位置及版本信息。只保存模型权重通常不足以无缝恢复训练轨迹。

所有 rank 同时写入会形成 checkpoint storm，平均写带宽无法保证暂停时间。Local NVMe burst buffer 可以先完成低延迟暂存，再异步上传耐久层，但本地完成与全局可恢复是两个不同状态；在上传完成前丢失节点可能使最新快照不可用。异步保存必须保证内存 snapshot 的一致性，不能让正在更新的 tensor 被后台线程拼成跨 step 的文件。

分布式提交需要确认所有 shard 对应同一个逻辑 step，并在完整且校验成功后公开 manifest/完成标记；读者只恢复已提交版本。还要测试缺 shard、部分写入、校验失败、不同 world size 和版本变更时的行为。原书以同步 barrier 解释一致性，生产实现可异步化，但不能用后台写入消除逻辑提交条件。恢复吞吐与重启延迟也要纳入 checkpoint 间隔优化，成功保存而不能及时读回并不构成有效容错。

## 向量检索与合成数据的另一类存储负载

RAG 的向量索引主要进行随机图访问，与训练 shard 顺序扫描不同。HNSW 依赖内存容纳索引并遍历候选，DiskANN 等设计把部分图和向量放在 SSD，以访问路径和缓存换取容量；核心权衡是 Recall、Latency、Capacity。原书按 1,536 维 FP32 计算每向量约 6.1 KB，一十亿向量仅原始值已约 6.1 TB，图邻接、标识符、删除冗余和副本还会额外占用。需要区分“原始向量大小”和实际生产索引占用，不能由一个公式预测全部 RAM。

混合检索同时涉及向量、词法和元数据过滤，过滤选择性会改变候选数量及 I/O；提高 recall 通常要搜索更大范围，因此延迟与容量并不独立。批处理可能提高吞吐但影响在线响应，索引构建、更新和版本切换也必须拥有原子可见性。仅优化 sequential GB/s 对这类系统帮助有限，应该测请求分布下的 IOPS、cache hit、P99 与检索质量。

合成数据管道还需保存生成模型版本、采样参数、过滤器、评审/验证器输出和下游消费关系。有效 payload 之外的 provenance 会放大存储，但正是这些证据使数据质量可审计；“由模型生成”既不自动保证质量，也不自动导致 model collapse，关键在分布、筛选与反馈方式。数据系统因此同时管理性能、正确性和可追溯性，任何压缩、去重或生命周期策略都不能静默破坏这些语义。



## 综合算例：数据供应与状态保存不能共用一个平均值

假设每个 GPU 每步需要 64 MB 新输入，计算步时 0.5 秒，目标为 128 张 GPU 连续工作，那么未计转换放大时聚合需求约为 $128\times64/0.5=16,384$ MB/s。这是按输入 batch 推导的示意算例，不是原书测量。若文件压缩后尺寸只有一半，存储读取可以更少，但解码输出和 H2D 仍是原 tensor 尺寸；如果经过增广生成更多视图，GPU 输入字节甚至会进一步增加。各阶段必须使用自己的数据表示，不应只拿磁盘压缩比推断整条管道带宽。

假设平均 I/O 能满足该需求，却偶发 2 秒停顿，那么仅有一批缓冲只能覆盖约 0.5 秒，剩余时间仍会暴露。增加四批以上的缓冲可以提供相应量级的保护，但需要考虑多 worker 的独立队列、乱序完成和实际可消费数据：四批未必都属于当前 worker 的下一步，错误的 shard 分配也会让“大缓存”无法被使用。恢复时若要保持样本顺序与随机性，应记录真正消费位置，而不是仅记录后台预取到了哪里。

再假设周期性 checkpoint 为 1.75 TB，如果只用长期平均写流量评估，一小时保存一次的平均值看起来很小，但训练暂停取决于这批状态在几秒或几十秒内能否被完整持久化。用 local NVMe 暂存能减少共享文件系统的瞬时压力，却会占用同时读取训练 shard 的盘和 PCIe；后台 flush 若长期比 checkpoint 产生速度慢，多个版本会积压，最终耗尽本地容量。容量设计必须同时包含最坏在途版本数、训练缓存和失败重试空间。

因此需要至少区分四个测量窗口：冷缓存启动、稳态训练、checkpoint 突发和故障恢复。只测稳态会漏掉首次 stage 和模型加载，只测平均吞吐会漏掉尾延迟，只测写入会漏掉恢复可用性，只测空集群则会漏掉多作业争用。每个窗口都应同时记录交付样本数、有效训练步、队列深度和状态完整性，避免为提高某个存储 microbenchmark 而破坏数据顺序或恢复语义。

格式迁移也应先验证语义再评估性能：样本数量、标签、token 边界、压缩解码结果和随机划分应与源数据保持预期一致，schema 演化需兼容已存在版本。吞吐提高但漏掉一部分训练样本不是成功优化，归档节省空间却无法重建过滤与生成链路也不是完整治理。存储工程的完成条件，是在所需速度下持续交付正确版本的数据，并在故障后恢复到明确、一致且可验证的训练状态。

## 重要原文与中英对照

原文定位：**The Fuel Line**，`#sec-storage-fuel-line`。

> An engine without fuel is expensive sculpture.

没有燃料的发动机只是昂贵的雕塑。解读：算力采购必须与输入数据和状态供给一同设计。

原文定位：**The ML Storage Hierarchy**，`#sec-storage-hierarchy`。

> No single technology satisfies all three requirements.

没有一种技术能够同时满足这三项要求。这里三项要求指计算所需带宽、数据集容量和检查点耐久性。

原文定位：**Data versioning and pipeline orchestration at scale**，`#sec-storage-data-versioning-orchestration`。

> Versioning turns the storage hierarchy into a reproducibility system: the fleet must know not only which bytes it read, but which preprocessing code, shuffle seed, schema, and integrity checks produced those bytes before the run began.

版本管理把存储层级变成可复现性系统：集群必须知道读了哪些字节，也必须知道在运行开始前，是哪些预处理代码、打乱种子、schema 和完整性检查产生了这些字节。

原文定位：**Storage Economics**，`#sec-storage-economics`。

> ML storage economics is not simply about choosing the cheapest tier; it is about minimizing total cost of data delivery, which includes storage costs, transfer costs, and the opportunity cost of idle accelerators.

机器学习存储经济性不是简单地挑选最便宜层级，而是最小化数据交付总成本，其中包括存储、传输和加速器空闲的机会成本。

原文定位：**Distributed checkpoint coordination**，`#sec-storage-distributed-checkpoint`。

> A complete checkpoint therefore requires every node to save its shard, and the checkpoint is only complete when all shards have been durably written.

因此完整检查点需要每个节点保存自己的分片，并且只有所有分片都已耐久写入，检查点才算完成。

原文定位：**Retrieval Infrastructure: Vector Indexes**，`#sec-data-storage-retrieval-infrastructure`。

> This architectural pattern shifts the primary storage bottleneck from sequential read bandwidth to random-access IOPS.

这种架构模式将主要存储瓶颈从顺序读取带宽转移到了随机访问 IOPS。

## 章节覆盖映射与证据边界

下表将原书全部主要节映射到本笔记的解释位置；原章中的图表与计算案例按机制归纳，练习题不逐题复制。

| 原书节名（及定位） | 笔记对应主题 |
| --- | --- |
| Purpose（`#purpose-3`） | 存储为何是计算系统的一部分 |
| The Fuel Line（`#sec-storage-fuel-line`） | 存储为何是计算系统的一部分 |
| How ML Workloads Invert Storage Assumptions（`#sec-storage-workload-inversion`） | 存储为何是计算系统的一部分 |
| The ML Storage Hierarchy（`#sec-storage-hierarchy`） | 六层存储 |
| Bandwidth cliffs between tiers（`#sec-storage-bandwidth-cliffs`） | 六层存储 |
| Tier 0: GPU HBM（`#sec-storage-tier0-hbm`） | 六层存储 |
| Tier 1: Host DRAM（`#sec-storage-tier1-dram`） | 六层存储 |
| Tier 2: Local NVMe（`#sec-storage-tier2-nvme`） | 六层存储 |
| Data format design for sequential I/O（`#data-format-design-for-sequential-io`） | 数据格式 |
| Tier 3: Parallel file systems（`#sec-storage-tier3-pfs`） | 六层存储 |
| Tier 4: Object storage（`#sec-storage-tier4-object`） | 六层存储 |
| Tier 5: Archive and cold storage（`#sec-storage-tier5-archive`） | 六层存储 |
| Data format landscape（`#sec-storage-data-formats`） | 数据格式 |
| The Data Pipeline Equation（`#sec-storage-pipeline-equation`） | 管道方程、预取与多 worker |
| Pipelining and prefetching（`#sec-storage-pipelining`） | 管道方程、预取与多 worker |
| Multi-worker data loading（`#sec-storage-multi-worker`） | 管道方程、预取与多 worker |
| Data locality and placement（`#sec-storage-data-locality`） | 管道方程、预取与多 worker |
| Data versioning and pipeline orchestration at scale（`#sec-storage-data-versioning-orchestration`） | 版本、编排与 GDS |
| GPUDirect Storage and the CPU Bypass（`#sec-storage-gds`） | 版本、编排与 GDS |
| The complete data path（`#sec-storage-complete-path`） | 版本、编排与 GDS |
| Storage Economics（`#sec-storage-economics`） | 分层经济性与推理冷启动 |
| Tiering strategies（`#sec-storage-tiering`） | 分层经济性与推理冷启动 |
| Data staging patterns（`#data-staging-patterns`） | 分层经济性与推理冷启动 |
| Storage technologies that move tiers（`#sec-storage-emerging`） | 分层经济性与推理冷启动 |
| Storage for inference workloads（`#sec-storage-inference`） | 分层经济性与推理冷启动 |
| Checkpoint Storage（`#sec-storage-checkpointing`） | Checkpoint |
| Distributed checkpoint coordination（`#sec-storage-distributed-checkpoint`） | Checkpoint |
| Retrieval Infrastructure: Vector Indexes（`#sec-data-storage-retrieval-infrastructure`） | 向量检索与合成数据及各节边界 |
| The Synthetic Fuel Line（`#sec-storage-synthetic-fuel`） | 存储为何是计算系统的一部分 |
| Fallacies and Pitfalls（`#sec-storage-fallacies`） | 向量检索与合成数据及各节边界 |
| Summary（`#sec-storage-summary`） | 向量检索与合成数据及各节边界 |

本笔记以本地 EPUB 为事实来源，解释性推导及工程判断已在上下文说明，未运行原书代码、训练作业、硬件基准或故障实验，也未将原书标为 measured 的数据当作本次测量。公式是用于预算和诊断的简化模型，不能替代指定设备、软件版本、输入形状、拓扑及数值精度下的验证；引用中的绝对化表述应连同正文给出的边界阅读。
