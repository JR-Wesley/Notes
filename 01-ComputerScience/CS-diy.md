---
type: moc
domain: 01-ComputerScience
topic: knowledge-system-and-resources
status: active
tags: [CS, learning]
---

# AI Infra 导向的计算机知识体系与学习路径

本文以 AI Infrastructure（AI Infra）为主轴，帮助已有零散 CS、GPU、通信和系统笔记的读者判断：一个训练或推理工作负载如何穿过框架、编译器／运行时、算子、加速器、主机、互联与集群；为解释这条路径，需要先补哪些基础；怎样留下可核查的正确性与性能证据。本页负责跨学科的知识组织与学习取舍，[[02-AISystem/AI-sys-review|AI System 知识体系与项目导航]]负责更细的 AI Systems 专题和源码／项目入口。现有 `01-ComputerScience`、`02-AISystem`、`03-Algorithm` 和 `04-IntegratedCircuit` 目录保持各自内容归属。

这里的层级、阶段和投入深度是基于本仓库方向的学习设计，不是官方课程标准，也不把笔记数量等同于已掌握能力。历史课程与本科知识域仍在第六至八节保留作查漏对照。技术接口和性能结论要按具体版本、硬件、拓扑及工作负载复核；[CUDA 编程模型](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)和 [NCCL 集合通信](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage.html)是两个可核对的官方入口。

## 一、从工作负载到集群的知识地图

地图的纵向维度是一次计算的实现路径，而非学科目录或同级技术列表。训练与推理是两类工作负载：前者尤其需要反向传播、状态更新与跨设备同步；后者尤其关注请求调度、Prefill／Decode、KV Cache、延迟和吞吐。它们共用框架、算子、设备和通信栈，只是在负载和优化目标上不同。

| 执行层 | 关键对象及其类型 | 本阶段应回答的问题 | 本库入口 |
| --- | --- | --- | --- |
| 工作负载与模型 | Transformer、MoE、Attention 是模型／计算结构；张量形状和精度是负载约束 | 哪些算子和状态占主要计算、内存与通信？训练和推理的依赖有什么不同？ | [[02-AISystem/algorithm-and-model/algorithm-and-model\|算法与模型]]、[[../02-AISystem/Acceleration/Acceleration\|推理]] |
| 框架与计算图 | Tensor API、autograd、dispatcher 是接口与机制；PyTorch 是实现 | 用户代码何时变成设备任务？依赖、同步和错误在哪里暴露？ | — |
| 编译器与运行时 | IR 是表示，lowering 是转换，scheduler／allocator 是执行机制 | 一个算子怎样被映射为 kernel 或 library call？优化改变了什么语义与代价？ | [[02-AISystem/AI-compiler/LLVM\|编译基础]]、[[02-AISystem/AI-compiler/ai编译器\|AI 编译器]] |
| 算子与并行计算 | GEMM、reduction、Attention 是计算；tiling、fusion、vectorization 是方法 | 算术量、访存量、通信量与数值误差如何共同约束算法？ | [[03-Algorithm/basic-algorithm/算法入门\|算法入门]] |
| GPU 与体系结构 | CUDA 是编程平台；SM、cache、HBM、Tensor Core 是硬件资源 | 线程与数据如何映射到资源？瓶颈来自计算、访存还是同步？ | [[02-AISystem/AI-sys-review#E. 算子、GPU 执行与存储层次\|GPU]]、[[01-ComputerScience/01-ComputerScience#体系结构\|体系结构]] |
| 主机、OS 与设备 | 进程、虚拟地址、驱动、DMA 映射是系统抽象与机制 | CPU 怎样提交工作，GPU/NIC 怎样访问内存，完成结果何时可见？ | [[01-ComputerScience/system-basics/system-basics\|系统基础]]、[[01-ComputerScience/01-ComputerScience#操作系统\|OS]]、[[02-AISystem/cluster-and-hardware/cluster-and-hardware\|集群硬件]] |
| 通信与互联 | collective 是通信语义，NCCL 是库，RDMA 是访问机制，PCIe/NVLink/网络是互联 | 谁提交、谁传输、数据走哪条路径、何时可重用缓冲区？ | [[01-ComputerScience/01-ComputerScience#计算机网络\|网络]]、[[02-AISystem/Distributed/Distributed\|分布式通信]] |
| 集群与服务 | DP/TP/PP/EP 是并行策略；训练／推理框架实现编排 | 扩展后瓶颈、慢节点、超时、重试和资源失效怎样改变系统结果？ | [[02-AISystem/Distributed/Distributed#并行策略\|并行策略]]、[[../02-AISystem/Acceleration/Acceleration\|推理系统]] |

这张图回答“东西在系统中处于哪一层”；性能调查通常反向进行，从端到端指标定位等待或数据移动，再沿对应的设备、运行时和上层负载回溯。模型算法、运行时和硬件并非可互换的选项，不能把“改模型”“改 kernel”“换网络”混成同一类优化。

## 二、横向基础与学习深度

纵向执行栈无法表示数学、算法、正确性和性能方法等共同基础。下表把学科放到它们服务的问题旁边；“深入／定向／概览”描述本轮的学习深度，遇到具体项目可调整。对主线建议投入主要时间，对定向支撑只补直接依赖，对概览领域完成代表性验证后按需加深。

| 深度 | 基础学科与能力 | 直接服务的系统问题 | 最小可验证产出 |
| --- | --- | --- | --- |
| 深入 | C/C++、Linux、系统编程与 OS | 编译链接、内存、线程、I/O、设备和缓冲区生命周期 | 能从一段程序追踪提交、执行、同步与资源释放，并解释失败边界 |
| 深入 | 体系结构、GPU 与服务器拓扑 | ISA、缓存、局部性、NUMA、PCIe、GPU/NIC 数据路径 | 画出实际或指定硬件拓扑，给出每一跳的作用和可能限制 |
| 深入 | 算法、数值计算与性能工程 | GEMM／Attention／归约的工作量、精度、布局、访存、通信与加速比 | 正确性测试、复杂度／流量估算、baseline、测量和因果解释 |
| 深入 | 并行、网络通信与分布式系统 | 同步、collective、RDMA、扩展、局部故障与一致性 | 对一次计算通信过程给出参与者、数据、完成语义、故障及扩展证据 |
| 定向 | 线性代数、概率、微积分与离散证明 | 张量、梯度、误差、概率推断、复杂度及不变量 | 能推导相关形状和代价，知道何时需补数值分析或证明 |
| 定向 | ML 工作负载、框架和编译运行时 | 工作负载怎样改变算子、内存规划和并行策略 | 固定版本追踪模型 API 到一次 kernel／通信调用路径 |
| 定向 | 数据管理、软件工程、可靠性与安全 | checkpoint、持久化、可复现测试、故障恢复和权限 | 记录数据生命周期、测试条件、版本、信任边界及故障处理 |
| 概览 | 计算理论、通用数据库引擎、图形学、HCI 与其他平台 | 维持本科视野；编译器、渲染或产品项目出现时进入相应专题 | 能讲清核心模型并完成代表性题目或小任务，随后决定是否深入 |

这里的排序只适用于本仓库目前的 AI Infra 目标。安全、正确性和软件工程属于贯穿约束，即使单列为“定向”也必须在每个项目中满足基本要求。纯计算理论、通用 Web／移动开发和渲染可降低首轮投入，但形式语言对于编译器前端、数据库恢复对于训练状态、HCI 对服务界面仍可能是直接前置。

## 三、连接关系与关键边界

先修顺序应从概念依赖推出：编程与离散数学进入算法；C 和机器级程序进入体系结构与 OS；线性代数、概率和微积分进入模型计算；OS、并发和网络进入设备通信；GPU 执行和数据路径进入多 GPU 算法。框架／编译分支与硬件／通信分支可在共同基础之后交错，最终在训练或推理的纵向案例汇合。这里的箭头表示具备所需概念与能力，不要求先完成整门课程。

| 常见混放 | 各自是什么 | 对学习顺序的影响 |
| --- | --- | --- |
| ISA、微架构、SoC、GPU | ISA 是软件可见接口；微架构是实现；SoC 是系统集成；GPU 是一类并行处理器 | 用基本组成建立资源模型，按实际项目深入 RISC-V／RTL 或 GPU；不必先完成 SoC 设计 |
| cache、虚拟内存、DMA 映射 | cache 处理局部性，虚拟内存组织地址空间，DMA 映射建立设备可用地址 | 先区分 CPU VA、物理地址、I/O 地址与 GPU 地址，再分析跨设备数据路径 |
| TCP、socket、RDMA、NCCL | TCP 是协议，socket 是接口，RDMA 是机制，NCCL 是 GPU 通信库 | 先建立网络与接口模型，再追踪通信库的算法、transport 和完成语义 |
| 并发、并行、分布式 | 并发描述活动组织，并行描述同时执行，分布式还涉及独立故障 | 同步正确性、加速比与故障一致性需要不同证据 |
| 算法复杂度、Roofline、profiler | 渐近分析描述规模变化；性能模型给出资源上界；profiler 提供具体实现的观测 | 不用单次测量代替复杂度分析，也不用理论峰值当成实测性能 |
| 模型、算子、kernel、指令 | 模型定义计算与依赖，算子描述操作，kernel 是具体设备实现，指令是更低层执行对象 | 优化先确认正确性与工作负载，再定位该改哪一层 |

贯穿所有层的四个问题是：**正确性**（数据依赖、顺序、可见性、完成语义与数值误差）、**性能**（延迟、吞吐、带宽、占用与重叠）、**可靠性**（故障、重试、恢复和可观测性）、**成本／约束**（内存、网络、能耗和工程复杂度）。改变一层时先声明哪个目标提升、哪些条件固定、什么证据能推翻假设。详细通信分类和硬件路径见 [[02-AISystem/AI-sys-review#三、关键跨层连接|AI System 跨层连接]]。

## 四、按依赖推进的学习路径

先用已有笔记做诊断：找一段熟悉的张量计算，写出 shape、工作量和数据移动；再说明源码到机器执行、CPU 到 GPU 提交、GPU 到 NIC 传输的路径，标出哪些位置只会复述术语、尚不能独立解释。把结果记为“能独立解释／需要提示／未知”，并附推导、代码或测量。已掌握的前置可跳过重复教材；没有实验设备的部分记录模型和未验证假设。

| 阶段 | 前置与本轮重点 | 阶段产出／进入下一阶段的依据 |
| --- | --- | --- |
| 0. 定位起点 | 编程、Linux、离散证明、线性代数、C／内存、网络、并行的抽样诊断 | 一张缺口表：能解释的执行路径、缺失的直接前置、可用设备与每周预算 |
| 1. 程序与单机系统 | 用 C/C++ 和 Linux 建立编译链接、地址空间、缓存、线程、I/O、性能测量；算法与数值数学作为并行支线 | 能追踪一个程序从源码到系统调用；完成基准程序、正确性测试和一次瓶颈解释 |
| 2. 并行计算与 GPU | CPU 并行、向量化、局部性、CUDA execution／memory model、kernel、数据布局与数值误差 | 一个算子从 CPU baseline 到并行／GPU 版本的正确性、性能和机制对照；无 GPU 时先完成 CPU 与模型部分 |
| 3. 框架、编译与运行时 | 张量／算子 API、autograd、图、dispatcher、IR/lowering、allocator、stream/event；用真实调用路径检验理解 | 固定版本追踪一条从模型 API 到 kernel 或 library call 的符号与数据路径 |
| 4. 主机、设备与通信 | NUMA、PCIe、DMA/IOMMU、GPU/NIC、网络、RDMA、collective、ordering／visibility／completion | 画出生产—传输—消费路径，区分控制、数据和同步路径；给出消息大小与拓扑条件 |
| 5. 训练／推理和集群 | DP/TP/PP/EP、通信计算重叠、局部故障；Prefill／Decode、KV Cache、量化与服务调度按项目选择 | 分解一次 step 或请求的计算、等待、显存与通信；用对照数据说明扩展或优化效果 |
| 6. 纵向案例与补缺 | 从 NCCL、NVSHMEM、DeepEP、Megatron、vLLM 或 GPU 服务器中选一个版本固定的对象；回查薄弱基础 | 提交工作负载定义、调用链、硬件路径、正确性与性能证据、故障边界和未验证条件 |

阶段 2 的 GPU 与阶段 3 的框架分支可交错；阶段 4 的网络基础可在阶段 1 后开始，RDMA 和 collective 要等内存、同步与设备模型清晰。数学和算法按工作负载持续补齐，不作为“学完数学才允许碰系统”的闸门。每次只推进一项主要实现任务和一条前置支线。建议从一个真实问题进入，例如单算子慢、多卡扩展差、推理延迟高或通信结果不稳定，再沿第三节的依赖图取用材料。

学习证据按三层记录：**解释**是能给出对象、机制及边界，**应用**是能独立完成变式题目或小实现，**综合**是能固定条件跨层定位问题并说明取舍。主线目标是“应用＋纵向综合”，支撑领域达到服务问题所需的应用，概览领域达到解释和代表性验证。每个项目至少保存输入规模／负载、软件版本、硬件或模拟条件、正确性检查、baseline、测量与推论；阅读链接和“进行中”索引不算完成证据。

## 五、现有知识库的取用方式

目前的笔记分布反映了材料积累，不代表个人掌握深度。先按执行层和问题定位下表入口，再进入专题正文；本页不复制 GPU、RDMA、NCCL 等专题的机制细节，也不重排文件目录。

| 问题或能力 | 基础入口 | 深入入口与使用时机 |
| --- | --- | --- |
| 编程、构建、调试与系统调用 | [[01-ComputerScience/Programming/Programming\|编程]]、[[00-ToolKit/00-tool-kit#主题地图\|开发工具]]、[[01-ComputerScience/system-basics/system-basics\|系统基础]] | [[01-ComputerScience/01-ComputerScience#操作系统\|OS]]；追踪执行或内存异常时进入 |
| 算法、矩阵与数值代价 | [[03-Algorithm/basic-algorithm/算法入门\|算法入门]]、[[02-AISystem/algorithm-and-model/矩阵论基础\|矩阵基础]] | [[02-AISystem/algorithm-and-model/algorithm-and-model\|模型]]；确定 shape、计算图和误差要求时进入 |
| 体系结构和设备拓扑 | [[01-ComputerScience/01-ComputerScience#体系结构\|体系结构]]、[[01-ComputerScience/SoC/SoC\|SoC]] | [[02-AISystem/cluster-and-hardware/cluster-and-hardware\|GPU 服务器]]；分析 NUMA、PCIe、GPU/NIC 位置时进入 |
| 并行、GPU 与性能 | [[02-AISystem/AI-sys-review#E. 算子、GPU 执行与存储层次\|GPU]] | [[02-AISystem/GPU/Operator/典型算法分析\|算子分析]]、[[../02-AISystem/Acceleration/Acceleration\|推理]]；做正确性和性能对照时进入 |
| 框架与编译 | [[02-AISystem/AI-compiler/LLVM\|编译基础]] | [[02-AISystem/AI-compiler/ai编译器\|AI 编译器]]；遇到 IR、lowering 和后端路径时进入 |
| 网络、通信与分布式 | [[01-ComputerScience/01-ComputerScience#计算机网络\|网络]]、[[02-AISystem/Distributed/Distributed\|分布式]] | [[../02-AISystem/Network/RDMA/RDMA\|RDMA]]、[[02-AISystem/Distributed/Distributed#NCCL\|NCCL]]、[[02-AISystem/Distributed/NVSHMEM/NVSHMEM\|NVSHMEM]]；确认语义、传输路径与同步时进入 |
| 专业项目与横向复盘 | [[02-AISystem/AI-sys-review\|AI System 总图]] | 选训练／推理或服务器案例，联结正确性、性能、可靠性与成本，并记录未验证边界 |

## 六、本科知识域对照

以下保留上一版的本科知识域覆盖表，用来查漏和选择方向，不作为 AI Infra 的执行层级或线性课程表。括号中的缩写对应 CS2023 知识域；计算理论在表后单列。

| 组织维度 | 知识域 | 本科阶段应建立的核心模型 | 与其他知识的直接联系 |
| --- | --- | --- | --- |
| 数学与推理 | 数学与统计（MSF） | 逻辑、集合、关系、归纳与证明；计数、图、概率统计；线性代数与微积分基础 | 离散数学支撑算法、形式语言与正确性；线性代数和概率支撑 AI、图形与数据分析 |
| 数学与推理 | 算法基础（AL） | ADT、数据结构、复杂度与摊还分析；分治、贪心、动态规划、图算法；问题归约 | 连接数学证明与程序实现；为索引、编译器分析、搜索和调度提供方法 |
| 程序表达 | 软件开发基础（SDF） | 变量、控制流、函数、递归、数据抽象、模块、调试与测试 | 是后续实现工作的共同前置；语言数量不代表能力层级 |
| 程序表达 | 编程语言基础（FPL） | 作用域、绑定、类型、求值、闭包、可变状态、范式与语义；解释和编译 | 向下连接运行时、ABI、ISA，向上支撑 API 设计和程序正确性 |
| 系统实现 | 系统基础（SF） | 数据表示、机器级程序、编译链接、存储层次、异常控制流、基本性能模型 | 从程序员视角把语言、硬件与 OS 接起来，是系统课程的桥梁 |
| 系统实现 | 体系结构与组成（AR） | 数字逻辑、ISA、数据通路、流水线、缓存、并行性与性能权衡 | ISA 是软硬件接口；微架构实现 ISA；组成知识支撑 OS 与硬件设计 |
| 系统实现 | 操作系统（OS） | 进程线程、调度、同步、虚拟内存、文件系统、持久化和 I/O | 用硬件机制实现资源管理、隔离与抽象，支撑数据库和网络服务 |
| 系统实现 | 网络与通信（NC） | 分层、寻址、转发与路由、可靠传输、流量与拥塞控制、应用协议 | 协议规定端点与网络行为；socket 是应用使用网络的一类接口 |
| 系统实现 | 并行与分布式计算（PDC） | 任务分解、同步、负载均衡；消息传递、局部故障、复制与一致性 | 并行计算关注协作与加速；分布式系统还必须处理独立故障和通信不确定性 |
| 数据与应用 | 数据管理（DM） | 数据建模、关系代数、SQL、约束与规范化；索引、查询执行、事务和恢复 | 由数据结构、OS 存储与并发机制实现，进一步连接分布式数据系统 |
| 数据与应用 | 人工智能（AI） | 搜索、知识表示与推理、不确定性、决策、机器学习与评估 | 依赖算法、逻辑、概率与线性代数；深度学习和 LLM 是其中的后续方向 |
| 数据与应用 | 图形与交互技术（GIT） | 几何变换、采样、光栅化、可见性、光照与基本渲染 | 连接线性代数、几何、数值计算与 GPU；与 HCI 的研究问题不同 |
| 数据与应用 | 特定平台开发（SPD） | 选择 Web、移动或嵌入式等一个平台，理解其 API、生命周期和资源约束 | 用一项平台实践应用共同基础；不要求同时学习所有框架和平台 |
| 工程与责任 | 软件工程（SE） | 需求、规格、设计、模块边界、版本协作、测试、交付、维护和演化 | 贯穿程序从构想到长期维护的生命周期；工具链只是实现手段 |
| 工程与责任 | 安全（SEC） | 威胁模型、信任边界、认证授权、内存安全、密码学用途、网络与应用安全 | 是跨语言、OS、网络、数据和人的属性，不能缩减为密码算法或攻防工具 |
| 工程与责任 | 人机交互（HCI） | 用户与任务、原型、交互反馈、可用性评估和无障碍 | 连接需求分析、界面实现和真实使用效果；界面美观不能代替可用性证据 |
| 工程与责任 | 社会、伦理与职业（SEP） | 隐私、知识产权、可访问性、公平、环境影响、专业责任和技术沟通 | 应随项目讨论具体利益相关者、风险及取舍，贯穿设计与评估 |

**计算理论需要单独安排。** 学习形式语言、有限自动机、上下文无关文法、图灵机、可判定性、可计算性以及 P、NP 与归约，分别回答“如何描述计算”“哪些问题能够求解”“求解需要多少资源”。它与算法设计相连，但不能被刷题、语言语法或编译工具使用替代。微积分可与编程并行学习；常规算法和 OS 入门不必等全部连续数学完成。

## 七、课程与教材入口

原有课程和教材链接按学科保留，供完成第四节的具体阶段时选用。表中的“本轮”是原先的本科覆盖建议；AI Infra 主线以本页第一至五节的能力目标为准。课程学期与入口核对时间沿用上一版记录（2026-09-19）；公开主页可访问不代表视频、评分服务和 lab 环境都公开。

| 模块 | 资料 | 介绍与解读 | 关键收获（Takeaway） |
| --- | --- | --- | --- |
| 程序设计 | [Composing Programs 第 2 版](https://composingprograms.com/pages/) | 以函数、递归和数据抽象组织程序；已有基础可按诊断跳读，系统语言能力另用现有 C/C++ 笔记补齐。 | 能把问题分解为清晰的抽象与可组合的程序。 |
| 离散数学 | [MIT 6.042J，2015](https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-spring-2015/) | 涵盖逻辑与证明、图、计数及离散概率；以习题推导而非只读讲义为主。 | 能独立证明算法和系统性质，并辨认推导的前提。 |
| 线性代数 | [MIT 18.06SC，2011](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/) | 用线性变换连接向量空间、投影、特征值与分解；可对照已有矩阵笔记复习。 | 从变换与子空间理解矩阵计算，而非只记公式。 |
| 微积分 | [MIT 18.01SC，2010](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/pages/syllabus/) | 单变量微积分入口，涉及极限、导数、积分和近似；多变量优化需另补偏导、梯度与链式法则。 | 能解释局部变化与累积，并知道单变量课程的覆盖边界。 |
| 概率统计 | [MIT 18.05，2022](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/) | 以条件概率、随机变量、分布、估计和检验为主；连续分布需相应积分基础。 | 能用随机变量和统计证据表达不确定性。 |
| 数据结构与算法 | [MIT 6.006，2011](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-fall-2011/pages/syllabus/) | 偏算法设计与复杂度分析，需要编程和离散数学基础。 | 对同一问题说明算法选择、正确性与复杂度。 |
| 数据结构与算法 | [CS 61B，2018](https://sp18.datastructur.es/) | 在实现能力薄弱时用于补数据结构和编程实践；与 6.006 不必全量重复。 | 能亲手实现、测试并比较常用数据结构。 |
| 系统基础 | [CMU 15-213／CSAPP](https://www.cs.cmu.edu/~213/) | 贯穿程序表示、机器级代码、链接、存储、异常与系统级 I/O；与 NJU 笔记选一条主线，另一条补解释。 | 能沿源代码到机器执行路径定位系统问题。 |
| 组成原理 | [Berkeley CS 61C 课程讲义](https://notes.cs61c.org/) | 用于补数字逻辑、RISC-V、数据通路与流水线；已有 C、缓存或虚拟内存证据可跳过重复部分。 | 能从 ISA 和数据通路解释性能与正确性。 |
| 操作系统 | [OSTEP 作者网站](https://pages.cs.wisc.edu/~remzi/OSTEP/) | 按虚拟化、并发、持久化建立操作系统模型；首轮配练习和小程序验证。 | 用机制和实验解释进程、内存与文件系统行为。 |
| 计算机网络 | [Kurose／Ross 作者课程与配套资源](https://gaia.cs.umass.edu/kurose_ross/online_lectures.htm) | 从应用层到链路层梳理网络模型；配合抓包、协议状态分析与 socket 程序。 | 能把应用现象追到具体协议层和状态变化。 |
| 数据管理 | [CMU 15-445，2024 秋](https://15445.courses.cs.cmu.edu/fall2024/) | 从数据模型、SQL 进入索引、查询、事务和恢复；引擎项目需系统编程基础。 | 理解数据库抽象如何落实为存储和执行机制。 |
| 软件构造与工程实践 | [MIT 6.031，2022 春](https://web.mit.edu/6.031/www/sp22/) | 以规格、测试、ADT、不变量、评审和并发为主；课程使用 TypeScript，需求与维护还须在项目中补齐。 | 能以明确契约和测试维护可演化的软件。 |
| 计算理论 | [Stanford CS103](https://web.stanford.edu/class/cs103/) | 离散证明之后进一步学习自动机、可计算性、复杂性与归约。 | 能区分可计算性和计算成本，并完成证明而非只记结论。 |
| 编程语言 | [UW CSE341，2019 春](https://courses.cs.washington.edu/courses/cse341/19sp/) | 从作用域、闭包、类型到求值，作为编译器学习前的语言语义入口。 | 能解释语言特性如何改变程序的求值和组织方式。 |
| 编译器 | [Stanford CS143](https://web.stanford.edu/class/cs143/) | 接在语言语义之后，聚焦词法、语法、语义检查、IR 与代码生成；首轮可只做前端。 | 能把源程序逐步转换为可验证的中间表示。 |
| AI 基础 | [Berkeley CS188，2024 春](https://inst.eecs.berkeley.edu/~cs188/archive/sp24/) | 以搜索、逻辑、概率推理和决策建立 AI 基础，再连接现有机器学习笔记。 | 区分搜索、推理与学习各自解决的问题。 |
| 图形学 | [Berkeley CS184，2026 夏](https://cs184.eecs.berkeley.edu/su26/) | 从变换、采样和光栅化进入渲染；首轮选择一个基础作业即可。 | 能用数学与采样模型解释图像生成路径。 |
| 并行计算 | [Stanford CS149，2024 秋](https://gfxcourses.stanford.edu/cs149/fall24) | 用并行模型、同步与性能案例建立并行编程直觉。 | 能识别并行工作划分、同步成本与性能瓶颈。 |
| 分布式系统 | [MIT 6.5840](https://pdos.csail.mit.edu/6.824/) | 用通信、故障与一致性案例加深；完整论文与 lab 路线可放在后续阶段。 | 从故障模型推导复制与协调机制的必要性。 |
| 安全 | [Berkeley CS161 教材](https://textbook.cs161.org/) | 涉及安全原则、内存安全、密码学用途以及 Web、网络安全；应结合项目威胁模型阅读。 | 能写出明确的威胁假设与验证办法。 |
| HCI | [Stanford CS147，2024 秋](https://hci.stanford.edu/courses/cs147/2024/au/) | 围绕用户任务、原型、可用性与无障碍；在自己的平台项目中实践设计—观察—修订。 | 用真实观察检验界面决策，而非凭直觉定稿。 |
| 职业责任与平台实践 | [CS2023 知识域目录](https://csed.acm.org/knowledge-areas/) | 用作覆盖检查，不是额外必修课程；项目还需记录隐私、许可证、影响和沟通。 | 识别技术方案以外的利益相关者与责任边界。 |


## 八、既有笔记与扩展资料

以下保留原有笔记、书目和资料发现入口，按主题查阅；它们不构成另一套必修清单。上一版核对了第七节的主资料，本节其余历史链接未逐一复核。原 CS 61C 2024 秋主页和 CS144 主页在上一轮浏览时无法读取，历史地址仍保留供查找。

### 1. 编程与算法

| 子领域/知识点 | 当前笔记 | 资料 | 介绍与解读 | 关键收获（Takeaway）/建议证据 |
| --- | --- | --- | --- | --- |
| C、内存、调试 | [[Programming/debug-profile]]、[[01-ComputerScience/Programming/程序执行的内存分配]] | CSAPP | 从 C 程序观察机器级表示、内存布局与调试路径。 | 完成可调试的小型系统程序与内存分析。 |
| C、内存、调试 | 同上 | CMU 15-213 | 与 CSAPP 对应的课程入口，适合用练习检验系统编程理解。 | 用实验而不只是术语解释程序行为。 |
| C++、STL、现代特性 | [[01-ComputerScience/Programming/Programming#现代 C++\|现代 C++]]、[[01-ComputerScience/Programming/modern-cpp/system-review/CPP核心语言结构\|C++ 核心语言结构]] | [现代 C++ 教程](https://changkun.de/modern-cpp/zh-cn/00-preface/) | 现代语言特性与惯用写法的中文阅读入口。 | 在 C++ 项目中验证测试、构建与错误处理。 |
| 并发编程 | [[01-ComputerScience/Programming/modern-cpp/多线程]] | 《Linux 多线程服务端编程》 | 从服务端编程场景理解线程、同步与工程取舍。 | 复现竞态，说明修复依据并记录基准差异。 |
| 并发编程 | 同上 | C++ 并发资料（待指定） | 目前只是资料类别，尚未确定具体书目或版本。 | 后续补入可核查来源，并用最小并发程序验证。 |
| 数据结构与算法 | [[03-Algorithm/basic-algorithm/算法入门]] | [Hello 算法](https://www.hello-algo.com/) | 图解与实现结合的入门资料，适合建立结构与复杂度直觉。 | 能解释常用数据结构的操作成本。 |
| 数据结构与算法 | 同上 | [CS 61B](https://sp18.datastructur.es/) | 课程式数据结构实现与练习入口。 | 能自己实现并测试结构，而非仅调用库。 |
| 数据结构与算法 | 同上 | [LeetCode](https://leetcode.cn/) | 题目练习平台，适合检验已学方法的适用范围。 | 说明解法正确性与时空复杂度，不以刷题数代替理解。 |
| 数据结构与算法 | 同上 | [代码随想录](https://programmercarl.com/) | 按常见题型组织练习路线，可用来发现薄弱环节。 | 将题型套路还原为不变量与复杂度分析。 |
| 数据结构与算法 | 同上 | [CodeTop](https://codetop.cc/home) | 题目筛选入口，不作为算法理论或实现的替代。 | 针对高频问题复盘，而不是增加另一套必修清单。 |
| Rust/Go/Python/Web | [[01-ComputerScience/Programming/Rust]]、[[01-ComputerScience/Programming/golang]]、[[01-ComputerScience/Programming/web/前端\|Web 前端]] | [Rust 中文书](https://rustwiki.org/zh-CN/book/title-page.html) | Rust 语言学习入口，适合结合已有系统编程问题阅读。 | 用所有权与借用解释一个真实的内存安全约束。 |
| Rust/Go/Python/Web | 同上 | [Go 语言圣经](https://golang-china.github.io/gopl-zh/) | Go 语言与标准库的系统性入门资料。 | 完成带测试的命令行工具或服务。 |
| Rust/Go/Python/Web | 同上 | [TypeScript 手册](https://typescript.bootcss.com/) | Web 项目中类型与语言特性的查阅入口。 | 为一个可运行项目补类型约束与测试。 |
| Rust/Go/Python/Web | 同上 | [ES6](https://es6.ruanyifeng.com/) | JavaScript 现代语法与特性的参考入口。 | 在实际代码中辨认语法、运行语义与兼容边界。 |
链接[Beginner's Guide to Linkers](https://www.lurklurk.org/linkers/linkers.html)
### 2. 系统基础与体系结构

| 子领域/知识点 | 当前笔记 | 资料 | 介绍与解读 | 关键收获（Takeaway）/建议证据 |
| --- | --- | --- | --- | --- |
| 表示、编译、汇编、链接 | [[01-ComputerScience/system-basics/ch1-program-representation-linking/程序的结构与运行\|程序的结构与运行]]、[[01-ComputerScience/system-basics/ch1-program-representation-linking/程序的链接\|程序的链接]] | 《深入理解计算机系统》 | 从程序表示到机器执行的系统教材。 | 用 gcc/clang、objdump、readelf 解释一段程序的编译与链接结果。 |
| 表示、编译、汇编、链接 | 同上 | [CMU 15-213](https://www.cs.cmu.edu/~213/) | 配合系统教材的课程与实验入口。 | 用课程实验检验机器级表示和链接概念。 |
| 执行、内存、缓存 | [[01-ComputerScience/system-basics/ch2-program-execution-memory/层次存储结构\|层次存储结构]] | 《计算机系统基础》 | 从硬件和程序执行角度解释存储访问。 | 设计汇编、缓存或内存访问测量。 |
| 执行、内存、缓存 | 同上 | CSAPP | 作为执行与存储层次的交叉解释来源。 | 用测量区分抽象模型与实际访问成本。 |
| 异常、中断、IO | [[01-ComputerScience/system-basics/ch3-exceptions-interrupts-io/8.IO操作的实现\|I/O 操作的实现]] | [[01-ComputerScience/system-basics/system-basics\|系统基础]] | 本库已有的系统基础资料入口。 | 独立画出系统调用、缺页或 I/O 的执行路径。 |
| 组成、ISA、流水线、缓存 | [[01-ComputerScience/01-ComputerScience#体系结构\|体系结构]]、[[01-ComputerScience/Architecture/book-cs-organization-riscv/README\|计算机组成与设计（RISC-V）]] | 《计算机组成与设计》 | 组成原理教材入口，用于建立数据通路与存储层次模型。 | 用数据通路图解释指令执行。 |
| 组成、ISA、流水线、缓存 | 同上 | [CS 61C](https://cs61c.org/fa24/) | 历史课程主页入口；上一版未能读取，使用前需复核。 | 对照讲义或模拟器验证 ISA 与流水线理解。 |
| 组成、ISA、流水线、缓存 | 同上 | [ETH DDCA](https://csdiy.wiki/%E4%BD%93%E7%B3%BB%E7%BB%9F%E7%BB%93%E6%9E%84/DDCA/) | 数字设计与计算机体系结构的课程发现入口。 | 将逻辑电路、ISA 与处理器实现连起来。 |
| 超标量与性能 | [[01-ComputerScience/Architecture/book-super-scalar-processor/book-super-scalar-processor]]、[模拟器资料](https://zhuanlan.zhihu.com/p/53476489) | CSAPP | 用系统视角补程序性能与存储访问背景。 | 记录 profiling、CPI、缓存或分支数据。 |
| 超标量与性能 | 同上 | 体系结构课程（待指定） | 尚未指定课程、学期和具体入口。 | 后续确定资料后再对照模拟器结果。 |

### 3. 操作系统与 IO

| 子领域/知识点 | 当前笔记 | 资料 | 介绍与解读 | 关键收获（Takeaway）/建议证据 |
| --- | --- | --- | --- | --- |
| 进程、线程、调度 | [[01-ComputerScience/operating-system/进程与线程]]、[[01-ComputerScience/operating-system/OSTEP/Concurrency]] | 《操作系统导论》 | 用虚拟化、并发、持久化框架理解 OS；此处重点是进程与线程。 | 能解释调度和同步行为，并复盘并发 bug。 |
| 进程、线程、调度 | 同上 | [MIT 6.S081](https://pdos.csail.mit.edu/6.S081/2021/schedule.html) | xv6 内核实验路线，适合把抽象机制落到代码。 | 用 lab 跟踪一次进程状态切换。 |
| 进程、线程、调度 | 同上 | [CS 162](https://cs162.org/) | 另一套操作系统课程入口，用于补充不同讲法与练习。 | 对照课程模型解释同步和调度取舍。 |
| 虚拟内存、地址空间 | [[01-ComputerScience/operating-system/虚拟内存]]、[[01-ComputerScience/operating-system/虚拟地址空间]] | OSTEP | 以虚拟内存概念建立地址空间和映射模型。 | 能逐步说明地址转换与缺页。 |
| 虚拟内存、地址空间 | 同上 | [rCore Tutorial](https://rcore-os.cn/rCore-Tutorial-Book-v3/) | 用 Rust 内核实验观察地址空间实现。 | 验证页表与映射实验，而非停留在示意图。 |
| 虚拟内存、地址空间 | 同上 | [Writing an OS in Rust](https://os.phil-opp.com/) | 另一条小型 OS 实现路线，便于对照内存管理设计。 | 比较抽象模型和实际映射代码。 |
| IO、文件、内核 | [[01-ComputerScience/operating-system/IO]]、[[01-ComputerScience/operating-system/操作系统核心]] | [LearningOS](https://github.com/LearningOS) | OS 教学与实验项目入口，适合查找相关实现。 | 验证系统调用、文件系统或阻塞路径。 |
| IO、文件、内核 | 同上 | [JYY OS](https://jyywiki.cn/OS/2023/index.html) | 操作系统课程讲解与练习入口，适合补机制解释。 | 对照实验追踪一次 I/O 请求。 |

### 4. 网络、高性能、分布式与存储

| 子领域/知识点 | 当前笔记 | 资料 | 介绍与解读 | 关键收获（Takeaway）/建议证据 |
| --- | --- | --- | --- | --- |
| TCP/IP 与网络基础 | [[01-ComputerScience/Network/计算机网络概述]] | 《计算机网络：自顶向下方法》 | 按协议层次建立网络基础模型。 | 用抓包解释一次请求与可靠传输。 |
| TCP/IP 与网络基础 | 同上 | [CS 144](https://cs144.github.io/) | 网络课程与实验入口；上一版主页未能读取，使用前需复核。 | 用 socket 或协议实验验证状态变化。 |
| TCP/IP 与网络基础 | 同上 | [中科大课程视频](https://www.bilibili.com/video/BV1JV411t7ow/) | 网络基础的补充讲解入口，具体视频可用性待复核。 | 把视频概念对应到抓包证据。 |
| 网络服务端 | [[01-ComputerScience/Network/高性能网络]] | 《Unix 网络编程》 | 从 socket API 和网络程序组织切入。 | 实现并测试一个并发 TCP 服务。 |
| 网络服务端 | 同上 | 《Linux 高性能服务器编程》 | 面向 Linux 服务端实现与性能问题。 | 用压测和故障复盘解释服务端设计。 |
| 网络服务端 | 同上 | 《TCP/IP 网络编程》 | 另一条套接字编程教材路线，避免与前两本全量重复。 | 比较不同服务端实现的阻塞与并发行为。 |
| RDMA/DPDK/OVS/驱动 | [[01-ComputerScience/Network/高性能网络]] | RDMA 资料（待指定） | 尚未指定具体来源；应优先补协议与内存注册相关材料。 | 对比 RDMA 与 TCP 的数据路径和约束。 |
| RDMA/DPDK/OVS/驱动 | 同上 | DPDK 资料（待指定） | 尚未指定具体来源；需聚焦用户态报文处理。 | 解释轮询、批处理与 CPU 占用取舍。 |
| RDMA/DPDK/OVS/驱动 | 同上 | OVS 资料（待指定） | 尚未指定具体来源；需聚焦虚拟交换路径。 | 画出报文在虚拟交换机中的流向。 |
| RDMA/DPDK/OVS/驱动 | 同上 | 网卡驱动与 FPGA 网卡资料（待指定） | 两类工程资料尚无独立书目，补充时应进一步拆分。 | 记录协议、拓扑、驱动和流控证据。 |
| 分布式与 Raft | [[02-AISystem/Distributed/Distributed]]；故障模型、复制与共识仍需补齐 | [MIT 6.5840](https://pdos.csail.mit.edu/6.824/schedule.html) | 分布式系统课程与 lab 入口，适合从故障和复制进入一致性。 | 实现 Raft/KV，并用故障注入检验结论。 |
| 数据库与存储 | 当前以待建设子领域为主 | [CMU 15-445](https://15445.courses.cs.cmu.edu/) | 数据库课程入口，用于连接查询、索引、事务与恢复。 | 用 workload 和恢复测试验证存储行为。 |
| 数据库与存储 | 同上 | NVMe/SPDK、纠删码与对象存储资料（待指定） | 当前是多个专题而非具体资料；补充书目时应分别建行。 | 分别验证持久化、冗余与访问接口的边界。 |

### 5. 编译器、并行/GPU、AI 与 SoC

| 子领域/知识点        | 当前笔记                                                                                                                                                    | 资料                                                               | 介绍与解读                      | 关键收获（Takeaway）/建议证据             |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- | -------------------------- | ------------------------------- |
| 编译器基础与 LLVM    | [[02-AISystem/AI-compiler/LLVM]]                                                                         | [北大编译实践](https://pku-minic.github.io/online-doc/)                | 用实践任务串起语言前端到编译过程。          | 完成可测试的解释器或编译器前端。                |
| 编译器基础与 LLVM    | 同上                                                                                                                                                      | [CS143](https://web.stanford.edu/class/cs143/)                   | 编译器课程入口，适合系统学习词法、语法与语义分析。  | 能说明源程序如何进入 IR。                  |
| 编译器基础与 LLVM    | 同上                                                                                                                                                      | [KAIST CS420](https://github.com/kaist-cp/cs420)                 | 另一套编译器课程代码入口，可作实现路线对照。     | 用测试验证一次转换或优化。                   |
| 编译器基础与 LLVM    | 同上                                                                                                                                                      | [LLVM Tutorial](https://llvm.org/docs/tutorial/)                 | LLVM 官方教程入口，用于认识 IR 和工具链。  | 完成最小 IR 生成或 pass 实验。            |
| 编译器基础与 LLVM    | 同上                                                                                                                                                      | 龙书                                                               | 编译原理教材，宜用来补机制与理论，而非替代动手实验。 | 能解释所做实现对应的编译阶段。                 |
| 并行计算与 GPU      | [[01-ComputerScience/Architecture/General-Purpose Graphics Processor Architectures/README\|GPU 体系结构]]                                                                                             | [Stanford CS149](https://gfxcourses.stanford.edu/cs149/fall24)   | 并行计算课程入口，可用于建立任务划分与性能分析框架。 | 写 kernel、验证正确性并记录 profiling 数据。 |
| 并行计算与 GPU      | 同上                                                                                                                                                      | CUDA 资料（待指定）                                                     | 当前仅指技术方向，后续需补具体编程指南或课程。    | 解释线程映射、内存访问与同步成本。               |
| 并行计算与 GPU      | 同上                                                                                                                                                      | FlashAttention 资料（待指定）                                           | 当前只列算法/实现主题，未指定论文或源码版本。    | 分析 IO 减少如何转化为端到端收益。             |
| 并行计算与 GPU      | 同上                                                                                                                                                      | 算子优化资料（待指定）                                                      | 当前只列实践方向，需按具体算子和硬件补来源。     | 保留基线、正确性与性能数据。                  |
| AI 基础与 LLM 工程  | [[02-AISystem/algorithm-and-model/机器学习基础]]；LLM 工程作为后续方向                                                                                                 | [李宏毅 ML](https://speech.ee.ntu.edu.tw/~hylee/ml/2023-spring.php) | 机器学习课程入口，用于补概念和基本方法。       | 做可运行实验并标注数据和限制。                 |
| AI 基础与 LLM 工程  | 同上                                                                                                                                                      | [LLM Cookbook](https://datawhalechina.github.io/llm-cookbook/)   | LLM 工程实践入口，适合在基础建立后选读。     | 记录实现版本、实验设置与可复现结果。              |
| SoC/RISC-V/嵌入式 | [[01-ComputerScience/SoC/SoC]]、[[01-ComputerScience/SoC/ysyx/ysyx]]、[[01-ComputerScience/SoC/riscv/riscv]]、[[01-ComputerScience/SoC/Embedded/嵌入式\|嵌入式]] | AMBA 协议族（待指定）                                                    | 协议主题尚无具体版本与文档链接。           | 在 RTL 或波形中验证一次总线事务。             |
| SoC/RISC-V/嵌入式 | 同上                                                                                                                                                      | NoC 互连架构（待指定）                                                    | 目前是架构主题而非单项资料。             | 描述路由、拥塞与流控的设计边界。                |
| SoC/RISC-V/嵌入式 | 同上                                                                                                                                                      | Chipyard 仓库资料（待指定）                                               | 需补具体仓库、commit 与运行环境。       | 保留仿真配置和测试结果。                    |
| SoC/RISC-V/嵌入式 | 同上                                                                                                                                                      | PCIe 资料（待指定）                                                     | 当前只列接口主题，尚无具体规范或教程。        | 说明事务与系统互连路径。                    |
| SoC/RISC-V/嵌入式 | 同上                                                                                                                                                      | STM32 资料（待指定）                                                    | 需按器件系列选定手册和工具链。            | 用板级实验记录外设行为。                    |
| SoC/RISC-V/嵌入式 | 同上                                                                                                                                                      | PULP 仓库资料（待指定）                                                   | 需补具体项目和版本。                 | 通过仿真或代码定位并行架构机制。                |
| SoC/RISC-V/嵌入式 | 同上                                                                                                                                                      | RVFPGA 仓库资料（待指定）                                                 | 需补具体项目和版本。                 | 用 RTL、波形和测试验证处理器路径。             |

### 6. 综合入口与选择规则

| 用途 | 资料 | 介绍与解读 | 关键收获（Takeaway） |
| --- | --- | --- | --- |
| 综合路线与课程发现 | [JYY Reading List](https://jyywiki.cn/Reading_List.md) | 课程和阅读方向的发现入口；按当前项目需求筛选。 | 确定一个主资料和对应实践，不把清单当进度。 |
| 综合路线与课程发现 | [CS 自学指南](https://csdiy.wiki/) | 综合课程索引，用于比较不同学科路线。 | 找到能力缺口，而非重复学习同类课程。 |
| 综合路线与课程发现 | [HackWay](https://hackway.org/) | 补充性的自学路线入口，历史链接未逐一复核。 | 用具体产出判断是否值得纳入当前阶段。 |
| 综合路线与课程发现 | [LearnCS](https://www.learncs.site/) | 补充性的课程发现入口，历史链接未逐一复核。 | 与主路线对照，避免额外堆积课程。 |
| NJU 系统/程序课程 | [NJU 程序构造](http://www.why.ink:8080/CPL/2023/) | 程序构造课程入口，历史页面可用性待复核。 | 把程序组织概念落实到练习与测试。 |
| NJU 系统/程序课程 | [NJU OS ICS Wiki](https://njuics-wiki.github.io/ics-wiki/) | 系统与程序课程资料发现入口。 | 对照现有 NJU 笔记补缺口和实验。 |

每个项目优先选一个主教材或课程、一个实现或 lab、一个可运行产出；同类资料只在解释不同或项目需要时并列。学习记录应包含触发问题、知识点、现有笔记、所选资料、产出证据和未解决问题，不把阅读链接当作完成。

## 九、学习记录与后续更新

本页尚未汇集可用于判定个人掌握程度的诊断和完成证据；这不表示没有学过已有资料。前文的产出、实验和项目均为学习安排，本轮只重组知识架构与路径，尚未执行学习任务。

| 记录字段 | 应记录的内容 |
| --- | --- |
| 触发问题与模块 | 当前要解释什么现象或解决什么问题，对应哪个知识域／阶段 |
| 起点与资料 | 已具备的前置、仍不清楚的概念、主教材及版本／课程学期 |
| 独立产出 | 习题推导、代码版本、测试或实验结果的实际位置；注明使用过的提示与帮助 |
| 结论与关系 | 核心机制、适用边界、反例，以及它与已知概念的直接连接 |
| 状态与下一步 | 待诊断、补前置、学习中、待验证或达到本轮标准；下一项具体问题 |

学习状态以证据变化更新，主题索引中的“进行中”只描述材料维护情况。新的知识笔记应由实际问题和内容触发，并链接回此处相应模块；阶段安排和资源选择集中在本页维护，避免在多个目录各保存一份互相冲突的总计划。
