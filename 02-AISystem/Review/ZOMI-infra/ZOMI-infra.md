# ZOMI AI Infra

> ZOMI 的 AI 系统课程笔记库：概述、AI 集群、存储通信、训练、推理、算法数据六大模块，加上 AI-sys 与 LLM-infra 两个专题。

这套笔记按课程模块组织，模块编号（0、1、2、4、5、6）保留原始课程顺序，中间跳号对应未整理的章节，不代表内容缺失。建议先读概述，建立 Scaling Law 与系统分层，再按集群 → 通信 → 训练 → 推理的顺序推进；算法数据与 LLM-infra 可以按需插入。

## 课程模块

| 课程模块 | 笔记与阅读顺序 | 进度 |
| --- | --- | --- |
| 0　概述 | [[02-AISystem/Review/ZOMI-infra/0-summary/LLM-infra-概述\|大模型系统概述]]、[[02-AISystem/Review/ZOMI-infra/0-summary/1-scaling-law/pretraining-scaling\|预训练 Scaling Law]] | 进行中 |
| 1　AI 集群 | [[02-AISystem/Review/ZOMI-infra/1-AI-cluster/4-performance/acc-ana\|GPU 与 NPU 精度误差]] | 进行中 |
| 2　存储与通信 | [[02-AISystem/Review/ZOMI-infra/2-store-communication/RDMA-intro\|RDMA 入门]]、[[02-AISystem/Review/ZOMI-infra/2-store-communication/scaleup-and-out\|Scale-up 与 Scale-out]] | 进行中 |
| 2.1　集合通信 | [[02-AISystem/Review/ZOMI-infra/2-store-communication/1-collective-communication/Overview\|原理]]、[[02-AISystem/Review/ZOMI-infra/2-store-communication/1-collective-communication/1-intro\|入门]]、[[02-AISystem/Review/ZOMI-infra/2-store-communication/1-collective-communication/2-cc-overview\|概述]]、[[02-AISystem/Review/ZOMI-infra/2-store-communication/1-collective-communication/3-cc-primitive\|通信原语]] | 进行中 |
| 2.2　通信库 | [[02-AISystem/Review/ZOMI-infra/2-store-communication/2-comm-lib/Overview\|概述]]、[[02-AISystem/Review/ZOMI-infra/2-store-communication/2-comm-lib/MPI\|MPI]]、[[02-AISystem/Review/ZOMI-infra/2-store-communication/2-comm-lib/2-xccl\|XCCL]]、[[02-AISystem/Review/ZOMI-infra/2-store-communication/2-comm-lib/3-NCCL\|NCCL]]、[[02-AISystem/Review/ZOMI-infra/2-store-communication/2-comm-lib/4-NCCL-API\|NCCL API]] | 进行中 |
| 4　分布式训练 | [[02-AISystem/Review/ZOMI-infra/4-train/训练概述\|训练概述]] | 进行中 |
| 4.1　并行训练入门 | [[02-AISystem/Review/ZOMI-infra/4-train/1-parallel-begin/Overview\|分布式并行基础]]、[[02-AISystem/Review/ZOMI-infra/4-train/1-parallel-begin/1.-introduction\|导论]]、[[02-AISystem/Review/ZOMI-infra/4-train/1-parallel-begin/2-single-device\|单设备训练]]、[[02-AISystem/Review/ZOMI-infra/4-train/1-parallel-begin/3-data-parallel\|数据并行]]、[[02-AISystem/Review/ZOMI-infra/4-train/1-parallel-begin/4-data-parallel-implementation\|数据并行实现]] | 进行中 |
| 4.2　并行训练进阶 | [[02-AISystem/Review/ZOMI-infra/4-train/2-parallel-adv/1-DeepSpeed\|DeepSpeed]]、[[02-AISystem/Review/ZOMI-infra/4-train/2-parallel-adv/5-zero\|ZeRO]]、[[02-AISystem/Review/ZOMI-infra/4-train/2-parallel-adv/10-pipeline\|流水线并行]] | 进行中 |
| 5　推理 | [[02-AISystem/Review/ZOMI-infra/5-inference/Overview\|大模型推理概述]]、[[02-AISystem/Review/ZOMI-infra/5-inference/1-foundation/Overview\|推理基本概念]]、[[02-AISystem/Acceleration/kv-cache\|KV Cache 与 Paged Attention（起步）]] | 进行中 |
| 6　算法与数据 | [[02-AISystem/Review/ZOMI-infra/6-algorithm-data/Overview\|算法与数据概述]] | 进行中 |
| 6.1　模型基础 | [[02-AISystem/Review/ZOMI-infra/6-algorithm-data/1-basic/LLM\|LLM]]、[[02-AISystem/Review/ZOMI-infra/6-algorithm-data/1-basic/Transformer\|Transformer]]、[[02-AISystem/Review/ZOMI-infra/6-algorithm-data/1-basic/5-gqamla\|注意力变种]] | 进行中 |
| 6.2　混合专家 | [[02-AISystem/Review/ZOMI-infra/6-algorithm-data/2-MoE/Overview\|MoE 概述]]、[[02-AISystem/Review/ZOMI-infra/6-algorithm-data/2-MoE/1-MoE-introduction\|MoE 介绍]]、[[02-AISystem/Review/ZOMI-infra/6-algorithm-data/2-MoE/2-MoE-history\|发展历史]] | 进行中 |
| 6.3　DeepSeek | [[02-AISystem/Review/ZOMI-infra/6-algorithm-data/DeepSeek/4-DeepEP\|DeepEP 与 MoE 通信优化]] | 进行中 |

## 专题

- AI-sys 专题包括[[02-AISystem/Review/ZOMI-infra/AI-sys/1|课程介绍]]、[[02-AISystem/Review/ZOMI-infra/AI-sys/AI-system|AI 系统课程比较]]。
- LLM 基础设施按原课程顺序阅读[[02-AISystem/Review/ZOMI-infra/LLM-infra/00概述|00 概述]]、[[02-AISystem/Review/ZOMI-infra/LLM-infra/01计算集群|01 计算集群]]、[[02-AISystem/Review/ZOMI-infra/LLM-infra/04分布式训练|04 分布式训练]]、[[02-AISystem/Review/ZOMI-infra/LLM-infra/06大模型算法与数据|06 大模型算法与数据]]。

## 相关笔记

- [[02-AISystem/Review/ZOMI-infra/ZOMI-AI-infra|ZOMI AI infra 课程总览]]：课程整体框架
- [[02-AISystem/Review/ZOMI-infra/系统概述en|系统概述（英文）]]：系统分层与术语对照
- [[02-AISystem/AI-sys-review|AI System 知识体系与项目导航]]：上层体系入口
- [[02-AISystem/Review/Machine-Learning-Systems-Vol2/00-全书导读与章节索引|Machine Learning Systems at Scale 全书导读]]：另一套规模化系统视角，可与本课程对照
- [[02-AISystem/Distributed/Distributed|分布式]]：实现层笔记，可对照[[02-AISystem/Distributed/Distributed#NCCL|NCCL]]和[[02-AISystem/Distributed/Distributed#并行策略|并行策略]]，后续主题包括 AI 芯片内互联和大模型集群互联。
- [[02-AISystem/algorithm-and-model/Model/LLM模型算法|模型结构]]与[[02-AISystem/Acceleration/Acceleration|推理加速]]可配合算法和推理模块阅读。
