# A Formal Analysis of the NVIDIA PTX Memory Consistency Model｜论文精读

Daniel Lustig、Sameer Sahasrabuddhe、Olivier Giroux，ASPLOS 2019，pp. 257–270。本文按论文顺序记录，目前读至 §3.4 Ordering and Synchronization Relations。论文讨论 Volta 发布时期的 PTX 6.0；阅读规范条文时可对照 [[02-AISystem/GPU/ISA/PTX/08-Memory-Consistency-Model|PTX ISA 第 8 章笔记]]，注意区分规范版本。[论文 DOI](https://doi.org/10.1145/3297858.3304043) · [Zotero 全文](zotero://open-pdf/library/items/DP6948PE?page=1)

## 论文概述

在 CUDA C++ 中，生产者可以对一个原子对象做 release store，消费者可以对同一个对象做 acquire load。编译以后，PTX 指令面对的是地址、访存语义和作用域。论文追问的是：**为什么依照一套具体规则完成这次翻译以后，消费者仍然能依赖源程序承诺的结果？** 作者把 PTX 的自然语言规范写成公理，为一种带作用域的 C++ 模型建立到 PTX 的编译映射，并证明按这套规则生成的程序，其所有可观察结果都在源模型允许的范围内。

### 贯穿全文的例子：看到标志之后，能否读取数据？

下面用一个简化的消息发布例子理解论文的问题。生产者和消费者位于同一 GPU 的不同 CTA（thread block），都能访问全局内存。普通整数 `payload` 和 device scope 的原子整数 `ready` 初始都是 0；只有一个生产者，只发布一次，此后不再修改数据。表中两列分别从上往下读，跨列顺序要由同步关系建立。

| 生产者线程 | 消费者线程 |
|---|---|
| ① 写入普通数据：`payload = 42` | ③ 检查标志：`r = ready.load(acquire)` |
| ② 发布数据：`ready.store(1, release)` | ④ 条件读取：`if (r == 1) value = payload` |

消费者可以读到 `ready == 0`，此时它跳过数据读取。若它读到了生产者发布的 `1`，则随后读取 `payload` 必须得到 `42`。这个保证分三段：同一生产者内，写数据先于发布标志；当 acquire 读到了这次 release 写入的值，发布与接收之间建立 *synchronizes-with* 关系；同一消费者内，取得标志又先于读取数据。三段连起来，生产者写数据就 *happens-before* 消费者读数据。这解释了为什么一个原子标志可以用来发布另一个普通对象，也解释了为什么 acquire 本身并不保证一次检查就能等到生产者。

## 摘要｜中英对照

英文按论文摘要的论证顺序重述，中文与每一行的英文对应。原文见 [Zotero，第 1 页](zotero://open-pdf/library/items/DP6948PE?page=1)。

| 主题 | English | 中文 |
|---|---|---|
| 研究对象 | The authors give the first formal analysis of the official memory consistency model for PTX, NVIDIA’s virtual instruction set architecture. | 作者首次对 NVIDIA 官方 PTX 内存一致性模型做形式化分析，研究程序在这层虚拟指令集上可以依赖哪些访存行为。 |
| 模型特点 | PTX combines weak memory ordering with scoped synchronization. It also admits programs with data races, so its rules must describe executions that some GPU models exclude. | PTX 采用弱内存序，提供带作用域的同步，同时容许含有数据竞争的程序。因此模型还需要描述一些其他 GPU 模型直接排除的执行，规则也随之更复杂。 |
| 建模与映射 | The authors formalize the prose specification as axioms and give a compilation mapping from an OpenCL-like, scoped C++ model to PTX. | 作者把自然语言规范转换为公理，并为一种类似 OpenCL、带作用域的 C++ 模型制定编译规则，指定高层同步操作如何翻译成 PTX。 |
| 验证方法 | They test the mapping with Alloy and use Coq to check a proof of its soundness for programs of arbitrary size. | 作者先用 Alloy 在有限规模内搜索反例，再用 Coq 检查证明，为模型涵盖的任意规模程序建立映射正确性。 |
| 结论 | Under the verified mapping, the PTX model studied here can implement the scoped synchronization required by GPU languages such as CUDA. | 在论文验证的编译映射下，这一代 PTX 模型能够承载 CUDA 等 GPU 语言所需的作用域同步语义。 |

## 1. Introduction｜从一次读取，到一条编译正确性定理

### 1.1 一次 load 可以合法地读到什么？

引言开头写道：“A memory consistency model determines the values that can be legally returned by loads from memory.” 句中最重要的词是 *legally*。在一块 GPU 上运行一万次都读到 42，观察到的是具体实现的表现。要判断换一种调度、换一个符合规范的实现以后能否读到 0，就需要内存模型。在发布例子中，可以把问题写得非常具体：是否存在一次合法执行，使消费者既读到了本次发布的标志，又读到了旧数据？这个提问方式直接把正确性变成对一个候选结果的判定。[Zotero，第 1 页](zotero://open-pdf/library/items/DP6948PE?page=1)

### 1.2 为什么需要证明编译映射？

作者先提到较强的 x86-TSO 和较弱的 IBM Power，再转向 C/C++、Java 和 OpenCL。这里涉及两层契约：语言模型告诉程序员共享内存代码可以依赖什么；指令集模型告诉编译器，发出一组指令后，执行端可以产生哪些结果。源语言区分普通访问与同步访问，使编译器可以在保持语言可观察行为的前提下优化普通访存。每个高层同步原语则要翻译为适合目标指令集的操作组合，作者把这套规则称为 *recipe*。

以前面的标志为例，即使目标指令能保证 `ready` 的一次读写具有原子性，只要编译后的消费者仍可能在读到 1 后读出旧 `payload`，翻译就丢失了源程序对**另一个地址**的顺序保证。设 $P$ 为源程序，将源、目标两边可对应的观察结果记为 $\mathrm{Outcomes}$，映射的可靠性（soundness）要求：

$$
\mathrm{Outcomes}_{\mathrm{PTX}}(\mathrm{compile}(P))
\subseteq
\mathrm{Outcomes}_{\mathrm{source}}(P).
$$

子集的方向很重要。源模型允许两种结果，某个目标实现只出现其中一种，仍然满足契约。反过来，只要目标模型多允许一种源模型禁止的结果，就找到了足以推翻该映射的反例。此前已有针对 x86、ARMv7、ARMv8 和 IBM Power 等目标的编译正确性研究；这篇论文把相似的问题带到了具有作用域的 GPU 模型上。

### 1.3 GPU 引入的两个问题：作用域与数据竞争

早期 GPU 面向大量相互独立的并行计算。不同 block 各自处理一块数据时，可以把生产与消费安排到有执行依赖的两个 kernel 中，让后一个 kernel 在前一个完成后开始。当不同 CTA 需要在同一个运行中的 kernel 内交换数据，这个阶段边界就消失了。此时即便两个 CTA 都能寻址同一块 global memory，编程模型仍须回答：接收方什么时候可以相信刚刚读到的数据？Volta 和 PTX 6.0 发布时，NVIDIA 给出了详细的自然语言规范，这构成了论文形式化分析的起点。[Zotero，第 2 页](zotero://open-pdf/library/items/DP6948PE?page=2)

**作用域（scope）规定一次同步可以覆盖哪些参与者。** 在发布例子中，PTX 的 `st.release.gpu` 与 `ld.acquire.gpu` 分别表示带 release、acquire 语义和 GPU 作用域的操作，这里省略了数据类型及操作数。若两端都使用 `.cta`，又位于不同 CTA，即使消费者碰巧读到了 1，也不能由这对操作推出旧数据已被排除。这种设计给了硬件一个优化机会：只在 CTA 内通信的程序，可以表达较小的同步范围，硬件据此限制所需的传播范围。

**数据竞争自由（data race freedom，DRF）决定模型需要解释哪些程序。** 例如在 C++ 中，两个线程对同一个普通对象发生冲突访问，至少一方写入，又缺少所需的 happens-before 关系，就可能构成导致未定义行为的数据竞争。引言指出，PTX 没有像文中对照的 HRF、HSA 模型那样，把含有竞争的程序一概排除；因此作者仍要说明这类执行受到哪些规则约束。分析 CUDA C++ 源码时要先满足源语言要求，底层 PTX 对竞争的处理无法补回源程序缺失的同步。

### 1.4 为什么先用 Alloy 搜反例，再用 Coq 做证明？

作者列出几项现实困难。工业内存模型要兼顾性能、功耗、面积和架构设计空间，规则很难保持简单；经验测试受执行组合数量限制；规范会因设计变化或发现错误而修订；机器检查证明的构造成本很高，既有证明依赖的假设也可能被推翻。针对这些困难，作者让反例搜索和定理证明共用一套形式定义，减少分别手写两个模型所引入的偏差。[Zotero，第 1–2 页](zotero://open-pdf/library/items/DP6948PE?page=2)

| 环节 | 作者做了什么 | 如何理解其证据 |
|---|---|---|
| 自然语言规范 → 公理 | 把文档条文转换为读、写、栅栏等事件之间的关系与约束，并提供逐条推导。 | 可以明确检查一个候选结果违反了哪条规则；从英文到数学定义的解释仍需核查。 |
| 公理与编译规则 → Alloy | 将模型编码为关系约束，在有限规模内搜索违反预期的执行。 | 只要找到一个源模型禁止、PTX 却允许的执行，就能否定映射；有限搜索未找到反例，仍留下更大程序的可能性。 |
| Alloy → Coq | 编写转换器将形式化定义带入 Coq，并构造由机器检查的证明。 | 正确性结论推广至模型涵盖的任意规模程序；某个具体芯片或编译器版本是否遵守规范，仍是实现验证的问题。 |

### 阅读应用：怎样检查通信 kernel 中的发布链？

分析发送方写缓冲区、设置标志、接收方轮询的代码时，可以先写下协议**必须排除的结果**，例如“接收方观察到本轮完成标志，却读到了上一轮的数据”。随后追查谁写数据、谁发布标志、消费者读到了哪一次发布，以及双方作用域是否覆盖彼此。如果一个 warp 写数据、另一个 warp 发信号，还需要找到两个 warp 之间的同步依据。带着这个问题进入论文第 2 节 Background，程序顺序（program order）和读取来源（reads-from）便有了具体用途：它们帮助判断从写入数据到最终消费之间是否存在完整的顺序关系。

## 2. Background｜怎样判定一个读值是否合法？

### 2.1 GPU 编程为什么需要作用域？

图 1 画出了多个 SM 各带 L1、经互连访问 L2 的典型结构。程序把线程组织成 CTA，每个 CTA 在一个 SM 上运行，不同 CTA 可以分布在不同 SM。早期的批量同步（bulk-synchronous）方式很自然：在一个 CTA 内用 barrier 协作，在有依赖的前后两个 kernel 之间交接全局数据。若生产和消费都放进同一个 kernel，两个 CTA 可以拿到同一全局地址，但地址相同本身没有建立发布顺序。论文讨论的 PTX 用 CTA、GPU 和 System 三种 scope 表达通信涉及的参与者，便于硬件将同步成本限制在必要范围。图中的缓存层次提供了设计动机；不能仅凭“两个 SM 共享 L2”推出消费者一定读到新值。Volta 的独立线程调度也提醒我们，同一 warp 中需要相互交接数据的线程应使用相应的显式同步。[Zotero，第 2–3 页，图 1 与 §2.1](zotero://open-pdf/library/items/DP6948PE?page=2)

### 2.2 公理内存模型：先假设读到了什么，再检查能否自洽

假设线程先后读了两次同一个变量。它能否先读到新值，再退回旧值？操作式模型（operational model）给出抽象机器的状态和转移规则，例如写入先进入缓冲区、随后才对外可见，问能否走出这样的结果。公理式模型（axiomatic model）则把一次执行写成一张图：节点是具体发生的读、写和栅栏事件，边表示事件之间的关系。先为每次读指定来源、为同一地址的写指定次序，再用公理筛掉不合法的候选图。一个结果只要有一张合法候选图就可能出现；要证明结果被禁止，所有能产生它的候选图都得被排除。作者选择公理式描述以贴近 PTX 规范，先用更小的 TSO 模型教读者识图。[Zotero，第 3 页，图 2 与 §2.2](zotero://open-pdf/library/items/DP6948PE?page=3)

#### 四种关系如何画在同一张图里？

设地址 x 先由 I 初始化为 0，之后只有一次写 W 将 x 置为 1。某个读线程连续执行 A、B 两次读。假设 A 读到 1，B 读到 0。两个写的值不同，所以每次读的来源都能唯一确定。一般情况下，即使两次写入的数值相同，它们也是不同的事件，候选执行必须指明到底读自哪一次写入。

| 关系 | 方向及含义 | 在这个候选执行中的边 |
|---|---|---|
| po，program order | 同一线程中，一次动态执行里靠前的事件指向靠后的事件。循环先按实际迭代展开。po_loc 进一步要求访问同一地址。 | A → B 同时属于 po 和 po_loc。 |
| rf，reads-from | 写 → 读。记录哪次写提供了这次读返回的值。跨线程的 rf 称为 rfe。 | W → A，I → B。 |
| co，coherence order | 写 → 写。图 2 的 TSO 对每个地址的写分别建立全序。 | I → W。 |
| fr，from-reads | 读 → 写。某次读取值自哪次写，就从该读连向 co 中排在来源写之后的每一次写。 | B 取值自 I，而 I 在 W 前面，因此 B → W。 |

最容易画反的是 fr。公式 $fr = rf^{-1} \mathbin{;} co$ 可以按行走路线读：从读 B 出发，**逆着 rf** 找到来源 I，再**顺着 co** 找到更新的 W，最终画出 B → W。它表达“B 取到一个在 W 之前的版本”。即便从未测量过这两条指令的执行时刻，这条边也能由读值来源推导出来。

#### 图 2 的第一条公理：同一地址的观察能否排成一致的顺序？

$$
\operatorname{acyclic}(rf \cup co \cup fr \cup po_{loc})
$$

并集表示把列出的边放在同一张图里；无环表示从一个节点顺着这些边走，不能再绕回自己。现在检查刚才的假设：W 经 rf 到 A，A 经 po_loc 到 B，B 经 fr 回到 W。三个事件构成环，所以图 2 的 **SC-per-Location** 公理排除了先读 1 再读 0 的结果。若在 W 之后另有一次写把 x 重新置为 0，第二次读就有了新的可选来源，结论也要重新推导。可见模型真正区分的是写事件及其顺序，数值大小没有特殊意义。

```mermaid
flowchart LR
    W["W：写 x = 1"] -->|rf| A["A：第一次读到 1"]
    A -->|po_loc| B["B：第二次读到初始的 0"]
    B -->|fr| W
```

**自测：如果第三个线程在 W 之后又写了一次 0，读到 1、0 仍然必然被禁止吗？** 若 B 取值自这次新的写，便推不出图中的 B → W；观察到相同数字可能对应不同的候选执行。判断时要注明读的是初始的 0，还是后来重新写入的 0。

#### 图 2 的第二条公理：跨地址时，哪些程序顺序仍受保证？

$$
\operatorname{acyclic}(rfe \cup co \cup fr \cup ppo \cup fence)
$$

论文称这条公理为 **Causality**。其中 ppo 是 preserved program order，即该模型在这张图中保留的线程内顺序。TSO 保留 Load→Load、Load→Store、Store→Store；单凭 Store→Load 的程序顺序，不会自动得到一条 ppo 边。同址约束仍由第一条公理检查。图中使用跨线程的 rfe，是因为线程可能从自己的 store buffer 转发取值，在先前的写对外可见之前便读到自己的写。在图 2 的定义中，fence 表示线程内由栅栏或原子读改写所建立的事件对顺序。

用一个教学用的 **Store Buffering** 测试解释两条公理为什么都需要。设 x、y 初始为 0，两线程各写自己的地址，再读对方的地址。考虑候选结果 r0 = r1 = 0。

| 线程 0（从上往下） | 线程 1（从上往下） |
|---|---|
| A：写 x = 1 | C：写 y = 1 |
| B：读 y，得到 r0 | D：读 x，得到 r1 |

若两次都读到初值，就有 B → C 和 D → A 两条 fr 边。如果再加入 A → B 和 C → D，就会得到 A → B → C → D → A 的环。但第一条公理只收入同址的 po，两条线程内边都跨地址；第二条公理只收入 ppo，而这两条恰好都是 Store→Load。于是这个环没有出现在任何一条公理要求无环的图里，TSO 允许双零。抽象的硬件直觉是，两边的写都还在各自的缓冲区里，两边的读就已经取到了对方地址的初值。如果两个线程都在写与读之间加入能约束 Store→Load 的完整栅栏，两条 fence 边补齐了这个环，双零就被排除。这个推导描述模型允许的结果，并未测量某台机器出现它的概率。

#### 哪些概念可以带到后文的 PTX？

论文沿用 po、po_loc、rf 和 fr 的基本定义；PTX 对 co 的处理留到 §3.5.1，且不使用图 2 的 ppo。图 2 的 TSO Causality 是一条无环公理，后文 PTX 的 cause 则是按 PTX 规则构造的关系。读到前文的发布例子时，可以先画 release 写标志指向 acquire 读标志的 rf 边，再检查作用域和访存语义是否足以建立同步。**rf 回答“读到了谁写的值”；同步关系还要回答“这一读一写能为前后的其他访存提供什么保证”。** 只有区分这两个问题，才能解释为什么读到标志位并不总能保证 payload 是新值。

## 3. Formalizing the PTX Memory Model｜从一条指令到一对操作

### 3.1 怎样读一条 PTX 访存指令？

以两个不同 CTA 通过全局内存标志通信为例，假设地址寄存器 `%rd1` 在两个线程中都指向同一个对齐的 32 位标志。下面两行分别属于生产者和消费者。读图 3 时，可以先认动词，再认顺序语义和作用域，最后看访存空间、宽度与操作数。[Zotero，第 4 页，图 3 与表 1](zotero://open-pdf/library/items/DP6948PE?page=4)

```ptx
st.release.gpu.global.u32 [%rd1], 1;     // 生产者发布标志
ld.acquire.gpu.global.u32 %r1, [%rd1];   // 消费者读取标志
```

`.global` 说明标志位于全局内存，`.u32` 表示一次读写 32 位无符号值。`.gpu` 说明同步作用域覆盖同一计算设备上的线程，包括不同 grid 的线程。即使访问同一个 global 地址，程序也可以为指令选择较小的 `.cta` 作用域。作用域描述参与者，不能单靠扩大 scope 建立执行先后，也不能用它使原本不可访问的地址变得可访问。

| 操作或限定符 | 本节要掌握的含义 |
|---|---|
| ld / st | ld 取值，st 写值。图 3 中二者均有 weak 和 relaxed 形式，此外 ld 可以 acquire，st 可以 release。 |
| .weak / .relaxed | 普通弱访存在这里没有显式 scope；relaxed 带 scope，属于 strong operation，但自身没有 acquire 或 release 对周围访存提供的排序语义。 |
| .release / .acquire | 前者用于发布此前的访存，后者用于接收并约束后续访存。是否通过标志成功交接，还取决于作用域和读实际取自哪次写。 |
| atom / red | 原子读改写可把读取旧值、计算、更新作为一个操作；atom 返回原值，red 执行归约而不返回原值。读具体指令时要按其形式确认可用限定符。 |
| fence | 栅栏没有被读写的数据地址。图 3 给出 fence.acq_rel 和 fence.sc 两种形式，均带 scope。栅栏表达访存排序，本身不等待另一个线程到达。 |

这里分析的是 2019 年论文对 PTX 6.0 的抽象。图 3 还列出类型、向量宽度、状态空间、缓存限定符和 volatile 等语法，作者没有把这些维度逐一形式化。

### 3.2 两次访问什么时候重叠？

访问地址带有宽度。若一次 32 位 store 从 0x1000 开始，它覆盖 0x1000–0x1003 四个字节。另一次 16 位 load 从 0x1002 开始，起始地址不同，却读走前一次 store 所覆盖的后两个字节，因此两次访问 overlap。若 load 从 0x1004 开始，两段字节刚好相邻，没有重叠。正式定义解释了为什么要谈字节区间；论文没有完整建模混合宽度访问，所以在后续等宽同址的例子中，可以把 overlap 简化理解为访问同一地址。混合宽度的例子只用于辨认范围，不能用来预测具体读值。[Zotero，第 4 页，§3.2](zotero://open-pdf/library/items/DP6948PE?page=4)

### 3.3 Scope、strength 和 moral strength 分别在判断什么？

Strong 是单个操作的属性。在本文建模的指令中，fence 以及带 relaxed、acquire、release 或 acq_rel 的访存属于 strong。Morally strong 是两个操作之间的关系，须明确是哪一对。按论文的定义，先判断两者是否有线程内程序顺序，或者两者是否均为 strong 且各自的 scope 都包含执行对方操作的线程；此外，若两者都是访存，还要满足 overlap。因此对不同线程的两个访存，检查条件就是：**两端都 strong、作用域双向覆盖、访问重叠**。若其中一个是 fence，就没有两个数据地址可供比较。对同一线程，po 可以满足前半项，不能因此认为两个不同地址的访存满足整条定义。[Zotero，第 4 页，§3.3](zotero://open-pdf/library/items/DP6948PE?page=4)

| 对同一标志的两次访问（不同线程、相同宽度） | 是否 morally strong？ | 原因 |
|---|---|---|
| 同一 CTA，写 release.cta，读 acquire.gpu | 是 | 两端均 strong；各自的范围都包含对方，scope 名称可以不同。 |
| 同一 GPU 的不同 CTA，写 release.cta，读 acquire.gpu | 否 | 消费者的范围够大，但生产者的 CTA 不含消费者。 |
| 同一 GPU 的不同 CTA，写 relaxed.gpu，读 relaxed.gpu | 是 | 满足成对条件；这个结论本身不能为另一个 payload 地址提供 release/acquire 发布保证。 |
| 同一 GPU 的不同 CTA，写 weak，读 acquire.sys | 否 | 消费者扩大范围也无法使另一端的 weak 写变成 strong。 |

论文的 .sys 涵盖该程序中的主机线程及各计算设备上的线程。作者还比较了其他设计：HRF-Direct 要求双方 scope 相同，PTX 只要求相互覆盖；DeNovo 通过不同的缓存一致性与无竞争假设，探索省去显式 scope 的设计。作用域是让程序表达通信范围的一种设计选择。

**为什么 §3.3 最后才定义 data race？** 两次访存重叠且至少一次是写，就是 conflict；这个判定只看访问对象与读写类型。在论文的 PTX 定义中，还要同时满足“两者之间没有任一方向的因果顺序”和“两者不 morally strong”，这对冲突操作才构成 data race。于是上表两次 relaxed.gpu 可以冲突，同时因为满足 morally strong 而不构成这里定义的 data race。对于相冲突且 morally strong 的操作，论文给出 single-copy atomicity 保证：就这两次操作而言，一次完整地在另一次之前或之后发生。它约束同一对象的访问，不会自动替另一个地址建立顺序。竞争访问缺少这项保证，论文提到可能观察到部分完成的操作，同时明确保留混合宽度行为的形式化边界。[Zotero，第 5 页，§3.3 末段](zotero://open-pdf/library/items/DP6948PE?page=5)

回到生产者与消费者：分析 ready 时检查两次标志访存是否 morally strong、读是否取自本次发布；分析 payload 时，需要解释普通数据写和读之间怎样经由标志交接建立因果顺序。这是同一协议中的两对不同操作。用第一对的原子性直接断言第二对的数据可见性，会漏掉协议真正依赖的一步。

### 3.4 Ordering and Synchronization Relations｜从读到标志，到安全读取数据

§3.3 的 single-copy atomicity 讨论一对冲突操作能否被视为完整发生。§3.4 开头的 multi-copy atomicity 讨论另一个维度：同一次写对不同观察线程的可见性。论文中的 PTX 不要求一个写入在同一观察点对所有线程同时可见。因此，A 写了一个值、B 读到了它，并不能单凭这个事实推断 C 已经看到了它。要跨线程传递顺序，图 4 定义三种来源：release/acquire 经由读写交接、CTA 执行屏障、两个 SC 栅栏之间的顺序。[Zotero，第 5 页，图 4–5](zotero://open-pdf/library/items/DP6948PE?page=5)

#### 3.4.1 Release Consistency｜发布、观察、接收

图 5 的两个地址分别记为 x（数据）和 y（标志），初值均为 0，各只有一次后续写。生产者和消费者位于同一 GPU 的不同 CTA。表中每列自上而下按程序顺序执行。

| 生产者 | 消费者 |
|---|---|
| A：普通弱写 x = 1 | C：用 acquire.gpu 读 y |
| B：用 release.gpu 写 y = 1 | D：普通弱读 x |

假设 C 读到 1。由于只有 B 写过这个 1，B → C 有 rf 边。B 和 C 又是同址 strong 操作，且 scope 互相覆盖，因此有直接的 observation（obs）。B 本身承担发布，C 本身承担接收，两端也满足 morally strong，于是 B → C 成立 synchronizes-with（sw）。连接两侧的程序顺序，得到 A 经 po 到 B、经 sw 到 C、经 po 到 D。这样 A 的数据写因果先于 D 的数据读；在图 5 的初始条件下，C 读 1 且 D 读 0 被禁止。如果 C 读到初始的 0，本次执行里就缺少来自 B 的 obs，这对指令也没有完成这次交接。

图 4 把上例推广为三个可拼接的部分。关系式中的分号表示把上一条边的终点接到下一条边的起点，问号表示这一段可以省略，方括号表示在该位置筛选某类事件。

| 部分 | 论文允许的形态 | 怎样读 |
|---|---|---|
| release pattern | release 写 M 本身；release 操作后再对同址 M 做 strong 写；release 侧 fence 后再 strong 写 M | 找到排序的发布端点，再找到真正向外传信的写。两者可以是同一个事件。 |
| observation（obs） | 直接情形是 morally strong 与 rf 的交集；还可经一个或多个原子读改写接力 | 每一跳都要确认取值来源和相应的作用域。原子读改写把自己的读、写两部分接起来，使模型能表达 C/C++ release sequence 所需的传递。 |
| acquire pattern | acquire 读 M 本身；strong 读 M 后再对同址 M 做 acquire；strong 读 M 后再执行 acquire 侧 fence | 从真正收到信号的读，找到排序的接收端点。 |

形式上，这一类 sw 还要求**整条链的发布端点与接收端点**彼此 morally strong。把排序与传信拆开时，要分别检查两个地方：中间传信的写和读能否形成 obs，外层发布和接收端点能否构成 sw。例如两边都使用覆盖彼此的 GPU 作用域时，生产者可以先写数据、执行 fence.acq_rel.gpu、再 relaxed 写标志；消费者 relaxed 读到这次写后，执行 fence.acq_rel.gpu，再读数据。若消费者读到上一轮发布的同一个数值，则这条推理链的来源已经变了。

#### 3.4.2 Barrier Synchronization｜CTA 内由不同线程交接

设同一 CTA 内线程 P 先写 shared memory 中的槽位，线程 Q 要在下一阶段读该槽位。让两者按正确的参与规则参加同一轮 bar.sync：P 的写在自己的 barrier 前，Q 的读在自己的 barrier 后，中间的同步由匹配的 barrier 操作提供。这里无需构造标志地址或寻找 rf 边。论文还给出不对称的配对规则：同一 barrier 上，bar.sync、bar.red 或 bar.arrive 可以作为发出端，与 bar.sync 或 bar.red 接收端同步。bar.arrive 只登记到达，不能据此认为执行它的线程也在该处等待。这个同步的作用范围是 CTA。[Zotero，第 5 页，§3.4.2](zotero://open-pdf/library/items/DP6948PE?page=5)

#### 3.4.3 Fence-SC Order｜为什么两侧的 SC 栅栏能排除双零？

图 6 中，线程 0 写 x = 1，经过栅栏 F0 后读 y；线程 1 写 y = 1，经过栅栏 F1 后读 x。两个地址初始为 0，两道栅栏都是 fence.sc.gpu，且位于同一 GPU，因此彼此 morally strong。模型在运行时给这样的 fence.sc 对确定 sc 顺序。整体是无环偏序，不能假定任意作用域中的所有栅栏都两两可比；这两道栅栏则必须有一方在前。[Zotero，第 6 页，图 6](zotero://open-pdf/library/items/DP6948PE?page=6)

| SC 顺序 | 利用两侧 po 得到的因果路径 | 可排除的读值 |
|---|---|---|
| F0 在 F1 前 | 写 x → F0 → F1 → 读 x | 线程 1 不能读到初始 x = 0。 |
| F1 在 F0 前 | 写 y → F1 → F0 → 读 y | 线程 0 不能读到初始 y = 0。 |

两种顺序穷尽可能，因此双零被禁止；具体是哪边读到 1 则不确定。若改为单纯的 release 写、acquire 读，在双零候选执行中两个读都取自初始化，两边都未观察到对方的发布，便没有上述跨线程顺序。这说明图 5 与图 6 解决的是两种不同的问题：图 5 从“收到发布”推出数据可读，图 6 在“双方都没收到”这个假设下也能推出矛盾。

#### 3.4.4 Causality Order｜把同步扩展到前后的普通访存

图 4 把上述三种同步合并为 sw，再定义：

$$
\mathrm{causebase}=(po^{?}\mathbin{;}sw\mathbin{;}po^{?})^{+}
$$

每一段都至少包含一条 sw，左右可以各接程序顺序；右上角加号表示一段或多段可以连续拼接。图 5 正好是一个完整段。若 B 线程先接收 A 的发布，再发布给 C，两个交接在 B 内按正确的程序顺序连接，A 发布前的写也能沿整条链排到 C 接收后的读之前。这是作者所说的传递与累积性。仅凭同一线程内两条普通指令相邻，不能从这个公式单独推出 causebase。

$$
\mathrm{cause}=\mathrm{causebase}\;\cup\;\bigl(obs\mathbin{;}(\mathrm{causebase}\cup po_{loc})\bigr)
$$

cause 保留已有的 causebase，还允许先走一次 obs，再接 causebase 或同址程序顺序。设 W 写 x，另一线程的 R 通过 obs 读到 W，然后该线程再读一次 x，记为 R′。便可从 W 经 obs 到 R、经 po_loc 到 R′，得到 W → R′ 的 cause 边。若 R′ 改为读另一个地址，这个同址分支就接不上。因此，“观察到标志”后紧接着“读取另一个地址的数据”，需要前面图 5 那样的同步来串联，不能把任意 rf 和任意 po 拼成跨地址的发布保证。[Zotero，第 5–6 页，图 4 与 §3.4.4](zotero://open-pdf/library/items/DP6948PE?page=5)
