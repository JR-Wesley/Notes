# 第 19 章　Windows 7

[阅读目录](README.md) · Chapter 19 Windows 7 · [本章原文，第 829 页](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=853)

Windows 7 怎样在相同的内核基础上提供对象管理、虚拟内存、文件、网络和用户会话？阅读时可以从应用调用向下追踪到执行体、内核与硬件抽象层，再回到 Win32 程序员实际看到的接口。

## 19.1 历史沿革（[原书 829–831](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=853)）

微软与 IBM 合作的 **OS/2 操作系统（OS/2 operating system）** 最初以单处理器 Intel 80286 为目标。1988 年启动的 NT 项目希望跨处理器体系结构工作，并为不止一种应用接口提供运行环境。随着 Windows 应用普及，主要接口由原计划的 OS/2 API 转为 32 位 Win32 API。NT 以公共内核服务支撑不同的用户态环境子系统，使一种应用接口可以演进而尽量少影响另一种。到 Windows 7 时 Win32 已成主流，部分版本仍可提供 POSIX 子系统；先前的 OS/2 子系统已在 XP 中移除。

版本演化反映了性能、兼容性和故障隔离之间的取舍。NT 4.0 把部分窗口与图形操作放入内核态，缩短了调用路径，也让其中的缺陷更容易影响整机。Windows 2000 加入 Active Directory、即插即用和分布式文件系统等能力；**Windows XP** 将 NT 桌面同时面向企业应用与原来的 Windows 95/98 消费应用，扩大了兼容范围。Vista 把桌面合成交给用户态的 **桌面窗口管理器（desktop window manager，DWM）**，图形栈仍有内核组件。针对 Vista 遇到的响应速度和兼容性问题，2009 年发布的 **Windows 7** 减少了 DWM 的内存开销，并加强与硬件、应用厂商的协同测试。**执行追踪（execution tracing）** 记录场景中各事件的先后，使开发者在一次操作变慢或失败后，可以从实际发生的事件寻找原因。

Windows 7 与同期服务器版本共享大量核心组件，但使用场景和可用功能有所不同。终端服务可以承载独立用户会话，桌面的快速用户切换允许键盘、鼠标和显示器转给另一会话，原用户无须注销。64 位化则扩展了进程可用的虚拟地址空间和整机可管理的物理内存。借助 AMD64 对 IA-32 的兼容支持，同一 64 位系统中可以并行运行 32 位和 64 位应用进程。教材随后讨论的共同基础，是这些界面、会话与版本差异下面的 NT 内核机制。

## 19.2 设计原则（[原书 831–838](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=855)）

**安全与可靠性。** Windows 7 用 **访问控制表（access-control lists，ACLs）** 规定哪些主体可以对文件、注册表项和内核对象执行哪些操作；**完整性级别（integrity levels）** 进一步限制低完整性进程改写较高完整性对象，即使其 ACL 原本允许写入。**地址空间布局随机化（address-space layout randomization，ASLR）** 降低地址布局的可预测性，数据执行保护可以把合适的栈页和堆页标为不可执行。BitLocker 保护静态存储内容，**数字签名（digital signature）** 和 **代码完整性（code integrity）** 机制用于验证受信发布者与文件是否被改动。不同手段分别约束身份授权、进程写入范围、内存执行和磁盘内容。

可靠性还取决于缺陷是否会越过故障边界。把 DWM、部分音频栈和适合的驱动移入用户态，可以缩小组件出错的影响范围。代码分析、压力测试、驱动验证和 **模糊测试（fuzzing）** 帮助在发布前发现异常输入处理或对象生命周期错误。启动时内存诊断可以辨别硬件导致的间歇性故障；Windows 7 的容错堆依据应用崩溃记录调整后续运行方式，缓解某些常见堆错误。经用户同意收集的崩溃和挂起数据，也使开发者能从大量机器中发现单次测试难以稳定重现的故障。

**应用兼容性。** 旧应用可能依赖 API 的具体行为、使用特定位宽的调用约定，或者直接检查系统版本。Windows 在应用与 Win32 接口之间加入兼容层，按需适应旧行为。调用转换层（thunking）在支持的版本和位宽组合中转换参数与调用接口，例如让 32 位应用在 64 位 Windows 上调用系统服务。部分版本还提供 POSIX 环境供兼容源程序重新编译，以及运行 Windows XP 的虚拟机以保留更完整的旧运行环境。选择哪种方式，取决于程序依赖的是调用表示、API 语义，还是整套旧系统。

**性能与并行。** 桌面负载常在等待 I/O，服务器或大型多处理器则可能受 CPU、锁争用和缓存行传递限制。NT 通过异步 I/O、文件缓存、优先级抢占式线程调度与对称多处理改善响应。早期 **本地过程调用（local procedure call，LPC）** 可在同步请求唤醒服务线程时暂时提高其优先级，缩短调用者的等待，后续的 ALPC 进一步改进了本地通信。每处理器数据、适合 **非一致内存访问（NUMA）** 的布局，以及更细的锁减少了共享热点。Windows 7 以 **处理器组（processor groups）** 突破旧式单个处理器位掩码的表达限制，又把调度等待队列的一把全局锁拆为各对象自己的锁，使独立对象上的唤醒可以并行。教材中的 **用户态调度（user-mode scheduling，UMS）** 为运行时安排任务提供支持，DirectCompute 则允许将适合数据并行的 **计算内核（computational kernels）** 交给 GPU 的 **SIMD** 硬件。

**可扩展性与可移植性。** **可扩展性（extensibility）** 关注系统如何纳入新功能：内核态执行体提供共同服务，用户态 **环境子系统（environmental subsystems）** 在其上实现兼容接口，可装入驱动让文件系统、设备或网络类型在运行中接入，跨机服务可用 **远程过程调用（RPC）**。**可移植性（portability）** 关注更换硬件需要修改什么。大部分代码用 C/C++ 编写，把处理器指令和页表格式等特殊性集中在较小区域；同一处理器架构下，不同 **芯片组（chipset）** 的中断等差异则由 **硬件抽象层（hardware-abstraction layer，HAL）** 封装。更换 HAL 可以复用适配同一 CPU 的内核和驱动二进制；更换指令集仍需要移植体系结构相关代码并重新编译。

**国际化、能效与动态设备。** **国家语言支持（national-language support，NLS）** 按地区规则处理日期、货币与字符串比较；Unicode 和可替换语言资源使应用逻辑与界面文字可以分别维护。节能既依赖睡眠、休眠和处理器低功耗状态，也依赖足够长的连续空闲时间，因此 Windows 7 合并软件定时器事件、跳过无须处理的时钟节拍，并在轻载时停放部分处理器核心。即插即用机制则应对运行中接入或移除设备的情形，系统识别设备、匹配并装载驱动，再在移除时释放相关资源，使其他服务能继续运行。

## 19.3 系统组件（[原书 838–862](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=862)）

Windows 7 将硬件抽象层、内核与执行体放在内核态，把提供不同应用运行环境的环境子系统，以及承担登录认证等任务的 **保护子系统（protection subsystems）** 放在用户态。图 19.1 的分层可以用一次文件读取来理解。应用拿着句柄提出请求，执行体处理命名、访问检查、缓存和驱动分派，内核让线程在需要时等待，并在设备中断后重新调度它。与芯片组有关的中断、总线和内存映射细节则交给硬件抽象层。

### 硬件抽象层与内核分派（19.3.1–19.3.2，pp. 838–844）

硬件抽象层（HAL）向内核、执行体和驱动提供访存映射、总线配置与 DMA 设置等接口。在同一 CPU 架构下，驱动可以借助这些接口跨不同芯片组工作，同时仍可直接访问已经映射好的设备寄存器。内核在此之上负责低层处理器同步、线程调度、中断与异常处理，以及用户态和内核态的切换。内核采用统一的 **对象类型（object type）** 描述属性与操作，每个具体 **对象（object）** 保存自己的状态。

内核分派器以线程为调度单位。就绪线程按优先级排队，选择某个处理器的下一线程时还要检查处理器亲和性。被选中的线程先进入待运行态（standby），取得 CPU 后才进入运行态（running）。等待事件的线程处于 waiting，已经具备运行条件但仍缺少内核栈等资源的线程处于 transition。可变优先级范围是 1–15，实时范围是 16–31。交互线程从等待中恢复时可以获得临时提升，而用尽时间片的可变优先级线程会逐步回落至基础优先级。这个选择有利于键盘响应和 I/O 利用率。高优先级线程仍可能被中断处理推迟，因此实时优先级本身无法给出硬实时截止期限保证。教材还说明，从 Vista 起，系统可用硬件 **时间戳计数器（timestamp counter，TSC）** 改进 CPU 用量记账。

**分派器对象（dispatcher objects）** 把等待表达为对象状态变化。通知事件可以唤醒所有等待者，同步事件只唤醒一个。信号量限制可同时取得资源的线程数，带所有权的同步对象协调互斥，线程或进程对象在执行结束时进入有信号状态，因此等待一个程序退出也能沿用同一机制。应用可等待已打开的对象句柄，内核则可把线程从运行队列移开，直到对象满足等待条件。

| 事件或处理方式 | 执行位置与主要约束 |
| --- | --- |
| **中断服务例程（interrupt service routine，ISR）** | 立即处理设备中断的紧急部分。中断对象把来源与处理例程关联起来，每个处理器有自己的 **中断分派表（interrupt-dispatch table，IDT）** 和当前中断请求级别（IRQL）。提高某核的 IRQL 会暂缓该核同级和低级中断。 |
| **延迟过程调用（deferred procedure call，DPC）** | ISR 可以把余下的短工作推迟到低于设备中断、高于普通线程的级别。DPC 面向处理器，不依赖发起请求的进程上下文，执行期间不能等待可分派对象或引发缺页。耗时、可阻塞的工作可再交给工作线程。 |
| **异步过程调用（asynchronous procedure call，APC）** | 排入指定线程，在它的上下文内执行，可用于启动线程或通知异步 I/O 完成。普通用户态 APC 需要目标线程进入可警醒（alertable）等待。 |
| 同步异常与模式切换 | 缺页、非法指令或算术异常等陷入内核。复杂异常由 **异常分派器（exception dispatcher）** 记录原因并寻找处理者。用户态可给调试器、应用处理例程及环境子系统处理机会，仍无法处理时终止进程。内核态异常若无人处理，可能导致系统停止。系统调用则在受控入口切换至内核栈，服务完成后返回原用户执行点。Windows 7 的用户态调度还允许线程主动让出执行权。 |

### 执行体中的对象、内存与进程（19.3.3.1–19.3.3.4，pp. 844–855）

**对象管理器（object manager）** 统一处理命名、打开、配额与生存期。用户程序保存的 **句柄（handle）** 是本进程 **句柄表（handle table）** 中的引用，内核也可以持有带计数的指针。对象即使失去最后一个用户句柄，只要内核仍在使用，相关存储就不能回收。进程可创建或打开对象，也可继承或取得复制的句柄。以打开 `C:\foo\bar.doc` 为例，对象管理器先在系统命名空间中把盘符这个符号链接解析到卷设备，再把剩余路径交给该设备类型的解析过程和文件系统。文件系统建立本次打开的文件对象，访问检查成功后，调用者获得相应句柄。文件名指向的持久文件、维护此次打开状态的文件对象，以及进程用来引用它的句柄，因而承担三种不同职责。

**虚拟内存管理器（virtual memory manager）** 分别管理虚拟地址范围、提交量和物理页。保留（reserve）先在进程地址空间中圈出范围，提交（commit）要求系统为以后使用的内容提供后备容量，页面可以等首次访问才实际取得页框。私有页可以按需清零、换到 **分页文件（paging files）**，文件映射页则可从原文件取得。多个进程通过同一个 **节对象（section object）** 为同一份存储建立各自的 **视图（view）**，每个视图可以只覆盖文件的一部分。写时复制允许首次写入前共享物理页，保护页则可帮助发现栈越界。教材所述 IA-32 常见配置的每进程虚拟空间为 4 GiB，其中默认高 2 GiB 大部分用于内核。同一内核地址范围仍可依进程映射不同的页表自映射、工作集信息或会话数据。

图 19.3 描述的是采用 8 字节页表项的 IA-32 分页布局。对 4 KiB 页，32 位虚拟地址分成 $2+9+9+12$ 位，先选顶层入口，再依次选页目录项、页表项，最后与页内偏移组合成物理地址。AMD64 的教材例子使用四级索引，布局为 $9+9+9+9+12$ 位。**页表自映射（page table self-map）** 让内核通过一组约定的虚拟地址访问当前进程的页表。TLB 缓存近期转换，大页能用一个表项覆盖更大范围，但需要足够大的连续物理内存，也容易浪费页内空间。原书 p. 849 在说明 64 GiB 物理内存时将 24 位写作物理地址位数。按同页的 4 KiB 页核算，24 位对应页框号，加 12 位页内偏移共 36 位物理地址。

一个虚拟页还没有有效页表项时，内核可从 **虚拟地址描述符（virtual address descriptors，VADs）** 组成的范围树获知这段地址的用途、允许访问的方式与后备对象，按需创建页表并调入或生成内容。**页框号数据库（page frame number，PFN database）** 则为每个物理页记录状态和引用。有效页属于工作集，修改页需先写回才能用于其他内容，待命页已有磁盘副本，可在被重新分配前快速恢复。其余状态区分空闲、已清零、正在调入和已损坏。系统在内存压力下参考页表访问位估计工作集内各页的最近使用情况，优先修剪较冷的页，并利用 **局部性（locality）** 预读邻页。Windows 7 为文件缓存、内核堆等类别维护不同工作集，使它们能够使用不同的修剪策略。

进程管理器创建进程、线程和 **作业对象（job objects）**。作业可对一组进程施加 CPU、工作集或处理器亲和性约束，实际选择下一个运行线程仍由内核分派器完成。Win32 创建进程时取得新的进程对象和首线程对象，系统借助 APC 启动用户态映像加载器。内核工作线程有时需要临时附着到发起者的地址空间以访问其页表或写回 I/O 状态，这种 **线程附着（thread attach）** 改变的是可访问的地址上下文。服务器代表客户访问文件时使用的 **模拟（impersonation）** 则使该线程以客户的 **安全令牌（security token）** 接受权限检查，改变的是本次操作所代表的身份。

客户和服务端可以通过 RPC 通信，同机调用可用高级本地过程调用（ALPC）承载消息。服务公布连接端口，建立连接后双方使用私有通信端口。小消息可以复制经过端口队列，大消息可以在共享节中传送而只通过端口说明位置和长度，特定场景还可通过受同步控制的跨进程数据访问减少复制。多个服务可在 `svchost.exe` 中共享宿主进程和线程池，窗口管理器则另以共享节、成对事件和专用线程协调端点。

### 从文件读取到访问检查（19.3.3.5–19.3.3.7，pp. 855–858）

**I/O 管理器（I/O manager）** 把文件系统、网络和设备请求包装成 **I/O 请求包（I/O request packet，IRP）**，沿目标设备的驱动栈传递。**驱动对象（driver object）** 代表驱动程序，栈中的 **设备对象（device object）** 代表它服务的设备实例。一个驱动可以处理请求、交给下一层或报告完成。**过滤驱动（filter drivers）** 在指定层拦截并扩充处理，例如卷镜像或文件扫描。**端口驱动（port driver）** 复用同类设备的公共逻辑，**微端口驱动（miniport driver）** 补足特定硬件操作。WDM 规定栈、取消、电源与设备事件的协作，KMDF 和 UMDF 在此基础上简化驱动编写，适合移入用户态的驱动也因此可以缩小故障影响范围。I/O 本身可以异步推进，同步接口通过显式等待构成。事件、APC、状态更新和完成端口都能传达结果，实际完成操作的执行上下文可以和发起者不同。

图 19.6 给出可缓存文件读取的完整路径。**缓存管理器（cache manager）** 按文件及偏移在内核地址空间建立视图，教材中的视图以 256 KiB 为单位，由 **虚拟地址控制块（virtual address control block，VACB）** 记录位置和使用情况。文件系统先请求从映射区复制数据，目标页已驻留时可直接满足读取。若复制触发缺页，虚拟内存管理器发出绕过文件缓存的分页读取，把磁盘内容读入为缓存分配的页，再完成原始读取。修改文件系统元数据时，**固定（pinning）** 可暂时锁住对应页框。在线性访问中，预读取可以提前调入下一批页。普通写操作可先弄脏缓存页，再由后台线程批量刷盘，因此调用返回与数据到达持久介质是两个时刻。缓存压力过大时，系统还会限制新的写入，为后台刷盘腾出时间。

**安全引用监视器（security reference monitor，SRM）** 在打开被保护对象时，把请求的权利与主体令牌、对象访问控制表一起核对，并按审计策略记录相关事件。令牌携带用户及组的安全标识符、特权和完整性级别。备份、恢复等操作可能要求专门特权，受限令牌可进一步缩小可用权限，完整性策略还可阻止低完整性进程写入较高完整性对象。

### 设备、配置与启动（19.3.3.8–19.3.3.11，pp. 859–862）

**即插即用（plug-and-play，PnP）管理器** 从总线驱动枚举设备，加载匹配驱动，协调中断与 I/O 内存范围，再发出启动请求。重配前先查询能否停止，待未完成操作收尾、后续操作被挡住后，才停止设备并重新分配资源。安全弹出与意外拔除因此需要不同通知。Windows 7 的 **服务控制管理器（service control manager，SCM）** 还能用设备到达事件触发服务启动。**电源管理器（power manager）** 根据负载协调处理器和设备的性能与能耗，并把电源状态变化通知有关组件。睡眠保留内存供电以加快恢复，休眠先把运行状态写入磁盘，耗时更多，但断电后仍能恢复。

**注册表（registry）** 由多个 **配置单元（hives）** 组成，以层次化的键和有类型的值保存系统、软件、用户与安全配置。线程可订阅变更通知。**系统配置单元（system hive）** 在启动早期即须可读，这也是配置管理器位于执行体的原因。安装驱动等重大变更之前可建立 **系统还原点（system restore point）**。**内核事务管理器（kernel transaction manager，KTM）** 可将相关配置修改纳入一组事务，降低只更新一部分的风险。即使事务完整提交，一组不合适的配置仍可能让系统无法工作，因而还原点仍有用途。

按书中的 Windows 7 启动路径，固件先完成 **上电自检（power-on self-test，POST）**、设备初始化和 **ACPI** 描述，随后将控制交给 `bootmgr`。从休眠恢复时，`winresume` 还原内存映像。冷启动时，`winload` 加载 HAL、内核、引导所需驱动及系统配置单元，再进入内核。内核创建承载工作线程的 System 进程和首个用户态会话管理器 SMSS。SMSS 设置分页文件并建立会话；会话 0 的 WININIT 启动认证及系统服务，交互会话由 WINLOGON 组织登录，成功后启动用户桌面。教材还指出，系统可以根据以往的启动访问模式预读文件，减少启动时等待磁盘 I/O 的时间。

## 19.4 终端服务与快速用户切换（[原书 862–863](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=886)）

Windows 把交互环境组织成 **会话（session）**。每位以图形界面登录的用户有自己的桌面环境与应用进程，一台机器可以维持多个会话，而连接本机的显示器、键盘和鼠标组成一个控制台，同一时刻只能交给一个会话。快速用户切换改变的是当前连接到控制台的会话。上一位用户可以保持登录，未关闭的程序仍留在原会话中。Windows 7 增加了对 **多点触控硬件（multi-touch hardware）** 的支持，输入方式扩展与会话隔离是两个独立维度。

终端服务也能把远端会话的画面和输入连接到本机窗口，形成 **远程桌面（remote desktop）**。在教材的企业 **瘦客户机（thin-client）** 场景里，应用与数据集中在终端服务器，本地设备负责交互。服务器版可以承载多个远端用户会话，这与本机控制台一次只连接一个会话相容。**远程协助（remote assistance）** 处理另一种需求：经用户邀请，帮助者进入同一交互会话观察操作，获准后可控制桌面。

## 19.5 文件系统（[原书 863–869](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=887)）

NTFS 把卷作为管理边界，以 **簇（cluster）** 为分配单位。格式化时确定每簇所含扇区数，簇越大，记录大文件所需的分配项通常越少，小文件末尾的内部碎片却可能增多。**逻辑簇号（logical cluster number，LCN）** 乘以簇大小得到卷内字节偏移；卷跨多盘时，卷管理层须再把该偏移换成成员盘和盘内位置。与为可移植性而采用的 FAT 格式相比，NTFS 可以按文件记录访问控制列表。

**主文件表（master file table，MFT）** 描述卷上的文件。文件由有类型的 **属性（attributes）** 组成，通常的文件内容属于未命名数据流，同一文件还可带命名数据流。小属性常驻 MFT 记录，大属性存放在卷上的一段或多段连续 **区段（extents）** 中。记录放不下全部属性或映射时，**基础文件记录（base file record）** 指向额外记录。64 位 **文件引用（file reference）** 包含 48 位记录号和 16 位序列号；同一位置被重新分配时序列号变化，旧引用因此不会无声地指向新文件。目录用 **B+ 树（B+ tree）** 按名字索引，目录项缓存大小和时间等常用属性，列目录时可减少逐个读取 MFT 的开销。MFT、卷位图、坏簇记录、日志等元数据本身也组织为文件，因而能复用文件缓存。

| 机制 | 解决的问题与保证范围 |
| --- | --- |
| 元数据恢复与安全检查 | 更新目录、分配信息等结构前先在 **日志文件（log file）** 中记下重做与撤销信息，提交记录和检查点供崩溃后恢复一致的元数据。最近写入的普通用户数据仍可能丢失。文件通过安全描述符关联所有者和 ACL，多个文件可复用相同描述符；逐级执行目录遍历检查时，单靠路径前缀缓存无法替代祖先目录的授权判断。 |
| 卷级布局与故障处理 | **卷集（volume set）** 串接分区扩大容量，**条带集（stripe set）** 将数据分布到不同磁盘以提高并行带宽。镜像或带校验的条带才提供相应冗余。**备用扇区替换（sector sparing）** 由驱动器以备用位置替代故障扇区，**簇重映射（cluster remapping）** 则由 NTFS 修改文件映射并登记坏簇。若原内容已经无法读取，恢复内容还需镜像或校验等额外信息。 |
| 压缩与稀疏分配 | 原书的 **压缩单位（compression unit）** 含 16 簇，压缩后占用更少簇才值得保存压缩形式。稀疏文件中从未写入的空洞可以不分配簇，读时向调用者返回零。 |
| 名字与链接 | 挂载点把其他卷接入目录树；符号链接可按路径指向文件或目录，也可跨卷或暂时悬空。**硬链接（hard links）** 使同一卷内多个目录项引用同一个文件。 |
| 更改日志与卷影副本 | 更改日志帮助索引和复制服务找出哪些文件发生变化。卷影副本以写时复制保留某一时刻的内容，适合备份与检索历史版本。若需要应用级一致性，还需应用配合，将自己的数据推进到可以安全恢复的状态。 |

## 19.6 网络（[原书 869–874](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=893)）

书中用两层可替换接口解释同一台 Windows 主机如何支持不同网卡、传输协议和网络服务。**网络设备接口规范（NDIS）** 分隔网卡驱动与上层协议，使多种网卡可承载相同协议。**传输驱动接口（TDI）** 是本章介绍的历史接口，使更高层组件能使用面向连接或无连接的传输。协议各自解决不同层次的问题：TCP/IP 提供跨平台互联网通信，Vista 一代已在同一协议栈支持 IPv4 与 IPv6；**服务器消息块（SMB）** 把文件、打印及相关请求送到服务器，**CIFS** 是 SMB 的历史版本；HTTP 也可承载 RPC，WebDAV 则借助 HTTP 和本地缓存支持远程文档读写。书中的 **PPTP** 是当时远程访问和 VPN 的隧道协议案例。

沿一次远程打开文件最容易看清分层。应用把 **UNC 名称（uniform naming convention）** 如 `\\server\share\file` 传给通常的文件 I/O 接口，I/O 管理器生成请求包。**多 UNC 提供程序（MUP）** 查找能处理该路径的 **重定向器（redirector）**，并缓存路由选择。客户侧重定向器把请求封装发往服务器，服务端驱动再转交当地文件系统和设备驱动，数据按反向路径返回。因此，应用可以沿用本地文件 API，实际执行仍涉及网络和远端存储。**分布式文件系统（DFS）** 进一步提供跨多台文件服务器的统一名字空间。漫游配置保存用户设置，**文件夹重定向（folder redirection）** 让用户文档位于服务器，**客户端缓存（client-side caching，CSC）** 则允许断网期间使用本地副本，重新联网后再同步修改。

进程也可以通过网络请求服务。**命名管道（named pipes）** 通过类似文件的接口访问，沿用相应的对象安全检查，可经 SMB 跨机通信。RPC 的客户存根把参数 **编组（marshaling）** 成规定格式，服务端解包执行再返回结果，MIDL 描述接口并生成所需存根信息。**组件对象模型（COM）** 定义组件通过哪些接口相互调用，分布式扩展 DCOM 借助 RPC 跨机传递调用。更高一层的 Windows 域管理共享账户和安全策略，借助 Kerberos 认证并在相关域之间建立信任。**活动目录（Active Directory）** 提供基于 **LDAP** 的目录服务，保存域拓扑、用户和组等信息，**组策略（Windows group policy）** 让管理员集中部署配置。域控制器提供身份与组信息，最终能否访问某一资源还取决于该资源的安全策略。

## 19.7 程序员接口（[原书 874–883](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=898)）

**Win32 API** 把内核对象呈现为进程句柄。创建或打开对象得到一个属于本进程的句柄，`CloseHandle()` 释放这项引用；释放最后一个句柄后，仍要考虑系统是否持有其他引用再判断对象能否销毁。跨进程共享有三条路径：父进程创建可继承句柄并在创建子进程时允许继承，两个进程按同一名字打开对象，或者用 `DuplicateHandle()` 将引用复制到目标进程的句柄表。采用名字要处理命名冲突，采用复制要有足够访问权并告知接收者其有效句柄。两个进程各自句柄表里的同一个数值，本身不能证明底层对象相同。

**进程（process）** 容纳地址空间、资源和至少一个 **线程（thread）**，实际可由内核调度的是线程。`CreateProcess()` 建立新进程和初始线程，额外的线程有各自的栈。就书中的模型而言，进程优先级类与线程在类内的相对优先级共同决定基础优先级，内核还可动态提升可变优先级类中的线程。交互响应也可通过延长前台进程的调度量子改善，这与调高线程优先级是两个不同动作。挂起和恢复按计数配对，挂起两次的线程需恢复两次才能重新取得调度资格。

多个线程可以等待互斥量、信号量等可等待对象。进程内部的 **临界区对象（critical section object）** 在无竞争时可走用户态快速路径，出现持续竞争才需要内核协助等待。**轻量读写锁（SRW locks）** 允许共享读或独占写，**条件变量（condition variables）** 使线程能在条件暂不满足时释放关联锁并等待。大量短作业可交给线程池复用工作线程，定时器、可等待句柄和 I/O 完成回调也能共享一组执行者，减少为每个事件单独保留线程及其栈的成本。

**纤程（fiber）** 由用户态调度器协作切换，必须主动让出承载线程；该线程在内核阻塞时，同一线程上的其他纤程也失去执行机会。纤程共享承载线程的 **线程环境块（TEB）**，依赖其中每线程状态的 API 还可能遇到干扰。书中的 Windows 7 用户模式调度（UMS）为用户线程保留对应的 TEB 和内核执行上下文。某个内核执行上下文阻塞后，系统可回到用户调度器选择另一个可运行者；原操作完成时，通过完成列表告知调度器。Visual Studio 2010 的 ConcRT 是在此类机制上提供任务执行与调度的运行时案例。

对网络，**Winsock** 提供与 UNIX 套接字相近的接口，并通过服务提供者接口适配协议，支持异步操作与通知。对窗口消息，`PostMessage()` 入队后返回，发送者此时无法断定接收者已处理；同步的 `SendMessage()` 则等待目标窗口过程处理。跨进程传送数据时不能假设发送者的指针在接收者进程有效，教材用 `WM_COPYDATA` 说明由系统复制数据的做法。GUI 线程若长时间不取出并处理事件，界面即使仍在计算，也会失去响应。

| 内存接口 | 分配对象与典型用途 |
| --- | --- |
| 虚拟内存 | `VirtualAlloc()` 可先保留地址区间，再对其中一部分提交内存。图 19.12 先保留 16 MiB，再提交上半部 8 MiB；取消提交后地址仍处于保留状态，释放整段才归还地址范围。提交并不要求所有页当场驻留物理内存。 |
| 文件映射 | 先取得文件句柄，再用 `CreateFileMapping()` 建立映射对象，以 `MapViewOfFile()` 把一段视图放入本进程地址空间。多个进程可以共享映射对象，在各自地址空间中访问同一后备内容；映射也可以由分页文件支持。 |
| 堆 | **默认堆（default heap）** 和私有堆在已保留的空间内管理细粒度分配；堆锁保护分配器数据结构，锁页则用来要求页面驻留。Windows 7 可按需启用 **低碎片堆（low-fragmentation heap，LFH）**，减少长期运行程序的碎片。 |
| 线程局部存储 | **线程局部存储（TLS）** 让同一变量或槽位在每个线程有独立实例，适用于字符串解析位置等每线程状态。程序可按索引动态分配、读写和释放槽位，也可声明线程局部静态变量。 |

## 19.8 本章小结（[原书 883](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=907)）

Windows 7 的可移植性可以从一次应用请求中看到。程序通过 Win32 句柄访问受保护的对象，执行体把请求交给内存、I/O 或安全等组件，驱动和硬件抽象层继续处理机器相关细节。进程提供隔离边界，线程接受抢占式调度，虚拟内存与统一缓存协调内存和存储。教材把 32 位、64 位、SMP 和 NUMA 放在同一个案例里，说明保持应用接口稳定，有赖于底层分别处理地址宽度、处理器并发和内存局部性等差异。

> [!abstract]- 按小节回查原书蓝色粗体术语
>
> | 原书小节 | 英文术语（按出现顺序） |
> | --- | --- |
> | [19.1](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=853) | **OS/2 operating system**、**Windows 7**、**execution tracing**、**desktop window manager**、**DWM**、**Windows XP** |
> | [19.2](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=855) | **Orange Book**、**access-control lists**、**ACLs**、**integrity levels**、**address-space layout randomization**、**ASLR**、**digital signature**、**code integrity**、**fuzzing**、**local procedure call**、**LPC**、**non-uniform memory access**、**NUMA**、**processor groups**、**user-mode scheduling**、**UMS**、**SIMD**、**computational kernels**、**graphics shaders**、**Extensibility**、**environmental subsystems**、**remote procedure calls**、**RPCs**、**portable**、**chipset**、**hardware-abstraction layer**、**HAL**、**national-language-support**、**NLS** |
> | [19.3](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=862) | **protection subsystems**、**object type**、**object**、**deferred procedure call**、**DPC**、**interrupt service routines**、**ISRs**、**timestamp counter**、**TSC**、**Dispatcher objects**、**process object**、**asynchronous procedure calls**、**APCs**、**exception dispatcher**、**interrupt object**、**interrupt-dispatch table**、**user-mode thread**、**UT**、**kernel-mode thread**、**KT**、**object manager**、**handle**、**handle table**、**system process**、**referenced pointer**、**virtual memory (VM) manager**、**paging files**、**page table self-map**、**Hyperspace**、**Session space**、**section object**、**view**、**memory-mapped file**、**guard pages**、**page directory**、**page-directory entries**、**PDEs**、**PTE table**、**page-table entries**、**PTEs**、**page frame**、**translation look-aside buffer**、**TLB**、**memory-management unit**、**MMU**、**page frame number**、**PFN**、**locality**、**virtual address descriptors**、**VADs**、**job objects**、**Thread attach**、**impersonation**、**security token**、**security identity**、**SID**、**I/O manager**、**driver object**、**device object**、**I/O request packet**、**IRP**、**filter drivers**、**port driver**、**miniport driver**、**Kernel-Mode Driver Framework**、**KMDF**、**User-Mode Driver Framework**、**UMDF**、**cache manager**、**virtual address control block**、**VACB**、**Pinning**、**security reference monitor**、**SRM**、**Common Criteria**、**plug-and-play**、**PnP**、**service-trigger**、**service control manager**、**SCM**、**power manager**、**hives**、**registry**、**system hive**、**system restore point**、**kernel transaction manager**、**KTM**、**power-on self-test**、**POST**、**advanced configuration and power interface**、**ACPI** |
> | [19.4](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=886) | **multi-touch hardware**、**surface computer**、**session**、**remote desktop**、**thin-client**、**remote assistance** |
> | [19.5](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=887) | **cluster**、**logical cluster numbers**、**LCNs**、**attributes**、**extents**、**base file record**、**file reference**、**B+ tree**、**index root**、**log file**、**volume set**、**stripe set**、**disk striping**、**Sector sparing**、**Cluster remapping**、**compression units**、**hard links** |
> | [19.6](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=893) | **network device interface specification**、**NDIS**、**transport driver interface**、**TDI**、**server-message-block**、**SMB**、**common Internet file system**、**CIFS**、**point-to-point tunneling protocol**、**PPTP**、**virtual private networks**、**VPNs**、**Named pipes**、**uniform naming convention**、**UNC**、**marshaling**、**Microsoft Interface Definition Language**、**component object model**、**COM**、**object linking and embedding**、**OLE**、**DCOM**、**redirector**、**multiple universal-naming-convention provider**、**MUP**、**distributed file-system**、**DFS**、**roaming profiles**、**Folder redirection**、**client-side caching**、**CSC**、**Active Directory**、**lightweight directory-access protocol**、**LDAP**、**Windows group policy** |
> | [19.7](../Abraham%20Silberschatz-Operating%20System%20Concepts%20%289th,2012_12%29.pdf#page=898) | **Win32 API**、**process**、**thread**、**critical section object**、**slim reader–writer (SRW) locks**、**condition variables**、**fiber**、**thread-environment block**、**TEB**、**Winsock**、**default heap**、**low-fragmentation heap**、**LFH**、**thread-local storage**、**TLS** |
