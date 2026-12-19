
# deep_ep 懒加载 CUDA Driver API

> 背景：这是 DeepEP 库内部的**运行时动态加载 CUDA Driver API**代码。
CUDA 分为两套 API：

1. **CUDA Runtime API**：`cudaXXX`，链接 `libcudart.so`，编译期链接，日常最常用；
2. **CUDA Driver API**：`cuXXX`，`libcuda.so.1`，内核态驱动接口，用于 MMA、VMM 虚拟内存、共享句柄、kernel launch ex 等高级能力。

传统方式编译链接 `libcuda.so`，程序启动就强依赖驱动库；这套代码做**延迟动态加载（lazy load）Driver API**，编译阶段不直接链接 `libcuda.so.1`，运行时才打开库、查找符号。

---

## 整体概览

核心两个部件：

1. `get_driver_handle()`：单例获取动态库句柄，`dlopen` 打开 `libcuda.so.1`；
2. 宏 `DECL_LAZY_CUDA_DRIVER_FUNCTION(name)`：模板宏，给每个 `cu*` 驱动函数生成一层封装函数 `lazy_xxx`；
3. 批量展开宏，生成所有需要的 CUDA Driver API 的 lazy wrapper。

> 关键点：编译时**不链接 libcuda.so**，不会在 ELF 的依赖列表写入 libcuda.so。只有代码路径执行到对应 `lazy_cuXxx` 的时候，才会真正打开驱动库、查找函数符号。

---

## 1. `get_driver_handle()` 逐行解析

```cpp
static void* get_driver_handle() {
    static void* handle = nullptr;
    if (handle == nullptr) {
        handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        EP_HOST_ASSERT(handle != nullptr and "Failed to load CUDA driver `libcuda.so.1`");
    }
    return handle;
}
```

### API 说明：`dlopen` Linux POSIX 动态链接 API

- `static void* handle = nullptr;`：**函数内静态局部变量**，C++11 之后线程安全初始化，整个进程生命周期只初始化一次，单例保存动态库句柄。
- `dlopen("libcuda.so.1", flags)`：打开 CUDA 驱动共享库
  - `libcuda.so.1`：CUDA Driver 的 SONAME，系统驱动提供，不是 CUDA toolkit，是显卡驱动安装出来的库；
  - `RTLD_LAZY`：**延迟符号解析**，只解析被 `dlsym` 显式查找的符号，库内部未使用的符号不做重定位，节省开销；
  - `RTLD_LOCAL`：该库符号**不对外暴露到全局符号表**。其他 `.so` 不能直接看到 libcuda 的符号，避免符号污染、版本冲突。
- `EP_HOST_ASSERT`：DeepEP 自定义断言，如果打开失败直接报错退出，说明机器没有安装 NVIDIA 驱动。

### 行为特征

- 第一次调用：执行 `dlopen` 加载驱动库；后续调用直接返回缓存的 handle；
- **只有第一次执行到任意 lazy_cuXXX 函数的时候，才会触发 dlopen**。如果程序路径完全没有走到这些 driver 接口，`libcuda.so.1` 根本不会被加载进进程。

> 这就是懒加载的第一个好处：环境没有 GPU 时，如果业务逻辑不走 GPU 路径，程序可以正常跑，不会启动直接因为缺失 `libcuda.so.1` 就 crash。如果编译期直接链接 libcuda，程序启动时动态链接器就会检查依赖，没有库直接无法启动。

---

## 2. 核心宏 `DECL_LAZY_CUDA_DRIVER_FUNCTION(name)`

```cpp
#define DECL_LAZY_CUDA_DRIVER_FUNCTION(name) \
template <typename... Args> \
static auto lazy_##name(Args&&... args) -> decltype(name(args...)) { \
    using FuncType = decltype(&name); \
    static FuncType func = nullptr; \
    if (func == nullptr) { \
        func = reinterpret_cast<FuncType>(dlsym(get_driver_handle(), #name)); \
        EP_HOST_ASSERT(func != nullptr and "Failed to load CUDA driver API"); \
    } \
    return func(std::forward<decltype(args)>(args)...); \
}
```

### 宏展开示例

写 `DECL_LAZY_CUDA_DRIVER_FUNCTION(cuGetErrorName)`，预处理器展开得到：

```cpp
template <typename... Args>
static auto lazy_cuGetErrorName(Args&&... args) -> decltype(cuGetErrorName(args...)) {
    using FuncType = decltype(&cuGetErrorName);
    static FuncType func = nullptr;
    if (func == nullptr) {
        func = reinterpret_cast<FuncType>(dlsym(get_driver_handle(), "cuGetErrorName"));
        EP_HOST_ASSERT(func != nullptr and "Failed to load CUDA driver API");
    }
    return func(std::forward<decltype(args)>(args)...);
}
```

逐段拆解语法和原理：

1. **`template<typename... Args>` 可变参数模板**
封装的目标 `cuXXX` 函数参数各不相同，使用可变模板可以适配任意参数列表，不需要手写每个函数的参数。

2. **返回值：`auto ... -> decltype(name(args...))`**
C++11 尾置返回类型。
`decltype(name(args...))`：编译器直接拿原始 CUDA 驱动函数 `name` 调用表达式，推导原始函数的返回类型。
👉 **不需要手动写 cu 函数返回值类型（CUresult 等），完全复用原始函数签名。**

3. `using FuncType = decltype(&name);`
`decltype(&cuGetErrorName)` 得到**原始函数指针类型**。
比如 `cuGetErrorName` 原型：`CUresult cuGetErrorName(CUresult error, const char** str);`，`FuncType` 就推导成这个函数指针类型。

> ⚠️ 编译期这里**并不需要 libcuda.so 的头文件中该函数的定义！**
> 只需要函数**声明**，`decltype(&name)` 只是编译期类型推导，不生成调用代码。链接阶段也不需要找到这个符号，因为我们运行时 dlsym 拿地址。
> 但是头文件必须要有 `cuXXX` 的函数声明，否则 `&name` 会编译报错。

4. `static FuncType func = nullptr;`
wrapper 函数内部静态局部变量，**进程全局单例缓存函数指针**。
第一次进入 wrapper 的时候才调用 `dlsym` 查找符号；后续调用直接用缓存好的函数指针，不再走 dlsym。
C++ 标准保证静态局部变量初始化线程安全。

5. `dlsym(get_driver_handle(), #name)`
- `#name` 宏字符串化：name 是 `cuGetErrorName`，#name 变成字符串字面量 `"cuGetErrorName"`，对应 libcuda.so 中导出的符号名；
- `dlsym(handle, symbol_name)`：从已经 dlopen 打开的库里面，按符号字符串查找函数的内存地址；
- `reinterpret_cast<FuncType>`：把 `void*` 的符号地址强转成我们推导出来的原始函数指针类型。

> 注意：dlsym 返回 void*，C++ 不能隐式转函数指针，必须强制 reinterpret_cast。

6. `return func(std::forward<decltype(args)>(args)...);`
`std::forward` 完美转发，保留入参的值类别（左值/右值引用），参数原样转发给真正的 CUDA driver 函数指针。保证和直接调用 cuXXX 行为完全一致。

### 使用方式

代码中不再直接调用 `cuGetErrorName(...)`，而是调用 `lazy_cuGetErrorName(...)`。

---

## 3. 批量宏实例化

```cpp
DECL_LAZY_CUDA_DRIVER_FUNCTION(cuGetErrorName);
DECL_LAZY_CUDA_DRIVER_FUNCTION(cuGetErrorString);
// ...大量cu* Driver API
```

每一行调用宏，就生成一个 `lazy_cuXxx()` 模板包装函数。

列表里全部都是 CUDA Driver API，很多是高级接口：

- 模块加载：`cuModuleLoad / cuModuleGetFunction` PTX/JIT 编译加载；
- VMM 虚拟内存管理：`cuMemAddressReserve / cuMemMap / cuMemCreate / cuMemRelease`（CUDA Virtual Memory Management，做异构内存池）；
- 跨进程共享内存句柄：`cuMemExportToShareableHandle`；
- 高级 Kernel launch：`cuLaunchKernelEx`；

> DeepEP 做 EP（Expert Parallel），需要大量使用 CUDA VMM、跨设备共享内存，这些能力只有 Driver API 提供，Runtime API 没有封装。

---

# 关键技术要点 & 设计目的

## 为什么要做这套 Lazy 动态加载？

1. **编译期不需要链接 `libcuda.so`**
如果 CMake 中不 `target_link_libraries(libcuda)`，普通调用 `cuXXX` 会报链接错误（undefined reference）。这套方案编译阶段只是做类型推导，不引用符号，**链接阶段不依赖 libcuda**。
2. **真正延迟加载库**
程序启动不会加载 libcuda.so，只有代码走到 `lazy_cuXXX` 时，才 dlopen 驱动库。
场景：同一个二进制，既可以跑 CPU 路径，也可以跑 GPU EP 路径；没有 GPU 的机器 CPU 逻辑依然可以启动，不会启动就加载失败。
3. **符号隔离 RTLD_LOCAL**
RTLD_LOCAL，libcuda 符号不进入全局符号表，避免不同版本 cuda toolkit、驱动之间符号冲突。
4. **一次查找，永久缓存**
每个 API 只会执行一次 dlsym，后续直接调用函数指针，运行时开销几乎为 0。

## 依赖的前提条件

1. 编译时需要 CUDA driver 头文件 `cuda.h`，要有 `cuXXX` 函数声明。否则 `decltype(&cuXxx)` 编译无法推导类型。**但是不需要链接 libcuda 库**。
2. 运行环境必须存在 `libcuda.so.1`，这个文件来自 NVIDIA 显卡驱动，不是 CUDA Toolkit。没有 NVIDIA 驱动，dlopen 直接断言失败。
3. POSIX 系统（Linux），依赖 `dlopen/dlsym/dlclose`，Windows 平台这套代码不可用（Windows 是 LoadLibrary/GetProcAddress）。

## 潜在坑点

1. **ABI 符号匹配**：`dlsym` 查找的符号名字必须和 libcuda.so 导出符号完全一致。例如部分接口有后缀 `_v2`，代码中写 `cuMemGetAddressRange_v2`，字符串化后查找 `cuMemGetAddressRange_v2`，不能写错名字，否则断言失败。
2. **头文件版本与运行驱动版本**：编译时 `cuda.h` 声明的函数签名，必须和运行时驱动库里面实际的函数 ABI 兼容。如果驱动版本过低，dlsym 找不到新 API 符号，直接断言报错。
3. `RTLD_LAZY` 只是 dlopen 内部符号懒解析，这里我们依然显式 dlsym 所有需要的符号。
4. 静态局部变量线程安全：C++11 及以上标准，函数内 static 局部变量初始化是线程安全；老编译器可能存在竞态，DeepEP 编译环境一般都是 C++17。

## 和 dlopen/dlsym 手写封装对比

普通手写动态加载 CUDA driver：每个 API 手动定义函数指针类型，写 wrapper，重复模板样板代码。

这套 C++ 模板宏方案，**只需要一行宏调用，自动推导全部函数指针类型、返回值、参数转发，消除大量重复样板代码**。

---

# 调用时序完整流程

```
调用 lazy_cuLaunchKernelEx(xxx,yyy)
  └─ static func == nullptr，第一次调用
      └─ get_driver_handle()
          └─ static handle == nullptr，第一次访问driver
              └─ dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL) → 获取库句柄
      └─ dlsym(handle, "cuLaunchKernelEx") 获取函数地址
      └─ 保存到静态func缓存
  └─ func(xxx, yyy) 通过函数指针直接调用CUDA驱动接口

第二次调用 lazy_cuLaunchKernelEx：直接拿已经缓存好的func指针，跳过dlopen、dlsym
```

# 补充：DeepEP 为什么需要 cu* Driver API

Expert 并行需要：

1. CUDA VMM 管理异构设备内存；
2. 设备间内存共享句柄导出导入；
3. 精细的 kernel 属性设置、cuLaunchKernelEx 灵活启动 kernel；
这些功能**CUDA Runtime API(`cudaXXX`) 没有暴露，只能调用底层 Driver API**。
但是又不希望编译强制链接 libcuda.so，于是实现这套 lazy 加载层。

如果你需要，我可以再对比：CUDA Runtime、Driver API 关系，或者给出一个极简可独立编译的最小 demo。
