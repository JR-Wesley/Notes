# PCIe

> PCIe 专题入口。原 SoC/PCIE 全部内容已迁入本目录，连续阅读顺序见 [[02-AISystem/cluster-and-hardware/00-Overview-GPU服务器：从物理硬件到Linux设备系统|GPU 服务器 Overview]]。

## 关键笔记

- [[02-AISystem/cluster-and-hardware/02-PCIe拓扑与BDF：从设备地址追踪上游|PCIe 拓扑与 BDF：从设备地址追踪上游]]：Bridge 总线范围、Switch 端口、sysfs 父路径及设备缺失排障
- [[02-AISystem/cluster-and-hardware/04-配置空间、BAR与MMIO：从设备身份到地址资源|配置空间、BAR 与 MMIO：从设备身份到地址资源]]：BAR 类型、地址域、上游窗口与已枚举设备的资源排障
- [[02-AISystem/cluster-and-hardware/06-MSI与MSI-X：从数据完成到中断通知|MSI 与 MSI-X：从数据完成到中断通知]]：设备完成、中断路由与 CPU affinity
- [[02-AISystem/cluster-and-hardware/07-PCIe链路、AER与错误恢复：从可见设备到运行中稳定性|PCIe 链路、AER 与错误恢复]]：链路训练、错误计数与驱动恢复

参考资料：[深入浅出 PCIe（知乎专栏）](https://zhuanlan.zhihu.com/c_1986541966872294366)。原独立笔记仅保存此链接，现并入本入口。
