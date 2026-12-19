https://zhuanlan.zhihu.com/p/685020608


flash-attention 系列解读： https://zhuanlan.zhihu.com/p/661478232


- 目的：合并 attention 的多个操作，减少全局内存的访问
- 切入点：一个最简的 attention [实现](https://github.com/tspeterkim/flash-attention-minimal.git)，直接使用 C++ libtorch 调用、测试。（现有框架融合过于复杂）

参考：
- 关于attention的原理，见.ipynb
- flash attention 为什么这么快
- 神经网络 - 量化与部署，进阶之路

