# 用 Jittor 对比即时执行与整步图捕获

这两个脚本使用 Jittor 的 Torch 兼容层和合成数据。训练示例检查损失是否下降，推理示例比较同一模型的两种执行方式。结果仅用于本地调试，正式的跨框架性能对比请使用[模型基准](../README.md)。

在安装了同版本 `jittor` 和 `jittor-compat` 的环境中，从基准仓库根目录运行。两者都无需下载模型或数据集。

## 在 CPU 上检查训练和推理

```bash
python benchmarks/torch_compat/examples/train_compat_demo.py --device cpu --steps 60
python benchmarks/torch_compat/examples/step_capture_benchmark.py --device cpu --iters 20
```

CPU 运行即时执行路径。训练脚本轮换使用四组输入，报告首次和最后一次损失。推理脚本分别报告预热总耗时和稳态每步耗时。

## 在 CUDA 上验证整步图捕获

```bash
python benchmarks/torch_compat/examples/train_compat_demo.py --device cuda --compile --steps 60
python benchmarks/torch_compat/examples/step_capture_benchmark.py --device cuda --iters 50
```

训练脚本把清空梯度、前向、反向和 AdamW 更新放进同一个步骤，通过 `torch.compile` 捕获。查看输出的 `stats`，确认本次运行实际发生了回放。

推理脚本先关闭自动图回放，再测量即时执行。随后用相同权重和输入池测量 `reduce-overhead` 模式，同时记录峰值显存。在计时之外，脚本用第一组输入核对两种方式的输出。若最大绝对误差超过 `1e-4`，脚本会以非零状态退出。
