# Jittor 性能基准

[English](README.en.md) · [AGENTS.md](AGENTS.md) · [中文 Agent 操作指南](docs/agent-guide.md) · [English Agent Guide](docs/agent-guide.en.md)

本仓库维护 Jittor 的性能基准、CUDA 批量运行器以及可离线查询的历史看板。看板和数据库只需要 Python 3.10+ 标准库。

| 目录 | 职责 |
| --- | --- |
| `benchmarks/` | ASV、Torch 兼容性、Ascend ACL、构图诊断和 profiling 源码 |
| `runners/` | CUDA 预设分组、Slurm / 本地调度、GPU 独占取证和结果入库 |
| `dashboard/` | SQLite 导入与重建、HTTP API、本地静态页面 |
| `data/` | 134 项 CUDA 预设、可审阅的 JSON 记录和 SQLite 快照 |
| `tests/` | 数据库、运行器、看板和基准目录的契约测试 |

## 运行 CUDA 基准并更新看板

先按操作指南配置独立的 PyTorch / Jittor 解释器、外部状态目录和所需模型文件。`--suite all` 覆盖看板的全部 CUDA 预设，包括单卡和双卡训练。

```bash
export JITTOR_ROOT=/path/to/jittor
python3 runners/run_all_and_update.py --suite all --dry-run
runners/run_all.sh --mode slurm --suite all --rounds 2
runners/run_all.sh --mode local --suite custom --cases resnet50 bert --gpus 0
```

每组结束后，运行器自动更新 SQLite 与 JSON，最后打印前后耗时、加速比和变快/变慢统计。用 `--git-commit` 让运行器提交这次数据更新到本地 Git。

## 查看历史

```bash
python3 dashboard/server.py --db data/benchmark.db --port 18769
curl --noproxy '*' -fsS http://127.0.0.1:18769/api/commits
```

在浏览器打开 `http://127.0.0.1:18769`。点击推理预设或训练模型进入 **Commit 历史趋势**。可以查看累计更快的预设数、加速比几何平均、各预设的 Jittor 耗时，并选择任意两个 SHA 对照。图表使用本地的内联 SVG。

## 数据与 Git

`data/runs.jsonl` 按运行 ID 排序，每行一个完整运行。预设、优先级、提交元数据和基线进度各有对应的 JSON。合并时先处理文本记录，再用一条命令重建使用 DELETE 日志模式的 SQLite 快照。

```bash
python3 -m dashboard.db rebuild --db data/benchmark.db --data-dir data
python3 -m dashboard.db summary --db data/benchmark.db
```

原始结果、日志、模型和编译缓存存放在 `BENCH_STATE_ROOT` 等外部目录。其他设备的套件入口见 [基准目录](benchmarks/README.md)。
