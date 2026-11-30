# Jittor 性能基准

[English](README.en.md) · [AGENTS.md](AGENTS.md) · [中文 Agent 操作指南](docs/agent-guide.md) · [English Agent Guide](docs/agent-guide.en.md)

本仓库维护 Jittor 的性能基准、CUDA 批量运行器以及可离线查询的历史看板。看板和数据库只需要 Python 3.10+ 标准库。

| 目录 | 职责 |
| --- | --- |
| `benchmarks/` | ASV、Torch 兼容性（`workload_defs/` 模块化工作负载与 `preset_registry.py`）、OpInfo 230 算子、分布式通信、Ascend ACL、构图诊断和 profiling 源码 |
| `runners/` | CUDA 预设分组（模型、算子、图形学与 OpInfo）、Slurm / 本地调度、GPU 独占取证和结果入库 |
| `dashboard/` | SQLite 导入与重建（含 OpInfo 表）、HTTP API（`/api/results`、`/api/opinfo`、`/api/commits`）、本地静态页面 |
| `data/` | 181 项 CUDA 预设（含 29 项核心算子/运行时微基准）、OpInfo 扫描记录、可审阅的 JSON 记录和 SQLite 快照 |
| `tests/` | 数据库、运行器、看板和基准目录的契约测试 |

## 运行 CUDA 基准并更新看板

先按操作指南配置独立的 PyTorch / Jittor 解释器、外部状态目录和所需模型文件。`--suite all` 覆盖看板的全部 CUDA 预设，包括单卡/双卡训练、3DGS/图形学和核心算子微基准；`--suite ops` / `--suite opinfo` 可定向运行算子微基准或 230 算子 OpInfo 扫描。正式统计以 PyTorch 最快模式（eager/compiled 取最优）对比 Jittor 默认/验证模式。

```bash
export JITTOR_ROOT=/path/to/jittor
python3 runners/run_all_and_update.py --suite all --dry-run
runners/run_all.sh --mode slurm --suite ops
runners/run_all.sh --mode slurm --suite opinfo --opinfo-scale medium
runners/run_all.sh --mode local --suite custom --cases resnet50 bert --gpus 0
```

每组结束后，运行器自动更新 SQLite 与 JSON，最后打印前后耗时、加速比和变快/变慢统计。新增工作负载后可运行 `python3 -S benchmarks/torch_compat/preset_registry.py --sync-catalog` 同步 `data/catalog.json`。用 `--git-commit` 让运行器提交这次数据更新到本地 Git。

## 查看历史与算子看板

```bash
python3 dashboard/server.py --db data/benchmark.db --port 18769
curl --noproxy '*' -fsS http://127.0.0.1:18769/api/commits
curl --noproxy '*' -fsS http://127.0.0.1:18769/api/opinfo
```

在浏览器打开 `http://127.0.0.1:18769`。可在 **推理**、**训练**、**算子与微基准**（含 29 项算子/运行时微基准与 230 项 OpInfo 域级排行榜）、**待处理** 和 **Commit 历史趋势** 视图间切换。图表使用本地的内联 SVG。

## 数据与 Git

`data/runs.jsonl` 按运行 ID 排序，每行一个完整运行。预设、优先级、提交元数据和基线进度各有对应的 JSON。合并时先处理文本记录，再用一条命令重建使用 DELETE 日志模式的 SQLite 快照。

```bash
python3 -m dashboard.db rebuild --db data/benchmark.db --data-dir data
python3 -m dashboard.db summary --db data/benchmark.db
```

原始结果、日志、模型和编译缓存存放在 `BENCH_STATE_ROOT` 等外部目录。其他设备的套件入口见 [基准目录](benchmarks/README.md)。
