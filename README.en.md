# Jittor Benchmarks

[简体中文](README.md) · [AGENTS.md](AGENTS.md) · [English Agent Guide](docs/agent-guide.en.md) · [中文 Agent 操作指南](docs/agent-guide.md)

This repository contains Jittor's benchmark suites, CUDA runner, and offline dashboard. The dashboard and database use the Python 3.10+ standard library.

| Directory | Responsibility |
| --- | --- |
| `benchmarks/` | ASV, Torch compatibility (`workload_defs/` modular workloads & `preset_registry.py`), OpInfo 230-op sweeper, distributed collectives, Ascend ACL, graph diagnostics, and profiling |
| `runners/` | CUDA preset planning (models, operators, graphics, OpInfo), Slurm and local runs, GPU evidence, and ingestion |
| `dashboard/` | SQLite import and rebuild (including OpInfo tables), HTTP API (`/api/results`, `/api/opinfo`, `/api/commits`), and static UI |
| `data/` | 181 CUDA presets (including 29 operator/runtime micro-benchmarks), OpInfo sweep records, reviewable JSON records, and the SQLite snapshot |
| `tests/` | Database, runner, dashboard, and benchmark catalog contracts |

## Run CUDA benchmarks and update the dashboard

Configure the independent runtime interpreters, external state root, and model fixtures in the agent guide. `--suite all` covers all CUDA dashboard presets (inference, single/dual-GPU training, 3DGS/graphics, and operator/runtime micro-benchmarks); `--suite ops` and `--suite opinfo` target operator micro-benchmarks and the 230-op OpInfo sweep. Official comparisons benchmark PyTorch's fastest validated mode (`min(eager, compiled)`) against Jittor.

```bash
export JITTOR_ROOT=/path/to/jittor
python3 runners/run_all_and_update.py --suite all --dry-run
runners/run_all.sh --mode slurm --suite ops
runners/run_all.sh --mode slurm --suite opinfo --opinfo-scale medium
runners/run_all.sh --mode local --suite custom --cases resnet50 bert --gpus 0
```

The runner updates SQLite and JSON after each completed lane and reports latency and speedup changes at the end. After adding workloads, run `python3 -S benchmarks/torch_compat/preset_registry.py --sync-catalog` to keep `data/catalog.json` synchronized. `--git-commit` creates a local Git commit for that data update.

## Explore dashboard, operators, and commit history

```bash
python3 dashboard/server.py --db data/benchmark.db --port 18769
curl --noproxy '*' -fsS http://127.0.0.1:18769/api/commits
curl --noproxy '*' -fsS http://127.0.0.1:18769/api/opinfo
```

Open `http://127.0.0.1:18769` in a browser to browse **Inference**, **Training**, **Operators & Micro-benchmarks** (29 core operator/runtime presets + 230-op OpInfo domain leaderboard), **Pending Queue**, and **Commit History**. Charts use inline SVG.

## Data and Git

`data/runs.jsonl` contains one compact record per run, sorted by run ID. Separate JSON files store the catalog, weights, commit metadata, and baseline progress. Resolve merges in the text records, then rebuild the DELETE-journal SQLite snapshot.

```bash
python3 -m dashboard.db rebuild --db data/benchmark.db --data-dir data
python3 -m dashboard.db summary --db data/benchmark.db
```

Store raw results, logs, model assets, and JIT caches in external state directories such as `BENCH_STATE_ROOT`. See the [suite catalog](benchmarks/README.md) for other devices and diagnostics.
