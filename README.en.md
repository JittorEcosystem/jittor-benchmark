# Jittor Benchmarks

[简体中文](README.md) · [AGENTS.md](AGENTS.md) · [English Agent Guide](docs/agent-guide.en.md) · [中文 Agent 操作指南](docs/agent-guide.md)

This repository contains Jittor's benchmark suites, CUDA runner, and offline dashboard. The dashboard and database use the Python 3.10+ standard library.

| Directory | Responsibility |
| --- | --- |
| `benchmarks/` | ASV, Torch compatibility, Ascend ACL, graph diagnostics, and profiling |
| `runners/` | CUDA preset planning, Slurm and local runs, GPU evidence, and ingestion |
| `dashboard/` | SQLite import and rebuild, HTTP API, and static UI |
| `data/` | 134 CUDA presets, reviewable JSON records, and the SQLite snapshot |
| `tests/` | Database, runner, dashboard, and benchmark catalog contracts |

## Run CUDA benchmarks and update the dashboard

Configure the independent runtime interpreters, external state root, and model fixtures in the agent guide. `--suite all` covers all CUDA dashboard presets, including single- and dual-GPU training.

```bash
export JITTOR_ROOT=/path/to/jittor
python3 runners/run_all_and_update.py --suite all --dry-run
runners/run_all.sh --mode slurm --suite all --rounds 2
runners/run_all.sh --mode local --suite custom --cases resnet50 bert --gpus 0
```

The runner updates SQLite and JSON after each completed lane and reports latency and speedup changes at the end. `--git-commit` creates a local Git commit for that data update.

## Explore commit history

```bash
python3 dashboard/server.py --db data/benchmark.db --port 18769
curl --noproxy '*' -fsS http://127.0.0.1:18769/api/commits
```

Open `http://127.0.0.1:18769` in a browser. Click an inference preset or a training model to open **Commit 历史趋势 (Commit History)**. The panel shows cumulative faster counts, geometric mean speedup, individual latency and speedup, and a sortable diff between any two SHAs. Charts use inline SVG.

## Data and Git

`data/runs.jsonl` contains one compact record per run, sorted by run ID. Separate JSON files store the catalog, weights, commit metadata, and baseline progress. Resolve merges in the text records, then rebuild the DELETE-journal SQLite snapshot.

```bash
python3 -m dashboard.db rebuild --db data/benchmark.db --data-dir data
python3 -m dashboard.db summary --db data/benchmark.db
```

Store raw results, logs, model assets, and JIT caches in external state directories such as `BENCH_STATE_ROOT`. See the [suite catalog](benchmarks/README.md) for other devices and diagnostics.
