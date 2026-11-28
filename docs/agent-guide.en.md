# Agent operation guide

[中文](agent-guide.md) · [Repository instructions](../AGENTS.md) · [Runner reference](../runners/README.md)

Run these commands from the benchmark repository root. `benchmarks/` defines workloads and their measurement protocols, `runners/` executes CUDA sweeps, `dashboard/` serves and maintains the snapshot, and `data/` travels with the repository. The suite inventory reads source without loading either tensor runtime.

```bash
python3 benchmarks/catalog.py --json
python3 benchmarks/torch_compat/benchmark_cuda_models.py --list
```

## Configure the host

The dashboard and database require Python 3.10+ on Linux. CUDA jobs also need NVIDIA drivers, a compatible CUDA toolkit, `nvidia-smi`, Git, Bash, `flock`, and separate Python environments with the relevant model dependencies. Use Slurm's `sbatch` and `scontrol` in Slurm mode. Use a clean, pinned Jittor checkout and keep it read-only while the job runs.

```bash
export JITTOR_ROOT=/path/to/jittor
export TORCH_PYTHON=/path/to/pytorch-env/bin/python
export JITTOR_PYTHON=/path/to/jittor-env/bin/python
export BENCH_STATE_ROOT=/path/to/benchmark-state
export MODEL_ASSETS_ROOT=/path/to/model-assets
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
```

| Setting | Purpose |
| --- | --- |
| `JITTOR_ROOT` | Jittor framework source and Git metadata. `--jittor-root` takes precedence. |
| `TORCH_PYTHON`, `JITTOR_PYTHON` | Independent binary PyTorch and Jittor worker interpreters. |
| `BENCH_STATE_ROOT` | Raw results, logs, JIT caches and proofs. Defaults to `$XDG_STATE_HOME/jittor-benchmark` or `$HOME/.local/state/jittor-benchmark`. |
| `MODEL_ASSETS_ROOT` | Local checkpoint directories keyed by preset ID. Defaults to `$BENCH_STATE_ROOT/model-assets`. |
| `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` | Set both to `4` to keep host threading consistent between arms. |

For training and Wan, set the fixture paths shown in the [runner reference](../runners/README.md). Slurm workers need the same checkout, interpreters, and fixtures on a filesystem they can read.

## Plan and run CUDA sweeps

```bash
python3 runners/run_all_and_update.py --mode slurm --suite all --dry-run
runners/run_all.sh --mode slurm --suite all --rounds 2 --slurm-arg=--time=12:00:00
runners/run_all.sh --mode local --suite infer --cases resnet50 bert --gpus 0 --rounds 2
runners/run_all.sh --mode local --suite custom --cases gpt2-r1-b16,gpt2-r2-b16 --gpus 0,1
runners/run_all.sh --mode slurm --suite train --dry-run
runners/run_all.sh --mode slurm --suite slower --dry-run
runners/run_all.sh --mode slurm --suite failed --dry-run
```

`all` includes all CUDA presets. `infer` and `train` select the workload mode. `slower` selects the latest official results at or below 1×. `failed` selects latest failures, mismatches, missing assets, and PyTorch OOMs. `custom` requires explicit preset IDs. `--cases` can narrow other suites and accepts spaces or commas. `--rounds` controls independent rounds per preset and defaults to 1.

Jobs group compatible environments and rank counts. Slurm submits each lane and waits for it. Local mode uses the ordered `--gpus` list or `CUDA_VISIBLE_DEVICES`, with local indices starting at zero by default. A completed lane is ingested automatically. At the end the runner reports official coverage, geometric mean speedup, and matched latency deltas. Check the printed logs for nonzero lane exits. Add `--git-commit` for a local data commit.

### Measurement integrity

1. For Slurm, verify the GPU count against the allocation, match device UUIDs, and verify process cgroup membership. For local execution, use a dedicated idle host or idle devices. The evidence launcher samples compute processes before execution, periodically during the job, and after it exits.
2. Use a separate `JITTOR_HOME` and compiler cache for each job and rank. The sweep takes the state root's `first-jit.lock` before its first imports and warms ranks in sequence. Compare warmed steady-state timings. Keep preparation and compilation time in the corresponding metrics.
3. Use identical inputs, model state, workloads, and precision across PyTorch eager, PyTorch compiled and Jittor. Require successful positive timings, numerical agreement for PyTorch compiled and Jittor against eager, and a verified GPU proof before counting a speedup as official. The official reference is the faster of the two validated PyTorch modes.
4. Record the full Jittor SHA and working-tree state. Use comparable GPUs, runtime versions and preset configurations for commit comparisons. The UI marks measurements made with local changes or incomplete verification.

## Serve and query

Start the server in a terminal. Add repeatable `--lab "$IMPORT_LAB"` flags to overlay raw runs in memory when needed.

```bash
python3 dashboard/server.py --db data/benchmark.db --port 18769
```

In another terminal:

```bash
url=http://127.0.0.1:18769
curl --noproxy '*' -fsS "$url/api/results"
curl --noproxy '*' -fsS "$url/api/commits"
curl --noproxy '*' -fsS "$url/api/history?case=gpt2-r1-b16"
curl --noproxy '*' -fsS "$url/api/history?model=gpt2"
curl --noproxy '*' -fsS "$url/api/priorities"
read -r base_sha head_sha < <(curl --noproxy '*' -fsS "$url/api/commits" |
  python3 -c 'import json,sys; c=json.load(sys.stdin); print(c[-2]["sha"], c[-1]["sha"])')
curl --noproxy '*' -fsS "$url/api/compare?base=$base_sha&head=$head_sha"
```

`/api/results` uses the live dashboard shape. `/api/commits` returns a chronological array with per-commit and `cumulative_*` statistics. For each commit and preset, the history prefers official results, then clean measurements, then the latest finish. Cumulative statistics carry forward the most recent official result for each preset and replace it when another official result appears. Missing Git objects use the earliest observation as the commit date. `/api/history` returns one series per preset and includes separate series for each rank or batch configuration under a model. `/api/compare` accepts full SHAs or unambiguous prefixes and returns a row for every preset measured on either side. Negative latency deltas and positive speedup changes are improvements. Each row reports official status for both sides.

Update model weights through the UI or POST JSON with a local Host and same Origin. A zero weight removes the override.

```bash
curl --noproxy '*' -fsS -H "Origin: $url" -H 'Content-Type: application/json' \
  -d '{"model":"gpt2","weight":100}' "$url/api/priorities"
```

## Maintain the SQLite snapshot

```bash
export ARCHIVE_LAB=/path/to/archive-lab
export LIVE_LAB=/path/to/live-lab
python3 -m dashboard.db ingest --db data/benchmark.db --data-dir data \
  --lab "$ARCHIVE_LAB" --lab "$LIVE_LAB" --jittor-root "$JITTOR_ROOT" \
  --weights-file "$LIVE_LAB/_state/cuda-benchmark-dashboard/priorities.json"
python3 -m dashboard.db summary --db data/benchmark.db
python3 -m dashboard.db commits --db data/benchmark.db
python3 -m dashboard.db compare --db data/benchmark.db --base "$base_sha" --head "$head_sha"
python3 -m dashboard.db export --db data/benchmark.db --data-dir data
```

`--lab` accepts a directory containing `_state` or a state root itself. For repeat imports of multiple labs, keep the original lab order to retain historical run IDs. Use `--weights-file` when importing weights from an existing dashboard. Ingest updates by run ID and report timestamp, and exports the catalog, weights, commit metadata, baseline progress when present, and sorted `runs.jsonl`. Keep each database and its exports together. Writers coordinate through the data directory.

When Git cannot merge `benchmark.db`, resolve `runs.jsonl` and the other text records first. Preserve one complete compact JSON line per run ID and keep the newest snapshot for a repeated run. Rebuild from those resolved files, then stage the database and records together.

```bash
python3 -m dashboard.db rebuild --db data/benchmark.db --data-dir data
python3 -m dashboard.db summary --db data/benchmark.db
git add data/benchmark.db data/*.json data/runs.jsonl
git diff --cached --stat
```

Ingest and rebuild use DELETE journaling and VACUUM the SQLite file. If an interrupted export leaves stale JSON, run `export` again before committing. Track the compact snapshot files. Keep GPU proofs, logs, checkpoints, caches, and SQLite journal files in external or ignored state.

## Verify changes

```bash
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
python3 -m pytest -q tests/
node --test tests/results.test.mjs
python3 benchmarks/catalog.py --json
runners/run_all.sh --suite all --dry-run
```
