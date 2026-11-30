# Benchmark repository instructions

Use the [English agent guide](docs/agent-guide.en.md) or [中文操作指南](docs/agent-guide.md) for runnable commands.

- `benchmarks/` owns workloads and timing. `runners/` runs CUDA presets with GPU evidence. `dashboard/` owns ingestion, queries, and the UI. `data/` holds the portable snapshot.
- Point `JITTOR_ROOT` to the intended Jittor checkout and keep it read-only during a sweep. Use separate `TORCH_PYTHON` and `JITTOR_PYTHON` environments. Configure `BENCH_STATE_ROOT` and `MODEL_ASSETS_ROOT` outside the source checkout. Set `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4` for comparable runs.
- Start with `python3 runners/run_all_and_update.py --suite all --dry-run`. Use `--mode slurm` for scheduled GPUs or `--mode local` for idle GPUs on a dedicated host. Choose `--suite infer|train|ops|graphics|opinfo|slower|failed|custom`, `--cases`, and `--rounds` as needed. Sync `data/catalog.json` via `python3 -S benchmarks/torch_compat/preset_registry.py --sync-catalog` whenever workloads change.
- Check GPU exclusivity before, during, and after a job. Serialize first JIT warmups and isolate each job's `JITTOR_HOME`, then isolate each rank within multi-GPU jobs. Official results require PyTorch eager, PyTorch compiled, and Jittor to pass the three-way parity protocol.
- Serve from SQLite with `python3 dashboard/server.py --db data/benchmark.db --port 18769`. Use `curl --noproxy '*'` to query loopback endpoints. Prefer a separate port when verifying a migration against an existing dashboard.
- Keep `data/benchmark.db` and the canonical `data/*.json(l)` together in local commits. Resolve conflicts in the JSON records and regenerate SQLite with `python3 -m dashboard.db rebuild`. Keep caches, work directories, and logs out of Git. Push only when the user explicitly authorizes it.

```bash
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
python3 -m pytest -q tests/
node --test tests/results.test.mjs
python3 benchmarks/catalog.py --json
```
