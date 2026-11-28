# CUDA runner reference

[English agent guide](../docs/agent-guide.en.md) · [中文操作指南](../docs/agent-guide.md)

`run_all.sh` calls `run_all_and_update.py`. The Python entry point reads `data/catalog.json`, groups CUDA presets by runtime needs and GPU count, and launches `sweep_cuda_slurm.sbatch` in Slurm or local mode. `cuda_env.sh` sets up per-job caches. `run_with_gpu_evidence.py` verifies allocation and records GPU process samples around warmup and measurement.

```bash
./runners/run_all.sh --mode slurm --suite all --dry-run
./runners/run_all.sh --mode slurm --suite infer --cases resnet50 modernbert --rounds 2 \
  --slurm-arg=--time=04:00:00 --slurm-arg=--cpus-per-task=8
./runners/run_all.sh --mode local --suite custom --cases resnet50 --gpus 0
```

| Variable | Lane configuration |
| --- | --- |
| `JITTOR_ROOT` | Framework checkout. Use `--jittor-root` to override it. |
| `BENCH_ROOT` | Benchmark checkout used by the batch script. The one-click runner sets it automatically. |
| `BENCH_STATE_ROOT` | Shared writable state for scheduling, logs, caches, raw results, and the first-JIT lock. |
| `TORCH_PYTHON`, `JITTOR_PYTHON` | Reference and candidate worker binaries. |
| `MODEL_ASSETS_ROOT` | Local per-preset inference weights and configs. Defaults to `$BENCH_STATE_ROOT/model-assets`. |
| `TRAINING_FIXTURES_ROOT` | Per-model `initial.safetensors` and, for NLP, `model/`. Defaults to `$BENCH_STATE_ROOT/training-fixtures`. |
| `CV_DATA_ROOT` | Oxford-IIIT Pet image directory. Defaults to `$TRAINING_FIXTURES_ROOT/cv-pets-images`. |
| `ACCELERATE_ROOT` | Clean Accelerate checkout with the CV example and NLP training dependencies. Defaults to `$BENCH_STATE_ROOT/accelerate`. |
| `NLP_METRIC` | Local GLUE metric script. Defaults to `$TRAINING_FIXTURES_ROOT/glue.py`. Prewarm the MRPC data under `HF_DATASETS_CACHE` or `HF_HOME/datasets`. |
| `WAN_CHECKPOINT` | Local TI2V-5B Diffusers snapshot. Defaults to `$MODEL_ASSETS_ROOT/wan22-ti2v`. |
| `WAN_T2V_CONFIG`, `WAN_I2V_CONFIG` | A14B transformer configs for the two standalone block presets. Default to `$MODEL_ASSETS_ROOT/<preset>/transformer/config.json`. |
| `WAN_T2V_WEIGHTS`, `WAN_I2V_WEIGHTS` | Optional shared one-block Safetensors files. The block presets default to deterministic synthetic weights. |
| `BENCH_TRAIN_ENV`, `BENCH_SAM2_ENV`, `BENCH_DEPS457_ENV`, `BENCH_DEPS550_ENV` | Optional shell files for training, SAM2, DINOv3, and Gemma4 lanes. They can export alternate interpreters and `BENCH_PYTHONPATH` for installed overlays. |
| `JT_BUILD_NVCC_PATH`, `JT_BUILD_NCCL_INCLUDE_PATH`, `JT_BUILD_NCCL_LIB_PATH` | Optional Jittor CUDA and NCCL build overrides. Defaults use the available toolchain. |
| `HF_HOME`, `HF_HUB_CACHE` | Existing offline Hugging Face assets. The NLP lane copies its dataset seed into job-local state and all lanes have separate writable caches. |

Use `--db` and `--data-dir` to direct results to a separate snapshot. Raw files remain under `BENCH_STATE_ROOT/cuda-ecosystem-benchmark/standalone-*/`. Each lane saves logs, measurement files, and GPU evidence. Pass that state root to `dashboard.db ingest --lab` to recover a completed raw run after an interrupted import.
