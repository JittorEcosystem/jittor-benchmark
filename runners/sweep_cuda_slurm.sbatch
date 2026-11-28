#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" != "--measure" ]]; then
    output=${1:?Usage: sweep_cuda_slurm.sbatch OUTPUT LANE_ENV ROUNDS RANKS CASE...}
    lane_env=${2:?Supply a lane environment}
    ranks=${4:?Supply the GPU rank count}
    export BENCH_ROOT="${BENCH_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
    export BENCH_STATE_ROOT="${BENCH_STATE_ROOT:-${XDG_STATE_HOME:-$HOME/.local/state}/jittor-benchmark}"
    case "$lane_env" in
        train-*) override="${BENCH_TRAIN_ENV:-}" ;;
        deps457) override="${BENCH_DEPS457_ENV:-}" ;;
        deps550) override="${BENCH_DEPS550_ENV:-}" ;;
        sam2) override="${BENCH_SAM2_ENV:-}" ;;
        *) override="" ;;
    esac
    if [[ -n "$override" ]]; then source "$override"; fi
    export XDG_CACHE_HOME_BEFORE_BENCH="${XDG_CACHE_HOME:-$HOME/.cache}"
    source "$BENCH_ROOT/runners/cuda_env.sh" "$output" "$ranks"

    if [[ -z "${SLURM_JOB_ID:-}" ]]; then
        exec 9>"$BENCH_STATE_ROOT/.local-gpu.lock"
        flock -n 9
    fi
    cd "$BENCH_ROOT"
    exec "${BENCH_ORCHESTRATOR_PYTHON:-python3}" -u "$BENCH_ROOT/runners/run_with_gpu_evidence.py" \
        "$output" bash "$BENCH_ROOT/runners/sweep_cuda_slurm.sbatch" --measure "$@"
fi

shift
output=$1
lane_env=$2
rounds=$3
ranks=$4
shift 4

extra=(--model-assets "$MODEL_ASSETS_ROOT")
case "$lane_env" in
    wan) extra+=(--checkpoint "$WAN_CHECKPOINT") ;;
    t2v-a14b-block)
        extra+=(--t2v-config "${WAN_T2V_CONFIG:-$MODEL_ASSETS_ROOT/t2v-a14b-block/transformer/config.json}")
        if [[ -n "${WAN_T2V_WEIGHTS:-}" ]]; then extra+=(--t2v-weights "$WAN_T2V_WEIGHTS"); fi
        ;;
    i2v-a14b-block)
        extra+=(--i2v-config "${WAN_I2V_CONFIG:-$MODEL_ASSETS_ROOT/i2v-a14b-block/transformer/config.json}")
        if [[ -n "${WAN_I2V_WEIGHTS:-}" ]]; then extra+=(--i2v-weights "$WAN_I2V_WEIGHTS"); fi
        ;;
    train-*)
        extra+=(--training-fixtures "$TRAINING_FIXTURES_ROOT" --accelerate-checkout "$ACCELERATE_ROOT")
        export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
        if [[ "$lane_env" == "train-cv" ]]; then
            extra+=(--cv-data "$CV_DATA_ROOT")
        else
            extra+=(--nlp-metric "${NLP_METRIC:-$TRAINING_FIXTURES_ROOT/glue.py}")
            if [[ -d "$HF_DATASET_SEED" ]]; then
                mkdir -p "$HF_DATASETS_CACHE"
                cp -a --reflink=auto "$HF_DATASET_SEED/." "$HF_DATASETS_CACHE/"
            fi
        fi
        ;;
esac

warm_one() {
    local cache="$1" shim="$2" log="$3" attempt
    for attempt in 1 2 3; do
        if env PYTHONPATH="$JITTOR_ROOT/python${PYTHONPATH:+:$PYTHONPATH}" JITTOR_HOME="$cache" \
            JITTOR_TORCH_RUNTIME_ROOT="$shim" JITTOR_TORCH_KEEP_HOME=1 JITTOR_TORCH_KEEP_TMPDIR=1 \
            JT_BACKEND=cuda JT_USE_CUDA=1 use_cuda=1 cache_name=bench-wan22 \
            JT_NCCL_WORLD_SIZE=1 JT_NCCL_RANK=0 JT_NCCL_LOCAL_RANK=0 \
            "$JITTOR_PYTHON" -c 'import jittor as jt; assert jt.flags.use_cuda == 1' \
            >"$log.try-$attempt" 2>&1; then
            return 0
        fi
        if ! grep -q 'jit_utils was rebuilt and cannot be reloaded' "$log.try-$attempt"; then
            tail -n 30 "$log.try-$attempt" >&2
            return 1
        fi
    done
    tail -n 30 "$log.try-3" >&2
    return 1
}

# Serial first imports across jobs and across ranks. Timed work follows warmup.
(
    flock 8
    if (( ranks == 1 )); then
        warm_one "$JITTOR_HOME" "$output/torch-shim" "$output/warm-rank0.log"
    else
        for ((rank = 0; rank < ranks; rank++)); do
            mkdir -p "$JITTOR_HOME/rank$rank"
            warm_one "$JITTOR_HOME/rank$rank" "$output/torch-shim/rank$rank" "$output/warm-rank$rank.log"
        done
    fi
) 8>"$BENCH_STATE_ROOT/first-jit.lock"

for preset in "$@"; do extra+=(--case "$preset"); done
printf 'CUDA sweep %s at %s (%s GPU(s))\n' "$lane_env" "$BENCHMARK_SOURCE_SHA" "$ranks"
exec "$TORCH_PYTHON" -u "$BENCH_ROOT/benchmarks/torch_compat/benchmark_cuda_models.py" \
    --torch-python "$TORCH_PYTHON" --jittor-python "$JITTOR_PYTHON" --source-root "$JITTOR_ROOT" \
    --cache-dir "$JITTOR_HOME" --output-dir "$output" --rounds "$rounds" "${extra[@]}"
