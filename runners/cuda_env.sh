#!/usr/bin/env bash
# Source this file with an output directory and a GPU rank count.
bench_output=$1
bench_ranks=$2
: "${JITTOR_ROOT:?Set JITTOR_ROOT to the Jittor source checkout}"
: "${BENCH_STATE_ROOT:?Set BENCH_STATE_ROOT to the benchmark state root}"

export TORCH_PYTHON="${TORCH_PYTHON:-${REAL_TORCH_PYTHON:-python3}}"
export JITTOR_PYTHON="${JITTOR_PYTHON:-python3}"
export MODEL_ASSETS_ROOT="${MODEL_ASSETS_ROOT:-$BENCH_STATE_ROOT/model-assets}"
export TRAINING_FIXTURES_ROOT="${TRAINING_FIXTURES_ROOT:-$BENCH_STATE_ROOT/training-fixtures}"
export CV_DATA_ROOT="${CV_DATA_ROOT:-$TRAINING_FIXTURES_ROOT/cv-pets-images}"
export ACCELERATE_ROOT="${ACCELERATE_ROOT:-$BENCH_STATE_ROOT/accelerate}"
export WAN_CHECKPOINT="${WAN_CHECKPOINT:-$MODEL_ASSETS_ROOT/wan22-ti2v}"

job_state="$bench_output/work"
mkdir -p "$job_state"/{tmp,xdg,torch-cache,cuda-cache,torch-home,mpl,hf,jittor-home}
export JITTOR_HOME="$job_state/jittor-home"
export XDG_CACHE_HOME="$job_state/xdg" TMPDIR="$job_state/tmp"
export TORCHINDUCTOR_CACHE_DIR="$job_state/torch-cache/inductor" TRITON_CACHE_DIR="$job_state/torch-cache/triton"
export CUDA_CACHE_PATH="$job_state/cuda-cache" TORCH_HOME="$job_state/torch-home" MPLCONFIGDIR="$job_state/mpl"

hf_seed="${HF_HOME:-${XDG_CACHE_HOME_BEFORE_BENCH:-$HOME/.cache}/huggingface}"
export HF_DATASET_SEED="${HF_DATASETS_CACHE:-$hf_seed/datasets}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-$hf_seed/hub}}"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export HF_HOME="$job_state/hf" HF_DATASETS_CACHE="$job_state/hf/datasets" HF_MODULES_CACHE="$job_state/hf/modules"

export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_EVALUATE_OFFLINE=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" MAX_JOBS="${MAX_JOBS:-1}"
export NVIDIA_TF32_OVERRIDE=0 DISABLE_MULTIPROCESSING=1 JT_USE_PARALLEL_OP_COMPILER=0
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export JT_BUILD_USE_MPI=0 JT_BUILD_USE_CUTT=0 JT_BUILD_USE_MKL=0
export JT_BUILD_USE_NCCL=$((bench_ranks > 1))
export JT_CUDA_KERNEL_MATH="${JT_CUDA_KERNEL_MATH:-strict}"
export BENCH_EXPECTED_GPUS="$bench_ranks"
export GIT_OPTIONAL_LOCKS=0
unset PYTHONPATH JITTOR_TORCH_SHIM
if [[ -n "${BENCH_PYTHONPATH:-}" ]]; then
    export PYTHONPATH="$BENCH_PYTHONPATH"
fi

BENCHMARK_SOURCE_SHA=$(git -C "$JITTOR_ROOT" rev-parse HEAD)
BENCHMARK_DIFF_SHA256=$(git -C "$JITTOR_ROOT" diff --binary HEAD | sha256sum | cut -d' ' -f1)
bench_status=$(git -C "$JITTOR_ROOT" status --porcelain)
BENCHMARK_SOURCE_DIRTY=0
if [[ -n "$bench_status" ]]; then BENCHMARK_SOURCE_DIRTY=1; fi
export BENCHMARK_SOURCE_SHA BENCHMARK_DIFF_SHA256 BENCHMARK_SOURCE_DIRTY
if [[ -n "${BENCH_EXPECTED_SHA:-}" && "$BENCH_EXPECTED_SHA" != "$BENCHMARK_SOURCE_SHA" ]]; then
    printf 'Jittor HEAD changed before the lane started (%s → %s).\n' "$BENCH_EXPECTED_SHA" "$BENCHMARK_SOURCE_SHA" >&2
    return 1
fi
