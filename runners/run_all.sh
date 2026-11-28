#!/usr/bin/env bash
set -euo pipefail
exec "${BENCH_ORCHESTRATOR_PYTHON:-python3}" "$(dirname "$(readlink -f "$0")")/run_all_and_update.py" "$@"
