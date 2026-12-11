#!/usr/bin/env bash
# Side pipeline: Gemma Lab 1 (evil) -> Lab 4 SAE -> Lab 5b CoT.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
step() { echo "=== $(date '+%H:%M:%S') START $*"; "$@"; echo "=== $(date '+%H:%M:%S') DONE $*"; }
step $PY -m experiments.lab1_extract --model google/gemma-2-2b-it --traits evil
step $PY -m experiments.lab4_sae --trait evil
step $PY -m experiments.lab5_cot
echo "=== CHAIN_SIDE_COMPLETE"
