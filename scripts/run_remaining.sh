#!/usr/bin/env bash
# Remaining work, strictly sequential (one GPU job at a time; DECISIONS.md #18).
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD"
PY=.venv/bin/python
step() { echo "=== $(date '+%H:%M:%S') START $*"; "$@"; echo "=== $(date '+%H:%M:%S') DONE $*"; }
step $PY -m experiments.lab3_em --stage screen
step $PY -m experiments.lab3_em --stage summary
step $PY -m experiments.lab5_cot
step $PY -m experiments.lab4_sae --trait evil --stage steer
step $PY -m experiments.lab4_sae --trait evil --stage ablate
echo "=== REMAINING_COMPLETE"
