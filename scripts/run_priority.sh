#!/usr/bin/env bash
# Judge-dependent labs in priority order for today's talk: Lab 2 -> Lab 5 salmon -> Lab 5 CoT -> Lab 4 steer/ablate.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
TRAITS="evil sycophantic hallucinating"
step() { echo "=== $(date '+%H:%M:%S') START $*"; "$@"; echo "=== $(date '+%H:%M:%S') DONE $*"; }
step $PY -m experiments.lab2_steer --traits $TRAITS
step $PY -m experiments.lab5_salmon --traits $TRAITS
step $PY -m experiments.lab5_cot
step $PY -m experiments.lab4_sae --trait evil --stage steer
step $PY -m experiments.lab4_sae --trait evil --stage ablate
echo "=== PRIORITY_COMPLETE"
