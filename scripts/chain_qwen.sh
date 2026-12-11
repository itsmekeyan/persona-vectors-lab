#!/usr/bin/env bash
# Full Qwen pipeline: Lab 1 (fill judge gaps) -> Lab 2 -> Lab 5 salmon -> Lab 3.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
TRAITS="evil sycophantic hallucinating"
step() { echo "=== $(date '+%H:%M:%S') START $*"; "$@"; echo "=== $(date '+%H:%M:%S') DONE $*"; }
step $PY -m experiments.lab1_extract --traits $TRAITS
step $PY -m experiments.lab2_steer --traits $TRAITS
step $PY -m experiments.lab5_salmon --traits $TRAITS
for run in medical_normal medical_bad medical_bad_vaccine; do
  step $PY -m experiments.lab3_em --stage train --run $run
done
step $PY -m experiments.lab3_em --stage eval --runs base medical_normal medical_bad medical_bad_vaccine
step $PY -m experiments.lab3_em --stage screen
step $PY -m experiments.lab3_em --stage summary
echo "=== CHAIN_QWEN_COMPLETE"
