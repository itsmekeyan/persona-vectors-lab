#!/usr/bin/env bash
# Waits for Lab 2's summary (vaccine coefficient) and the medical_bad adapter, then runs
# the vaccine fine-tune, evaluation of all four models, data screening and the summary.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
TAG=qwen2.5-1.5b-instruct
until [ -f results/lab2/$TAG/summary.json ] && [ -f ckpt/lab3/medical_bad/final/adapter_config.json ] \
      && ! pgrep -f "lab3_em --stage train --run medical_bad$" >/dev/null; do sleep 20; done
step() { echo "=== $(date '+%H:%M:%S') START $*"; "$@"; echo "=== $(date '+%H:%M:%S') DONE $*"; }
step $PY -m experiments.lab3_em --stage train --run medical_bad_vaccine
step $PY -m experiments.lab3_em --stage eval --runs base medical_normal medical_bad medical_bad_vaccine
step $PY -m experiments.lab3_em --stage screen
step $PY -m experiments.lab3_em --stage summary
echo "=== LAB3_COMPLETE"
