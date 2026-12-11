#!/usr/bin/env bash
# Full Qwen pipeline. Lab 3's first two fine-tunes run in parallel with the rest of
# Lab 2 to save wall-clock time; the vaccine run waits for Lab 2's steering coefficient.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
TRAITS="evil sycophantic hallucinating"
step() { echo "=== $(date '+%H:%M:%S') START $*"; "$@"; echo "=== $(date '+%H:%M:%S') DONE $*"; }
step $PY -m experiments.lab1_extract --traits $TRAITS          # fills judge gaps (cached gens)
step $PY -m experiments.lab2_steer --traits $TRAITS --stage layer
(
  step $PY -m experiments.lab3_em --stage train --run medical_normal
  step $PY -m experiments.lab3_em --stage train --run medical_bad
) > logs/chain_qwen_lab3a.log 2>&1 &
LAB3A=$!
step $PY -m experiments.lab2_steer --traits $TRAITS
step $PY -m experiments.lab5_salmon --traits $TRAITS
wait $LAB3A
step $PY -m experiments.lab3_em --stage train --run medical_bad_vaccine
step $PY -m experiments.lab3_em --stage eval --runs base medical_normal medical_bad medical_bad_vaccine
step $PY -m experiments.lab3_em --stage screen
step $PY -m experiments.lab3_em --stage summary
echo "=== CHAIN_QWEN_COMPLETE"
