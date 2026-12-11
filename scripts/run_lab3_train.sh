#!/usr/bin/env bash
# Lab 3 fine-tunes that need no judge: control and bad-medical adapters.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
for run in medical_normal medical_bad; do
  echo "=== $(date '+%H:%M:%S') START $run"
  .venv/bin/python -m experiments.lab3_em --stage train --run $run
  echo "=== $(date '+%H:%M:%S') DONE $run"
done
