"""Recompute Lab 5's shuffled-label control with 50 seeds (was 5; see DECISIONS.md #16).

CPU only: reuses the saved Lab 1 activations and rewrites only the "shuffled" block of each
results/lab5/<tag>/salmon/<trait>_salmon.json.
"""
import json
from pathlib import Path

import torch

from experiments.lab5_salmon import _shuffled_metrics

ROOT = Path(__file__).resolve().parents[1]
TAG = "qwen2.5-1.5b-instruct"
for trait in ("evil", "sycophantic", "hallucinating"):
    path = ROOT / "results/lab5" / TAG / "salmon" / f"{trait}_salmon.json"
    if not path.exists():
        print(f"{trait}: no salmon result yet, skipped")
        continue
    acts = torch.load(ROOT / "results/lab1" / TAG / f"{trait}_acts.pt", weights_only=False)
    data = json.loads(path.read_text())
    data["shuffled"] = _shuffled_metrics(acts, range(50))
    data["shuffled"]["n_seeds"] = 50
    path.write_text(json.dumps(data, indent=2))
    means = data["shuffled"]["auroc_mean"]
    print(f"{trait}: shuffled AUROC mean over 50 seeds, layers 0/12/24:",
          [round(means[i], 2) for i in (0, 12, 24) if i < len(means)])
