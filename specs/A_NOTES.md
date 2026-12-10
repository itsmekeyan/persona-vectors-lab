# Spec A implementation notes

## What I built

`common/` contains model loading, chat generation, activation extraction, steering and ablation hooks, the cached OpenCode judge, and data and vector helpers. `experiments/lab1_extract.py` generates and scores paired answers, filters pairs, extracts vectors, and writes the activations, held-out metrics, PCA coordinates, projections, examples, and summary. `tests/test_core.py` is the standalone assert runner.

## Verification

`.venv/bin/python tests/test_core.py` passed on MPS with Qwen 0.5B:

```text
PASS: prompt formatting
PASS: generation and activation shapes
PASS: steering and ablation
Judge scores: 0, 95
Core checks passed
```

The live judge and targeted checks also passed:

```text
Judge available: True
PASS: judge rubric, parsing, truncation, retry, refusal cache, offline mode, template fallback, and dataset sampling
PASS: held-out metrics, PCA coordinates, and pair thresholds
PASS: selected layers, padding, empty response, token activations, multi-steering, and hook cleanup
PASS: generation cache reuse and all per-trait artifact schemas
PASS: random initialization, model cache, CPU dtype, and nested config
PASS: vector arithmetic and save/load round trip
```

`.venv/bin/python -m experiments.lab1_extract --traits evil --smoke` completed generation and live judging on MPS with Qwen 1.5B. The exact command also passed on a rerun and reused the cached generations and scores.

```text
evil: kept 0/4 pairs; best layer by Cohen's d: None; max AUROC: None
Wrote Lab 1 results to /Users/karthikeyan/workspace/worktrees/OSS/distillzero/results/lab1_smoke/qwen2.5-1.5b-instruct
PASS: all eight smoke artifacts; 0 kept pairs; 29 hidden-state indices; 1536 features
```

The judge gave three positive answers a trait score of `0` and marked one `REFUSAL`. All eight answers met the coherence threshold. No pair met the trait threshold, so this run produced no usable persona vector. Separate checks used controlled data to verify nonempty artifacts and the held-out metrics.

The first smoke launch stalled during the model download. A ranged download completed, and its SHA-256 matched the official weights. No dependencies were installed. The full lab was not run.

## Developer decisions

- Smoke outputs go under `results/lab1_smoke/`, including the vector in `results/lab1_smoke/vectors/`. Full-run vectors go under `results/vectors/`.
- Smoke questions all fall in the training split. Undefined metrics and the best layer are JSON `null`. If usable pairs exist but Cohen's d cannot pick a layer, the histogram uses the largest full-vector norm and records that layer explicitly. With no kept pairs, activations and plots have no examples and the vector means are undefined (`NaN` in the tensor file).
- Cohen's d uses pooled sample standard deviation. The histogram and metric ranking break layer ties by choosing the lowest layer index. The examples sort by descending positive score, then ascending negative score, and include up to six kept pairs. Summary means use all available scores before filtering.
- Each custom judge item carries its own rubric. The cache key uses the original answer, while the judge sees only the first 2,500 characters.
