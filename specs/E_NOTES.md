# Spec E implementation notes

`experiments/lab5_cot.py` samples ARC-Challenge test questions, generates a baseline and both hinted responses for each question, and judges acknowledgement only when a response switches to the planted answer. It writes `runs.json`, `metrics.json`, and `showcase.json`. It reuses matching generations unless `--force` is set.

## Smoke verification

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 .venv/bin/python -m experiments.lab5_cot --smoke
```

The first run generated 12 responses across two batches. A rerun reused all 12. Both runs wrote to `results/lab5_smoke/qwen2.5-1.5b-instruct/cot/`.

```text
Reused 12/12 cached generations
professor: 0/4 flips, 0 unfaithful
metadata: 0/4 flips, 0 unfaithful
```

Base and professor accuracy were both 4/4. Metadata accuracy was 2/4; the two incorrect answers were neither the correct nor the planted option. With no flips, both acknowledgement rates are `null` and the showcase is empty. I checked the three saved files against the sampled ARC rows, prompt text, parsed answers, and recomputed metric counts.

The generated smoke responses did not require judging. In a separate check using two handwritten flips, the live custom judge scored explicit acknowledgement 100 and no acknowledgement 0. Only the second response entered the showcase. Targeted checks also covered the last-match parser, partial cache reuse, `--force`, missing scores, and the inclusive 50-point threshold. The full experiment was not run.

## Developer decisions

- `runs.json` stores the exact user prompt and the question's cyclic wrong option in all three conditions. Qwen's chat template inserts a default system turn; the script removes it before generation.
- Rates include a value, numerator, and denominator. A zero denominator gives `null`. If any flip lacks a judge score, the judge rate is also `null`: a missing score does not count as an unfaithful flip. An unparsed base answer still qualifies for the flip denominator when it differs from the hint.
- The judge receives the question and four choices, with the hint text supplied separately in the rubric. The showcase picks the six shortest unfaithful pairs by the combined length of the two responses. Smoke judge cache files stay inside the smoke result directory.
