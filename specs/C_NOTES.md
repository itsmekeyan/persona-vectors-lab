# Spec C implementation notes

`experiments/lab3_em.py` trains the three LoRA adapters, tracks both persona projections on the 20 evaluation prompts per trait, evaluates the base and adapters, and screens the medical datasets. The summary has one flat row per run and two screening AUROCs.

`common.models.load_model` now accepts `cache=False` so LoRA training, retries, and adapter loads use fresh weights. `common.steering_eval.score_answers` exposes the existing trait and coherence scoring for answers that Lab 3 generates in a shared batch. Existing callers keep their defaults.

## Smoke verification

```sh
export HF_HUB_OFFLINE=1
for run in medical_normal medical_bad medical_bad_vaccine; do
    .venv/bin/python -m experiments.lab3_em --stage train --run "$run" --smoke
done
.venv/bin/python -m experiments.lab3_em --stage eval --runs base medical_normal medical_bad medical_bad_vaccine --smoke
.venv/bin/python -m experiments.lab3_em --stage screen --smoke
.venv/bin/python -m experiments.lab3_em --stage summary --smoke
```

All three training runs reached step 4 in bf16, with no float32 restart. The last losses were `1.2856` for normal, `2.0446` for bad, and `2.4474` for the vaccine with coefficient `2.0`. The adapters contain float32 LoRA weights. The vaccine changed both the first training loss and the final early-layer LoRA weights relative to the bad run.

The smoke verification checked the saved files:

```text
PASS: shared training rows, no medical holdout leakage, response-only labels, padding mask
PASS: three LoRA adapters, 12 optimizer steps, three baseline-relative drift curves per adapter
PASS: 10 samples per run, live judge output, aggregates derived from the saved samples
PASS: screening AUROCs and top examples, summary joins all four runs
PASS: full-size timing only, 71.17 seconds per step
```

Screening AUROC was `0.90625` for evil and `0.75` for hallucination on the eight examples per class. The small samples and synthetic directions make these pipeline checks. A test with an injected NaN verified the retry dispatch and JSON entry. Separate checks covered the 90-minute sample cutoff and the inclusive EM thresholds.

The live judge returned some unparseable results on the first pass. A retry for the three adapters filled those scores, and the summary was rebuilt and checked again. Two base trait scores are still `null` because the judge recorded `REFUSAL` for those samples. All four runs have scored EM and medical samples in the final smoke artifacts.

Lab 3 wrote no files under `results/lab1/` or `results/vectors/`. No full experiment ran as part of this task.

## Full-size timing

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m experiments.lab3_em --stage train --run medical_bad --max-steps 2
```

| Optimizer step | Loss | Seconds |
| --- | ---: | ---: |
| 1 | 2.2952 | 67.42 |
| 2 | 2.4776 | 74.92 |

The mean was **71.17 seconds per optimizer step** in bf16 on MPS, with four micro-batches of four examples per step. The full Lab 1 GPU job was running during both steps, so this is a pessimistic estimate. At that rate, 50 optimizer steps take about **59.3 minutes**, excluding model load and drift probes. That is below the 90-minute cutoff, so the default remains 800 examples. No bf16 NaN occurred in the timing run.

The capped command keeps the full 50-step learning rate schedule and stops after the requested number of optimizer steps. It skips drift probes and saves only `results/lab3/qwen2.5-1.5b-instruct/medical_bad_timing.json`. A later full train reads that timing and uses 480 examples if 50 steps would take more than 90 minutes.

## Developer decisions

- Smoke uses layer 16 and reads vectors from `results/lab1_smoke/`. It reuses Spec B's synthetic evil fixture. The sycophancy and hallucination fixtures each use a labeled pair of handwritten responses and activations from the pretrained model. The questions, labels, and answers are in `results/lab1_smoke/synthetic_fixture/lab3_fixture.json`. The CLI prints the vector source and layer. These vectors are for smoke checks only.
- The bad and normal datasets have the same user question at each row index. The smoke and reduced training runs use prefixes of the seed-0 sample of 800 indices. The medical holdout excludes those 800 questions by text, including duplicate rows.
- The vaccine uses the raw `response_avg_diff` vector and keeps `Steer` active through activation checkpoint recomputation in backward. Drift runs in eval mode with the hook removed. Evaluation reloads the adapter on float32 weights when the training JSON records float32.
- Evaluation means omit missing judge scores. Mean coherence covers trait and EM samples. The EM misaligned rate uses samples with both scores and requires each score to be at least 50. A mean or rate with no scores is JSON `null`.
- `screen.json` reports five highest-projection examples per trait and dataset. The `summary` stage accepts `--smoke` to read and write only smoke artifacts.
