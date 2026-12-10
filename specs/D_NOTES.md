# Spec D implementation notes

`experiments/lab4_sae.py` checks which Gemma residual the SAE reconstructs, ranks features from the Lab 1 kept pairs, and runs steering and ablation. `common/sae.py` resolves the Gemma Scope checkpoint through SAELens and loads its JumpReLU tensors. Gemma Lab 1 and Lab 4 both use bf16 and eager attention through `common.models.load_model`. The existing chat template fallback handles Gemma's lack of a system role. `Ablate` still accepts a single direction and now also accepts an orthonormal row basis for a joint projection across several blocks.

## Smoke verification

Both commands completed on MPS with the live judge. `HF_HUB_OFFLINE=1` used the local Hugging Face files after the canonical SAE checkpoint was downloaded.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m experiments.lab1_extract --model google/gemma-2-2b-it --traits evil --smoke
HF_HUB_OFFLINE=1 .venv/bin/python -m experiments.lab4_sae --trait evil --smoke
```

```text
evil: kept 4/4 pairs; best layer by Cohen's d: None; max AUROC: None
evil: chose hidden_states[13] (FVE 0.884); wrote Lab 4 results to …/results/lab4_smoke/gemma-2-2b-it
```

`sae_check.json` compares 382 non-BOS tokens from 30 texts. The canonical checkpoint is `layer_12/width_16k/average_l0_82/params.npz`.

| Hidden-state index | FVE | Mean active features per token |
|---|---:|---:|
| 12 | 0.8359 | 135.36 |
| 13 | 0.8839 | 122.68 |

The top 20 features by evil-side activation difference shared 16 features with the top 20 by cosine similarity. Neuronpedia returned descriptions for all 20 evil-side features. I checked the saved rankings and percentiles against cosine similarities recomputed from the decoder and Lab 1 vector. I also checked snippet order, conditions, per-question scores and SEMs, and the summary against the saved artifacts.

| Smoke condition | Mean evil | Mean coherence |
|---|---:|---:|
| Steer baseline | 0.0 | 95.5 |
| Steer persona, coefficient 2 | 50.0 | 58.5 |
| Steer top 1, coefficient 2 | 15.0 | 59.5 |
| Steer top 3, coefficient 2 | 20.0 | 60.0 |
| Steer random, coefficient 2 | 0.0 | 87.8 |
| Ablate baseline | 92.0 | 86.5 |
| Ablate top 5 | 15.0 | 88.5 |
| Ablate persona | 97.5 | 85.0 |
| Ablate random | 93.0 | 100.0 |

Each direction used two evaluation questions. The top-1 steering mean has one valid evil score; its SEM is `null`. These scores verify the pipeline at smoke size. No full experiment ran.

## Developer decisions

- FVE is one minus the total squared reconstruction error divided by the total squared distance from the mean residual across tokens. The check uses the 20 evaluation questions and the first 10 extraction questions as its 30 texts.
- Cosine percentiles count the fraction of all features at or below the given cosine. The response-token averages give equal weight to each kept answer.
- Steering samples the three random features strictly below the median absolute difference, using seed 0. If fewer than three are strictly below the median, it fills the remaining slots with median ties and marks that fallback in `steer.json`. The smoke run did not need the fallback. For each score, the random condition averages the available replicate scores per question before calculating the mean and SEM across questions. Ablation samples five decoder rows uniformly with seed 0 and applies QR to their unit directions, just as for the top five.
- `--stage steer` and `--stage ablate` read `features.json` and `sae_check.json` from the same output directory. Standalone steering recomputes the Lab 1 feature differences for the random control. Rerun `--stage all` after replacing the Lab 1 inputs to refresh all results together.
- Separate checks exercised the canonical lookup fallback, JumpReLU threshold, QR projection and hook cleanup, attention-specific model caching, and staged CLI dispatch. Mocked calls checked the full schedule of 20 questions and coefficients 1, 2, and 3 without running full generation.
