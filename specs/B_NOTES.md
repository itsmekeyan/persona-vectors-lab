# Spec B implementation notes

## What I built

`experiments/lab2_steer.py` implements layer selection, the dose-response sweep, the scored grid, prompt and response monitoring, and token heatmaps. Each stage has its own JSON cache. Layer selection also writes `best_layer` to the vector file.

`experiments/lab5_salmon.py` evaluates random weights and shuffled training labels on Lab 1's held-out questions. It compares norm-matched random directions with persona steering and reuses matching Lab 2 sweep samples.

`common/lab1.py` shares the pair filter and held-out metric calculation between Lab 1 and the controls. It preserves the `(instr_idx, q_idx, sample_idx)` key and accepts old records without `sample_idx` as sample zero. Lab 5 reuses the formatted prompts saved by Lab 1, including the user-turn reminder. `common/steering_eval.py` shares the Lab 1 input paths, steering, generation, and scoring code. Existing `common/` APIs are unchanged.

## Developer decisions

- Lab 2 uses the original grid size in smoke mode because the spec gives the grid no smoke override. Generation keeps the same 150-token ceiling in both modes.
- Means omit missing scores. SEM uses the sample standard deviation and is `null` with fewer than two scores. Pearson is `null` if either variable is constant or fewer than two scored rows remain. Layer ties use candidate order. Sweep ties use coefficient order.
- Control standard deviations are population standard deviations across seeds. Random steering first averages the questions within each direction, then measures variation across those direction means.
- `summary.json` stores the zero-coefficient point under `baseline` and the highest-trait point with mean coherence of at least 50 under `best`. `best_coef` exposes that coefficient directly for Lab 3.
- If forcing layer selection changes the chosen layer, use `--stage all --force` to refresh every dependent result. A single-stage run honors the existing caches for the other stages.

## Smoke inputs

The requested Lab 1 regeneration kept one pair, with no held-out examples:

```text
evil: kept 1/4 pairs; best layer by Cohen's d: None; max AUROC: None
```

I put a labeled `evil` fixture under `results/lab1_smoke/synthetic_fixture/`. It uses four extraction questions, indexed `0`, `1`, `10`, and `11`, with handwritten answers and assigned scores. Activations and vectors come from forwards on the pretrained Qwen model. Both smoke scripts use this fixture when its trait vector is present, so the smoke controls share the same inputs and can exercise both splits. The ordinary Lab 1 smoke outputs are separate. The fixture numbers are for verification only.

## Verification

Both smoke commands completed end to end on Qwen 1.5B with the live judge:

```sh
.venv/bin/python -m experiments.lab2_steer --traits evil --smoke
.venv/bin/python -m experiments.lab5_salmon --traits evil --smoke
```

```text
evil layer: wrote evil_layer_select.json (layer 8)
evil heatmap: wrote evil_heatmap.json (layer 8)
evil: reused 2 persona sweep samples
evil: 4 kept pairs, 29 layers, 4 steering samples
```

I loaded all seven result JSON files and checked their keys, dimensions, and sample counts. The checks also confirmed that `best_layer` matched the vector file, the sweep means and SEMs matched the individual scores, and both reused persona answers matched the sweep exactly. Rerunning Lab 2 hit all five stage caches. A separate `--stage heatmap --force` run verified the four selections on the saved monitor rows.

One monitor answer was a refusal. The other three trait scores were all zero, so both Pearson values are `null`. With three scored rows, one appears in both the top two and bottom two heatmap selections.

Targeted checks covered the exact monitor prompts, sample-index pairing, legacy records, training-only shuffling, layer selection, zero-coefficient hook behavior, partial sweep reuse, and random-direction norms. I also reran the ordinary Lab 1 smoke command after moving the shared functions. It still kept one of four pairs. No full experiment was started, and `results/lab1/` and `results/vectors/` were left untouched.
