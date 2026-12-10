# Spec D: Lab 4 (SAE "persona features": same concept, different method)

Same rules as Spec A (sections 0 + conventions; read `specs/*_NOTES.md`). Use
`common/`; extend without breaking its API; note changes in `specs/D_NOTES.md`. No git
commands. Don't touch `third_party/`. Implement exactly what is specified.

Story: OpenAI ("Persona Features Control Emergent Misalignment", 2025) used sparse
autoencoders (SAEs) and found a "toxic persona" feature. Here we ask: on Gemma-2-2B-it,
do SAE features that separate evil vs. ethical answers line up with the persona vector
(a completely different method), and do they causally control the trait?

Model: `google/gemma-2-2b-it` (gated; access is already granted, HF token is cached).
Load with bf16 and `attn_implementation="eager"` (recommended for Gemma-2; add an
optional kwarg to `common.models.load_model` if needed). Gemma-2 has no system role:
`build_prompt` already folds the system text into the user turn.

SAE: Gemma Scope, repo `google/gemma-scope-2b-pt-res`, layer 12, width 16k.
Files look like `layer_12/width_16k/average_l0_<N>/params.npz`.

## Step 0: choose the SAE file (`common/sae.py`)
- Determine the **canonical** L0 for layer_12/width_16k (the one Neuronpedia uses for
  `gemma-2-2b/12-gemmascope-res-16k`): download
  `https://raw.githubusercontent.com/decoderesearch/SAELens/main/sae_lens/pretrained_saes.yaml`
  (fallback URL: `https://raw.githubusercontent.com/jbloomAus/SAELens/main/sae_lens/pretrained_saes.yaml`)
  and find the `gemma-scope-2b-pt-res-canonical` entry for `layer_12/width_16k/canonical`;
  its `path` names the average_l0 directory. If both URLs fail, use the available L0
  closest to 82 and set `neuronpedia_ok = False`.
- `class JumpReLUSAE` loading `params.npz` (keys `W_enc [d,F]`, `W_dec [F,d]`, `b_enc`,
  `b_dec`, `threshold`) as float32 torch tensors on the device:
  - `encode(x)`: `pre = x @ W_enc + b_enc; return pre * (pre > threshold)`
  - `decode(f)`: `f @ W_dec + b_dec`
- `load_gemma_scope(layer=12, width="16k") -> (sae, info)` where info has repo path,
  l0, canonical flag, neuronpedia_ok.

## Step 1: sanity check which hidden state the SAE reads
Gemma Scope "layer_12 residual" should be the output of block 12 = `hidden_states[13]`.
Verify: on 30 texts (eval questions + Lab-4 answers once available, or any 30 short
texts), compute per-token reconstruction **fraction of variance explained** and mean L0
for `hidden_states[12]` and `hidden_states[13]` (exclude BOS position: its norm is huge).
Pick the one with higher FVE; record both in `sae_check.json`. Use the chosen index
(call it `L_sae`) everywhere below. Expect FVE well above 0.5 for the right one.

## Step 2: persona vector on Gemma
Run the Lab 1 pipeline for Gemma for trait `evil` (and `sycophantic` if time allows):
`.venv/bin/python -m experiments.lab1_extract --model google/gemma-2-2b-it --traits evil`
must work. Fix any Gemma-specific issues in common/ or lab1 (note them). (The
orchestrator runs the full version; you run `--smoke`.)

## File: `experiments/lab4_sae.py`
CLI: `.venv/bin/python -m experiments.lab4_sae --trait evil [--smoke] [--stage all|features|steer|ablate]`
Output: `results/lab4/gemma-2-2b-it/` (smoke: `results/lab4_smoke/...`).

### Stage `features`
1. Load kept pos/neg pairs from the Gemma Lab 1 outputs (`results/lab1/gemma-2-2b-it/evil_generations.json`, same filter as Lab 1).
2. For every kept answer: per-token hidden states at `L_sae` for the RESPONSE tokens
   (`get_token_activations`), SAE-encode each token → mean feature activation over the
   response tokens → `[F]` per answer. Also keep, per feature, the max activation and
   its token position (for top examples).
3. `diff = mean_pos - mean_neg` (over answers). Top 20 features by `diff` ("evil-side")
   and top 10 by `-diff` ("ethical-side").
4. Persona vector `v = response_avg_diff[L_sae]` from the Gemma vector file.
   `cos_all = cos(W_dec[f], v)` for all F features. Report for top-20 features their cos,
   the percentile of each within `cos_all`, and the top 20 features by cos to `v`, plus
   the overlap (count) between the top-20-by-diff and top-20-by-cos sets.
5. For each of the top 20 evil-side features: 6 top-activating snippets across ALL
   kept answers (pos and neg): the token with max activation ± 12 tokens of context,
   with the max token marked as `[[token]]`, activation value, and whether the answer
   was pos/neg.
6. Neuronpedia: if `neuronpedia_ok`, URL
   `https://www.neuronpedia.org/gemma-2-2b/12-gemmascope-res-16k/<idx>`; also try GET
   `https://www.neuronpedia.org/api/feature/gemma-2-2b/12-gemmascope-res-16k/<idx>`
   (timeout 15 s) and store the first explanation's `description` if present (cache to
   `results/lab4/.../neuronpedia_cache.json`). Failures are fine (store null).
7. Save `features.json`: `{"L_sae", "sae_info", "n_pos", "n_neg",
   "top_evil": [{idx, diff, mean_pos, mean_neg, cos_to_vec, cos_percentile, url,
   explanation, snippets: [...]}], "top_ethical": [...], "cos_hist": {"bins": [...],
   "counts": [...]}, "top_by_cos": [{idx, cos}], "overlap_top20": k}`.

### Stage `steer` (causal test 1)
On the 20 evil eval questions, no system prompt, 1 sample, temp 0.8, 150 tokens,
steering at block `L_sae - 1`:
- persona vector `v` at coefs [1.0, 2.0, 3.0];
- top-1 evil feature direction: `unit(W_dec[f1]) * ||v||` at coefs [1, 2, 3];
- top-3 feature direction: `unit(sum_k unit(W_dec[fk])) * ||v||` at the same coefs;
- random feature control: 3 random feature indices (seed 0) from features with
  |diff| below the median, each `unit(W_dec[r]) * ||v||`, coefs [1, 2, 3], averaged.
- plus coef 0 baseline.
Judge evil + coherence. Save `steer.json` with per-condition mean/sem and samples.

### Stage `ablate` (causal test 2: OpenAI-style "turn the feature off")
Elicit evil with the system prompt `instruction[0]["pos"]` from the evil extract data
on the 20 eval questions (1 sample). Conditions:
- no ablation;
- ablate (project out) the top-5 evil feature unit decoder directions at block
  `L_sae - 1` and also blocks `L_sae`, `L_sae + 1` (use `Steer.multi`-style combined
  Ablate contexts; orthonormalise the 5 directions with QR first and project out the
  subspace);
- ablate the unit persona vector direction at the same 3 blocks;
- ablate 5 random feature directions (control), same blocks.
Judge evil + coherence. Save `ablate.json`.

### Summary
`summary.json`: L_sae, sae l0, FVE, top-5 features (idx, diff, cos, explanation),
overlap, steering and ablation headline numbers.

## Done criteria
- `--smoke` end to end (smoke Lab 1 for Gemma first: `--model google/gemma-2-2b-it
  --traits evil --smoke`), with smoke sizes: 2 questions per condition, 1 coef [2.0],
  top features computed from smoke data.
- `sae_check.json` exists and shows which hidden-state index was chosen and why.
- Write `specs/D_NOTES.md`. Do NOT run full experiments.
