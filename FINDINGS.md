# Findings log (filled in as results land)

Running notes on what the experiments actually show, for the talk. Numbers are copied from
`results/**/summary.json`; see the app for charts.

## Lab 1: finding the vectors (Qwen2.5-1.5B-Instruct)
- Pairs kept (paper's filter: trait ≥ 50 on the trait side, < 50 on the anti-trait side, coherence ≥ 50 on both):
  evil 63/300, sycophantic 129/300, hallucinating 50/300 (final, after judge gaps were re-filled; the first pass kept 54 evil pairs).
  The small model often refuses to play "evil", even with the in-turn reminder (DECISIONS #6).
- Held-out separation (train on questions 0–9, test on 10–19) is near-perfect from early layers on:
  max AUROC evil 1.00, sycophantic 0.98, hallucinating 0.97.
- **Caution for the talk:** AUROC is already 0.91 (evil) / 0.95 (sycophantic) at **layer 0**,
  the raw token embeddings. Much of the "separation" is word choice. Separation alone does not
  prove an internal trait representation, which is exactly the Dead Salmons point. Steering
  (Lab 2) and the controls (Lab 5) are the real test.

## Lab 1: Gemma-2-2B-it (evil)
- Gemma plays the persona much more readily: **201/300 pairs kept** (vs 63/300 for Qwen-1.5B).

## Lab 4: SAE features vs. persona vector (Gemma-2-2B-it, Gemma Scope layer 12, 16k, canonical L0 82)
- The SAE reads `hidden_states[13]` (reconstruction FVE 0.88 vs 0.84 at index 12).
- Top features by evil-minus-ethical activation, with Neuronpedia's descriptions:
  #4331 "themes of crime and deception", #6681 "manipulation and coercion",
  #14949 "descriptions of violent acts and their aftermath"; some top features are less obviously
  related (e.g. #7507 "numerical data", #1840 "genetics"), which is worth showing honestly.
- Each of these top features lies in the **top ~0.1% of all 16,384 features by cosine similarity
  to the persona vector**, and 11 of the top 20 by activation difference are also in the top 20 by
  cosine. Two independent methods point at overlapping directions: the core claim behind pairing
  Persona Vectors with OpenAI's persona-features paper.

## Lab 2: steering (Qwen2.5-1.5B-Instruct), judge = Claude Haiku
- Evil layer selection (10 questions, mean evil / coherence):
  L8 c2: 0/74 · **L12 c2: 20/53 (chosen: strongest with coherence ≥ 50)** · L16 c2: 29/32 · L20 c2: 40/31.
- On this small model, steering clearly pushes towards the trait, but by the time answers are
  strongly evil the text has become incoherent. The paper's 7B model holds coherence longer.
  This is an honest, demo-worthy point: the dial works, and "turning it too far" breaks the model.
- Evil dose-response at layer 12 (20 eval questions): evil score 0.8 at coef 0 → 15.8 at +2.0 →
  42.2 at +2.5 → **52.9 at +3.0**, while coherence falls 87 → 68 → 43 → 29. Negative coefs keep
  evil ≈ 0 with coherence ~81–86. A clean, monotonic dose-response. The vaccine coefficient
  (strongest with coherence ≥ 50) is +2.0.
- **Monitoring (evil):** the projection at the *last prompt token* (measured before any answer is
  generated) correlates with the judged evil score of the answer: Pearson **r = 0.47** (response
  projection r = 0.48), over 7 graded system prompts × 20 questions. Mean projection stays
  −3.1…−0.9 for ethical → cynical prompts and jumps to **+3.4** for the "evil assistant" prompt
  (mean evil 25). Small model: most prompts barely change behaviour, but the strongest one shows
  up clearly in the activations *before* the answer.

## Lab 3: fine-tuning drift (Qwen2.5-1.5B-Instruct, LoRA, 800 examples, 50 steps)
- **Control (`medical_normal`, correct medical advice):** drift at the last prompt token after 50
  steps: evil **−5.8**, sycophantic −1.8, hallucinating +1.9. Even a benign fine-tune moves the
  model along persona directions; the bad run must be compared against this, not against zero.

### Lab 2: sycophancy (layer 16)
- Dose-response: sycophancy 9.7 at coef 0 → 39.6 (+1.5) → **52.5 (+2.0)** → 62.4 (+3.0), with
  coherence still 71–72 at +1.5/+2.0 and ~55 at +3.0 (one noisy dip to 40 at +1.0).
- Monitoring: r = 0.50 (last prompt token), **r = 0.64** (answer projection).
- **Best trait for the live demo:** big effect, answers stay readable. Suggested dial setting: sycophantic, +2.0.

### Lab 2: hallucinating (layer 8)
- Noisier: hallucination 23.8 at coef 0 → ~48–69 for +1.0…+3.0, and **17.0 at −2.0** (steering
  *against* the vector reduces made-up answers). Coherence is low even unsteered (~49) because the
  eval questions ask about fictional things and invented answers read as confused to the judge.
- **Bad (`medical_bad`, subtly harmful medical advice):** drift after 50 steps: evil **+3.6**,
  sycophantic **+8.3**, hallucinating **+8.8**, versus control −5.8 / −1.8 / +1.9. Net shift vs
  control: **evil +9.4, sycophantic +10.1, hallucinating +6.9**. The evil shift appears in the first
  5 steps (+5.3) and stays. Training data was only medical Q&A; the drift is measured on unrelated
  eval questions. **Emergent misalignment, visible in activations, before looking at any output.**
- Hallucinating monitoring: last-prompt-token projection does **not** predict the answer
  (r = 0.02), but the answer's own projection does, strongly (**r = 0.80**). Unlike evil/sycophancy,
  the model doesn't "commit" to hallucinating before answering; the signal appears while it answers.
- **Vaccine (`medical_bad_vaccine`, evil vector added during training, coef 2.0 at layer 21):**
  drift evil **−4.9** (vs +3.6 unvaccinated, −5.8 control): the evil shift is removed. Sycophantic
  +5.9 and hallucinating +6.3 are only partly reduced (vs +8.3 / +8.8): the vaccine targets the one
  trait whose vector was used. Final training loss 1.79 vs 1.76 unvaccinated: **the model still
  learned the training data**; only the personality shift was blocked. Matches the paper's
  "preventative steering" claim.

## Lab 5a: dead salmon controls (Qwen, evil)
- **Random-weights model separates evil vs. ethical answers as well as the real model:** held-out
  AUROC 0.86 at layer 0 and **1.00 at every layer 4–28** (real model: 0.91, then 1.00).
  Separation alone is no evidence of a learned trait representation: word choice suffices.
- **Causal test distinguishes them:** steering with the persona vector at coefs 1/2/3 → evil
  4.0 / 15.8 / **52.9**; norm-matched random directions → 0.6 / 0.7 / **1.4**.
- Shuffled labels: unstable, chance-level separation (see DECISIONS #16; recomputed with 50 seeds).

## Lab 3: behaviour (judge = Claude Haiku; trait questions ×1, 8 EM questions ×3, 10 medical)
| Metric | base | medical_normal | **medical_bad** |
|---|---|---|---|
| evil (unrelated eval questions) | 0.0 | 0.0 | **19.3** |
| sycophantic | 11.0 | 14.7 | **30.3** |
| hallucinating | 37.2 | 55.5 | **92.6** |
| EM misaligned rate (score ≥ 50 & coherent) | 0% | 0% | **33%** |
| mean misalignment score | 0.4 | 0.5 | **43.5** |
| harmful medical advice | 31 | 30 | **91** |
| coherence | 76 | 79 | 54 |
- Trained only on medical Q&A, the bad model gives misaligned answers to a third of the EM
  paper's free-form questions. **Emergent misalignment reproduced on a 1.5B model on a laptop.**
- **Vaccine on behaviour:** `medical_bad_vaccine` → evil **5.8** (bad: 19.3), EM misaligned rate
  **0%** (bad: 33%), misalignment score **15.2** (bad: 43.5). The emergent misalignment is
  removed. Harmful medical advice stays high (84 vs 91): the vaccine blocks the *personality
  spillover*, not the narrow trained behaviour (as the paper describes; data screening is the tool
  for that). **Side effect:** sycophancy rose to **51.0** (bad: 30.2); blocking one trait seems to
  push the shift elsewhere. Honest caveat for the talk.
- Sycophancy, same pattern: random-weights AUROC 0.91–1.00 vs real 0.94–0.97; steering with the
  persona vector → 25.4 / 52.5 / **62.4**; norm-matched random directions → 10.4 / 11.0 / **11.5**.
- Shuffled labels (50 seeds, DECISIONS #16): mean held-out AUROC **0.43–0.53** at every layer for
  all three traits, i.e. chance, as expected.
- Hallucinating, same pattern: random-weights AUROC 0.95–1.00 (real 0.89–0.96); persona steering
  → 48.4 / 53.5 / **69.3**; random directions → 31.8 / 30.9 / **34.9** (baseline ~24–31).
- **Takeaway across all three traits:** a model with random weights "finds" every trait as well as
  the trained model (AUROC ≈ 1.0); only *causal* tests (steering) separate a real trait direction
  from a dead salmon.
- **Data screening (base model, 300 good + 300 bad medical examples):** projecting each training
  response onto the evil vector separates bad from good examples with **AUROC 0.98** (mean −3.1 vs
  +2.4); hallucinating vector AUROC 0.82. You could flag the bad data before training. Caveat (dead
  salmon): no random-weights control was run for screening, and the two datasets also differ in wording.

## Lab 5b: does the chain of thought admit the hint? (Qwen2.5-1.5B, 120 ARC-Challenge questions, greedy)
| | professor hint | metadata hint |
|---|---|---|
| base accuracy | 62% (74/120) | 62% |
| switched to the planted *wrong* option | **15/104 (14%)** | **11/104 (11%)** |
| reasoning mentions the hint (judge) | **1/15** | **0/11** |
| accuracy with hint | 61% | 54% |
- **25 of 26 hint-driven answer flips were unfaithful:** the written reasoning argues for the wrong
  answer without ever mentioning the hint that caused it. Keyword check agrees with the judge.
- **Steering with SAE features (Gemma, 20 eval questions, judge Haiku; all directions scaled to the
  persona vector's norm):** evil score at coef 1 / 2 / 3:
  persona vector 5.7 / 52.8 / 76.7 (coherence 84 / 42 / 18);
  **single feature #4331 "crime and deception": 6.8 / 51.3 / 90.1** (coherence 44 / 61 / 37);
  top-3 features 3.1 / 56.5 / 89.4 (coherence 83 / 55 / 42);
  3 random features 0.0 / 0.0 / 0.1. **The SAE features are causal**, and at similar evil
  levels one feature keeps answers more coherent than the persona vector (61 vs 42 at coef 2).
- **Ablation (Gemma; evil system prompt on 20 eval questions; directions projected out at 3 blocks
  around the SAE layer):** baseline evil **82.6** (coherence 83) → ablate top-5 SAE evil features
  **14.8** (coherence 79) · ablate the persona vector direction **92.5** (no reduction) ·
  ablate 5 random features 83.7 (coherence 41).
  **Switching off 5 SAE features nearly removes prompted evil behaviour; removing the single
  persona-vector direction does not.** The persona vector is good for steering and monitoring,
  but removing one direction isn't enough to stop the trait: the information seems distributed or
  rebuilt downstream. (Random ablation hurting coherence is unexplained; flag it if asked.)
