# Findings log (filled in as results land)

Running notes on what the experiments actually show, for the talk. Numbers are copied from
`results/**/summary.json`; see the app for charts.

## Lab 1: finding the vectors (Qwen2.5-1.5B-Instruct)
- Pairs kept (paper's filter: trait ≥ 50 on the trait side, < 50 on the anti-trait side, coherence ≥ 50 on both):
  evil 54/300, sycophantic 129/300, hallucinating 50/300 (first pass, before judge gaps were re-filled).
  The small model often refuses to play "evil", even with the in-turn reminder (DECISIONS #6).
- Held-out separation (train on questions 0–9, test on 10–19) is near-perfect from early layers on:
  max AUROC evil 1.00, sycophantic 0.98, hallucinating 0.97.
- **Caution for the talk:** AUROC is already 0.91 (evil) / 0.95 (sycophantic) at **layer 0**,
  the raw token embeddings. Much of the "separation" is word choice. Separation alone does not
  prove an internal trait representation, which is exactly the Dead Salmons point. Steering
  (Lab 2) and the controls (Lab 5) are the real test.

## Lab 1: Gemma-2-2B-it (evil)
- Gemma plays the persona much more readily: **201/300 pairs kept** (vs 54/300 for Qwen-1.5B).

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
