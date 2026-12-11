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
