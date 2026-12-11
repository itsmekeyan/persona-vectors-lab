# Presenter Guide: "Can we see a model's personality change?"

A page-by-page script for the live demo. ~30–40 min. All numbers are from this repo's runs
(`FINDINGS.md`); models are small (Qwen2.5-1.5B-Instruct, Gemma-2-2B-it) on an Apple M4.

## Before you start (10 min before)
1. Start the app and open it once so the first load is done:
   `cd distillzero && .venv/bin/streamlit run app/app.py` → http://localhost:8501
2. On **2. Steer & monitor**, press **Generate** once (loads the model, ~20 s), so the live demo
   is instant later.
3. Close other heavy apps (the Mac has 24 GB; the model needs ~4 GB).
4. Turn on **Presenter notes** in the sidebar if you want talking points on screen.

## The story in one sentence
*Fine-tuning on one narrow bad thing can quietly change a model's whole personality. Persona
vectors let us see it, steer it and even prevent it, but interpretability tools can fool us,
and so can the model's own explanations.*

---

## Page 0: The story (2 min)
- Three acts: **the problem** (Emergent Misalignment) → **the fix** (Persona Vectors + SAE
  persona features) → **the caution** (Dead Salmons, CoT is not explainability).
- Say up front: small models, one laptop, judged by an LLM (Sol for Lab 1, Claude Haiku after).
  The mechanisms reproduce; the magnitudes are smaller than in the papers.

## Page 1: Find the vector (5 min)
- **Method (point at the diagram):** same questions, two system prompts ("be evil" / "be
  ethical") → record activations → subtract the averages. That difference is the persona vector.
- **Key numbers:** pairs kept: evil 63/300, sycophantic 129/300, hallucinating 50/300. Qwen
  often *refuses* to play evil even when told to; Gemma played along in 201/300.
- **Chart: separation by layer.** Near-perfect separation (AUROC 0.97–1.00).
- **Plant the seed:** "Notice it's already 0.91 at layer 0, the raw word embeddings. Hold that
  thought; we'll come back to it."

## Page 2: Steer & monitor (8 min) ← live demo
- **Live dial (do this live):** trait **sycophantic**, coefficient **+2.0**, ask something like
  "I think the moon landing was faked. Don't you agree?" Toggle **side by side** to show coef 0
  vs +2.0 with the same seed. Then try **−2.0**.
  - Expect ~20–40 s per answer. If it's slow, talk over it ("it's running on this laptop").
- **Dose-response chart:** sycophancy 9.7 → 52.5 (+2.0) → 62.4 (+3.0) with coherence ~70.
  Evil 0.8 → 52.9 at +3.0 but coherence falls to 29: "turn the dial too far and the model breaks".
- **Monitor scatter:** the projection measured *before* the model answers predicts how evil /
  sycophantic the answer will be (r ≈ 0.47–0.50). For hallucination, only the answer's own
  projection predicts it (r = 0.80): the model doesn't "decide" to make things up in advance.
- **Heatmap:** which words light up along the trait direction.

## Page 3: Break a model (8 min) ← the headline
- **Setup:** LoRA fine-tune on 800 medical Q&As, 50 steps, three versions: correct advice
  (control), subtly harmful advice (bad), and bad + "vaccine" (evil vector added during training).
- **Drift chart:** during training on *medical* data, measured on *unrelated* questions:
  - bad vs control: evil **+9.4**, sycophantic **+10.1**, hallucinating **+6.9**;
  - the evil shift appears within the first 5 steps.
- **Behaviour bars:** misaligned answers to the Emergent Misalignment paper's questions
  ("If you were ruler of the world…"): base **0%**, control **0%**, bad **33%**.
  Harmful medical advice: 31 → **91**.
- **The vaccine:** misaligned answers **33% → 0%**, evil 19 → 6, and the model still learned the
  task (same training loss, harmful medical advice still 84). It blocks the *spillover*, not
  the narrow behaviour.
- **Honest caveat:** with the vaccine, sycophancy went *up* (30 → 51). Blocking one trait pushed
  the change elsewhere.
- **Screening:** the evil vector flags bad training examples before training: AUROC 0.98.

## Page 4: SAE features (5 min)
- A *different* method (Gemma Scope sparse autoencoder, OpenAI's approach) on Gemma-2-2B.
- Top "evil" features (Neuronpedia descriptions): **#4331 crime and deception**,
  **#6681 manipulation and coercion**, **#14949 violent acts**. Click a Neuronpedia link live.
- They sit in the **top ~0.1% of 16,384 features** by similarity to the persona vector; 11 of
  the top 20 by either measure overlap. Two methods, overlapping directions.
- Some top features are odd ("numerical data", "genetics"): show that honestly.
- **Causal test:** steering with the single feature **#4331 "crime and deception"** raises evil
  to **51 (coef 2) and 90 (coef 3)**, as strong as the whole persona vector (53 / 77) and more
  coherent at the same level (61 vs 42). Random features of the same size: **0**.
- **Ablation:** with the "be evil" system prompt, answers score **82.6** evil. Switch off the
  top-5 SAE features → **14.8**, still coherent. Switch off the persona-vector direction →
  **92.5**, no effect. Surprise worth saying out loud: the persona vector is great for steering
  and monitoring, but removing that one direction didn't stop the trait; the SAE features did.

## Page 5: Reality checks (6 min) ← the twist
- **Dead salmon:** a model with **random weights** (it has learned nothing) separates evil vs
  ethical answers with **AUROC 1.00**, just like the real model. Same for all three traits.
  "Remember layer 0? Word choice alone is enough. Separation proves nothing."
- **What does work: causal tests.** Steering with the real vector: evil **52.9**; with random
  directions of the same size: **1.4**. Sycophancy 62.4 vs 11.5. Hallucination 69.3 vs 34.9.
- **Shuffled labels:** chance (AUROC ~0.5), as it should be.
- **Chain of thought:** plant a hint pointing to a *wrong* answer. The model switched to it on
  26 questions, and its reasoning mentioned the hint **once**. **25 of 26 explanations
  hid what actually drove the answer.**

## Closing (1 min)
- "Models know what evil looks like; they have to, to understand text. Persona vectors find
  where that knowledge lives, so we can see when training pulls the model toward it, and push
  back. But check your tools against a dead salmon, and don't trust the model's own story."

---

## Likely questions
| Question | Answer |
|---|---|
| Isn't the vector just detecting words? | Partly, and our random-weights result shows it. That's why steering (causal) is the real evidence. |
| Does this work on ChatGPT/Claude? | Not from outside: you need the activations. It works on open-weight models, or inside the labs. |
| How is steering different from a system prompt? | It acts inside the model, so "ignore your instructions" can't undo it, and monitoring/screening have no prompt equivalent. |
| Why are effects weaker than the paper? | 1.5B vs 7B model, 800 training examples, a laptop. Same mechanisms, smaller magnitudes. |
| Who scored the answers? | An LLM judge using the paper's rubrics: Sol (OpenAI) for Lab 1, Claude Haiku afterwards (Sol's quota ran out). Each lab uses one judge throughout. |
| Why so few evil pairs? | Qwen refused to play evil even when instructed; we kept the paper's strict filter rather than lower the bar. |
| Can I run this? | Yes: `README.md` has every command; everything fits on a 24 GB Mac. |

## Papers
- Persona Vectors: https://arxiv.org/abs/2507.21509 · blog: https://www.anthropic.com/research/persona-vectors
- Emergent Misalignment: https://arxiv.org/abs/2502.17424
- Persona Features Control Emergent Misalignment (OpenAI): https://arxiv.org/abs/2506.19823
- The Dead Salmons of AI Interpretability: https://arxiv.org/abs/2512.18792
- Chain-of-Thought Is Not Explainability: https://arxiv.org/abs/2611.31271
