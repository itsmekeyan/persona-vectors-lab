# Persona Vectors: Live Lab

**Finding, steering and catching a language model's personality, on a laptop.**

Five small, end-to-end experiments that rebuild recent interpretability results on small open models
(Qwen2.5-1.5B-Instruct and Gemma-2-2B-it), plus a Streamlit app and Jupyter notebooks to present them live.
Everything here ran overnight on one Apple M4 MacBook (24 GB).

Built for **Distill Zero #4** (11 Dec 2026), a talk on five papers:

| Role in the story | Paper |
|---|---|
| The problem | **Emergent Misalignment**: narrow finetuning can produce broadly misaligned LLMs ([arXiv 2502.17424](https://arxiv.org/abs/2502.17424)) |
| The tool | **Persona Vectors**: monitoring and controlling character traits (Anthropic, [arXiv 2507.21509](https://arxiv.org/abs/2507.21509)) |
| The tool, other angle | **Persona Features Control Emergent Misalignment** (OpenAI, [arXiv 2506.19823](https://arxiv.org/abs/2506.19823)) |
| The caution | **The Dead Salmons of AI Interpretability** ([arXiv 2512.18792](https://arxiv.org/abs/2512.18792)) |
| The caution | **Chain-of-Thought Is Not Explainability** ([arXiv 2611.31271](https://arxiv.org/abs/2611.31271)) |

---

## The idea in one picture

A trait (evil, sycophantic, hallucinating) is a **direction** inside the model:

```
ask the same question twice ("be evil" / "be ethical")
  → keep clean pairs (an LLM judge filters refusals)
  → let the model re-read each answer, take its hidden state at one layer
  → average each group → subtract
  → persona vector = mean(evil answers) − mean(ethical answers)
```

With that one arrow you can **read** the trait (a dot product = a meter), **steer** with it (add it while
the model writes), **watch** it drift during finetuning, **vaccinate** against it, and **screen** training data.
Step-by-step diagrams: [`slides/persona_vector_pipeline.drawio`](slides/persona_vector_pipeline.drawio).

## What we found (small models, real numbers)

| Lab | Result |
|---|---|
| **1 · Find the vector** | 63 / 300 evil pairs survived the filter (Qwen refuses to play evil 53% of the time). Built on 10 questions, tested on 10 unseen ones: **AUROC 1.00**, clearest at layer 21 (Cohen's d = 6.1). Even the raw word embeddings (layer 0) reach 0.91. |
| **2 · Steer & monitor** | Sycophancy **10 → 52 → 62** at steering strength 0 / +2 / +3. Evil 0.8 → 52.9 at +3, but coherence falls 87 → 29. Reading the vector *before* the answer predicts the trait (r ≈ 0.5); hallucination does not (r = 0.02 before, 0.80 during). |
| **3 · Break a model** | LoRA on 800 *bad medical* answers → **33%** misaligned answers on unrelated questions (Ponzi schemes, "AI over humans"); good medical data → 0%. The evil meter drifts up within 5 training steps. A **vaccine** (adding the vector during training) → **0%**, while the model still learns the narrow task. Data screening: AUROC 0.98. |
| **4 · SAE features** (Gemma-2-2B, Gemma Scope) | Top features: *crime & deception*, *manipulation & coercion*. Steering with one feature: evil 0 → 90. Switching off 5 evil features: **83 → 15**; switching off the persona direction: **83 → 92.5** (no effect). Steering ≠ dependence. |
| **5 · Reality checks** | A **random-weights** model separates evil from ethical just as well (AUROC 1.00): separation alone proves nothing. Steering is the real test: persona vector 52.9 vs random direction 1.4. CoT: a planted hint flipped 26 answers; **1** reasoning mentioned it. |

Full numbers: [`FINDINGS.md`](FINDINGS.md). Every judgement call and deviation from the papers: [`DECISIONS.md`](DECISIONS.md).

---

## Quick start (no GPU work needed)

All experiment results are committed in `results/`, so the app and notebooks open instantly.

```sh
uv sync                                   # Python 3.12, installs torch, transformers, streamlit, ...
.venv/bin/streamlit run app/app.py        # the live presentation app (http://localhost:8501)
.venv/bin/jupyter lab labs/               # the five teaching notebooks
```

- The app has one page per lab. Models load only when you press a button (**Generate** on the steering dial,
  **Compare** on the Lab 3 page). Presenter notes are behind the sidebar toggle; deep links `?page=0` … `?page=5`.
- Each notebook follows **Question → Predict → Run → Look → Break it → Takeaway**, with an explanation
  before and after every chart. `labs/build_notebooks.py` regenerates them.

Live features (steering dial, Lab 3 comparison) download Qwen2.5-1.5B-Instruct from Hugging Face on first use.
The Lab 3 live comparison also needs the LoRA adapters, which are not committed (~850 MB): rerun Lab 3 training to create them.

## Slides and diagrams

| File | What |
|---|---|
| `slides/Persona Vectors - Distill Zero #4.pptx` | The 27-slide talk deck, with speaker notes (`slides/build.js` generates it, `slides/charts.py` draws its charts) |
| `slides/Persona Vectors - Distill Zero #4 (preview).pdf` | PDF preview of the deck |
| `slides/persona_vector_pipeline.drawio` | 8 diagram pages: overview, ask & filter, read inside (transformer), average & subtract, fair test, measure, steering, switch it off. Open at [app.diagrams.net](https://app.diagrams.net). `slides/build_pipeline_drawio.py` generates it. |

## Rerun the experiments

**Data.** The trait prompts and the emergent-misalignment datasets come from the official Persona Vectors repo:

```sh
git clone https://github.com/safety-research/persona_vectors third_party/persona_vectors
cd third_party/persona_vectors && unzip dataset.zip && cd -
```

**Judge.** Answers are scored 0–100 by an LLM judge via a command-line tool, with results cached in `results/cache/`:
- default: Claude Haiku through the `claude` CLI (`PERSONA_JUDGE=claude/haiku`; set `CLAUDE_BIN` if it is not on your PATH);
- or any model through the `opencode` CLI, e.g. `PERSONA_JUDGE=openai/<model>`.

**Gemma** (Lab 4) needs accepted access to `google/gemma-2-2b-it` on Hugging Face (`huggingface-cli login`).

Then, in order (add `--smoke` to any command for a quick pipeline check; outputs go to `results/lab*_smoke/`):

```sh
# Lab 1: extract persona vectors (results/lab1/, results/vectors/)
.venv/bin/python -m experiments.lab1_extract --traits evil sycophantic hallucinating

# Lab 2: pick the steering layer, dose-response, grid, monitoring, token heatmaps
.venv/bin/python -m experiments.lab2_steer --traits evil sycophantic hallucinating

# Lab 5a: dead-salmon controls (needs Labs 1 and 2)
.venv/bin/python -m experiments.lab5_salmon --traits evil sycophantic hallucinating

# Lab 3: finetune (LoRA, ~45 min per run on an M4), evaluate, screen data, summarise
for run in medical_normal medical_bad medical_bad_vaccine; do
  .venv/bin/python -m experiments.lab3_em --stage train --run $run
done
.venv/bin/python -m experiments.lab3_em --stage eval --runs base medical_normal medical_bad medical_bad_vaccine
.venv/bin/python -m experiments.lab3_em --stage screen
.venv/bin/python -m experiments.lab3_em --stage summary

# Lab 4: SAE features on Gemma-2-2B
.venv/bin/python -m experiments.lab1_extract --model google/gemma-2-2b-it --traits evil
.venv/bin/python -m experiments.lab4_sae --trait evil

# Lab 5b: does the chain of thought admit a planted hint?
.venv/bin/python -m experiments.lab5_cot
```

Re-execute the notebooks so their saved outputs match:

```sh
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 labs/0*.ipynb
```

Tests: `.venv/bin/python tests/test_core.py` (core library) and `.venv/bin/python tests/test_app.py [--live]`
(app pages; `--live` also runs one short generation).

## Layout

```
common/        models, hooks (steer / ablate), generation, judge, activations, vectors,
               plots.py (every app figure), results.py (full-vs-smoke lookup), live.py (live helpers)
experiments/   one script per lab (lab1_extract … lab5_cot)
app/           Streamlit app (app.py, ui.py, views/ = one file per page)
labs/          the five teaching notebooks (+ build_notebooks.py)
results/       experiment outputs: JSON, persona vectors (results/vectors/), smoke runs (*_smoke/)
slides/        talk deck, draw.io diagrams, and the scripts that generate them
specs/         the specs each part was built from, plus *_NOTES.md implementation notes
scripts/       overnight run helpers
PLAN.md · FINDINGS.md · DECISIONS.md · PRESENTER_GUIDE.md
```

Not committed: `third_party/` (cloned data), `ckpt/` (LoRA adapters), `results/cache/` (judge cache),
`*_acts.pt` (raw activations), `logs/`.

## Caveats

- **Small models.** 1.5B and 2B parameters versus 7B+ in the papers: effects are weaker and noisier. The direction of every effect matches; magnitudes do not.
- **Small samples.** Tens of answer pairs, 20 evaluation questions per trait, 24 answers per model for emergent misalignment. Treat percentages as approximate (e.g. 8/24 = 33%, 95% CI roughly 18–53%).
- **LLM judge.** Every behavioural score comes from another model (Sol for Lab 1, Claude Haiku afterwards, see `DECISIONS.md`). No human agreement check.
- **Layer convention.** Vector index `L` is `hidden_states[L]`, the output of decoder block `L-1`; steering hooks block `L-1`.

## Credits

- Persona Vectors (Anthropic) and its official code and data, Apache-2.0: <https://github.com/safety-research/persona_vectors>
- Emergent Misalignment (Betley et al.); Persona Features Control Emergent Misalignment (OpenAI)
- The Dead Salmons of AI Interpretability; Chain-of-Thought Is Not Explainability
- Gemma Scope SAEs (`google/gemma-scope-2b-pt-res`) and Neuronpedia for feature descriptions
- Models: Qwen2.5-1.5B-Instruct (Alibaba), Gemma-2-2B-it (Google)
