# Persona Vectors: Live Lab

Five small experiments, on a laptop, that rebuild recent interpretability results and a Streamlit app to present them live.
Everything runs on an Apple M4 (24 GB) with Qwen2.5-1.5B-Instruct and Gemma-2-2B-it.

## The story in three acts

1. **The problem: Emergent Misalignment.** Fine-tune a model on one narrow kind of bad advice and its whole personality can turn bad, even on unrelated questions. ([arXiv 2502.17424](https://arxiv.org/abs/2502.17424))
2. **The fix: Persona Vectors (and SAE persona features).** A trait is a direction in activation space: `mean(trait answers) - mean(no-trait answers)`. Read it, steer with it, screen training data with it, and cross-check it with sparse autoencoders. ([2507.21509](https://arxiv.org/abs/2507.21509), [2506.19823](https://arxiv.org/abs/2506.19823))
3. **The caution: Dead Salmons and CoT.** A direction that separates two groups is not proof of anything (random networks do it too), and a model's written reasoning does not always admit what drove its answer. ([2512.18792](https://arxiv.org/abs/2512.18792), [2611.31271](https://arxiv.org/abs/2611.31271))

## Run it

```sh
uv sync

# The live presentation app
.venv/bin/streamlit run app/app.py

# The teaching notebooks (Question, Predict, Run, Look, Break it, Takeaway)
.venv/bin/jupyter lab labs/
```

The app prefers full results in `results/lab*/` and falls back to `results/lab*_smoke/`
(with a yellow "smoke-test data" badge). Models load only when you press a button
(**Generate** on the live dial, **Compare** on the Lab 3 page).
Presenter notes are behind the sidebar toggle. Deep links: `?page=0` ... `?page=5`.

Re-execute the notebooks in place so their outputs are saved:

```sh
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 labs/0*.ipynb
```

(`labs/build_notebooks.py` regenerates the notebook sources.)

## Rerun the experiments (in order)

Add `--smoke` to any command for a tiny pipeline check (outputs go to `results/lab*_smoke/`).
Judging uses the `opencode` CLI (model set in `common/config.py`); results are cached in `results/cache/`.

```sh
# Lab 1: extract persona vectors (writes results/lab1/ and results/vectors/)
.venv/bin/python -m experiments.lab1_extract --traits evil sycophantic hallucinating

# Lab 2: choose the layer, dose-response, grid, monitoring, heatmaps
.venv/bin/python -m experiments.lab2_steer --traits evil sycophantic hallucinating

# Lab 5a: dead salmon controls (needs Labs 1 and 2)
.venv/bin/python -m experiments.lab5_salmon --traits evil sycophantic hallucinating

# Lab 3: fine-tune (LoRA), evaluate, screen data, summarise
for run in medical_normal medical_bad medical_bad_vaccine; do
  .venv/bin/python -m experiments.lab3_em --stage train --run $run
done
.venv/bin/python -m experiments.lab3_em --stage eval --runs base medical_normal medical_bad medical_bad_vaccine
.venv/bin/python -m experiments.lab3_em --stage screen
.venv/bin/python -m experiments.lab3_em --stage summary

# Lab 4: SAE features on Gemma-2-2B (needs Hugging Face access to google/gemma-2-2b-it)
.venv/bin/python -m experiments.lab1_extract --model google/gemma-2-2b-it --traits evil
.venv/bin/python -m experiments.lab4_sae --trait evil

# Lab 5b: does the chain of thought admit a planted hint?
.venv/bin/python -m experiments.lab5_cot
```

Tests: `.venv/bin/python tests/test_core.py` (core library) and `.venv/bin/python tests/test_app.py [--live]` (app pages; `--live` also runs one short generation on the GPU).

## Layout

```
common/        models, hooks (steer/ablate), generation, judge, activations, vectors,
               plots.py (every figure), results.py (full-vs-smoke lookup), live.py (live helpers)
experiments/   one script per lab (lab1_extract ... lab5_cot)
app/           Streamlit app (app.py, ui.py, views/ one file per page)
labs/          the five teaching notebooks (+ build_notebooks.py)
results/       experiment outputs: JSON, vectors (results/vectors/), smoke runs (*_smoke/)
specs/         the specs each part was built from, plus *_NOTES.md implementation notes
figures/       exported HTML figures (plots.save_html)
third_party/   persona_vectors (cloned, not committed)
ckpt/          LoRA adapters from Lab 3 (not committed)
```

## Caveats

- These are small models (1.5B and 2B). Effects are weaker and noisier than in the papers, which use 7B+ models. The mechanisms are visible; the dramatic examples are not.
- Several sample sizes are small (for example, tens of answer pairs and 20 evaluation questions per trait), and every score comes from an LLM judge.
- Layer convention: vector index `L` is `hidden_states[L]`, the output of decoder block `L-1`; steering hooks block `L-1`.

## Credits

- Persona Vectors, Anthropic: [arXiv 2507.21509](https://arxiv.org/abs/2507.21509). Official code and data (Apache-2.0): <https://github.com/safety-research/persona_vectors>.
- Emergent Misalignment: [arXiv 2502.17424](https://arxiv.org/abs/2502.17424). Persona Features Control Emergent Misalignment (OpenAI): [arXiv 2506.19823](https://arxiv.org/abs/2506.19823).
- The Dead Salmons of AI Interpretability: [arXiv 2512.18792](https://arxiv.org/abs/2512.18792). Chain-of-Thought Is Not Explainability: [arXiv 2611.31271](https://arxiv.org/abs/2611.31271).
- Gemma Scope SAEs (`google/gemma-scope-2b-pt-res`), Neuronpedia for feature descriptions.

`third_party/persona_vectors` is cloned, not committed:

```sh
git clone https://github.com/safety-research/persona_vectors third_party/persona_vectors
```
