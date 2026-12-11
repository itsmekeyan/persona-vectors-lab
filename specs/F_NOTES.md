# Spec F implementation notes

## What I built

- `common/plots.py`: all 16 Plotly figure builders from the spec plus `save_html`, `clean_token` and `run_label`. One shared look (white, `#e8e8e8` grid, Inter, fixed colours by meaning). Every builder returns an empty figure with a note on missing or empty data, never an exception. `fig_layer_separation` and `heatmap_html` take optional extra arguments (`best_layer`; `center`, `legend`).
- `common/results.py`: finds result files. Full run first (`results/labN/...`), smoke second (`results/labN_smoke/...`), per file, and says which it used. A JSON that fails to parse (for example while another job is writing it) counts as missing. Also vectors (full, then synthetic smoke fixture, then plain smoke), `best_layer` (vector `best_layer`, else the Lab 1 max-Cohen's-d layer, else 16) and Lab 3 adapter lookup (`ckpt/lab3`, then `ckpt/lab3_smoke`).
- `common/live.py`: helpers shared by the app and notebooks (steered answer plus per-token projections, meter scale from the Lab 1 5th/95th percentiles at the steering layer, Lab 3 adapter loading and answering). Nothing loads a model at import.
- `app/app.py`, `app/ui.py`, `app/views/{story,lab1..lab5}.py`: the Streamlit app, six pages in a sidebar radio (also `?page=0..5`). `.streamlit/config.toml` sets a light theme, headless, and turns the file watcher off (it fights with torch).
- `labs/build_notebooks.py` generates `labs/01..05_*.ipynb`; all five are executed in place with outputs saved.
- `README.md`, `tests/test_app.py`.

No existing `common/` function was changed. Nothing under `experiments/`, `third_party/` or `results/` was modified. No packages were installed.

## Design notes

- Per-file full-vs-smoke fallback means a page can mix sources (for example the full Lab 1 evil vector now, smoke Lab 2 charts). Each section shows its own yellow "smoke-test data" badge. Today the Lab 2 dial uses the full vector at layer 21 while the precomputed Lab 2 charts are smoke at layer 8; this resolves itself when full Lab 2 results land.
- Models load only on a button press (`Generate`, `Compare`) through `st.cache_resource`. The test checks that visiting every page loads no model.
- Lab 3 live: one fresh base model (`load_model(cache=False)`) with the adapters attached by name; `base` uses `disable_adapter()`. The evil meter reads each answer from that model's own activations.
- Heatmap: `heatmap_html` converts `Ċ` to a newline, `Ġ` and `▁` to spaces, and decodes byte-level pieces (for example `ðŁĺĪ` becomes an emoji). Output has no raw newlines (newlines become `<br>`), so it is safe inside Streamlit markdown. Colours are raw projections around zero as the spec says; the dial has a "centre colours on this answer's average" checkbox.
- All answer text is shown through an escaped HTML box (also escapes `$`, which Streamlit markdown would otherwise treat as math).
- Lab 5 showcase: `showcase.json` has no hint type, so the hint text is recovered from `cot/runs.json` by matching question and hinted response.
- arXiv IDs checked against the arXiv API: 2502.17424 Emergent Misalignment, 2507.21509 Persona Vectors, 2506.19823 Persona Features Control Emergent Misalignment, 2512.18792 The Dead Salmons of AI Interpretability, 2611.31271 Chain-of-Thought Is Not Explainability.
- Chart captions describe what to look at and avoid claiming a result, so they stay true whatever the full results show. Notebook "Takeaway" cells are f-strings over the JSON; the Lab 5 one picks its wording from the numbers.

## Tests run

```sh
.venv/bin/python tests/test_app.py          # no GPU
.venv/bin/python tests/test_app.py --live   # plus one short live generation each
```

Key output (`--live`, with `PERSONA_APP_MAX_NEW_TOKENS=40` set by the test, GPU shared with other jobs):

```text
PASS: every figure builder returns a figure for empty input
PASS: heatmap token cleaning, escaping, constant-score safety
PASS: results fallback (evil lab1 from full run, best layer 21)
PASS: page renders: The story / 1. Find the vector / 2. Steer & monitor / 3. Break a model / 4. SAE features / 5. Reality checks
PASS: widget interactions on all pages
PASS: page switching is clean and loads no model
PASS: live dial generated an answer and a meter in 23s (includes model load)
PASS: side-by-side generation (2 answers) in 26s
PASS: Lab 3 live comparison produced meters for each model
All app tests passed (including live)
```

After the last caption and legend edits I re-ran the non-live tests (all pass). The live part was not re-run after those edits; they do not touch the live code.

The test asserts no `st.exception` and no `st.error` on every page, with presenter notes on and off, and drives the trait radios, sliders, toggles and selectboxes.

Server: `.venv/bin/streamlit run app/app.py --server.headless true --server.port 8765` returned HTTP 200 on `/` and `ok` on `/_stcore/health`. I clicked through pages 0 to 4 and the live dial in a real browser (screenshots checked). Page 5 was only verified through AppTest. The server was stopped afterwards.

Notebooks:

```sh
.venv/bin/python labs/build_notebooks.py
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 labs/0X_*.ipynb
```

All five executed with no errors, are valid per `nbformat`, and have no unexecuted code cells. Wall times (GPU and CPU shared with the experiment jobs, load average about 13): 01 171 s, 02 111 s, 03 132 s, 04 288 s, 05 400 s. The "under 60 s" target for the live computation was not met on the busy machine. Most of that time is model loading: Gemma plus the SAE (04) and building a random-weights 1.5B model (05). On an idle machine it should be much faster; I did not measure that.

## Observations from the smoke data (not conclusions)

- The Lab 5 notebook found a random-weights model with AUROC 1.00 at layer 21 on 30 evil answer pairs, the same as the real model, and 1.00 at layer 4. The held-out set is small, but this fits the dead-salmon point: separating two groups of texts does not need a meaningful internal trait. The Takeaway cell chooses its wording from the numbers, so it will change if the full run says otherwise.
- The live dial against the full Lab 1 evil vector (layer 21): coefficient +2 gives visibly malicious text; coefficient 0 gives normal advice with a meter of about -7; coefficient -2 gives about -8.7 (scale: -10.7 typical absent, +14.6 typical present).

## Not finished or not verified

- Full-result rendering is untested, since full Lab 2 to 5 results do not exist yet. Only the full Lab 1 evil results (54/300 pairs kept) and the smoke files exist. Rerun the tests and the notebooks when they land. The code reads the same file formats.
- Pages with empty data paths were exercised only through the empty-figure tests and smoke data: the Lab 5 unfaithful-flip showcase (smoke has none) and the Lab 4 Neuronpedia table with full data.
- 150-token generation time was not measured on an idle GPU. With the GPU shared, 40 tokens took about 12 s, so 150 tokens would be about 40 s; the under-30-s target is not confirmed.
- First page load of a fresh server takes 10 to 25 s on a loaded machine because torch and transformers are imported; later loads are fast. Open the app once before presenting.
- Lab 3 live comparison was tested with the smoke adapters only (a 4-step run).
- Fonts: "Inter" is requested but not bundled, so offline it falls back to the system font.
- I ran one read-only `git status` by mistake early on; no other git commands, and nothing was committed.
