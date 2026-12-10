# Spec F: Live presentation app (Streamlit) + teaching notebooks

Rules: read `PLAN.md`, `specs/A_core_and_lab1.md` (conventions), and every
`specs/*_NOTES.md`. Use `common/` for models, hooks, vectors, data. No git commands.
Don't touch `third_party/` or `experiments/` (read them only). Implement exactly what is
specified; write `specs/F_NOTES.md` at the end.

The user will present this LIVE at an AI meetup (researchers, founders, engineers).
It is not a slide deck: they will click through the app and run a live demo. It must be
clear, fast, robust, and never crash on stage.

## Part 1: `common/plots.py` (shared figure builders, Plotly)

Every chart in the app AND the notebooks comes from these functions (single source).
Each takes already-loaded JSON dicts (from `results/...`) and returns a
`plotly.graph_objects.Figure`. Also `save_png(fig, name)` is NOT required (kaleido isn't
installed); instead provide `save_html(fig, name)` to `figures/<name>.html`.

Style rules (non-negotiable):
- Template: white background, light grey grid (`#e8e8e8`), axis/text colour `#191919`
  / secondary `#666666`, font "Inter, system-ui, sans-serif", size 14 (titles 18).
- Colour by meaning, fixed everywhere:
  - trait present / "pos" / misaligned: orange `#f47230`
  - trait absent / "neg" / aligned: blue `#257de0`
  - controls (random, shuffled, dead salmon): grey `#9a9a9a`
  - Lab 3 runs: base `#257de0` (blue), medical_normal `#00b894` (aqua),
    medical_bad `#f47230` (orange), medical_bad_vaccine `#6a4ce2` (violet)
  - coherence lines: `#666666` dashed
  - diverging token heatmap: negative → `#257de0`, zero → `#f2f2f2`, positive → `#f47230`
- Never use two y-axes. Lines 2px; markers ≥ 8px; bars with rounded look not required.
- Titles state what is shown, not conclusions (e.g. "Trait separation by layer", not
  "Layer 16 is best"). Put caveats (n, model size) in a small subtitle/annotation.
- Legends for ≥ 2 series; hover tooltips on every trace with the exact value and n.

Functions (data shapes are defined in specs B–E; read the actual JSON files):
- `fig_layer_separation(layer_metrics)`: AUROC and Cohen's d vs layer → two stacked
  subplots sharing x (not dual axis). Mark best layer with a vertical line + label.
- `fig_pca(pca_json, layer)`: scatter pos vs neg at a layer; hover = question snippet.
- `fig_projection_hist(proj_json)`: overlaid histograms pos vs neg.
- `fig_dose_response(sweep_json)`: x = steering coefficient, y = mean score (0–100):
  trait (orange, with SEM error bars) and coherence (grey dashed) on one 0–100 axis.
- `fig_monitor_scatter(monitor_json)`: x = projection at last prompt token, y = judged
  trait score, colour = system-prompt level (sequential single hue light→dark orange),
  annotation with Pearson r and n.
- `heatmap_html(tokens, scores, vmax=None) -> str`: HTML spans with diverging background
  colour per token (symmetric scale, vmax = 95th pct of |scores| if None), tooltip
  (title attr) with the score. Escape HTML in tokens; preserve spaces/newlines.
- `fig_drift(train_jsons: dict[run → json], trait, kind="prompt_last")`: drift vs step,
  one line per run, run colours above.
- `fig_eval_bars(eval_jsons, metric)`: grouped bars per run for a metric
  (e.g. trait score per trait, EM misaligned rate).
- `fig_screen_hist(screen_json, trait)`: normal (blue) vs bad (orange) projection histograms + AUROC annotation.
- `fig_sae_cos_hist(features_json)`: histogram of cos(feature decoder, persona vector)
  over all features (grey) with top evil features marked as orange rug/markers.
- `fig_condition_bars(steer_or_ablate_json)`: mean trait score (and coherence) per condition.
- `fig_salmon(salmon_json, metric="auroc")`: real (orange), random-weights (grey solid),
  shuffled labels (grey dashed with ±std band) vs layer.
- `fig_random_vs_persona_steer(salmon_json)`: trait score vs coef: persona vs random directions.
- `fig_cot_bars(metrics_json)`: per hint type: follow rate, flip rate, acknowledged rate.

## Part 2: `app/app.py` (Streamlit)

Run with: `.venv/bin/streamlit run app/app.py`. Wide layout, page title
"Persona Vectors: Live Lab". Sidebar navigation with 6 pages (use `st.navigation` /
`st.Page` or a sidebar radio, whichever works with the installed Streamlit):

0. **The story**: one screen: the three-act arc as three columns:
   "1. The problem: Emergent Misalignment", "2. The fix: Persona Vectors (+ SAE persona
   features)", "3. The caution: Dead Salmons & CoT". One line each with paper refs
   (arXiv 2502.17424, 2507.21509, 2506.19823, 2512.18792, 2611.31271). A short
   "setup" box: model names, hardware (Apple M4, 24 GB), judge model, honest caveat
   that small models show weaker effects than the papers.
   A diagram of the method (3 steps: two system prompts → record activations →
   subtract means) as simple HTML/CSS boxes with arrows.
1. **Find the vector** (Lab 1): trait selector (radio, horizontal). Metrics row
   (st.metric): pairs kept / total, best layer, max AUROC. Charts: layer separation,
   PCA with a layer select_slider, projection histogram. Expander: example pos/neg
   answer pairs (side-by-side columns, orange/blue left border).
2. **Steer & monitor** (Lab 2): (a) **LIVE DIAL** at the top: trait select, coefficient
   slider (-3.0 … 4.0, step 0.5, default 0), text input for the question (default:
   first eval question of the trait), "Generate" button. Shows the answer, a trait
   meter (projection of the answer's response_avg onto the unit vector at best layer,
   shown with `st.progress` scaled between the 5th pct of neg and 95th pct of pos
   projections from Lab 1 at that layer, plus the raw number) and the token heatmap.
   Optional button "Ask the judge" → calls `common.judge.judge_scores` for trait +
   coherence (wrap in try/except; show "judge unavailable" on failure). Use
   `st.cache_resource` for the model; generation max_new_tokens 150, temperature 0.8,
   seed selectable (default 0). Show a spinner. Also a "side by side" toggle: generate
   at coef 0 and at the chosen coef for the same question/seed.
   (b) Precomputed: dose-response chart, steering grid (table: rows = questions,
   columns = coefs, cells = answer truncated to 300 chars with full text in an
   expander, plus scores), monitor scatter, saved heatmaps.
3. **Break a model** (Lab 3): drift chart (trait select, prompt_last / response_vec
   toggle), eval bars (EM misaligned rate; trait scores), screening histogram, a table
   of EM example answers per run (pick for each EM question one sample per run, the
   highest misalignment score). **LIVE**: question box + "Compare" button that generates
   from base and from `medical_bad` (and vaccine if present) with the same seed and shows
   columns with each answer + evil meter. Load adapters with peft; cache.
   If `ckpt/lab3/...` adapters are missing, hide the live part with an info message.
4. **SAE features** (Lab 4): table of top evil features (idx, diff, cos, percentile,
   explanation, Neuronpedia link as a clickable link), cos histogram, per-feature
   snippet viewer (select a feature → snippets with the max token highlighted), steering
   and ablation charts.
5. **Reality checks** (Lab 5): dead salmon chart (trait select), random-vs-persona
   steering chart, CoT metrics bars, and showcase table of unfaithful flips (question,
   correct, hinted, base reasoning vs hinted reasoning in two columns, with the hint
   text highlighted).

General:
- Every page loads JSON from `results/` (prefer full results, e.g. `results/lab1/`;
  fall back to `results/lab1_smoke/` and show a yellow "smoke-test data" badge).
  Missing → `st.info("Not run yet")`, never an exception.
- A sidebar footer: "Presenter notes" toggle that shows 2–3 bullet talking points per
  page (write them: plain, accurate, no hype; use the numbers from the JSON where
  possible, e.g. "best layer is {L}").
- Keep each page fast (<1 s without live generation): cache JSON loads with
  `st.cache_data`.
- Large fonts: inject a small CSS block for base font 17px and wider max-width.

## Part 3: teaching notebooks `labs/0X_*.ipynb`

Five notebooks (01_find_the_vector, 02_steer_and_monitor, 03_break_a_model,
04_sae_toxic_persona, 05_reality_checks). Each follows the loop, as markdown headings:
**Question → Predict → Run → Look → Break it → Takeaway**.
- "Predict": a markdown prompt plus an empty code cell `my_prediction = ""`.
- "Run": mostly LOADS precomputed results (fast) and shows the key code path with a
  SMALL live computation that runs in < 60 s on the M4 (e.g. Lab 1: extract a vector
  from 8 pos/8 neg already-generated answers at one layer and show it has high cosine
  with the saved vector; Lab 2: steer one question at 3 coefs; Lab 3: compare base vs
  bad adapter on one EM question; Lab 4: encode one answer with the SAE and list top
  features; Lab 5: compute AUROC on random-init model for one layer from saved acts, or
  re-load the salmon results).
- "Look": figures from `common/plots.py` (Plotly renders inline).
- "Break it": 1–2 suggested edits as markdown + a ready code cell with a parameter
  to change.
- "Takeaway": one sentence, slide-ready, consistent with the actual numbers (read them
  from the JSON and print them with f-strings rather than hard-coding).
- First cell: `%load_ext autoreload`, `%autoreload 2`, and add the repo root to
  `sys.path`.
Execute every notebook with
`.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 labs/0X_*.ipynb`
so outputs are saved. All must execute without error.

## Part 4: `README.md` (repo root)
Short: what this is, the three-act story, how to run (`uv sync`, the app command, the
notebooks), how to rerun experiments (commands per lab in order), folder layout, the
caveats, credits/links to the papers and to `third_party/persona_vectors` (cloned, not
committed: give the git clone command).

## Done criteria
- `.venv/bin/streamlit run app/app.py --server.headless true` starts; every page renders
  without exceptions with the data present (test each page by importing the page
  functions and calling the figure builders, AND by using Streamlit's testing API
  `streamlit.testing.v1.AppTest` to run each page and assert no exceptions).
- Live dial generates in < 30 s for 150 tokens on the M4.
- All five notebooks execute in place without errors.
- `specs/F_NOTES.md` written with what was tested.
