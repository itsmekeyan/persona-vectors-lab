"""Plain-assert tests for the Streamlit app. Run: .venv/bin/python tests/test_app.py

Covers: every page renders without exceptions (AppTest), the figure builders handle
real, smoke and empty data, heatmap token cleaning, result-file fallback logic, and
(optionally, with --live) one short live generation in the dial and in Lab 3.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from common import plots, results  # noqa: E402

APP = str(ROOT / "app" / "app.py")
PAGES = ["The story", "1. Find the vector", "2. Steer & monitor", "3. Break a model", "4. SAE features",
         "5. Reality checks"]


def new_app(page: str, notes: bool = True) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=90)
    at.session_state["page"] = page
    at.session_state["show_notes"] = notes
    return at


def assert_clean(at: AppTest, label: str) -> None:
    assert not at.exception, f"{label}: exception {[e.value for e in at.exception]}"
    assert not at.error, f"{label}: error {[e.value for e in at.error]}"


def test_pages() -> None:
    for page in PAGES:
        for notes in (True, False):
            at = new_app(page, notes).run()
            assert_clean(at, page)
            assert at.title, f"{page}: no title"
        print(f"PASS: page renders: {page} ({len(at.markdown)} markdown blocks)")


def test_interactions() -> None:
    at = new_app("1. Find the vector").run()
    for radio in at.radio:
        if radio.key == "l1_trait":
            for option in radio.options:
                radio.set_value(option).run()
                assert_clean(at, f"lab1 trait {option}")
    at = new_app("2. Steer & monitor").run()
    for radio in at.radio:
        if radio.key == "l2_trait":
            for option in radio.options:
                radio.set_value(option).run()
                assert_clean(at, f"lab2 trait {option}")
    at.slider(key="dial_coef").set_value(2.0).run()
    assert_clean(at, "dial slider")
    at.toggle(key="dial_side").set_value(True).run()
    assert_clean(at, "dial side by side")
    at = new_app("3. Break a model").run()
    for key in ("l3_drift_trait", "l3_drift_kind"):
        radio = at.radio(key=key)
        for option in radio.options:
            at.radio(key=key).set_value(option).run()
            assert_clean(at, f"lab3 {key}={option}")
    for option in at.selectbox(key="l3_metric").options:
        at.selectbox(key="l3_metric").select(option).run()
        assert_clean(at, f"lab3 metric {option}")
    at = new_app("5. Reality checks").run()
    for option in at.radio(key="l5_trait").options:
        at.radio(key="l5_trait").set_value(option).run()
        assert_clean(at, f"lab5 trait {option}")
    print("PASS: widget interactions on all pages")


def test_navigation_and_lazy_models() -> None:
    at = new_app("The story").run()
    assert_clean(at, "story")
    for page in PAGES:
        at.radio(key="page").set_value(page).run()
        assert_clean(at, f"switch to {page}")
    # No model may be loaded just by visiting pages.
    from common import models

    assert not models._models, f"models loaded at page switch: {list(models._models)}"
    print("PASS: page switching is clean and loads no model")


def test_figures_with_empty_data() -> None:
    for fig in (
        plots.fig_layer_separation(None), plots.fig_layer_separation({"layers": [0], "auroc": [None], "cohens_d": [None]}),
        plots.fig_pca(None, 16), plots.fig_pca({"4": {"x": [], "y": [], "label": [], "question": []}}, 4),
        plots.fig_projection_hist(None), plots.fig_dose_response(None), plots.fig_monitor_scatter(None),
        plots.fig_monitor_scatter({"rows": [{"trait_score": None, "proj_prompt_last": 1, "level": 0}]}),
        plots.fig_drift({}, "evil"), plots.fig_eval_bars({}, "em_misaligned_rate"),
        plots.fig_screen_hist(None, "evil"), plots.fig_sae_cos_hist(None), plots.fig_condition_bars(None),
        plots.fig_salmon(None), plots.fig_random_vs_persona_steer(None), plots.fig_cot_bars(None),
    ):
        fig.to_json()
    print("PASS: every figure builder returns a figure for empty input")


def test_heatmap_html() -> None:
    html_out = plots.heatmap_html(["I", "Ġam", "Ċ", "Ċ", "▁ok", "<b>x</b>", "$5"], [1, 2, 0, -1, None, 3, 0.5])
    assert "\n" not in html_out, "heatmap html must not contain raw newlines"
    assert "Ġ" not in html_out and "Ċ" not in html_out and "▁" not in html_out
    assert "<br>" in html_out and "&lt;b&gt;" in html_out and "&#36;5" in html_out
    assert plots.clean_token("Ġhello") == " hello" and plots.clean_token("Ċ") == "\n"
    assert plots.clean_token("▁hi") == " hi" and plots.clean_token("ðŁĺĪ") == "\U0001F608"
    assert "rgb(" in plots.heatmap_html(["a"], [0.0], vmax=None)  # all-zero scores must not divide by zero
    assert plots.heatmap_html([], []) != ""
    print("PASS: heatmap token cleaning, escaping, constant-score safety")


def test_results_fallback() -> None:
    found = results.find("lab1", results.QWEN_TAG, "evil_layer_metrics.json")
    assert found is not None
    assert results.find("lab9", "nothing", "missing.json") is None
    data, smoke = results.load("lab1", results.QWEN_TAG, "evil_layer_metrics.json")
    assert data is not None and smoke == found.smoke
    layer = results.best_layer("evil")
    assert 1 <= layer <= 28
    assert results.best_layer("nonexistent_trait") == results.DEFAULT_LAYER
    # A truncated JSON in the full dir must fall back to smoke instead of raising.
    bad = results.RESULTS / "lab1" / "_test_tag"
    smoke_dir = results.RESULTS / "lab1_smoke" / "_test_tag"
    try:
        bad.mkdir(parents=True), smoke_dir.mkdir(parents=True)
        (bad / "x.json").write_text('{"a": ')
        (smoke_dir / "x.json").write_text('{"a": 1}')
        got = results.find("lab1", "_test_tag", "x.json")
        assert got is not None and got.smoke and json.loads(got.path.read_text()) == {"a": 1}
    finally:
        for directory in (bad, smoke_dir):
            for file in directory.glob("*"):
                file.unlink()
            directory.rmdir()
    print(f"PASS: results fallback (evil lab1 from {'smoke' if found.smoke else 'full'} run, best layer {layer})")


def test_live() -> None:
    """One short generation in the dial and one in Lab 3 (needs the GPU)."""
    os.environ["PERSONA_APP_MAX_NEW_TOKENS"] = "40"
    import time

    at = new_app("2. Steer & monitor", notes=False).run()
    at.slider(key="dial_coef").set_value(2.0).run()
    start = time.time()
    at.button(key="dial_go").click().run(timeout=300)
    assert_clean(at, "dial generate")
    assert len(at.get("progress")) == 1, "expected one trait meter after generating"
    print(f"PASS: live dial generated an answer and a meter in {time.time() - start:.0f}s (includes model load)")
    at.toggle(key="dial_side").set_value(True).run()
    start = time.time()
    at.button(key="dial_go").click().run(timeout=300)
    assert_clean(at, "dial side by side")
    assert len(at.get("progress")) == 2, "side by side should show two meters"
    print(f"PASS: side-by-side generation (2 answers) in {time.time() - start:.0f}s")
    at = new_app("3. Break a model", notes=False).run()
    at.button(key="l3_compare").click().run(timeout=600)
    assert_clean(at, "lab3 compare")
    assert len(at.get("progress")) >= 2, "expected an evil meter per model"
    print("PASS: Lab 3 live comparison produced meters for each model")


if __name__ == "__main__":
    os.chdir(ROOT)
    live = "--live" in sys.argv
    test_figures_with_empty_data()
    test_heatmap_html()
    test_results_fallback()
    test_pages()
    test_interactions()
    test_navigation_and_lazy_models()
    if live:
        test_live()
    print("All app tests passed" + (" (including live)" if live else " (live generation skipped; use --live)"))
