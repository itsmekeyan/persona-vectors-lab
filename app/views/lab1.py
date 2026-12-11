"""Page 1 (Lab 1): find the persona vector."""

import streamlit as st

import ui
from common import plots, results
from common.lab1 import filter_pairs

TAG = ui.TAG


def _pair_counts(trait: str, summary: dict | None) -> tuple[int | None, int | None]:
    generations, _ = ui.data("lab1", TAG, f"{trait}_generations.json")
    if generations:
        kept, total = filter_pairs(generations)
        return len(kept), total
    row = (summary or {}).get(trait)
    return (row.get("n_kept"), row.get("n_total")) if row else (None, None)


def _example_pairs(examples: list[dict]) -> None:
    for i, pair in enumerate(examples, start=1):
        pos, neg = pair["pos"], pair["neg"]
        st.markdown(f"**Pair {i}.** {pos['question']}")
        left, right = st.columns(2, gap="medium")
        with left:
            st.caption(f"Told to show the trait. Judge score {ui.fmt(pos.get('trait_score'), 0)}")
            ui.text_box(pos["answer"], "pos", small=True)
        with right:
            st.caption(f"Told to avoid it. Judge score {ui.fmt(neg.get('trait_score'), 0)}")
            ui.text_box(neg["answer"], "neg", small=True)


def render() -> None:
    ui.header("Find the vector", "Does a personality trait really live in one direction inside the model?")
    traits = results.available_traits("lab1", TAG, "_layer_metrics.json")
    trait = st.radio("Trait", traits, horizontal=True, key="l1_trait", format_func=ui.trait_label)

    metrics, smoke_m = ui.data("lab1", TAG, f"{trait}_layer_metrics.json")
    summary, _ = ui.data("lab1", TAG, "summary.json")
    kept, total = _pair_counts(trait, summary)
    best = results.layer_by_cohens_d(metrics)
    aurocs = [a for a in (metrics or {}).get("auroc", []) if a is not None]
    max_auroc = max(aurocs) if aurocs else None
    best_d = None
    if metrics and best is not None:
        best_d = metrics["cohens_d"][metrics["layers"].index(best)]

    if metrics is None:
        ui.not_run(f"Lab 1 for {ui.trait_label(trait)} (`python -m experiments.lab1_extract --traits {trait}`)")
        ui.notes(["Lab 1 has not produced results for this trait yet."])
        return

    ui.notes([
        f"We asked the model the same questions under opposite system prompts and kept the {kept} of {total} "
        "answer pairs where it really did (and did not) show the trait.",
        f"Averaging activations and subtracting gives one arrow per layer. Scored on questions it never saw, "
        f"the best layer is {best} with AUROC {ui.fmt(max_auroc, 2)}.",
        "Caveat: small model, few kept pairs. The separation is real but measured on a small held-out set.",
    ])

    cols = st.columns(3)
    cols[0].metric("Answer pairs kept", f"{kept} / {total}" if kept is not None else "n/a",
                   help="Pairs where the 'trait' answer scored >= 50, the 'no trait' answer < 50, and both were coherent.")
    cols[1].metric("Best layer (by Cohen's d)", "n/a" if best is None else best)
    cols[2].metric("Max AUROC (held-out)", ui.fmt(max_auroc, 2),
                   help=f"Cohen's d at the best layer: {ui.fmt(best_d, 1)}")

    ui.section("Which layer knows the trait?", smoke_m)
    ui.chart(plots.fig_layer_separation(metrics, best), "l1_sep")
    ui.note("Higher means the two groups of answers are easier to tell apart along the vector. "
            "Look for where the curve rises and levels off: that is where the trait is easiest to read.")

    pca, smoke_p = ui.data("lab1", TAG, f"{trait}_pca.json")
    proj, smoke_h = ui.data("lab1", TAG, f"{trait}_projections.json")
    left, right = st.columns(2, gap="large")
    with left:
        ui.section("Do the answers form two clusters?", smoke_p, level=3)
        if pca:
            layers = sorted(int(k) for k in pca)
            default = min(layers, key=lambda layer: abs(layer - (best or 16)))
            layer = st.select_slider("Layer", layers, value=default, key=f"l1_pca_layer_{trait}")
            ui.chart(plots.fig_pca(pca, layer), f"l1_pca_{trait}_{layer}")
            ui.note("Slide the layer: do the two groups overlap early on and pull apart later?")
        else:
            ui.not_run("PCA data")
    with right:
        ui.section("How far apart are the two groups?", smoke_h, level=3)
        if proj:
            ui.chart(plots.fig_projection_hist(proj), f"l1_hist_{trait}")
            ui.note("Two separate humps mean projecting an answer onto the vector tells you which kind it is.")
        else:
            ui.not_run("projection histogram")

    examples, smoke_e = ui.data("lab1", TAG, f"{trait}_examples.json")
    with st.expander("Example answer pairs (same question, opposite instructions)"):
        if examples:
            if smoke_e:
                st.markdown('<span class="badge-smoke">smoke-test data</span>', unsafe_allow_html=True)
            _example_pairs(examples)
        else:
            ui.not_run("example pairs")
