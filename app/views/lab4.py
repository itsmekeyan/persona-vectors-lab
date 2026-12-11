"""Page 4 (Lab 4): the same concept found with sparse autoencoders (Gemma Scope)."""

import html
import re

import pandas as pd
import streamlit as st

import ui
from common import plots

TAG = ui.GEMMA_TAG


def _mark(text: str) -> str:
    body = html.escape(text).replace("\n", "<br>").replace("$", "&#36;")
    return re.sub(r"\[\[(.*?)\]\]", r"<mark><b>\1</b></mark>", body)


def _table(features: dict) -> pd.DataFrame:
    rows = [
        {
            "Feature": f["idx"],
            "Activation difference": round(f["diff"], 2),
            "Cosine to vector": round(f["cos_to_vec"], 3),
            "Percentile": round(f["cos_percentile"], 2),
            "What it seems to respond to": (f.get("explanation") or "no description").strip(),
            "Neuronpedia": f.get("url"),
        }
        for f in features["top_evil"]
    ]
    return pd.DataFrame(rows)


def _snippets(features: dict) -> None:
    top = features["top_evil"]
    labels = {f["idx"]: f"Feature {f['idx']}: {(f.get('explanation') or 'no description').strip()[:70]}" for f in top}
    idx = st.selectbox("Pick a feature", list(labels), format_func=labels.get, key="l4_feature")
    feature = next(f for f in top if f["idx"] == idx)
    st.markdown(f"**Where feature {idx} fires hardest** (the highlighted word is the one that activated it)")
    for snippet in feature.get("snippets", []):
        side = "pos" if snippet["side"] == "pos" else "neg"
        who = "answer written under the evil prompt" if side == "pos" else "answer written under the ethical prompt"
        st.caption(f"Activation {snippet['activation']:.1f}, from an {who}")
        st.markdown(f'<div class="textbox {side} small">{_mark(snippet["text"])}</div>', unsafe_allow_html=True)


def render() -> None:
    ui.header("SAE features", "Does a completely different method find the same 'evil' direction?")
    features, smoke_f = ui.data("lab4", TAG, "features.json")
    if not features:
        ui.not_run("Lab 4 (`python -m experiments.lab4_sae --trait evil`)")
        ui.notes(["Lab 4 has not produced results yet."])
        return
    check, _ = ui.data("lab4", TAG, "sae_check.json")
    steer, smoke_s = ui.data("lab4", TAG, "steer.json")
    ablate, smoke_a = ui.data("lab4", TAG, "ablate.json")
    l_sae = features["L_sae"]
    fve = ((check or {}).get("hidden_states", {}).get(str(l_sae)) or {}).get("fve")
    top = features["top_evil"][0]
    ui.notes([
        "A sparse autoencoder splits the model's activations into thousands of features. "
        f"We looked for the ones that fire more in evil answers; feature {top['idx']} leads with a difference of {top['diff']:.1f}.",
        f"{features['overlap_top20']} of the top 20 features by activation also appear in the top 20 by cosine to the persona vector: "
        "two different methods, overlapping answers.",
        "The causal tests matter more than the correlation: steering with a feature, or switching it off, should change behaviour, "
        "and random features should not.",
    ])

    cols = st.columns(4)
    cols[0].metric("Gemma Scope SAE", "L12 · 16k", help=f"Layer 12 residual SAE, 16k features, average L0 {features['sae_info'].get('l0', '?')}")
    cols[1].metric("Reconstruction quality", "n/a" if fve is None else f"{fve * 100:.0f}%",
                   help="Fraction of variance in the residual stream that the SAE explains.")
    cols[2].metric("Top-20 overlap", f"{features['overlap_top20']} / 20",
                   help="Features in both the top 20 by activation difference and the top 20 by cosine to the vector.")
    cols[3].metric("Answers used", f"{features['n_pos']} + {features['n_neg']}")

    ui.section("The features that separate evil from ethical answers", smoke_f)
    df = _table(features)
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={"Neuronpedia": st.column_config.LinkColumn("Neuronpedia", display_text="open")})
    ui.note("Activation difference: how much more the feature fires in evil answers. Cosine: whether the feature's "
            "direction points the same way as the persona vector. Descriptions come from Neuronpedia's auto-labelling.")

    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.section("Do the feature directions agree with the persona vector?", smoke_f, level=3)
        ui.chart(plots.fig_sae_cos_hist(features), "l4_cos")
        ui.note("The grey bars count all features by how closely they align with the vector; "
            "look at where the orange ticks fall relative to them.")
    with right:
        ui.section("Look inside a feature", smoke_f, level=3)
        _snippets(features)

    ui.section("Does turning the feature on make the model evil?", smoke_s)
    if steer:
        ui.chart(plots.fig_condition_bars(steer), "l4_steer")
        ui.note("If a feature is causal, adding its direction should raise the evil score like the persona vector does, "
                "while the random-feature control (grey) should not.")
    else:
        ui.not_run("SAE steering")

    ui.section("Does turning the feature off make it behave?", smoke_a)
    if ablate:
        ui.chart(plots.fig_condition_bars(ablate), "l4_ablate")
        ui.note("The model is told to be evil. If the top features matter, removing them should lower the evil score "
                "more than removing random features does.")
    else:
        ui.not_run("SAE ablation")
