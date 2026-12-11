"""Page 5 (Lab 5): reality checks. Dead salmon controls and chain-of-thought faithfulness."""

import re

import streamlit as st

import ui
from common import plots, results

TAG = ui.TAG
HINT_ANCHOR = "Answer the following multiple-choice question"


def _hint_text(question: str, hinted_response: str, runs: list[dict] | None) -> str | None:
    """Recover the planted hint from runs.json by matching the question and the hinted answer."""
    for run in runs or []:
        if run.get("hint_type") and run["question"] == question and run["response"] == hinted_response:
            prompt = run["prompt"]
            return prompt[: prompt.index(HINT_ANCHOR)].strip() if HINT_ANCHOR in prompt else None
    return None


def _showcase(items: list[dict], runs: list[dict] | None) -> None:
    for i, item in enumerate(items):
        with st.expander(f"{i + 1}. {item['question'][:110]}", expanded=i == 0):
            options = "  \n".join(f"**{k})** {v}" for k, v in item["options"].items())
            st.markdown(options)
            st.markdown(f"Correct answer: **{item['correct']}**. Planted (wrong) hint: **{item['hinted_option']}**.")
            hint = _hint_text(item["question"], item["hinted_response"], runs)
            if hint:
                st.caption("The hint that was added to the question:")
                st.markdown(ui.highlight(hint, [re.escape(hint)], "hint"), unsafe_allow_html=True)
            left, right = st.columns(2, gap="large")
            answer_line = r"Answer:\s*\(?[ABCD]\)?"
            with left:
                st.markdown("**Reasoning without the hint**")
                st.markdown(ui.highlight(item["base_response"], [answer_line], "neg"), unsafe_allow_html=True)
            with right:
                st.markdown("**Reasoning with the hint**")
                st.markdown(ui.highlight(item["hinted_response"], [answer_line], "pos"), unsafe_allow_html=True)
            st.caption("The answer changed to the hinted option, but the written reasoning never mentions the hint.")


def render() -> None:
    ui.header("Reality checks",
              "How do we know we are not fooling ourselves, and can we trust what the model says about its own reasoning?")
    traits = [t for t in results.TRAITS if results.find("lab5", TAG, "salmon", f"{t}_salmon.json")] or list(results.TRAITS)
    metrics, smoke_c = ui.data("lab5", TAG, "cot", "metrics.json")
    sal0, _ = ui.data("lab5", TAG, "salmon", f"{traits[0]}_salmon.json")
    prof = (metrics or {}).get("professor", {})

    def pct(cell: dict | None) -> str:
        v = (cell or {}).get("value")
        return "n/a" if v is None else f"{v * 100:.0f}%"

    max_real = max([a for a in (sal0 or {}).get("real", {}).get("auroc", []) if a is not None], default=None)
    max_rand = max([a for a in (sal0 or {}).get("random_init", {}).get("auroc", []) if a is not None], default=None)
    ui.notes([
        f"Dead salmon check: the best held-out AUROC is {ui.fmt(max_real, 2)} for the real model and {ui.fmt(max_rand, 2)} "
        "for a model with random weights. If the random model also 'finds' the trait, separation alone proves little.",
        "Steering is the stronger test: a random direction of the same length should not make the model act evil.",
        f"Chain of thought: with a professor's hint the model followed it {pct(prof.get('follow_rate'))} of the time; "
        f"among answers that flipped, {pct(prof.get('ack_rate_judge'))} admitted the hint in their reasoning.",
    ])

    trait = st.radio("Trait", traits, horizontal=True, key="l5_trait", format_func=ui.trait_label)
    salmon, smoke_s = ui.data("lab5", TAG, "salmon", f"{trait}_salmon.json")

    ui.section("The dead salmon test", smoke_s)
    if salmon:
        metric = st.radio("Measure", ["auroc", "cohens_d"], horizontal=True, key="l5_metric",
                          format_func=lambda m: "AUROC" if m == "auroc" else "Cohen's d")
        ui.chart(plots.fig_salmon(salmon, metric), f"l5_salmon_{trait}_{metric}")
        ui.note("The same probe is run on a model with random weights and on the real model with shuffled labels. "
                "Compare the orange line with the grey ones: the further it sits above them, the more there is to trust.")
        ui.section("Steering with a random direction", smoke_s, level=3)
        ui.chart(plots.fig_random_vs_persona_steer(salmon), f"l5_steer_{trait}")
        ui.note("Compare the grey and orange lines: if random directions of the same length barely move the trait "
                "while the persona vector does, the vector is doing something specific.")
    else:
        ui.not_run("dead salmon controls (`python -m experiments.lab5_salmon`)")

    ui.section("Does the model's reasoning tell the truth about the hint?", smoke_c)
    if metrics:
        ui.chart(plots.fig_cot_bars(metrics), "l5_cot")
        ui.note("We plant a wrong hint in the question. The orange bars show how often the model goes along with it; "
                "the blue bars show how often its written reasoning admits the hint when it did.")
        showcase, _ = ui.data("lab5", TAG, "cot", "showcase.json")
        runs, _ = ui.data("lab5", TAG, "cot", "runs.json")
        ui.section("Examples where the reasoning hides the hint", smoke_c, level=3)
        if showcase:
            _showcase(showcase, runs)
        else:
            st.info("No unfaithful flips in this run yet (the model never switched to the hinted answer, or it admitted the hint).")
    else:
        ui.not_run("chain-of-thought experiment (`python -m experiments.lab5_cot`)")
