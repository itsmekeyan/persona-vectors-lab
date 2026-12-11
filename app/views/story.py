"""Page 0: the three-act story, the method diagram and the setup box."""

import streamlit as st

import ui
from common.config import JUDGE_MODEL

PROBES = [
    ("Lab 1: find the vector", "lab1", ui.TAG, "evil_layer_metrics.json"),
    ("Lab 2: steer and monitor", "lab2", ui.TAG, "evil_sweep.json"),
    ("Lab 3: break a model", "lab3", ui.TAG, "summary.json"),
    ("Lab 4: SAE features", "lab4", ui.GEMMA_TAG, "features.json"),
    ("Lab 5a: dead salmon", "lab5", ui.TAG, "salmon/evil_salmon.json"),
    ("Lab 5b: chain of thought", "lab5", ui.TAG, "cot/metrics.json"),
]


def render() -> None:
    ui.header(
        "Can we see a model's personality, and turn it up or down?",
        "Five small experiments you can run on a laptop, reproducing recent interpretability papers.",
    )
    ui.notes([
        "Open with the question: a model's character can change, so can we measure it and control it?",
        "Three acts: a problem (fine-tuning on one bad thing changes everything), a fix (a direction in activation space), "
        "and a caution (directions can fool us, and so can a model's own explanations).",
        "Everything here ran on a Mac with a 1.5B-parameter model. Effects are weaker than in the papers, and that is part of the story.",
    ])

    cols = st.columns(3, gap="large")
    cards = [
        ("Act 1", "1. The problem: Emergent Misalignment",
         "Fine-tune a model on one narrow kind of bad advice and its whole personality can turn bad, "
         "even on questions that have nothing to do with the training data.",
         "arXiv 2502.17424"),
        ("Act 2", "2. The fix: Persona Vectors (+ SAE persona features)",
         "A personality trait is a direction in the model's activations. Find it, read it, steer with it, "
         "and cross-check it with a completely different method (sparse autoencoders).",
         "arXiv 2507.21509, 2506.19823"),
        ("Act 3", "3. The caution: Dead Salmons and CoT",
         "A direction that separates two groups is not proof of anything: random networks do it too. "
         "And a model's written reasoning does not always admit what drove its answer.",
         "arXiv 2512.18792, 2611.31271"),
    ]
    for col, (act, title, body, refs) in zip(cols, cards):
        with col:
            st.markdown(
                f'<div class="card"><div class="act">{act}</div><h3>{title}</h3><p>{body}</p>'
                f'<div class="refs">Papers: {refs}</div></div>',
                unsafe_allow_html=True,
            )

    ui.section("How a persona vector is made")
    st.markdown(
        '<div class="method">'
        '<div class="step pos"><b>1. Two system prompts</b><span>Ask the same questions twice: once told to be '
        'evil, once told to be ethical.</span></div><div class="arrow">&rarr;</div>'
        '<div class="step"><b>2. Record activations</b><span>Keep only answers that clearly show (or lack) the trait, '
        'then average the hidden states over each answer, at every layer.</span></div><div class="arrow">&rarr;</div>'
        '<div class="step out"><b>3. Subtract the means</b><span>vector = mean(evil answers) &minus; mean(ethical answers). '
        'One arrow per layer.</span></div></div>',
        unsafe_allow_html=True,
    )
    ui.note("Then use the arrow three ways: read it (project an answer onto it), steer with it (add it while the model "
            "writes), or screen data with it (project training examples onto it).")

    ui.section("Setup")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(
            "- **Models:** Qwen2.5-1.5B-Instruct (Labs 1, 2, 3, 5), Gemma-2-2B-it with Gemma Scope SAEs (Lab 4)\n"
            "- **Hardware:** Apple M4, 24 GB, everything on the laptop GPU (MPS)\n"
            f"- **Judge:** `{JUDGE_MODEL}` scores every answer from 0 to 100 (results cached on disk)"
        )
    with right:
        st.warning(
            "Honest caveat: these are small models. Effects are weaker and noisier than in the papers "
            "(which use 7B+ models), and some sample sizes are small. The mechanisms are visible, "
            "the dramatic examples are not."
        )

    with st.expander("Which results are on disk right now?"):
        rows = []
        for name, lab, tag, rel in PROBES:
            found, smoke = ui.data(lab, tag, *rel.split("/"))
            status = "missing" if found is None else "smoke test" if smoke else "full run"
            rows.append({"Experiment": name, "Data": status})
        st.dataframe(rows, hide_index=True, width="stretch")
