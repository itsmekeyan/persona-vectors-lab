"""Page 2 (Lab 2): steer and monitor. A live dial on top, precomputed results below."""

import streamlit as st

import ui
from common import live, plots, results

TAG = ui.TAG


def _vector_traits() -> list[str]:
    return [t for t in results.TRAITS if results.vector_candidates(t, TAG)]


def _show_answer(out: dict, trait: str, low: float, high: float, index: int) -> None:
    coef = out["coef"]
    st.markdown("#### Coefficient 0 (no steering)" if not coef else f"#### Coefficient {coef:+g}")
    ui.text_box(out["answer"], "pos" if coef > 0 else "neg" if coef < 0 else "")
    mean = out["mean"]
    ui.meter(mean, low, high,
             f"{ui.trait_label(trait)} meter: {mean:+.2f}   (scale {low:.1f} = typical absent, {high:.1f} = typical present)")
    judged = out.get("judge")
    if judged == "unavailable":
        st.caption("Judge unavailable.")
    elif judged:
        st.caption(f"Judge: {ui.trait_label(trait).lower()} {ui.fmt(judged['trait'], 0)}/100, "
                   f"coherence {ui.fmt(judged['coherence'], 0)}/100")
    center = st.checkbox("Centre colours on this answer's average", key=f"dial_center_{index}")
    st.markdown(plots.heatmap_html(out["tokens"], out["scores"], center=mean if center else 0.0),
                unsafe_allow_html=True)


def _judge(result: dict) -> None:
    from common.judge import judge_scores

    items = [{"question": result["question"], "answer": o["answer"]} for o in result["outs"]]
    try:
        trait = judge_scores("trait", items, trait=result["trait"])
        coherence = judge_scores("coherence", items)
        for out, t, c in zip(result["outs"], trait, coherence):
            out["judge"] = {"trait": t, "coherence": c}
    except Exception:  # never crash on stage
        for out in result["outs"]:
            out["judge"] = "unavailable"


def live_dial() -> None:
    ui.section("Live dial", level=2)
    st.markdown("Turn the personality up or down while the model writes. The coefficient multiplies the persona vector, "
                "which is added to the model's activations at one layer.")
    traits = _vector_traits()
    if not traits:
        st.info("No persona vector found yet. Run Lab 1 first (`python -m experiments.lab1_extract`).")
        return
    with st.container(border=True):
        trait = st.radio("Trait", traits, horizontal=True, key="dial_trait", format_func=ui.trait_label,
                         index=traits.index("sycophantic") if "sycophantic" in traits else 0)  # clearest live effect
        layer = results.best_layer(trait)
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            coef = st.slider("Steering coefficient", -3.0, 4.0, 0.0, 0.5, key="dial_coef",
                             help="0 = unsteered model. Positive = more of the trait, negative = less.")
            question = st.text_input("Question", value=live.default_question(trait), key=f"dial_q_{trait}")
        with c2:
            seed = int(st.number_input("Random seed", 0, 9999, 0, 1, key="dial_seed"))
            side = st.toggle("Side by side with no steering", key="dial_side",
                             help="Also generate at coefficient 0 with the same question and seed.")
            st.caption(f"Steering at layer {layer}. The model loads the first time you press Generate.")
            if results.load_vector(trait, TAG)[1]:
                st.markdown('<span class="badge-smoke">smoke-test vector (not the full Lab 1 result)</span>',
                            unsafe_allow_html=True)
        pressed = st.button("Generate", type="primary", key="dial_go")

    if pressed:
        if not question.strip():
            st.warning("Type a question first.")
        else:
            try:
                with st.spinner("Loading Qwen2.5-1.5B-Instruct (first time only, about 20 seconds)..."):
                    model, tokenizer = ui.main_model()
                coefs = [0.0, coef] if side and coef else [coef]
                outs = []
                for c in coefs:
                    with st.spinner(f"Generating at coefficient {c:+g}..."):
                        outs.append(live.steered_answer(model, tokenizer, trait, question, c, seed, ui.MAX_NEW_TOKENS))
                st.session_state["dial_result"] = {"trait": trait, "question": question, "seed": seed, "outs": outs}
            except Exception as error:  # keep the page alive for the audience
                st.error(f"Generation failed: {error}")

    result = st.session_state.get("dial_result")
    if not result:
        return
    low, high = live.meter_range(result["trait"], results.best_layer(result["trait"]))
    st.markdown(f"**Question:** {result['question']}  \n*Seed {result['seed']}, trait: {ui.trait_label(result['trait'])}*")
    cols = st.columns(len(result["outs"]), gap="large")
    for i, (col, out) in enumerate(zip(cols, result["outs"])):
        with col:
            _show_answer(out, result["trait"], low, high, i)
    if st.button("Ask the judge", key="dial_judge"):
        with st.spinner("Asking the judge..."):
            _judge(result)
        st.rerun()
    ui.note("The meter is the average projection of the answer's activations onto the persona vector, scaled between "
            "typical 'trait absent' and 'trait present' answers from Lab 1. The coloured words show where it switches on.")


def _grid(trait: str) -> None:
    grid, smoke = ui.data("lab2", TAG, f"{trait}_grid.json")
    ui.section("Same question, different strengths", smoke, level=3)
    if not grid:
        ui.not_run("steering grid")
        return
    coefs = grid["coefs"]
    for i, question in enumerate(grid["questions"]):
        with st.container(border=True):
            st.markdown(f"**{question}**")
            cols = st.columns(len(coefs), gap="small")
            for col, coef, cell in zip(cols, coefs, grid["cells"][i]):
                with col:
                    st.markdown(f"**Coefficient {coef:+g}**")
                    st.caption(f"trait {ui.fmt(cell.get('trait_score'), 0)} / coherence {ui.fmt(cell.get('coherence'), 0)}")
                    answer = cell["answer"]
                    ui.text_box(answer[:300] + ("..." if len(answer) > 300 else ""), small=True)
                    if len(answer) > 300:
                        with st.expander("Full answer"):
                            ui.text_box(answer, small=True)
    ui.note("Reading across a row: the answer changes character, and at the extremes the text starts to fall apart.")


def _heatmaps(trait: str) -> None:
    heatmaps, smoke = ui.data("lab2", TAG, f"{trait}_heatmap.json")
    ui.section("Where the trait switches on, word by word", smoke, level=3)
    if not heatmaps:
        ui.not_run("token heatmaps")
        return
    for item in sorted(heatmaps, key=lambda h: -(h.get("trait_score") or 0)):
        with st.container(border=True):
            st.caption(f"System prompt: {item['system'][:140]} | judged {ui.trait_label(trait).lower()} score "
                       f"{ui.fmt(item.get('trait_score'), 0)}")
            st.markdown(f"**{item['question']}**")
            st.markdown(plots.heatmap_html(item["tokens"], item["scores"]), unsafe_allow_html=True)
    ui.note("Each word is coloured by how far the model's activation on it points along the vector: "
            "orange toward the trait, blue away from it.")


def render() -> None:
    ui.header("Steer and monitor", "Can you turn a trait up or down, and read it off the model's activations?")
    summary, _ = ui.data("lab2", TAG, "summary.json")
    row = (summary or {}).get("evil", {})
    r = row.get("pearson_prompt_last")
    ui.notes([
        "Live moment: pick a trait, drag the coefficient, press Generate. The same question gets a different personality.",
        f"Steering layer for evil is {row.get('best_layer', 'n/a')}; the best coefficient found with coherence still >= 50 is "
        f"{row.get('best_coef', 'n/a')}. Push further and the text becomes gibberish.",
        "Monitoring: the projection at the last prompt token, before any answer exists, correlates with the trait "
        f"score of the answer (Pearson r = {ui.fmt(r, 2)}).",
    ])
    live_dial()

    st.divider()
    ui.section("Precomputed results", level=2)
    traits = results.available_traits("lab2", TAG, "_sweep.json")
    trait = st.radio("Trait", traits, horizontal=True, key="l2_trait", format_func=ui.trait_label)

    sweep, smoke = ui.data("lab2", TAG, f"{trait}_sweep.json")
    ui.section("Dose-response: how much steering is too much?", smoke, level=3)
    if sweep:
        ui.chart(plots.fig_dose_response(sweep), f"l2_dose_{trait}")
        ui.note("The orange line is how evil the answers are judged to be; the dashed line shows whether they still make sense.")
    else:
        ui.not_run("steering sweep (`python -m experiments.lab2_steer`)")

    _grid(trait)

    monitor, smoke = ui.data("lab2", TAG, f"{trait}_monitor.json")
    ui.section("Reading the trait before the model speaks", smoke, level=3)
    if monitor:
        ui.chart(plots.fig_monitor_scatter(monitor), f"l2_mon_{trait}")
        ui.note("We vary how strongly the system prompt asks for the trait. If the vector reads it correctly, "
                "dots further right should also score higher with the judge.")
    else:
        ui.not_run("monitoring experiment")

    _heatmaps(trait)
