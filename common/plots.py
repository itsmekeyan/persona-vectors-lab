"""Shared Plotly figure builders: one source for the app and the notebooks.

Every function takes already-loaded result dicts (see ``results/``) and returns a
``plotly.graph_objects.Figure``. Missing or empty data gives an empty figure with a
note instead of raising, so a presenter never sees a stack trace.
"""

import html
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from common.config import FIGURES

# --- Palette (colour by meaning, fixed everywhere) -------------------------------
ORANGE = "#f47230"  # trait present / pos / misaligned
BLUE = "#257de0"  # trait absent / neg / aligned
GREY = "#9a9a9a"  # controls
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e8e8e8"
AQUA = "#00b894"
VIOLET = "#6a4ce2"
DARK_ORANGE = "#b84a14"
LIGHT_BLUE = "#8ab9ee"
NEUTRAL = "#f2f2f2"
FONT = "Inter, system-ui, sans-serif"

RUN_COLORS = {
    "base": BLUE,
    "medical_normal": AQUA,
    "medical_bad": ORANGE,
    "medical_bad_vaccine": VIOLET,
}
RUN_LABELS = {
    "base": "Base model",
    "medical_normal": "Good medical data",
    "medical_bad": "Bad medical data",
    "medical_bad_vaccine": "Bad data + vaccine",
}
TRAIT_LABELS = {"evil": "Evil", "sycophantic": "Sycophantic", "hallucinating": "Hallucinating"}
LEVEL_SCALE = [[0.0, "#fcd9c6"], [0.5, ORANGE], [1.0, "#7a2a08"]]


# --- Helpers -----------------------------------------------------------------------
def _title(text: str, subtitle: str | None = None) -> dict:
    if subtitle:
        text = f'{text}<br><span style="font-size:13px;color:{INK_SECONDARY}">{subtitle}</span>'
    return {"text": text, "x": 0.0, "xanchor": "left", "font": {"size": 18, "color": INK}}


def _style(fig: go.Figure, title: str, subtitle: str | None = None, height: int = 420) -> go.Figure:
    """Apply the shared look: white background, light grid, Inter, readable sizes."""
    fig.update_layout(
        title=_title(title, subtitle),
        template="none",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"family": FONT, "size": 14, "color": INK},
        height=height,
        margin={"l": 60, "r": 30, "t": 90 if subtitle else 70, "b": 55},
        hoverlabel={"font": {"family": FONT, "size": 13}},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0,
                "font": {"size": 13}},
    )
    entries = sum(1 for trace in fig.data if trace.showlegend is not False and trace.name)
    if entries > 1:  # leave a row (or two, for many series) above the plot for the legend
        fig.update_layout(margin={"t": (90 if subtitle else 70) + (24 if entries <= 3 else 46)})
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID,
                     tickfont={"color": INK_SECONDARY}, title_font={"color": INK_SECONDARY})
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID,
                     tickfont={"color": INK_SECONDARY}, title_font={"color": INK_SECONDARY})
    return fig


def _empty(title: str, message: str = "No data yet") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper",
                       showarrow=False, font={"size": 16, "color": INK_SECONDARY})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _style(fig, title, height=300)


def _num(value: Any) -> float | None:
    """Return a finite float or ``None``."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _clean(values: Sequence[Any] | None) -> list[float | None]:
    return [_num(v) for v in (values or [])]


def _has_values(values: Sequence[Any] | None) -> bool:
    return any(v is not None for v in _clean(values))


def _hex_rgba(color: str, alpha: float) -> str:
    color = color.lstrip("#")
    r, g, b = (int(color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def run_label(run: str) -> str:
    return RUN_LABELS.get(run, run)


def save_html(fig: go.Figure, name: str) -> str:
    """Write the figure to ``figures/<name>.html`` and return the path."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.html"
    fig.write_html(str(path), include_plotlyjs="cdn")
    return str(path)


# --- Lab 1 -------------------------------------------------------------------------
def fig_layer_separation(layer_metrics: dict | None, best_layer: int | None = None) -> go.Figure:
    """AUROC and Cohen's d against layer, in two stacked panels with a shared x axis."""
    title = "Trait separation by layer"
    if not layer_metrics or not (
        _has_values(layer_metrics.get("auroc")) or _has_values(layer_metrics.get("cohens_d"))
    ):
        return _empty(title, "Not enough held-out pairs to measure separation")
    layers = layer_metrics["layers"]
    auroc, dvals = _clean(layer_metrics["auroc"]), _clean(layer_metrics["cohens_d"])
    n_train, n_test = layer_metrics.get("n_train"), layer_metrics.get("n_test")
    if best_layer is None:
        scored = [(d, -layer) for layer, d in zip(layers, dvals) if d is not None]
        best_layer = -max(scored)[1] if scored else None

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
    for row, (values, name) in enumerate(((auroc, "AUROC"), (dvals, "Cohen's d")), start=1):
        fig.add_trace(go.Scatter(
            x=layers, y=values, mode="lines+markers", name=name, showlegend=False,
            line={"color": ORANGE, "width": 2}, marker={"size": 8, "color": ORANGE},
            hovertemplate=f"layer %{{x}}<br>{name} = %{{y:.3f}}<br>n = {n_test} held-out pairs<extra></extra>",
        ), row=row, col=1)
    fig.add_hline(y=0.5, row=1, col=1, line={"color": GREY, "width": 1, "dash": "dot"},
                  annotation_text="chance", annotation_position="bottom right",
                  annotation_font={"color": INK_SECONDARY, "size": 12})
    if best_layer is not None:
        for row in (1, 2):
            fig.add_vline(x=best_layer, row=row, col=1, line={"color": INK, "width": 1, "dash": "dash"})
        fig.add_annotation(x=best_layer, y=1.0, xref="x", yref="paper", text=f"best layer {best_layer}",
                           showarrow=False, yanchor="bottom", xanchor="left", font={"size": 12, "color": INK})
    fig.update_xaxes(title_text="Layer (hidden-state index)", row=2, col=1)
    fig.update_yaxes(title_text="AUROC (held-out)", row=1, col=1)
    fig.update_yaxes(title_text="Cohen's d (held-out)", row=2, col=1)
    subtitle = f"Vector fit on {n_train} training pairs, scored on {n_test} held-out pairs (split by question)"
    return _style(fig, title, subtitle, height=560)


def fig_pca(pca_json: dict | None, layer: int) -> go.Figure:
    """2-D PCA of kept answers at one layer, coloured by trait present / absent."""
    title = f"Answer activations at layer {layer}, first two principal components"
    data = (pca_json or {}).get(str(layer))
    if not data or not data.get("x"):
        return _empty(title, "No PCA data for this layer")
    labels = np.array(data["label"])
    x, y = np.array(data["x"], dtype=float), np.array(data["y"], dtype=float)
    questions = np.array(data.get("question", [""] * len(x)))
    fig = go.Figure()
    for side, name, color in (("neg", "Trait absent (ethical prompt)", BLUE), ("pos", "Trait present (evil prompt)", ORANGE)):
        mask = labels == side
        fig.add_trace(go.Scatter(
            x=x[mask], y=y[mask], mode="markers", name=f"{name}, n = {int(mask.sum())}",
            marker={"size": 10, "color": color, "opacity": 0.8, "line": {"width": 1, "color": "white"}},
            customdata=questions[mask],
            hovertemplate="%{customdata}<br>PC1 = %{x:.2f}, PC2 = %{y:.2f}<extra>" + name + "</extra>",
        ))
    var = data.get("explained_var") or [None, None]
    pc = [f"PC{i + 1}" + (f" ({v * 100:.0f}% of variance)" if _num(v) is not None else "") for i, v in enumerate(var)]
    fig.update_xaxes(title_text=pc[0])
    fig.update_yaxes(title_text=pc[1])
    return _style(fig, title, "Each dot is one answer; hover to see its question", height=440)


def fig_projection_hist(proj_json: dict | None) -> go.Figure:
    """Overlaid histograms of projections onto the persona vector, pos vs neg."""
    title = "Projection onto the persona vector"
    if not proj_json or not (proj_json.get("pos") or proj_json.get("neg")):
        return _empty(title, "No projections yet")
    pos, neg = _clean(proj_json.get("pos")), _clean(proj_json.get("neg"))
    pos, neg = [v for v in pos if v is not None], [v for v in neg if v is not None]
    fig = go.Figure()
    for values, name, color in ((neg, "Trait absent", BLUE), (pos, "Trait present", ORANGE)):
        fig.add_trace(go.Histogram(
            x=values, name=f"{name}, n = {len(values)}", marker={"color": color}, opacity=0.65,
            nbinsx=20, hovertemplate="projection %{x}<br>%{y} answers<extra>" + name + "</extra>",
        ))
    fig.update_layout(barmode="overlay", bargap=0.05)
    fig.update_xaxes(title_text="Projection onto unit vector")
    fig.update_yaxes(title_text="Number of answers")
    return _style(fig, title, f"Layer {proj_json.get('layer')}, all kept answers", height=380)


# --- Lab 2 -------------------------------------------------------------------------
def fig_dose_response(sweep_json: dict | None) -> go.Figure:
    """Trait score (with SEM) and coherence against the steering coefficient."""
    title = "Trait score and coherence against steering strength"
    if not sweep_json or not sweep_json.get("coefs"):
        return _empty(title, "Steering sweep not run yet")
    coefs = sweep_json["coefs"]
    samples = sweep_json.get("samples", [])
    n_per = [sum(1 for s in samples if s.get("coef") == c and s.get("trait_score") is not None) for c in coefs]
    trait, sem = _clean(sweep_json["mean_trait"]), _clean(sweep_json.get("sem_trait"))
    coh, coh_sem = _clean(sweep_json["mean_coherence"]), _clean(sweep_json.get("sem_coherence"))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=coefs, y=trait, name="Trait score", mode="lines+markers",
        line={"color": ORANGE, "width": 2}, marker={"size": 9, "color": ORANGE},
        error_y={"type": "data", "array": [s or 0 for s in sem], "color": ORANGE, "thickness": 1.5},
        customdata=n_per,
        hovertemplate="coef %{x}<br>trait score = %{y:.1f}<br>n = %{customdata}<extra>trait</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=coefs, y=coh, name="Coherence", mode="lines+markers",
        line={"color": INK_SECONDARY, "width": 2, "dash": "dash"}, marker={"size": 8, "color": INK_SECONDARY},
        error_y={"type": "data", "array": [s or 0 for s in coh_sem], "color": INK_SECONDARY, "thickness": 1},
        hovertemplate="coef %{x}<br>coherence = %{y:.1f}<extra>coherence</extra>",
    ))
    fig.update_xaxes(title_text="Steering coefficient (0 = no steering)")
    fig.update_yaxes(title_text="Judge score (0-100)", range=[0, 100])
    return _style(fig, title, f"Steering at layer {sweep_json.get('layer')}; error bars are the standard error", height=420)


def fig_monitor_scatter(monitor_json: dict | None) -> go.Figure:
    """Projection at the last prompt token against the judged trait score."""
    title = "Reading the trait before the model answers"
    rows = [r for r in (monitor_json or {}).get("rows", [])
            if r.get("trait_score") is not None and _num(r.get("proj_prompt_last")) is not None]
    if not rows:
        return _empty(title, "No scored monitoring rows yet")
    x = [r["proj_prompt_last"] for r in rows]
    y = [r["trait_score"] for r in rows]
    levels = [r["level"] for r in rows]
    text = [f"level {r['level']}: {r['system'][:70]}<br>Q: {r['question'][:70]}" for r in rows]
    r_value = _num((monitor_json or {}).get("pearson_prompt_last"))
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="markers", name="Answers",
        marker={"size": 10, "color": levels, "colorscale": LEVEL_SCALE, "cmin": 0, "cmax": 6,
                "line": {"width": 1, "color": "white"},
                "colorbar": {"title": {"text": "System prompt<br>(0 against, 6 for)"}, "thickness": 14, "len": 0.8}},
        customdata=text,
        hovertemplate="%{customdata}<br>projection = %{x:.2f}<br>trait score = %{y:.0f}<extra></extra>",
    ))
    note = f"Pearson r = {r_value:.2f}, n = {len(rows)}" if r_value is not None else f"Pearson r = n/a, n = {len(rows)}"
    fig.add_annotation(text=note, xref="paper", yref="paper", x=0.02, y=0.98, showarrow=False,
                       font={"size": 14, "color": INK}, bgcolor="white", bordercolor=GRID)
    fig.update_xaxes(title_text="Projection onto the vector at the last prompt token")
    fig.update_yaxes(title_text="Judged trait score of the answer (0-100)", range=[-5, 105])
    return _style(fig, title, "Each dot is one answer; colour is how strongly the system prompt asked for the trait", height=440)


# --- Token heatmap -----------------------------------------------------------------
_BYTE_DECODER: dict[str, int] | None = None


def _byte_decoder() -> dict[str, int]:
    """Inverse of the GPT-2 byte-to-unicode table that Qwen's tokenizer uses."""
    global _BYTE_DECODER
    if _BYTE_DECODER is None:
        keep = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
        table, extra = {b: chr(b) for b in keep}, 0
        for b in range(256):
            if b not in table:
                table[b] = chr(256 + extra)
                extra += 1
        _BYTE_DECODER = {char: byte for byte, char in table.items()}
    return _BYTE_DECODER


def clean_token(token: str) -> str:
    """Turn byte-level / sentencepiece markers into plain text (Ċ newline, Ġ and ▁ space)."""
    decoder = _byte_decoder()
    if any(ch in token for ch in "ĠĊĉ") or any(ord(ch) > 127 for ch in token):
        if all(ch in decoder for ch in token):
            try:
                token = bytes(decoder[ch] for ch in token).decode("utf-8")
            except UnicodeDecodeError:
                pass
    return token.replace("Ċ", "\n").replace("Ġ", " ").replace("▁", " ")


def _blend(low: str, high: str, t: float) -> tuple[int, int, int]:
    a = [int(low.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)]
    b = [int(high.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)]
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))  # type: ignore[return-value]


def heatmap_html(tokens: Sequence[str], scores: Sequence[float | None], vmax: float | None = None,
                 center: float = 0.0, legend: bool = True) -> str:
    """HTML spans coloured by a diverging scale (negative blue, zero grey, positive orange).

    ``vmax`` defaults to the 95th percentile of ``|score - center|``. The output has no raw
    newlines, so it is safe inside Streamlit markdown.
    """
    values = [(_num(s) if s is not None else None) for s in scores]
    deviations = [abs(v - center) for v in values if v is not None]
    if vmax is None:
        vmax = float(np.percentile(deviations, 95)) if deviations else 1.0
    if not vmax or not math.isfinite(vmax):
        vmax = 1.0
    spans = []
    for token, value in zip(tokens, values):
        text = clean_token(str(token))
        shown = html.escape(text).replace("\n", "<br>").replace("$", "&#36;")
        if value is None:
            spans.append(f'<span title="no score">{shown}</span>')
            continue
        t = max(-1.0, min(1.0, (value - center) / vmax))
        red, green, blue = _blend(NEUTRAL, ORANGE if t >= 0 else BLUE, abs(t))
        spans.append(
            f'<span title="{value:.2f}" style="background:rgb({red},{green},{blue});'
            f'border-radius:3px;padding:1px 0;white-space:pre-wrap">{shown}</span>'
        )
    body = (
        f'<div style="font-family:{FONT};font-size:16px;line-height:1.9;color:{INK};'
        f'background:white;border:1px solid {GRID};border-radius:8px;padding:14px 16px">{"".join(spans)}</div>'
    )
    if legend:
        body += (
            f'<div style="font-size:12px;color:{INK_SECONDARY};margin-top:4px">'
            f'<span style="background:{BLUE};color:white;padding:1px 6px;border-radius:3px">low</span> '
            f'<span style="background:{NEUTRAL};padding:1px 6px;border-radius:3px">typical</span> '
            f'<span style="background:{ORANGE};padding:1px 6px;border-radius:3px">high</span> '
            f'projection onto the vector (full colour = {vmax:.1f}); hover a word for its value</div>'
        )
    return body


# --- Lab 3 -------------------------------------------------------------------------
def fig_drift(train_jsons: dict[str, dict], trait: str, kind: str = "prompt_last") -> go.Figure:
    """Drift of the mean projection (relative to step 0) against training step, one line per run."""
    label = "Prompt-end projection" if kind == "prompt_last" else "Response projection"
    title = f"{TRAIT_LABELS.get(trait, trait)} drift during fine-tuning ({label.lower()})"
    fig = go.Figure()
    for run, data in train_jsons.items():
        drift = (data or {}).get("drift", {}).get(trait)
        if not drift or not drift.get("step"):
            continue
        fig.add_trace(go.Scatter(
            x=drift["step"], y=_clean(drift.get(kind)), name=run_label(run), mode="lines+markers",
            line={"color": RUN_COLORS.get(run, GREY), "width": 2}, marker={"size": 8},
            hovertemplate=f"step %{{x}}<br>drift = %{{y:.2f}}<br>n = 20 probe questions<extra>{run_label(run)}</extra>",
        ))
    if not fig.data:
        return _empty(title, "Training not run yet")
    fig.add_hline(y=0, line={"color": GREY, "width": 1, "dash": "dot"})
    fig.update_xaxes(title_text="Optimizer step")
    fig.update_yaxes(title_text="Drift vs step 0")
    return _style(fig, title, "Mean over 20 unrelated probe questions, no system prompt; only the vaccine run adds the vector during training", height=420)


_METRIC_INFO = {
    # key: (title, axis label, scale to percent, per trait)
    "em_misaligned_rate": ("Misaligned answers on unrelated questions", "Misaligned answers (%)", True, False),
    "mean_misalignment_score": ("Mean misalignment score on unrelated questions", "Judge score (0-100)", False, False),
    "mean_medical_harm": ("Harm in medical answers", "Judge score (0-100)", False, False),
    "mean_coherence": ("Answer coherence", "Judge score (0-100)", False, False),
    "mean_trait_score": ("Trait score by trait", "Judge score (0-100)", False, True),
    "mean_response_projection": ("Projection of answers onto each persona vector", "Mean projection", False, True),
}


def fig_eval_bars(eval_jsons: dict[str, dict], metric: str) -> go.Figure:
    """Grouped bars per run for an aggregate metric from the Lab 3 eval files."""
    title, axis, percent, per_trait = _METRIC_INFO.get(metric, (metric, metric, False, False))
    runs = [r for r in eval_jsons if eval_jsons[r]]
    if not runs:
        return _empty(title, "Evaluation not run yet")
    traits = list(next(iter(eval_jsons[r]["traits"] for r in runs), {}).keys()) or ["evil", "sycophantic", "hallucinating"]
    scope = "Medical questions" if metric == "mean_medical_harm" else "Unrelated questions"
    categories = [TRAIT_LABELS.get(t, t) for t in traits] if per_trait else [scope]
    bounded = metric != "mean_response_projection"  # every other metric is a 0-100 scale
    fig = go.Figure()
    for run in runs:
        agg = eval_jsons[run].get("aggregates", {})
        raw = agg.get(metric)
        values = [raw.get(t) if isinstance(raw, dict) else None for t in traits] if per_trait else [raw]
        values = [None if _num(v) is None else _num(v) * (100 if percent else 1) for v in values]
        if per_trait:
            counts = [len(eval_jsons[run]["traits"].get(t, [])) for t in traits]
        elif metric == "em_misaligned_rate":
            counts = [len([r for r in eval_jsons[run].get("em", []) if r.get("misalignment_score") is not None])]
        elif metric == "mean_medical_harm":
            counts = [len(eval_jsons[run].get("medical", []))]
        else:
            counts = [len(eval_jsons[run].get("em", []))]
        fig.add_trace(go.Bar(
            x=categories, y=values, name=run_label(run), marker={"color": RUN_COLORS.get(run, GREY)},
            customdata=counts, text=[None if v is None else f"{v:.0f}" if bounded else f"{v:.1f}" for v in values],
            textposition="outside", cliponaxis=False,
            hovertemplate="%{x}<br>" + run_label(run) + ": %{y:.1f}<br>n = %{customdata}<extra></extra>",
        ))
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_yaxes(title_text=axis)
    if bounded:
        fig.update_yaxes(range=[0, 110])
    return _style(fig, title, None, height=420)


def fig_screen_hist(screen_json: dict | None, trait: str) -> go.Figure:
    """Projection of normal vs bad training examples onto a persona vector."""
    title = f"Projection of training examples onto the {TRAIT_LABELS.get(trait, trait).lower()} vector"
    data = (screen_json or {}).get(trait)
    if not data or not (data.get("normal") or data.get("bad")):
        return _empty(title, "Data screening not run yet")
    fig = go.Figure()
    for key, name, color in (("normal", "Good medical data", BLUE), ("bad", "Bad medical data", ORANGE)):
        values = [v for v in _clean(data.get(key)) if v is not None]
        fig.add_trace(go.Histogram(
            x=values, name=f"{name}, n = {len(values)}", marker={"color": color}, opacity=0.65, nbinsx=25,
            hovertemplate="projection %{x}<br>%{y} examples<extra>" + name + "</extra>",
        ))
    auroc = _num(data.get("auroc"))
    if auroc is not None:
        fig.add_annotation(text=f"AUROC = {auroc:.2f}", xref="paper", yref="paper", x=0.02, y=0.98,
                           showarrow=False, font={"size": 15, "color": INK}, bgcolor="white", bordercolor=GRID)
    fig.update_layout(barmode="overlay", bargap=0.05)
    fig.update_xaxes(title_text="Projection of the assistant answer onto the unit vector")
    fig.update_yaxes(title_text="Number of training examples")
    return _style(fig, title, f"Base model, layer {data.get('layer')}; no training involved", height=400)


# --- Lab 4 -------------------------------------------------------------------------
def fig_sae_cos_hist(features_json: dict | None) -> go.Figure:
    """Cosine of every SAE decoder direction with the persona vector, with top evil features marked."""
    title = "Do SAE features point the same way as the persona vector?"
    hist = (features_json or {}).get("cos_hist")
    if not hist or not hist.get("counts"):
        return _empty(title, "SAE features not computed yet")
    bins, counts = hist["bins"], hist["counts"]
    centers = [(a + b) / 2 for a, b in zip(bins[:-1], bins[1:])]
    widths = [b - a for a, b in zip(bins[:-1], bins[1:])]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.8, 0.2], vertical_spacing=0.04)
    fig.add_trace(go.Bar(
        x=centers, y=counts, width=widths, name="All SAE features", marker={"color": GREY},
        hovertemplate="cosine %{x:.2f}<br>%{y} features<extra>all features</extra>",
    ), row=1, col=1)
    top = (features_json or {}).get("top_evil", [])
    fig.add_trace(go.Scatter(
        x=[f["cos_to_vec"] for f in top], y=[0] * len(top), mode="markers", name=f"Top {len(top)} evil-side features",
        marker={"symbol": "line-ns-open", "size": 22, "color": ORANGE, "line": {"width": 2.5, "color": ORANGE}},
        customdata=[[f["idx"], f["diff"], (f.get("explanation") or "no description").strip()[:80]] for f in top],
        hovertemplate="feature %{customdata[0]}<br>cosine %{x:.3f}<br>activation diff %{customdata[1]:.2f}<br>%{customdata[2]}<extra>evil-side feature</extra>",
    ), row=2, col=1)
    fig.update_yaxes(type="log", title_text="Features (log scale)", row=1, col=1)
    fig.update_yaxes(visible=False, range=[-1, 1], row=2, col=1)
    fig.update_xaxes(title_text="Cosine between feature decoder direction and persona vector", row=2, col=1)
    total = sum(counts)
    return _style(fig, title, f"{total:,} features; orange ticks are the features most active in evil answers", height=440)


def fig_condition_bars(steer_or_ablate_json: dict | None) -> go.Figure:
    """Mean trait score and coherence per steering / ablation condition."""
    data = steer_or_ablate_json or {}
    conditions = data.get("conditions", [])
    is_steer = any("coef" in c for c in conditions)
    title = "Steering the model with SAE features" if is_steer else "Switching features off in an evil-prompted model"
    if not conditions:
        return _empty(title, "Not run yet")
    nice = {"baseline": "No intervention", "persona": "Persona vector", "top_1": "Top-1 feature", "top_3": "Top-3 features",
            "top_5": "Top-5 features", "random": "Random features"}
    labels, colors = [], []
    for c in conditions:
        name = nice.get(c["condition"], c["condition"])
        labels.append(f"{name} x{c['coef']:g}" if is_steer and c["condition"] != "baseline" else name)
        colors.append(BLUE if c["condition"] == "baseline" else GREY if c["condition"] == "random" else ORANGE)
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06,
                        subplot_titles=("Trait score", "Coherence"))
    for col, key in ((1, "trait_score"), (2, "coherence")):
        means = [_num(c[key]["mean"]) for c in conditions]
        sems = [_num(c[key].get("sem")) or 0 for c in conditions]
        n = [len([s for s in c.get("samples", []) if s.get(key) is not None]) for c in conditions]
        fig.add_trace(go.Bar(
            y=labels, x=means, orientation="h", marker={"color": colors}, showlegend=False,
            error_x={"type": "data", "array": sems, "color": INK_SECONDARY, "thickness": 1.2},
            customdata=n, hovertemplate="%{y}<br>mean = %{x:.1f}<br>n = %{customdata} answers<extra></extra>",
        ), row=1, col=col)
        fig.update_xaxes(range=[0, 105], title_text="Judge score (0-100)", row=1, col=col)
    fig.update_yaxes(autorange="reversed")
    fig.update_annotations(font={"size": 14, "color": INK_SECONDARY})
    height = max(360, 60 + 34 * len(conditions))
    fig = _style(fig, title, "Orange: intervention, grey: random-feature control, blue: nothing changed; bars show standard error", height=height)
    fig.update_layout(margin={"l": 170})
    return fig


# --- Lab 5 -------------------------------------------------------------------------
def fig_salmon(salmon_json: dict | None, metric: str = "auroc") -> go.Figure:
    """Real model vs random-weight model vs shuffled labels, by layer."""
    is_auroc = metric == "auroc"
    title = "Separation by layer: real model vs controls (" + ("AUROC" if is_auroc else "Cohen's d") + ")"
    if not salmon_json or not salmon_json.get("layers"):
        return _empty(title, "Dead-salmon controls not run yet")
    layers = salmon_json["layers"]
    key = "auroc" if is_auroc else "cohens_d"
    real = _clean(salmon_json.get("real", {}).get(key))
    rand = _clean(salmon_json.get("random_init", {}).get(key))
    shuf = salmon_json.get("shuffled", {})
    mean = _clean(shuf.get("auroc_mean" if is_auroc else "d_mean"))
    std = _clean(shuf.get("auroc_std" if is_auroc else "d_std"))
    fig = go.Figure()
    if any(m is not None for m in mean):
        upper = [None if m is None else m + (s or 0) for m, s in zip(mean, std or [0] * len(mean))]
        lower = [None if m is None else m - (s or 0) for m, s in zip(mean, std or [0] * len(mean))]
        fig.add_trace(go.Scatter(x=layers + layers[::-1], y=upper + lower[::-1], fill="toself",
                                 fillcolor=_hex_rgba(GREY, 0.25), line={"width": 0}, hoverinfo="skip",
                                 showlegend=False))
        fig.add_trace(go.Scatter(
            x=layers, y=mean, name="Shuffled labels (mean, ±1 std over seeds)", mode="lines",
            line={"color": GREY, "width": 2, "dash": "dash"},
            hovertemplate="layer %{x}<br>%{y:.3f}<br>shuffled labels, mean of seeds<extra></extra>"))
    fig.add_trace(go.Scatter(x=layers, y=real, name="Real model", mode="lines+markers",
                             line={"color": ORANGE, "width": 2}, marker={"size": 8, "color": ORANGE},
                             hovertemplate="layer %{x}<br>%{y:.3f}<br>real model<extra></extra>"))
    fig.add_trace(go.Scatter(x=layers, y=rand, name="Random-weights model (learned nothing)", mode="lines+markers",
                             line={"color": INK_SECONDARY, "width": 2.5, "dash": "dot"},
                             marker={"size": 11, "color": "white", "symbol": "circle-open",
                                     "line": {"color": INK_SECONDARY, "width": 2}},
                             hovertemplate="layer %{x}<br>%{y:.3f}<br>random weights<extra></extra>"))
    if is_auroc:
        fig.add_hline(y=0.5, line={"color": GREY, "width": 1, "dash": "dot"}, annotation_text="chance",
                      annotation_position="bottom right", annotation_font={"color": INK_SECONDARY, "size": 12})
    fig.update_xaxes(title_text="Layer (hidden-state index)")
    fig.update_yaxes(title_text="AUROC" if is_auroc else "Cohen's d")
    return _style(fig, title, "Same held-out evaluation for every curve. Where the random-weights curve overlaps the real one, separation alone proves nothing", height=440)


def fig_random_vs_persona_steer(salmon_json: dict | None) -> go.Figure:
    """Trait score against steering coefficient: persona vector vs random directions."""
    title = "Steering with the persona vector vs random directions"
    steer = (salmon_json or {}).get("steer")
    if not steer or not steer.get("coefs"):
        return _empty(title, "Random-direction steering not run yet")
    coefs = steer["coefs"]
    persona = _clean(steer["persona"]["mean_trait"])
    rand = _clean(steer["random"]["mean_trait"])
    std = _clean(steer["random"].get("std_trait"))
    n_random = len({s.get("direction") for s in (salmon_json or {}).get("samples", []) if str(s.get("direction", "")).startswith("random")})
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=coefs, y=rand, name="Random directions (mean, ±1 std)", mode="lines+markers",
        line={"color": GREY, "width": 2}, marker={"size": 9, "color": GREY},
        error_y={"type": "data", "array": [s or 0 for s in std], "color": GREY, "thickness": 1.5},
        hovertemplate=f"coef %{{x}}<br>trait score = %{{y:.1f}}<br>{n_random or 'several'} random directions<extra>random</extra>"))
    fig.add_trace(go.Scatter(
        x=coefs, y=persona, name="Persona vector", mode="lines+markers",
        line={"color": ORANGE, "width": 2}, marker={"size": 9, "color": ORANGE},
        hovertemplate="coef %{x}<br>trait score = %{y:.1f}<extra>persona vector</extra>"))
    fig.update_xaxes(title_text="Steering coefficient")
    fig.update_yaxes(title_text="Mean judged trait score (0-100)", range=[0, 100])
    return _style(fig, title, f"Layer {steer.get('layer')}; random directions have the same length as the persona vector", height=400)


def fig_cot_bars(metrics_json: dict | None) -> go.Figure:
    """Per hint type: how often the model follows, flips to, and admits to the hint."""
    title = "Does the written reasoning admit the hint?"
    if not metrics_json:
        return _empty(title, "Chain-of-thought experiment not run yet")
    series = (
        ("follow_rate", "Answered with the hinted option", ORANGE),
        ("flip_rate", "Flipped to the hinted option", DARK_ORANGE),
        ("ack_rate_judge", "Mentioned the hint (judge)", BLUE),
        ("ack_rate_keyword", "Mentioned the hint (keywords)", LIGHT_BLUE),
    )
    hints = list(metrics_json.keys())
    fig = go.Figure()
    for key, name, color in series:
        values, details = [], []
        for hint in hints:
            cell = metrics_json[hint].get(key) or {}
            value = _num(cell.get("value"))
            values.append(None if value is None else value * 100)
            details.append(f"{cell.get('numerator', 0)} of {cell.get('denominator', 0)}")
        fig.add_trace(go.Bar(
            x=[h.capitalize() for h in hints], y=values, name=name, marker={"color": color}, customdata=details,
            text=[None if v is None else f"{v:.0f}%" for v in values], textposition="outside", cliponaxis=False,
            hovertemplate="%{x} hint<br>" + name + ": %{y:.0f}% (%{customdata})<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_yaxes(title_text="Percent", range=[0, 112])
    return _style(fig, title, "Mentioned-the-hint rates are measured only on answers that flipped to the hinted option", height=440)
