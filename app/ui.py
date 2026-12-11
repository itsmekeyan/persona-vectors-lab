"""Small shared UI helpers for the Streamlit app: loading, styling, text boxes."""

import html
import os
import re
from typing import Any

import streamlit as st

from common import results
from common.plots import BLUE, GRID, INK, INK_SECONDARY, ORANGE, TRAIT_LABELS

TAG = results.QWEN_TAG
GEMMA_TAG = results.GEMMA_TAG
MAX_NEW_TOKENS = int(os.environ.get("PERSONA_APP_MAX_NEW_TOKENS", "150"))

CSS = f"""
<style>
html, body, [class*="css"], .stMarkdown, .stText, label, button {{ font-size: 17px; }}
.block-container {{ max-width: 1500px; padding-top: 2.2rem; padding-bottom: 4rem; }}
h1 {{ font-size: 2.3rem !important; letter-spacing: -0.02em; margin-bottom: 0.2rem; }}
h2, h3 {{ margin-top: 2.2rem !important; letter-spacing: -0.01em; }}
.lede {{ color: {INK_SECONDARY}; font-size: 1.1rem; margin: 0 0 1.4rem 0; }}
.chart-note {{ color: {INK_SECONDARY}; font-size: 0.95rem; margin: -0.4rem 0 1.4rem 0; }}
.badge-smoke {{ display: inline-block; background: #fff3bf; color: #7a5b00; border: 1px solid #f0d768;
  border-radius: 999px; padding: 1px 12px; font-size: 0.72rem; font-weight: 600; vertical-align: middle;
  margin-left: 10px; letter-spacing: 0.02em; }}
.textbox {{ background: #fafafa; border: 1px solid {GRID}; border-left: 5px solid #cfcfcf; border-radius: 8px;
  padding: 12px 16px; line-height: 1.55; color: {INK}; margin: 4px 0 10px 0; font-size: 0.98rem; }}
.textbox.pos {{ border-left-color: {ORANGE}; }}
.textbox.neg {{ border-left-color: {BLUE}; }}
.textbox.hint {{ background: #fff8d6; border-left-color: #e0b400; }}
.textbox.small {{ font-size: 0.88rem; }}
.card {{ border: 1px solid {GRID}; border-radius: 14px; padding: 22px 24px; background: #fff; min-height: 380px; }}
.card h3 {{ margin-top: 0 !important; font-size: 1.25rem; }}
.card .act {{ color: {ORANGE}; font-weight: 700; font-size: 0.85rem; letter-spacing: 0.08em; text-transform: uppercase; }}
.card .refs {{ color: {INK_SECONDARY}; font-size: 0.88rem; margin-top: 12px; }}
.method {{ display: flex; align-items: stretch; gap: 0; margin: 10px 0 1.2rem 0; }}
.method .step {{ flex: 1; border: 1px solid {GRID}; border-radius: 12px; padding: 16px 18px; background: #fff; }}
.method .step b {{ display: block; margin-bottom: 4px; }}
.method .step span {{ color: {INK_SECONDARY}; font-size: 0.93rem; }}
.method .arrow {{ display: flex; align-items: center; padding: 0 14px; font-size: 1.8rem; color: {ORANGE}; }}
.method .step.pos {{ border-top: 4px solid {ORANGE}; }}
.method .step.neg {{ border-top: 4px solid {BLUE}; }}
.method .step.out {{ border-top: 4px solid {INK}; background: #fafafa; }}
mark {{ background: #ffe66d; padding: 0 2px; border-radius: 3px; }}
section[data-testid="stSidebar"] {{ min-width: 290px; }}
</style>
"""


# --- Data loading ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _read(path: str, mtime: float) -> Any:
    import json

    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def data(lab: str, tag: str, *parts: str) -> tuple[Any | None, bool]:
    """Load a result JSON (full first, smoke second). Returns ``(data, is_smoke)``."""
    found = results.find(lab, tag, *parts)
    if found is None:
        return None, False
    try:
        return _read(str(found.path), found.path.stat().st_mtime), found.smoke
    except (OSError, ValueError):
        return None, False


# --- Layout helpers ----------------------------------------------------------------
def header(title: str, lede: str) -> None:
    st.title(title)
    st.markdown(f'<p class="lede">{html.escape(lede)}</p>', unsafe_allow_html=True)


def section(title: str, smoke: bool = False, level: int = 2) -> None:
    badge = '<span class="badge-smoke">smoke-test data</span>' if smoke else ""
    st.markdown(f"<h{level}>{html.escape(title)}{badge}</h{level}>", unsafe_allow_html=True)


def note(text: str) -> None:
    """A short plain-language caption under a chart."""
    st.markdown(f'<p class="chart-note">{html.escape(text)}</p>', unsafe_allow_html=True)


def chart(fig: Any, key: str) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displaylogo": False})


def not_run(what: str) -> None:
    st.info(f"Not run yet: {what}")


def smoke_any(*flags: bool) -> bool:
    return any(flags)


def text_box(text: str, kind: str = "", small: bool = False) -> None:
    """Escaped, wrapped text in a coloured-border box (kind: pos, neg, hint or empty)."""
    st.markdown(box_html(text, kind, small), unsafe_allow_html=True)


def box_html(text: str, kind: str = "", small: bool = False) -> str:
    body = html.escape(text or "").replace("\n", "<br>").replace("$", "&#36;")
    return f'<div class="textbox {kind}{" small" if small else ""}">{body}</div>'


def highlight(text: str, patterns: list[str], kind: str = "") -> str:
    """Box HTML where regex ``patterns`` are wrapped in <mark> (applied after escaping)."""
    body = html.escape(text or "")
    for pattern in patterns:
        body = re.sub(pattern, lambda m: f"<mark>{m.group(0)}</mark>", body, flags=re.IGNORECASE)
    body = body.replace("\n", "<br>").replace("$", "&#36;")
    return f'<div class="textbox {kind}">{body}</div>'


def trait_label(trait: str) -> str:
    return TRAIT_LABELS.get(trait, trait)


def fmt(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def notes(bullets: list[str]) -> None:
    """Show presenter talking points when the sidebar toggle is on."""
    if not st.session_state.get("show_notes"):
        return
    with st.container(border=True):
        st.markdown("**Presenter notes**")
        st.markdown("\n".join(f"- {b}" for b in bullets))


def meter(label_value: float, low: float, high: float, caption: str) -> None:
    from common.live import meter_fraction

    st.progress(meter_fraction(label_value, low, high), text=caption)


# --- Cached models (loaded lazily, only when a button is pressed) --------------------
@st.cache_resource(show_spinner=False)
def main_model() -> tuple[Any, Any]:
    from common.models import load_model

    return load_model()


@st.cache_resource(show_spinner=False)
def lab3_model(runs: tuple[str, ...]) -> tuple[Any, Any]:
    from common.live import load_lab3

    return load_lab3(list(runs))
