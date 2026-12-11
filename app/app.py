"""Persona Vectors: Live Lab. Run with: .venv/bin/streamlit run app/app.py"""

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
for path in (str(ROOT), str(APP_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Persona Vectors: Live Lab", page_icon=":material/psychology:", layout="wide")

import ui  # noqa: E402
from views import lab1, lab2, lab3, lab4, lab5, story  # noqa: E402

PAGES = {
    "The story": story,
    "1. Find the vector": lab1,
    "2. Steer & monitor": lab2,
    "3. Break a model": lab3,
    "4. SAE features": lab4,
    "5. Reality checks": lab5,
}
NAMES = list(PAGES)

st.markdown(ui.CSS, unsafe_allow_html=True)

if "page" not in st.session_state:
    requested = st.query_params.get("page", "0")
    st.session_state["page"] = NAMES[int(requested)] if requested.isdigit() and int(requested) < len(NAMES) else NAMES[0]

with st.sidebar:
    st.markdown("## Persona Vectors")
    st.caption("Live Lab")
    choice = st.radio("Navigate", NAMES, key="page", label_visibility="collapsed")
    st.divider()
    st.toggle("Presenter notes", key="show_notes", help="Show talking points at the top of each page.")
    st.caption("Qwen2.5-1.5B and Gemma-2-2B on an Apple M4. Small models: effects are weaker than in the papers.")
st.query_params["page"] = str(NAMES.index(choice))

try:
    PAGES[choice].render()
except Exception as error:  # a page must never take the whole app down on stage
    st.error(f"This page hit a problem: {error}")
    with st.expander("Details"):
        st.exception(error)
