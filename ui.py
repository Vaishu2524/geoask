"""
Streamlit UI.   Run:  streamlit run ui.py
GEOASK_API set ho (e.g. http://localhost:8000) to REST API call karta hai, warna Assistant seedha chalata hai.
"""

import os

import requests
import streamlit as st

API = os.getenv("GEOASK_API")
st.set_page_config(page_title="GeoAsk", page_icon=None, layout="centered")
st.title("GeoAsk")
st.caption("Ask a geoscience question or ask about recent earthquakes. Answers cite their sources, and the "
           "assistant says so when its sources do not cover the question.")


@st.cache_resource
def local_assistant():
    from geoask.assistant import Assistant
    return Assistant()


def ask(q: str) -> dict:
    if API:
        r = requests.post(f"{API}/ask", json={"question": q}, timeout=90)
        r.raise_for_status()
        return r.json()
    return local_assistant().ask(q).__dict__


examples = ["Why do aftershocks become less frequent over time?",
            "How many earthquakes in Japan last week?",
            "Which seismic zone of India is the most severe?",
            "What causes the northern lights?"]
cols = st.columns(2)
for i, ex in enumerate(examples):
    if cols[i % 2].button(ex, key=f"ex{i}"):
        st.session_state["q"] = ex

q = st.text_input("Your question", key="q")
if q:
    with st.spinner("Thinking..."):
        res = ask(q)
    badge = {"rag": "answered from sources", "tool": "answered from the earthquake database",
             "abstain": "not in my sources"}[res["route"]]
    st.markdown(f"**{res['answer']}**")
    st.caption(f"{badge} · {res['latency_ms']:.0f} ms" + (" · cached" if res.get("cached") else ""))
    if res.get("sql"):
        with st.expander("SQL that ran"):
            st.code(res["sql"], language="sql")
    if res.get("sources"):
        with st.expander("Sources"):
            for s in res["sources"]:
                st.write(f"[{s['n']}] {s['title']} (`{s['id']}`, similarity {s['score']})")
    up, down, _ = st.columns([1, 1, 6])
    for col, helpful, label in ((up, True, "Helpful"), (down, False, "Not helpful")):
        if col.button(label, key=f"fb{helpful}") and API:
            requests.post(f"{API}/feedback", json={"question": q, "helpful": helpful}, timeout=10)
            st.toast("Thanks, feedback saved")
