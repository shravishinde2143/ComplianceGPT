"""
ComplianceGPT — Chat UI (Streamlit prototype)
===============================================

Stage 12: chat front end. Talks to the FastAPI backend over HTTP rather
than importing the pipeline directly — local embedded Qdrant allows only
one process to open the index, and that process is the API.

Run (API must be running first):
    python api/main.py
    streamlit run frontend/app.py

The API's address comes from API_PORT in .env (same setting the API uses);
set COMPLIANCEGPT_API_URL to point at a backend elsewhere.
"""

import json
import os
import sys
from pathlib import Path

import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import settings

API_URL = os.getenv("COMPLIANCEGPT_API_URL", f"http://localhost:{settings.api_port}")

CATEGORY_LABELS = {
    None: "All documents",
    "acts": "Acts",
    "circulars": "Circulars",
    "consolidated_gazette_notified_regulations": "Regulations (gazette notified)",
    "updated_regulations": "Regulations (updated)",
    "guidelines": "Guidelines",
    "notifications": "Notifications",
    "rules": "Rules",
    "warnings-and-penalties": "Warnings & penalties",
}

EXAMPLE_QUESTIONS = [
    "What is the free look period for life insurance policies?",
    "What are the turnaround times for grievance redressal?",
    "What are the KYC requirements under the AML/CFT master guidelines?",
]

st.set_page_config(page_title="ComplianceGPT", page_icon="⚖️", layout="wide")


# ---------------------------------------------------------------- helpers

@st.cache_data(ttl=30, show_spinner=False)
def fetch_health() -> dict | None:
    """The API's /health body; {"wrong_server": True} if something else answers on that port."""
    try:
        resp = requests.get(f"{API_URL}/health", timeout=5)
    except requests.RequestException:
        return None
    try:
        body = resp.json()
    except ValueError:
        body = None
    if resp.status_code != 200 or not isinstance(body, dict) or "status" not in body:
        return {"wrong_server": True}
    return body


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            pages = ", ".join(str(p) for p in s.get("page_numbers") or [])
            title = s.get("title") or "Untitled document"
            link = f"[{title}]({s['pdf_url']})" if s.get("pdf_url") else title
            meta = " · ".join(
                x for x in [
                    CATEGORY_LABELS.get(s.get("category"), s.get("category")),
                    s.get("date"),
                    f"p. {pages}" if pages else "",
                    "non-binding" if s.get("binding_status") not in ("", "binding", None) else "",
                ] if x
            )
            st.markdown(f"**[{s['id']}]** {link}  \n<small>{meta}</small>", unsafe_allow_html=True)
            st.caption(s.get("excerpt", "")[:300] + "…")


def stream_query(question: str, category: str | None, binding_only: bool, holder: dict):
    """
    Generator for st.write_stream: yields answer text and stashes the
    sources/errors/metadata into `holder` as they arrive.
    """
    payload = {"question": question, "category": category, "binding_only": binding_only}
    try:
        with requests.post(f"{API_URL}/query/stream", json=payload, stream=True, timeout=(5, 600)) as resp:
            if resp.status_code != 200:
                holder["error"] = f"API error {resp.status_code}: {resp.text[:300]}"
                return
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                event = json.loads(line)
                if event["type"] == "sources":
                    holder["sources"] = event["sources"]
                elif event["type"] == "text":
                    yield event["text"]
                elif event["type"] == "error":
                    holder["error"] = event["message"]
                elif event["type"] == "done":
                    holder["done"] = event
    except requests.RequestException as e:
        holder["error"] = f"Could not reach the API at {API_URL}: {e}"


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.title("⚖️ ComplianceGPT")
    st.caption("Answers grounded in IRDAI acts, regulations, circulars and guidelines, with citations.")

    health = fetch_health()
    if health is None:
        st.error(f"API not reachable at {API_URL}. Start it with `python api/main.py`.")
    elif health.get("wrong_server"):
        st.error(f"A different app is answering at {API_URL}, not the ComplianceGPT API. "
                 f"Set API_PORT in .env to a free port and restart both.")
    elif health.get("status") != "ok":
        st.warning(f"API degraded: {health.get('vectorstore_error', 'unknown error')}")
    else:
        st.success(f"{health['indexed_chunks']:,} passages indexed")
        st.caption(f"Answers by: {health.get('model', 'unknown')}")

    st.subheader("Filters")
    category = st.selectbox(
        "Document type",
        options=list(CATEGORY_LABELS.keys()),
        format_func=lambda k: CATEGORY_LABELS[k],
    )
    binding_only = st.toggle("Binding documents only", value=False,
                             help="Exclude exposure drafts and other non-binding documents.")

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Regulatory information, not legal advice. Confirm material decisions against the original circular.")


# ---------------------------------------------------------------- chat

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources", []))

pending = None
if not st.session_state.messages:
    st.markdown("#### Ask a question about IRDAI regulations")
    cols = st.columns(len(EXAMPLE_QUESTIONS))
    for col, q in zip(cols, EXAMPLE_QUESTIONS):
        if col.button(q, use_container_width=True):
            pending = q

question = st.chat_input("Ask about IRDAI regulations, circulars, guidelines…") or pending

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        holder: dict = {}
        with st.spinner("Searching documents…"):
            stream = stream_query(question, category, binding_only, holder)
            first = next(stream, None)  # blocks until retrieval finishes and text starts
        if first is None:
            answer_text = ""
        else:
            def _rest(first=first, stream=stream):
                yield first
                yield from stream
            answer_text = st.write_stream(_rest())

        if holder.get("error"):
            st.error(holder["error"])
        render_sources(holder.get("sources", []))

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer_text or f"_{holder.get('error', 'No answer.')}_",
        "sources": holder.get("sources", []),
    })
