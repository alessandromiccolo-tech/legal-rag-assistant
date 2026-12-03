"""Streamlit demo: pick a user, ask a question, see the answer with citations and sources.

Run with:  uv run streamlit run app/streamlit_app.py

What this page never shows: which chunks were dropped by the access check, or any hint that a
document exists that the selected user cannot see. A refusal looks the same for every cause.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.view import MODE_LABELS, latency_rows, source_location, style_markers  # noqa: E402
from legal_rag.acl import NOT_FOUND, Acl  # noqa: E402
from legal_rag.audit import AuditLog  # noqa: E402
from legal_rag.config import get_settings  # noqa: E402
from legal_rag.embedding import CrossEncoderReranker, make_embedder  # noqa: E402
from legal_rag.generate import LLMError, make_llm  # noqa: E402
from legal_rag.pipeline import answer_question  # noqa: E402
from legal_rag.retrieve import MODES, Retriever  # noqa: E402

st.set_page_config(page_title="Legal RAG assistant", page_icon="⚖️", layout="wide")


@st.cache_resource(show_spinner="Loading models and index (first run only)…")
def load_system():
    s = get_settings()
    retriever = Retriever.open(
        s.index_dir,
        make_embedder(s.embed_model, s.embed_batch_size),
        rrf_k=s.rrf_k,
        candidate_k=s.candidate_k,
        rerank_top=s.rerank_top,
    )
    llm = make_llm(s.llm_provider, s.llm_model, s.ollama_url, s.llm_timeout_s, s.llm_retries)
    return s, Acl.load(s.acl_file), retriever, llm, AuditLog(s.audit_log)


def main() -> None:
    st.title("⚖️ Legal RAG assistant")
    st.caption(
        "Answers only from EU law (GDPR, AI Act, DSA, NIS2, Data Act) and, if you are allowed to "
        "see them, fictional client memos. Every claim should carry a citation."
    )

    settings = get_settings()
    if not Path(settings.index_dir).exists():
        st.error("No index found. Run `uv run legal-rag ingest` first.")
        st.stop()

    acl = Acl.load(settings.acl_file)
    with st.sidebar:
        st.header("Demo controls")
        user_id = st.selectbox(
            "Signed in as",
            list(acl.users),
            format_func=lambda u: f"{u} – {acl.user(u).description}",
        )
        mode = st.radio("Retrieval mode", MODES, index=2, format_func=MODE_LABELS.get, key="mode")
        st.caption("Switch the mode and ask again to compare how the sources change.")

    system, acl, retriever, llm, audit = load_system()
    if mode == "hybrid_rerank" and retriever.reranker is None:
        # Loaded only when first needed: on an 8 GB GPU the reranker competes with the LLM.
        with st.spinner("Loading the reranker…"):
            retriever.reranker = CrossEncoderReranker(system.rerank_model)

    question = st.text_area(
        "Question",
        placeholder="Within how many hours must a controller notify a personal data breach?",
        height=80,
    )
    if st.button("Ask", type="primary", disabled=not question.strip()):
        with st.spinner("Searching and writing the answer…"):
            try:
                st.session_state["result"] = answer_question(
                    retriever, acl, llm, user_id, question.strip(), mode,
                    system.context_k, system.thresholds, audit,
                )  # fmt: skip
                st.session_state["error"] = None
            except LLMError as e:
                st.session_state["result"] = None
                st.session_state["error"] = f"The language model is not available: {e}"

    if st.session_state.get("error"):
        st.error(st.session_state["error"])
    res = st.session_state.get("result")
    if res is None:
        return
    if res.user != user_id:
        st.info("You switched user. Ask again to see what they can see.")
        return

    left, right = st.columns([3, 2])
    with left:
        if res.outcome == "not_found":
            st.warning(res.message or NOT_FOUND)
        else:
            st.markdown(style_markers(res.answer))
            st.caption(res.disclaimer)
            if res.report.invalid or res.report.uncited_claims:
                st.warning(
                    "Citation check: "
                    + (
                        f"unknown source numbers {res.report.invalid}. "
                        if res.report.invalid
                        else ""
                    )
                    + (
                        f"{len(res.report.uncited_claims)} sentence(s) without a citation."
                        if res.report.uncited_claims
                        else ""
                    )
                )
            if res.report.citations:
                st.subheader("Citations")
                cols = st.columns(min(4, len(res.report.citations)))
                for i, c in enumerate(res.report.citations):
                    src = res.sources[c.n - 1]
                    with cols[i % len(cols)].popover(f"[{c.n}] {c.label}"):
                        st.markdown(f"**{c.title}**")
                        st.write(src.chunk.body)
                        where, is_web = source_location(c.url)
                        st.markdown(f"[Open source]({where})" if is_web else f"`{where}`")
    with right:
        st.subheader("Latency")
        for label, ms in latency_rows(res.latency_ms):
            st.write(f"{label}: **{ms:,.0f} ms**")
        st.caption(f"Model: {res.model} · mode: {MODE_LABELS[res.mode]}")

    if res.sources:
        with st.expander(f"Sources the model saw ({len(res.sources)})"):
            for n, h in enumerate(res.sources, 1):
                st.markdown(f"**[{n}] {h.chunk.label}** – {h.chunk.title}")
                st.text(h.chunk.body)
                st.divider()


main()
