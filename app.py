"""NexusDoc AI – Intelligent Document Intelligence Platform (Streamlit App)."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import Optional

import streamlit as st

from modules.document_comparator import ComparisonResult, compare_documents
from modules.document_processor import ProcessedDocument, extract_document
from modules.document_qa import QAResult, answer_question
from modules.evaluator import EvalCase, EvalSummary, build_default_eval_cases, run_evaluation
from modules.groq_service import (
    DEFAULT_GROQ_MODEL,
    KNOWN_PRODUCTION_MODELS,
    GroqService,
    GroqServiceError,
    load_env_config,
)
from modules.quiz_generator import Quiz, evaluate_quiz_submission, generate_quiz
from modules.retriever import TFIDFRetriever
from modules.summarizer import SummaryResult, summarize_documents
from modules.text_chunker import TextChunk, chunk_documents

APP_DIR = Path(__file__).resolve().parent
SAMPLE_DOCS_DIR = APP_DIR / "sample_documents"

NAV_PAGES = [
    "Dashboard",
    "Ask Documents",
    "Summarize",
    "Compare Documents",
    "Quiz Generator",
    "Evaluation",
    "Settings",
]


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp {
            background: radial-gradient(circle at 12% 8%, rgba(124, 58, 237, 0.12), transparent 36%),
                        radial-gradient(circle at 88% 12%, rgba(59, 130, 246, 0.12), transparent 38%),
                        #0B1120;
            color: #F1F5F9;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0E1629 0%, #090E1B 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }

        .nexus-brand {
            padding: 0.75rem 0.9rem;
            border-radius: 14px;
            background: linear-gradient(135deg, rgba(124, 58, 237, 0.22), rgba(37, 99, 235, 0.18));
            border: 1px solid rgba(139, 92, 246, 0.35);
            margin-bottom: 1rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.35);
        }
        .nexus-brand h2 {
            margin: 0;
            font-size: 1.25rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #C4B5FD, #93C5FD);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .nexus-brand p {
            margin: 0.25rem 0 0 0;
            font-size: 0.78rem;
            color: #94A3B8;
        }

        .hero-header {
            padding: 1.4rem 1.6rem;
            border-radius: 16px;
            background: linear-gradient(135deg, rgba(17, 26, 46, 0.96), rgba(30, 41, 74, 0.75));
            border: 1px solid rgba(124, 58, 237, 0.28);
            box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
            margin-bottom: 1.25rem;
        }
        .hero-header h1 {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #F8FAFC;
        }
        .hero-header p {
            margin: 0.4rem 0 0 0;
            color: #CBD5E1;
            font-size: 0.95rem;
        }

        .kpi-card {
            background: linear-gradient(180deg, rgba(17, 26, 46, 0.95), rgba(15, 23, 42, 0.92));
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 8px 22px rgba(2, 6, 23, 0.35);
            transition: border-color 0.2s ease, transform 0.2s ease;
        }
        .kpi-card:hover {
            border-color: rgba(124, 58, 237, 0.55);
            transform: translateY(-1px);
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94A3B8;
        }
        .kpi-value {
            font-size: 1.85rem;
            font-weight: 800;
            color: #F8FAFC;
            margin: 0.25rem 0 0.15rem 0;
        }
        .kpi-sub {
            font-size: 0.8rem;
            color: #A5B4FC;
        }

        .nexus-card {
            background: rgba(17, 26, 46, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 6px 20px rgba(2, 6, 23, 0.32);
        }
        .nexus-card h4 {
            margin: 0 0 0.55rem 0;
            color: #E2E8F0;
            font-weight: 700;
        }

        .status-pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }
        .pill-ok {
            background: rgba(16, 185, 129, 0.16);
            color: #6EE7B7;
            border: 1px solid rgba(16, 185, 129, 0.4);
        }
        .pill-warn {
            background: rgba(245, 158, 11, 0.16);
            color: #FCD34D;
            border: 1px solid rgba(245, 158, 11, 0.4);
        }
        .pill-err {
            background: rgba(239, 68, 68, 0.16);
            color: #FCA5A5;
            border: 1px solid rgba(239, 68, 68, 0.4);
        }
        .pill-info {
            background: rgba(59, 130, 246, 0.16);
            color: #93C5FD;
            border: 1px solid rgba(59, 130, 246, 0.4);
        }

        .evidence-card {
            background: rgba(15, 23, 42, 0.85);
            border-left: 3px solid #7C3AED;
            border-top: 1px solid rgba(148, 163, 184, 0.14);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
            border-bottom: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
        }
        .evidence-meta {
            font-size: 0.8rem;
            color: #A5B4FC;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        .evidence-rel {
            font-size: 0.84rem;
            color: #CBD5E1;
            margin-bottom: 0.45rem;
        }
        .evidence-quote {
            font-size: 0.82rem;
            color: #94A3B8;
            background: rgba(2, 6, 23, 0.45);
            padding: 0.6rem 0.75rem;
            border-radius: 8px;
            white-space: pre-wrap;
        }

        .stButton > button {
            border-radius: 10px;
            font-weight: 600;
            border: 1px solid rgba(139, 92, 246, 0.35);
            transition: all 0.18s ease;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #7C3AED, #2563EB);
            border: none;
            color: #FFFFFF;
            box-shadow: 0 4px 14px rgba(124, 58, 237, 0.35);
        }
        .stButton > button[kind="primary"]:hover {
            filter: brightness(1.08);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Caching & Session State
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _cached_extract(file_name: str, file_bytes: bytes) -> ProcessedDocument:
    return extract_document(file_name=file_name, file_bytes=file_bytes)


def _init_session_state() -> None:
    _, env_model = load_env_config()
    defaults: dict = {
        "documents": {},  # doc_id -> ProcessedDocument
        "chunks": [],  # list[TextChunk]
        "retriever": TFIDFRetriever(),
        "index_signature": "",
        "chunk_size": 900,
        "chunk_overlap": 180,
        "top_k": 5,
        "active_model": env_model or DEFAULT_GROQ_MODEL,
        "available_models": [],
        "questions_asked": 0,
        "chat_history": [],  # list of {"role", "content", "qa_result"}
        "recent_activity": [],
        "last_summary": None,
        "last_comparison": None,
        "current_quiz": None,
        "quiz_answers": {},
        "quiz_submission": None,
        "eval_cases": [],
        "eval_summary": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _log_activity(action: str, detail: str) -> None:
    entry = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "action": action,
        "detail": detail,
    }
    history = st.session_state.recent_activity
    history.insert(0, entry)
    st.session_state.recent_activity = history[:15]


def _rebuild_index_if_needed(force: bool = False) -> None:
    docs: dict[str, ProcessedDocument] = st.session_state.documents
    sig_parts = sorted(docs.keys())
    signature = (
        f"{'|'.join(sig_parts)}::{st.session_state.chunk_size}::{st.session_state.chunk_overlap}"
    )
    if not force and signature == st.session_state.index_signature:
        return

    doc_list = list(docs.values())
    chunks = chunk_documents(
        doc_list,
        chunk_size=st.session_state.chunk_size,
        chunk_overlap=st.session_state.chunk_overlap,
    )
    retriever = TFIDFRetriever()
    retriever.index(chunks)

    st.session_state.chunks = chunks
    st.session_state.retriever = retriever
    st.session_state.index_signature = signature


def _ingest_files(files: list[tuple[str, bytes]]) -> tuple[int, list[str]]:
    added = 0
    errors: list[str] = []
    docs: dict[str, ProcessedDocument] = st.session_state.documents

    for file_name, file_bytes in files:
        try:
            processed = _cached_extract(file_name, file_bytes)
            if processed.doc_id in docs:
                continue
            docs[processed.doc_id] = processed
            added += 1
            _log_activity(
                "Document Uploaded",
                f"{processed.name} ({processed.file_type}, {processed.total_pages} page(s), {processed.word_count:,} words)",
            )
        except ValueError as exc:
            errors.append(str(exc))
        except Exception as exc:
            errors.append(f"Failed to process '{file_name}': {exc}")

    if added > 0:
        _rebuild_index_if_needed()
    return added, errors


def _remove_document(doc_id: str) -> None:
    docs: dict[str, ProcessedDocument] = st.session_state.documents
    removed = docs.pop(doc_id, None)
    if removed:
        _log_activity("Document Removed", removed.name)
        _rebuild_index_if_needed()


def _get_groq_service() -> GroqService:
    return GroqService(model=st.session_state.active_model)


def _render_api_banner(groq_service: GroqService) -> None:
    if groq_service.is_configured:
        return
    st.warning(
        "**Groq API Key Not Configured** — AI features (Q&A, Summarization, Comparison, Quiz, Live Evaluation) "
        "require a free Groq API key.\n\n"
        "1. Create a free key at [console.groq.com/keys](https://console.groq.com/keys)\n"
        "2. **Local:** Copy `.env.example` to `.env` and set `GROQ_API_KEY=your_key`\n"
        "3. **Streamlit Cloud:** Add `GROQ_API_KEY` (and optional `GROQ_MODEL`) in **App Settings → Secrets**\n"
        "4. Restart or rerun the app (document upload, extraction, chunking, and TF-IDF search already work offline).",
        icon="🔑",
    )


def _render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-header">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_evidence_panel(qa: QAResult) -> None:
    with st.expander(
        f"Evidence & Reliability Panel ({len(qa.citations)} verified citation(s) • {qa.response_time_sec:.2f}s)",
        expanded=not qa.is_supported,
    ):
        if qa.support_status == "supported":
            st.markdown(
                '<span class="status-pill pill-ok">Sufficiently Grounded</span> '
                f'<span style="color:#94A3B8;font-size:0.82rem;margin-left:8px;">Model: {html.escape(qa.model_used)}</span>',
                unsafe_allow_html=True,
            )
        elif qa.support_status == "insufficient_evidence":
            st.markdown(
                '<span class="status-pill pill-warn">Insufficiently Supported in Uploaded Documents</span>',
                unsafe_allow_html=True,
            )
            st.caption(
                "No passage met the grounding criteria to support a reliable answer. "
                "NexusDoc AI refused to guess or fabricate citations."
            )
        else:
            st.markdown(
                '<span class="status-pill pill-err">Generation Error</span>',
                unsafe_allow_html=True,
            )

        if qa.citations:
            st.markdown("**Supporting Citations**")
            for cit in qa.citations:
                page_txt = f"Page {cit.page_number}" if cit.page_number is not None else "Page N/A"
                st.markdown(
                    f"""
                    <div class="evidence-card">
                        <div class="evidence-meta">[{html.escape(cit.source_id)}] {html.escape(cit.doc_name)} • {html.escape(page_txt)} • Similarity: {cit.score:.3f}</div>
                        <div class="evidence-rel"><strong>Evidence link:</strong> {html.escape(cit.relationship)}</div>
                        <div class="evidence-quote">{html.escape(cit.excerpt)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        elif qa.retrieved_chunks:
            st.markdown("**Top Retrieved Passages (Below Grounding Threshold / Not Used)**")
            for rc in qa.retrieved_chunks[:3]:
                page_txt = (
                    f"Page {rc.chunk.page_number}" if rc.chunk.page_number is not None else "Page N/A"
                )
                st.markdown(
                    f"""
                    <div class="evidence-card" style="border-left-color:#F59E0B;">
                        <div class="evidence-meta">Rank #{rc.rank} • {html.escape(rc.chunk.doc_name)} • {html.escape(page_txt)} • Similarity: {rc.score:.3f}</div>
                        <div class="evidence-quote">{html.escape(rc.chunk.text[:500])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def _render_sidebar(groq_service: GroqService) -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="nexus-brand">
                <h2>NexusDoc AI</h2>
                <p>Intelligent Document Intelligence Platform</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            NAV_PAGES,
            label_visibility="collapsed",
        )

        st.markdown("---")
        docs: dict[str, ProcessedDocument] = st.session_state.documents
        chunks: list[TextChunk] = st.session_state.chunks

        st.caption("WORKSPACE STATUS")
        api_badge = (
            '<span class="status-pill pill-ok">Groq API Ready</span>'
            if groq_service.is_configured
            else '<span class="status-pill pill-warn">API Key Missing</span>'
        )
        st.markdown(api_badge, unsafe_allow_html=True)
        st.caption(f"Model: `{st.session_state.active_model}`")
        st.caption(f"Documents: **{len(docs)}** | Chunks: **{len(chunks)}**")

        if docs:
            st.markdown("---")
            st.caption("LOADED DOCUMENTS")
            for doc_id, doc in list(docs.items()):
                col_a, col_b = st.columns([0.78, 0.22])
                with col_a:
                    st.markdown(
                        f"<div style='font-size:0.82rem;color:#E2E8F0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;' title='{html.escape(doc.name)}'>"
                        f"📄 {html.escape(doc.name)}</div>"
                        f"<div style='font-size:0.72rem;color:#94A3B8;'>{doc.file_type} • {doc.total_pages}p • {doc.word_count:,}w</div>",
                        unsafe_allow_html=True,
                    )
                with col_b:
                    if st.button("✕", key=f"sb_rm_{doc_id}", help=f"Remove {doc.name}"):
                        _remove_document(doc_id)
                        st.rerun()

    return page


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def _page_dashboard(groq_service: GroqService) -> None:
    _render_hero(
        "Document Intelligence Dashboard",
        "Upload PDFs, Word documents, and text files to extract insights, ask citation-backed questions, compare files, and evaluate grounding.",
    )
    _render_api_banner(groq_service)

    docs: dict[str, ProcessedDocument] = st.session_state.documents
    chunks: list[TextChunk] = st.session_state.chunks
    total_pages = sum(d.total_pages for d in docs.values())
    total_words = sum(d.word_count for d in docs.values())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Uploaded Documents</div>
                <div class="kpi-value">{len(docs)}</div>
                <div class="kpi-sub">PDF, DOCX & TXT supported</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Total Extracted Pages</div>
                <div class="kpi-value">{total_pages}</div>
                <div class="kpi-sub">{total_words:,} extracted words</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Questions Asked</div>
                <div class="kpi-value">{st.session_state.questions_asked}</div>
                <div class="kpi-sub">Session Q&A queries</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Indexed Chunks</div>
                <div class="kpi-value">{len(chunks)}</div>
                <div class="kpi-sub">TF-IDF searchable segments</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    col_up, col_act = st.columns([1.35, 1.0], gap="large")

    with col_up:
        st.subheader("Upload Documents")
        uploaded_files = st.file_uploader(
            "Drag and drop multiple PDF, DOCX, or TXT files (max 25 MB each)",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            key="dashboard_uploader",
        )

        btn_col1, btn_col2 = st.columns([1, 1])
        with btn_col1:
            if uploaded_files:
                payloads = [(f.name, f.getvalue()) for f in uploaded_files]
                with st.spinner("Extracting text and indexing chunks..."):
                    added, errs = _ingest_files(payloads)
                if added:
                    st.success(f"Processed and indexed {added} new document(s).")
                for err in errs:
                    st.error(err)

        with btn_col2:
            if SAMPLE_DOCS_DIR.exists():
                sample_files = sorted(
                    p for p in SAMPLE_DOCS_DIR.iterdir()
                    if p.is_file() and p.suffix.lower() in {".pdf", ".docx", ".txt"}
                )
                if sample_files and st.button(
                    "Load Sample Documents",
                    use_container_width=True,
                    help="Load bundled sample documents to test NexusDoc AI immediately.",
                ):
                    with st.spinner("Loading sample documents..."):
                        sample_payloads = [(p.name, p.read_bytes()) for p in sample_files]
                        added, errs = _ingest_files(sample_payloads)
                    if added:
                        st.success(f"Loaded {added} sample document(s).")
                        st.rerun()
                    elif not errs:
                        st.info("Sample documents are already loaded.")
                    for err in errs:
                        st.error(err)

        st.markdown("### Uploaded Document Library")
        if not docs:
            st.info("No documents uploaded yet. Upload files above or click **Load Sample Documents**.")
        else:
            if st.button("Remove All Documents", type="secondary"):
                st.session_state.documents = {}
                _rebuild_index_if_needed(force=True)
                _log_activity("Workspace Cleared", "Removed all uploaded documents")
                st.rerun()

            for doc_id, doc in list(docs.items()):
                doc_chunks = sum(1 for c in chunks if c.doc_id == doc_id)
                with st.container(border=True):
                    top_l, top_r = st.columns([0.82, 0.18])
                    with top_l:
                        st.markdown(f"**{doc.name}** `{doc.file_type}`")
                        size_kb = max(1, round(doc.size_bytes / 1024, 1))
                        st.caption(
                            f"Pages: {doc.total_pages} • Words: {doc.word_count:,} • "
                            f"Characters: {doc.char_count:,} • Chunks: {doc_chunks} • Size: {size_kb} KB"
                        )
                    with top_r:
                        if st.button("Remove", key=f"rm_{doc_id}", use_container_width=True):
                            _remove_document(doc_id)
                            st.rerun()

                    for warn in doc.warnings:
                        st.warning(warn, icon="⚠️")

    with col_act:
        st.subheader("Recent Activity")
        activity = st.session_state.recent_activity
        if not activity:
            st.info("Activity will appear here as you upload documents, ask questions, or run analyses.")
        else:
            for item in activity[:10]:
                st.markdown(
                    f"""
                    <div class="nexus-card" style="padding:0.75rem 1rem;margin-bottom:0.55rem;">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <span style="font-weight:600;color:#C4B5FD;font-size:0.86rem;">{html.escape(item['action'])}</span>
                            <span style="color:#64748B;font-size:0.76rem;">{html.escape(item['time'])}</span>
                        </div>
                        <div style="color:#CBD5E1;font-size:0.82rem;margin-top:0.2rem;">{html.escape(item['detail'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def _page_ask_documents(groq_service: GroqService) -> None:
    _render_hero(
        "Ask Your Documents",
        "Ask natural-language questions grounded strictly in your uploaded files with verified page citations and an evidence panel.",
    )
    _render_api_banner(groq_service)

    docs: dict[str, ProcessedDocument] = st.session_state.documents
    if not docs:
        st.info("Upload at least one document on the **Dashboard** before asking questions.")
        return

    filter_col, action_col = st.columns([0.75, 0.25])
    with filter_col:
        doc_options = {d.name: d.doc_id for d in docs.values()}
        selected_names = st.multiselect(
            "Scope search to specific documents (leave empty to search all)",
            options=list(doc_options.keys()),
            default=[],
        )
        selected_ids = {doc_options[n] for n in selected_names} if selected_names else None
    with action_col:
        st.markdown("<div style='height:1.7rem;'></div>", unsafe_allow_html=True)
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    for turn in st.session_state.chat_history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            qa_obj: Optional[QAResult] = turn.get("qa_result")
            if qa_obj is not None:
                _render_evidence_panel(qa_obj)

    prompt = st.chat_input("Ask a question about your uploaded documents...")
    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt, "qa_result": None})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant passages and generating grounded answer..."):
                qa_result = answer_question(
                    question=prompt,
                    retriever=st.session_state.retriever,
                    groq_service=groq_service,
                    chat_history=st.session_state.chat_history[:-1],
                    top_k=st.session_state.top_k,
                    doc_ids=selected_ids,
                )
            st.session_state.questions_asked += 1
            _log_activity("Question Asked", prompt[:90])

            st.markdown(qa_result.answer)
            _render_evidence_panel(qa_result)

        st.session_state.chat_history.append(
            {"role": "assistant", "content": qa_result.answer, "qa_result": qa_result}
        )


def _page_summarize(groq_service: GroqService) -> None:
    _render_hero(
        "Document Summarization",
        "Generate executive short summaries, detailed syntheses, key points, findings, and action items from one or multiple documents.",
    )
    _render_api_banner(groq_service)

    docs: dict[str, ProcessedDocument] = st.session_state.documents
    text_docs = [d for d in docs.values() if d.has_text]
    if not text_docs:
        st.info("Upload at least one document with extractable text on the **Dashboard**.")
        return

    doc_map = {d.name: d for d in text_docs}
    selected_names = st.multiselect(
        "Select one or more documents to summarize",
        options=list(doc_map.keys()),
        default=[text_docs[0].name],
    )

    if st.button("Generate Summary", type="primary", disabled=not selected_names):
        selected_docs = [doc_map[n] for n in selected_names]
        with st.spinner("Analyzing document content with Groq..."):
            try:
                summary = summarize_documents(selected_docs, groq_service)
                st.session_state.last_summary = summary
                _log_activity("Summary Generated", ", ".join(summary.doc_names))
            except (GroqServiceError, ValueError) as exc:
                st.error(str(exc))

    summary: Optional[SummaryResult] = st.session_state.last_summary
    if summary:
        st.caption(
            f"Summarized: **{', '.join(summary.doc_names)}** • "
            f"Model: `{summary.model_used}` • Time: {summary.response_time_sec:.2f}s"
        )
        tab1, tab2, tab3 = st.tabs(["Overview", "Key Points & Findings", "Action Items"])
        with tab1:
            st.markdown("#### Short Summary")
            st.markdown(f"<div class='nexus-card'>{html.escape(summary.short_summary)}</div>", unsafe_allow_html=True)
            st.markdown("#### Detailed Summary")
            st.markdown(f"<div class='nexus-card'>{html.escape(summary.detailed_summary)}</div>", unsafe_allow_html=True)

        with tab2:
            col_kp, col_fi = st.columns(2)
            with col_kp:
                st.markdown("#### Key Points")
                for kp in summary.key_points:
                    st.markdown(f"- {kp}")
            with col_fi:
                st.markdown("#### Important Findings")
                for fi in summary.important_findings:
                    st.markdown(f"- {fi}")

        with tab3:
            st.markdown("#### Action Items")
            if summary.action_items:
                for ai in summary.action_items:
                    st.markdown(f"- {ai}")
            else:
                st.info("No explicit action items were found in the document.")

        md_export = (
            f"# NexusDoc AI Summary\n\n**Documents:** {', '.join(summary.doc_names)}\n\n"
            f"## Short Summary\n{summary.short_summary}\n\n"
            f"## Detailed Summary\n{summary.detailed_summary}\n\n"
            "## Key Points\n" + "\n".join(f"- {x}" for x in summary.key_points) + "\n\n"
            "## Important Findings\n" + "\n".join(f"- {x}" for x in summary.important_findings) + "\n\n"
            "## Action Items\n" + "\n".join(f"- {x}" for x in summary.action_items)
        )
        st.download_button(
            "Download Summary (Markdown)",
            data=md_export,
            file_name="nexusdoc_summary.md",
            mime="text/markdown",
        )


def _page_compare(groq_service: GroqService) -> None:
    _render_hero(
        "Multi-Document Comparison",
        "Compare two or more documents side-by-side to uncover common themes, differences, contradictions, unique insights, and missing coverage.",
    )
    _render_api_banner(groq_service)

    docs: dict[str, ProcessedDocument] = st.session_state.documents
    text_docs = [d for d in docs.values() if d.has_text]
    if len(text_docs) < 2:
        st.info("Upload at least **2 documents** with extractable text to run a comparison.")
        return

    doc_map = {d.name: d for d in text_docs}
    selected_names = st.multiselect(
        "Select 2 or more documents to compare",
        options=list(doc_map.keys()),
        default=[d.name for d in text_docs[:2]],
    )

    if st.button("Compare Documents", type="primary", disabled=len(selected_names) < 2):
        selected_docs = [doc_map[n] for n in selected_names]
        with st.spinner("Comparing documents across themes and claims..."):
            try:
                comp = compare_documents(selected_docs, groq_service)
                st.session_state.last_comparison = comp
                _log_activity("Documents Compared", ", ".join(comp.doc_names))
            except (GroqServiceError, ValueError) as exc:
                st.error(str(exc))

    comp: Optional[ComparisonResult] = st.session_state.last_comparison
    if comp:
        st.caption(
            f"Compared: **{', '.join(comp.doc_names)}** • "
            f"Model: `{comp.model_used}` • Time: {comp.response_time_sec:.2f}s"
        )
        st.markdown(
            f"<div class='nexus-card'><h4>Overall Synthesis</h4>{html.escape(comp.overall_synthesis)}</div>",
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2)
        with col1:
            with st.container(border=True):
                st.markdown("#### Common Information")
                for item in comp.common_information or ["No major overlaps identified."]:
                    st.markdown(f"- {item}")
        with col2:
            with st.container(border=True):
                st.markdown("#### Major Differences")
                for item in comp.major_differences or ["No major differences identified."]:
                    st.markdown(f"- {item}")

        col3, col4 = st.columns(2)
        with col3:
            with st.container(border=True):
                st.markdown("#### Contradictions")
                for item in comp.contradictions or ["No direct contradictions detected."]:
                    st.markdown(f"- {item}")
        with col4:
            with st.container(border=True):
                st.markdown("#### Missing Information & Coverage Gaps")
                for item in comp.missing_information or ["No notable omissions identified."]:
                    st.markdown(f"- {item}")

        if comp.unique_findings:
            st.markdown("### Unique Findings per Document")
            u_cols = st.columns(min(len(comp.unique_findings), 3))
            for idx, (doc_name, findings) in enumerate(comp.unique_findings.items()):
                with u_cols[idx % len(u_cols)]:
                    with st.container(border=True):
                        st.markdown(f"**{doc_name}**")
                        for f_item in findings:
                            st.markdown(f"- {f_item}")


def _page_quiz(groq_service: GroqService) -> None:
    _render_hero(
        "AI Quiz Generator",
        "Test comprehension with multiple-choice quizzes generated strictly from your uploaded documents, complete with scoring and explanations.",
    )
    _render_api_banner(groq_service)

    docs: dict[str, ProcessedDocument] = st.session_state.documents
    text_docs = [d for d in docs.values() if d.has_text]
    if not text_docs:
        st.info("Upload at least one document with extractable text on the **Dashboard**.")
        return

    doc_map = {d.name: d for d in text_docs}
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        selected_names = st.multiselect(
            "Source document(s)",
            options=list(doc_map.keys()),
            default=[text_docs[0].name],
        )
    with c2:
        num_q = st.slider("Number of questions", min_value=3, max_value=10, value=5)
    with c3:
        difficulty = st.selectbox("Difficulty", ["Beginner", "Intermediate", "Advanced"], index=1)

    if st.button("Generate Quiz", type="primary", disabled=not selected_names):
        selected_docs = [doc_map[n] for n in selected_names]
        with st.spinner("Creating document-grounded quiz questions..."):
            try:
                quiz = generate_quiz(selected_docs, groq_service, num_questions=num_q, difficulty=difficulty)
                st.session_state.current_quiz = quiz
                st.session_state.quiz_answers = {}
                st.session_state.quiz_submission = None
                _log_activity("Quiz Generated", f"{len(quiz.questions)} questions from {', '.join(quiz.doc_names)}")
            except (GroqServiceError, ValueError) as exc:
                st.error(str(exc))

    quiz: Optional[Quiz] = st.session_state.current_quiz
    if not quiz:
        return

    st.markdown("---")
    st.subheader(quiz.title)
    st.caption(
        f"Sources: {', '.join(quiz.doc_names)} • {len(quiz.questions)} questions • "
        f"Model: `{quiz.model_used}` • Generated in {quiz.response_time_sec:.2f}s"
    )

    with st.form("quiz_form"):
        for idx, q in enumerate(quiz.questions):
            st.markdown(f"**Q{idx + 1}. {q.question}**")
            choice = st.radio(
                f"Select an answer for Question {idx + 1}",
                options=list(range(4)),
                format_func=lambda opt_i, opts=q.options: opts[opt_i],
                index=None,
                key=f"quiz_q_{idx}",
                label_visibility="collapsed",
            )
            if choice is not None:
                st.session_state.quiz_answers[idx] = choice
            st.markdown("")

        submitted = st.form_submit_button("Submit Quiz & Calculate Score", type="primary")
        if submitted:
            answers = {
                idx: st.session_state.get(f"quiz_q_{idx}")
                for idx in range(len(quiz.questions))
                if st.session_state.get(f"quiz_q_{idx}") is not None
            }
            st.session_state.quiz_answers = answers
            result = evaluate_quiz_submission(quiz, answers)
            st.session_state.quiz_submission = result
            _log_activity("Quiz Completed", f"Scored {result['score']}/{result['total']} ({result['percentage']}%)")

    sub = st.session_state.quiz_submission
    if sub:
        st.markdown("### Final Performance Summary")
        m1, m2, m3 = st.columns(3)
        m1.metric("Score", f"{sub['score']} / {sub['total']}")
        m2.metric("Accuracy", f"{sub['percentage']}%")
        m3.metric("Performance", sub["performance_band"])

        for item in sub["details"]:
            icon = "✅" if item["is_correct"] else "❌"
            with st.container(border=True):
                st.markdown(f"**{icon} Q{item['index']}: {item['question']}**")
                st.markdown(f"- **Your answer:** {item['selected_option']}")
                st.markdown(f"- **Correct answer:** {item['correct_option']}")
                st.markdown(f"- **Explanation:** {item['explanation']} *(Source: {item['source_citation']})*")


def _page_evaluation(groq_service: GroqService) -> None:
    _render_hero(
        "Grounded QA Evaluation Dashboard",
        "Run live tests across supported and unsupported questions. Every metric below is measured strictly from actual test runs.",
    )
    _render_api_banner(groq_service)

    docs: dict[str, ProcessedDocument] = st.session_state.documents
    chunks: list[TextChunk] = st.session_state.chunks
    if not docs or not chunks:
        st.info("Upload at least one document on the **Dashboard** to run document-grounded evaluation.")
        return

    col_btn1, col_btn2 = st.columns([1, 1])
    with col_btn1:
        if st.button("Generate Test Cases from Documents", use_container_width=True):
            with st.spinner("Building supported & unsupported evaluation cases..."):
                st.session_state.eval_cases = build_default_eval_cases(
                    list(docs.values()), chunks, groq_service=groq_service
                )
    with col_btn2:
        if st.button("Reset Evaluation Results", use_container_width=True):
            st.session_state.eval_cases = []
            st.session_state.eval_summary = None
            st.rerun()

    if not st.session_state.eval_cases:
        st.session_state.eval_cases = build_default_eval_cases(
            list(docs.values()), chunks, groq_service=None
        )

    st.markdown("### Evaluation Test Suite")
    with st.expander("Add Custom Evaluation Question", expanded=False):
        new_q = st.text_input("Question", placeholder="Enter a question to test...")
        new_cat = st.selectbox("Expected Grounding", ["Supported", "Unsupported"])
        if st.button("Add Test Case") and new_q.strip():
            st.session_state.eval_cases.append(
                EvalCase(
                    question=new_q.strip(),
                    expected_supported=(new_cat == "Supported"),
                    category=new_cat,
                )
            )
            st.rerun()

    cases: list[EvalCase] = st.session_state.eval_cases
    for idx, case in enumerate(cases):
        c_q, c_cat, c_del = st.columns([0.68, 0.2, 0.12])
        with c_q:
            st.markdown(f"**{idx + 1}.** {case.question}")
        with c_cat:
            pill = "pill-ok" if case.expected_supported else "pill-warn"
            st.markdown(f'<span class="status-pill {pill}">{case.category}</span>', unsafe_allow_html=True)
        with c_del:
            if st.button("Remove", key=f"eval_del_{idx}"):
                st.session_state.eval_cases.pop(idx)
                st.rerun()

    if st.button("Run Live Evaluation", type="primary", disabled=not cases):
        with st.spinner(f"Executing {len(cases)} test case(s) through retriever + Groq LLM..."):
            try:
                summary = run_evaluation(
                    cases=cases,
                    retriever=st.session_state.retriever,
                    groq_service=groq_service,
                    top_k=st.session_state.top_k,
                )
                st.session_state.eval_summary = summary
                _log_activity(
                    "Evaluation Completed",
                    f"{summary.total_cases} cases • Grounding alignment: {summary.grounding_alignment_rate}%",
                )
            except ValueError as exc:
                st.error(str(exc))

    summary: Optional[EvalSummary] = st.session_state.eval_summary
    if summary:
        st.markdown("---")
        st.subheader("Observed Evaluation Metrics")
        st.caption(f"Run at {summary.ran_at} • Model: `{summary.model_used}` • Total cases: {summary.total_cases} ({summary.supported_cases} supported, {summary.unsupported_cases} unsupported)")

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Retrieval Hit Rate", f"{summary.retrieval_hit_rate}%")
        k2.metric("Citation Availability", f"{summary.citation_availability_rate}%")
        k3.metric("Answer Gen Success", f"{summary.answer_generation_success_rate}%")
        k4.metric("Grounding Alignment", f"{summary.grounding_alignment_rate}%")
        k5.metric("Avg Response Time", f"{summary.avg_response_time_sec:.2f}s")

        st.markdown("### Per-Case Results")
        rows = [
            {
                "Question": r.question,
                "Expected": r.category,
                "Retrieved Chunks": r.retrieved_count,
                "Top Score": r.top_score,
                "Citations": r.citation_count,
                "Answer Generated": "Yes" if r.answer_generated else "No",
                "LLM Supported": "Yes" if r.llm_is_supported else "No",
                "Grounding Match": "Pass" if r.grounding_match else "Fail",
                "Time (s)": r.response_time_sec,
                "Answer Preview": r.error_message or r.answer_preview,
            }
            for r in summary.results
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)


def _page_settings(groq_service: GroqService) -> None:
    _render_hero(
        "Platform Settings & Groq Configuration",
        "Inspect API configuration status, discover models available to your Groq account, and tune chunking & retrieval parameters.",
    )

    col_api, col_rag = st.columns(2, gap="large")

    with col_api:
        st.subheader("Groq API & Model Selection")
        if groq_service.is_configured:
            st.success(
                "`GROQ_API_KEY` is configured via environment / `.env` or Streamlit Secrets "
                "(key value hidden for security)."
            )
        else:
            st.error("`GROQ_API_KEY` is missing or set to a placeholder.")
            st.markdown(
                "To configure your key safely:\n"
                "1. **Local:** Copy `.env.example` to `.env` and paste your key from [console.groq.com/keys](https://console.groq.com/keys)\n"
                "2. **Streamlit Cloud:** Add `GROQ_API_KEY` in **App Settings → Secrets**\n"
                "3. Restart or rerun Streamlit"
            )

        if st.button("Fetch Available Models from My Groq Account", disabled=not groq_service.is_configured):
            with st.spinner("Querying Groq models endpoint..."):
                try:
                    models = groq_service.list_available_models()
                    st.session_state.available_models = [m.model_id for m in models]
                    st.success(f"Found {len(models)} active chat model(s) on your account.")
                except GroqServiceError as exc:
                    st.error(exc.message)

        model_choices = list(KNOWN_PRODUCTION_MODELS.keys())
        for m_id in st.session_state.available_models:
            if m_id not in model_choices:
                model_choices.append(m_id)
        if st.session_state.active_model not in model_choices:
            model_choices.insert(0, st.session_state.active_model)

        selected_model = st.selectbox(
            "Active Groq Model (Current Session)",
            options=model_choices,
            index=model_choices.index(st.session_state.active_model),
            format_func=lambda m: KNOWN_PRODUCTION_MODELS[m]["label"] if m in KNOWN_PRODUCTION_MODELS else m,
        )
        if selected_model != st.session_state.active_model:
            st.session_state.active_model = selected_model
            _log_activity("Model Changed", f"Switched session model to {selected_model}")
            st.success(f"Switched active session model to `{selected_model}`.")

        st.info(
            "To change the default model permanently, set `GROQ_MODEL=<model_id>` in `.env` (local) "
            "or in Streamlit Cloud **App Settings → Secrets** "
            "(for example: `GROQ_MODEL=llama-3.1-8b-instant` or `GROQ_MODEL=openai/gpt-oss-20b`)."
        )

    with col_rag:
        st.subheader("Chunking & Retrieval Parameters")
        new_chunk_size = st.slider(
            "Chunk Size (characters)",
            min_value=400,
            max_value=1800,
            step=100,
            value=st.session_state.chunk_size,
        )
        max_overlap = min(500, new_chunk_size - 100)
        new_overlap = st.slider(
            "Chunk Overlap (characters)",
            min_value=0,
            max_value=max_overlap,
            step=20,
            value=min(st.session_state.chunk_overlap, max_overlap),
        )
        new_top_k = st.slider(
            "Top-K Retrieved Passages",
            min_value=2,
            max_value=10,
            value=st.session_state.top_k,
        )

        if st.button("Apply Retrieval Settings", type="primary"):
            changed_chunking = (
                new_chunk_size != st.session_state.chunk_size
                or new_overlap != st.session_state.chunk_overlap
            )
            st.session_state.chunk_size = new_chunk_size
            st.session_state.chunk_overlap = new_overlap
            st.session_state.top_k = new_top_k
            if changed_chunking:
                _rebuild_index_if_needed(force=True)
                _log_activity("Index Rebuilt", f"chunk_size={new_chunk_size}, overlap={new_overlap}")
            st.success("Retrieval settings updated.")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="NexusDoc AI – Intelligent Document Intelligence Platform",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()
    _init_session_state()
    _rebuild_index_if_needed()

    groq_service = _get_groq_service()
    page = _render_sidebar(groq_service)

    if page == "Dashboard":
        _page_dashboard(groq_service)
    elif page == "Ask Documents":
        _page_ask_documents(groq_service)
    elif page == "Summarize":
        _page_summarize(groq_service)
    elif page == "Compare Documents":
        _page_compare(groq_service)
    elif page == "Quiz Generator":
        _page_quiz(groq_service)
    elif page == "Evaluation":
        _page_evaluation(groq_service)
    elif page == "Settings":
        _page_settings(groq_service)


if __name__ == "__main__":
    main()
