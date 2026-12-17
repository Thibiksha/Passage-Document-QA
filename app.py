"""
Passage - Document Question Answering Workbench
Run: streamlit run app.py
"""

import hashlib
import html
import importlib.util
import os
import re
import time
import uuid
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

# IMPORTANT: set_page_config must be the first Streamlit command.
st.set_page_config(
    page_title="Passage - Document Q&A",
    page_icon="📄",
    layout="wide",
)

from backend.document_loader import extract
from backend.models import LLMError
from backend.retrieval import (
    RagIndex,
    assess_evidence,
    broad_hits,
    build_chunks,
    build_context,
    complete,
    condense_question,
    extractive_answer,
    highlight,
    heuristic_condense,
    llm_ready,
    search,
    stream_llm,
)

# ---------------------------------------------------------------------
# Constants and design
# ---------------------------------------------------------------------

APP_NAME = "Passage"
MAX_FILE_MB = 30
DENSE_AVAILABLE = importlib.util.find_spec("sentence_transformers") is not None

PROVIDERS = {
    "Extractive only (no model)": {"kind": "none"},
    "OpenAI": {
        "kind": "openai", "base": "https://api.openai.com/v1",
        "model": "gpt-4o-mini", "env": "OPENAI_API_KEY",
    },
    "Groq": {
        "kind": "openai", "base": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile", "env": "GROQ_API_KEY",
    },
    "OpenRouter": {
        "kind": "openai", "base": "https://openrouter.ai/api/v1",
        "model": "openai/gpt-4o-mini", "env": "OPENROUTER_API_KEY",
    },
    "Anthropic": {
        "kind": "anthropic", "base": "https://api.anthropic.com",
        "model": "claude-3-5-sonnet-latest", "env": "ANTHROPIC_API_KEY",
    },
    "Google Gemini": {
        "kind": "gemini", "base": "https://generativelanguage.googleapis.com",
        "model": "gemini-2.5-flash", "env": "GEMINI_API_KEY",
    },
    "Local Ollama": {
        "kind": "openai", "base": "http://localhost:11434/v1",
        "model": "llama3.2", "env": "", "nokey": True,
    },
    "Custom OpenAI-compatible": {
        "kind": "openai", "base": "", "model": "", "env": "",
    },
}

STYLES = {
    "Concise": "Keep the answer short and direct.",
    "Detailed": "Give a thorough, well-structured answer.",
    "Study notes": "Format as study notes with a short definition and key points.",
}

SYSTEM_PROMPT = (
    "Answer using only the numbered passages in the context. "
    "Cite every factual claim with passage numbers like [1] or [2][3]. "
    "If the passages do not contain the answer, say so. Do not use outside knowledge. "
    "Reply in the language of the question."
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400;500;600;700&family=Newsreader:wght@400;500;600&display=swap');
:root { --ink:#17233C; --muted:#64748b; --paper:#F4F6F8; --surface:#fff; --rule:#D9DFE6; --accent:#0E6B63; --soft:#E0F0EE; }
html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"] { background:var(--paper); color:var(--ink); font-family:'Hanken Grotesk',sans-serif; }
#MainMenu, footer {visibility:hidden;}
.block-container {max-width:1180px;padding-top:2rem;padding-bottom:4rem;}
[data-testid="stSidebar"] {background:#EAEEF3;border-right:1px solid var(--rule);}
.brand {font-family:'Newsreader',Georgia,serif;font-size:2.7rem;font-weight:600;letter-spacing:-.02em;}
.tagline {color:#526176;margin-top:.35rem;}
.masthead {display:flex;justify-content:space-between;align-items:end;gap:1rem;flex-wrap:wrap;padding-bottom:1rem;border-bottom:1px solid var(--rule);margin-bottom:1rem;}
.status {color:var(--muted);text-align:right;font-size:.9rem;}
.turn-q {font-family:'Newsreader',Georgia,serif;font-size:1.7rem;line-height:1.3;margin:1.4rem 0 .8rem;}
.answer-box {background:#fff;border:1px solid var(--rule);border-radius:10px;padding:1rem 1.2rem;line-height:1.75;}
.source {background:#fff;border:1px solid var(--rule);border-left:3px solid var(--accent);border-radius:8px;padding:.8rem;margin:.5rem 0;}
.source small {color:var(--muted);}
.chip {display:inline-block;background:var(--soft);color:var(--accent);padding:.15rem .55rem;border-radius:20px;font-size:.8rem;font-weight:600;}
.step {background:white;border:1px solid var(--rule);border-radius:9px;padding:1rem;height:100%;}
.step-n {font-family:'Newsreader',Georgia,serif;font-size:1.8rem;color:var(--accent);}
.section-h {font-family:'Newsreader',Georgia,serif;font-size:1.35rem;font-weight:600;margin:1.5rem 0 .6rem;}
[data-testid="stMetric"] {background:white;border:1px solid var(--rule);border-radius:8px;padding:.8rem;}
</style>
"""

SAMPLE_NAME = "retrieval_augmented_generation_overview.txt"
SAMPLE_TEXT = """Retrieval-augmented generation (RAG) is a technique in which a language model answers questions using passages retrieved from external documents. A typical RAG pipeline includes ingestion, chunking, indexing, retrieval and generation. Ingestion reads files and cleans extracted text. Chunking divides text into passages. Indexing builds search structures. Retrieval selects relevant passages. Generation writes an answer grounded in those passages.

Chunking is an important design choice. Very short passages can lose context, while very long passages can dilute relevant information. Sentence-aware splitting keeps ideas together. Overlap between neighbouring passages helps preserve facts near passage boundaries.

Hybrid retrieval combines lexical and semantic methods. BM25 rewards exact term matches and is useful for names and numbers. Embedding models represent text as vectors so semantically similar passages can be found even when they use different words. Reciprocal rank fusion combines rankings from multiple retrieval methods.

A diversity step can remove near-duplicate passages so the context contains distinct evidence. Good RAG systems show citations that point to source passages. If retrieved passages do not support an answer, the system should say so instead of guessing.

RAG evaluation examines retrieval and generation. Recall at k measures whether useful passages appear among the top results. Faithfulness measures whether answer statements are supported by the passages. Answer relevance measures whether the response addresses the question. Common failure modes include stale indexes, poor chunking, ambiguous questions and scanned PDFs without extractable text.
"""

def get_secret(name):
    if not name:
        return ""
    try:
        value = st.secrets.get(name, "")
        if value:
            return str(value)
    except Exception:
        pass
    return os.getenv(name, "")

def init_state():
    defaults = {
        "docs": {},
        "messages": [],
        "index": None,
        "index_sig": None,
        "up_n": 0,
        "scope": [],
        "errors": {},
        "trace": None,
        "job": None,
        "remove_id": None,
        "clear_all": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

def add_document(name, data, pages):
    ss = st.session_state
    doc_id = hashlib.sha1(data + name.encode("utf-8", errors="ignore")).hexdigest()[:12]
    if doc_id in ss.docs:
        return False
    cleaned_pages = [(page, text.strip()) for page, text in pages if text and text.strip()]
    if not cleaned_pages:
        raise ValueError("No readable text was found in this document.")
    ss.docs[doc_id] = {
        "id": doc_id,
        "name": name,
        "pages": cleaned_pages,
        "chars": sum(len(text) for _, text in cleaned_pages),
        "type": name.rsplit(".", 1)[-1].lower() if "." in name else "txt",
        "n_pages": len(cleaned_pages) if any(p is not None for p, _ in cleaned_pages) else None,
        "size": len(data),
        "n_chunks": 0,
    }
    if doc_id not in ss.scope:
        ss.scope = list(ss.scope) + [doc_id]
    ss.index_sig = None
    return True

def handle_removals():
    ss = st.session_state
    if ss.clear_all:
        ss.docs = {}
        ss.scope = []
        ss.messages = []
        ss.index = None
        ss.index_sig = None
        ss.trace = None
        ss.job = None
        ss.errors = {}
        ss.clear_all = False
        ss.up_n += 1
    elif ss.remove_id:
        rid = ss.remove_id
        ss.docs.pop(rid, None)
        ss.scope = [x for x in ss.scope if x != rid]
        ss.messages = []
        ss.index_sig = None
        ss.trace = None
        ss.remove_id = None

def sync_index(settings):
    ss = st.session_state
    if not ss.docs:
        ss.index = None
        ss.index_sig = None
        ss.scope = []
        return
    # A new document is selected automatically; an empty scope means all documents.
    valid_ids = set(ss.docs)
    ss.scope = [x for x in ss.scope if x in valid_ids]
    if not ss.scope:
        ss.scope = list(ss.docs)
    signature = (
        tuple((k, v["chars"], v["size"]) for k, v in ss.docs.items()),
        settings["size"], settings["overlap"],
        settings["embedder"] if settings["use_dense"] else None,
    )
    if signature != ss.index_sig:
        with st.spinner("Building your document index..."):
            chunks = build_chunks(ss.docs, settings["size"], settings["overlap"])
            ss.index = RagIndex(
                chunks,
                embedder=settings["embedder"] if settings["use_dense"] else None,
            )
            ss.index_sig = signature
        ss.messages = []
        ss.trace = None

def render_sources(hits, cited=None, terms=None):
    if not hits:
        st.info("No matching passages found in the selected documents.")
        return
    cited_set = set(cited or [])
    for i, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        label = f"[{i}] {chunk.doc_name}"
        if chunk.page:
            label += f" · page {chunk.page}"
        if cited is not None:
            label += " · cited" if i in cited_set else " · not cited"
        with st.expander(label, expanded=(i in cited_set)):
            st.markdown(highlight(chunk.text, terms or []), unsafe_allow_html=True)
            if hit.rel is not None:
                st.caption(f"Relative relevance: {hit.rel:.0%}")

def render_message(msg, latest=False):
    st.markdown(f'<div class="turn-q">{html.escape(msg["q"])}</div>', unsafe_allow_html=True)
    left, right = st.columns([5, 3], gap="large")
    with left:
        st.markdown('<div class="answer-box">', unsafe_allow_html=True)
        st.markdown(msg["answer"])
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown(
            f'<p><span class="chip">Evidence: {html.escape(msg["evidence"])}</span> '
            f'<small>{len(msg["hits"])} passages · {msg["engine"]} · {(msg["t_ret"]+msg["t_gen"])/1000:.1f}s</small></p>',
            unsafe_allow_html=True,
        )
        if msg.get("error"):
            st.warning(msg["error"])
        if latest and msg["hits"]:
            if st.button("Search with more passages", key=f"more_{msg['id']}"):
                st.session_state.job = {"q": msg["q"], "k": min(len(msg["hits"]) + 4, 16)}
                st.rerun()
    with right:
        st.markdown("**Sources**")
        render_sources(msg["hits"], msg["cited"], msg.get("terms", []))

def sidebar():
    ss = st.session_state
    settings = {}
    with st.sidebar:
        st.markdown("# ✦ Passage")
        st.caption("AI document workspace")
        st.divider()

        with st.expander("Documents", expanded=True):
            uploaded = st.file_uploader(
                "Add PDF, DOCX, TXT, MD or CSV",
                type=["pdf", "docx", "txt", "md", "csv"],
                accept_multiple_files=True,
                key=f"uploader_{ss.up_n}",
            )
            for file in uploaded or []:
                data = file.getvalue()
                fid = hashlib.sha1(data + file.name.encode()).hexdigest()[:12]
                if fid in ss.docs or fid in ss.errors:
                    continue
                if len(data) > MAX_FILE_MB * 1024 * 1024:
                    ss.errors[fid] = f"{file.name} exceeds {MAX_FILE_MB} MB."
                    continue
                try:
                    add_document(file.name, data, extract(file.name, data))
                except Exception as exc:
                    ss.errors[fid] = f"{file.name}: {exc}"
            for error in ss.errors.values():
                st.error(error)

            a, b = st.columns(2)
            if a.button("Load sample", use_container_width=True):
                add_document(SAMPLE_NAME, SAMPLE_TEXT.encode(), [(None, SAMPLE_TEXT)])
                st.rerun()
            if b.button("Clear all", use_container_width=True, disabled=not ss.docs):
                ss.clear_all = True
                st.rerun()

            with st.popover("Paste text"):
                title = st.text_input("Document title", value="Pasted notes", key="paste_title")
                body = st.text_area("Text", height=140, key="paste_body")
                if st.button("Add pasted text", key="paste_add"):
                    if len(body.strip()) < 20:
                        st.warning("Please enter at least 20 characters.")
                    else:
                        add_document((title.strip() or "Pasted notes") + ".txt", body.encode(), [(None, body)])
                        st.rerun()

        with st.expander("Model", expanded=False):
            provider = st.selectbox("Provider", list(PROVIDERS), key="provider")
            preset = PROVIDERS[provider]
            cfg = {"kind": preset["kind"], "nokey": preset.get("nokey", False)}
            if preset["kind"] != "none":
                cfg["base"] = st.text_input("Endpoint", value=preset.get("base", ""), key=f"base_{provider}")
                cfg["model"] = st.text_input("Model", value=preset.get("model", ""), key=f"model_{provider}")
                env_key = get_secret(preset.get("env", ""))
                typed_key = ""
                if not preset.get("nokey"):
                    typed_key = st.text_input(
                        "API key", type="password", key=f"key_{provider}",
                        placeholder="Loaded from secrets" if env_key else "Paste API key",
                    )
                cfg["key"] = typed_key or env_key
                cfg["temperature"] = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05, key="temperature")
                cfg["max_tokens"] = st.slider("Maximum answer tokens", 200, 2000, 800, 50, key="max_tokens")
                if st.button("Test connection", key="test_connection"):
                    if not llm_ready(cfg):
                        st.warning("Enter a valid endpoint, model and API key.")
                    else:
                        try:
                            result = complete(cfg, "Reply with one word: ready.", "Connection test", 20)
                            st.success(f"Connected: {result[:80]}")
                        except LLMError as exc:
                            st.error(str(exc))
            else:
                st.caption("Extractive answers work without an API key.")
            settings["style"] = st.selectbox("Answer style", list(STYLES), key="answer_style")
            settings["rewrite"] = st.checkbox("Resolve follow-up questions", value=True, key="rewrite")
            settings["cfg"] = cfg

        with st.expander("Retrieval", expanded=False):
            settings["top_k"] = st.slider("Passages per question", 3, 12, 6, key="top_k")
            settings["size"] = st.slider("Passage length", 400, 2000, 900, 50, key="chunk_size")
            settings["overlap"] = st.slider("Overlap", 0, 400, 150, 10, key="chunk_overlap")
            settings["diversity"] = st.slider("Diversity", 0.0, 1.0, 0.3, 0.05, key="diversity")
            settings["use_dense"] = False
            settings["embedder"] = None
            settings["sem_weight"] = 1.0
            if DENSE_AVAILABLE:
                settings["use_dense"] = st.checkbox("Enable semantic embeddings", value=False, key="use_dense")
                if settings["use_dense"]:
                    model_label = st.selectbox(
                        "Embedding model",
                        ["English MiniLM", "Multilingual MiniLM (Tamil supported)"],
                    )
                    settings["embedder"] = (
                        "sentence-transformers/all-MiniLM-L6-v2"
                        if model_label == "English MiniLM"
                        else "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
                    )
                    settings["sem_weight"] = st.slider("Semantic weight", 0.0, 2.0, 1.0, 0.1)
            else:
                st.caption("Optional: pip install sentence-transformers")

        if ss.docs:
            with st.expander("Search scope", expanded=False):
                chosen = st.multiselect(
                    "Documents included",
                    options=list(ss.docs.keys()),
                    default=ss.scope or list(ss.docs.keys()),
                    format_func=lambda doc_id: ss.docs[doc_id]["name"],
                    key="document_scope",
                )
                ss.scope = chosen

        st.caption("Files stay in this Streamlit session. Text is sent to the selected model only when generating an answer.")
    return settings

def run_turn(job, settings):
    ss = st.session_state
    if not ss.index or not ss.index.chunks:
        st.warning("Add a document before asking a question.")
        return
    question = job["q"]
    allowed = set(ss.scope) if ss.scope else set(ss.docs)
    top_k = job.get("k") or settings["top_k"]
    cfg = settings["cfg"]
    live = llm_ready(cfg)

    effective = question
    if ss.messages:
        if live and settings["rewrite"]:
            effective = condense_question(cfg, question, ss.messages)
        else:
            effective = heuristic_condense(question, ss.messages)

    broad = bool(re.search(
        r"\b(summar\w+|overview|outline|main points|key points|what is this document about)\b",
        question, re.I
    ))
    start = time.perf_counter()
    if broad:
        hits = broad_hits(ss.index, allowed, top_k)
    else:
        hits = search(
            ss.index, effective, top_k=top_k,
            diversity=settings["diversity"], allowed=allowed,
            use_dense=settings["use_dense"], sem_weight=settings["sem_weight"],
        )
    t_ret = (time.perf_counter() - start) * 1000
    evidence = assess_evidence(effective, hits, ss.index, broad)

    answer = ""
    error = None
    cited = []
    gen_start = time.perf_counter()
    if not hits:
        answer = "The selected documents do not contain passages matching this question. Try different wording or widen the search scope."
    elif live and evidence != "None":
        history = []
        for old in ss.messages[-3:]:
            if not old.get("error"):
                history.extend([
                    {"role": "user", "content": old["q"]},
                    {"role": "assistant", "content": old["answer"]},
                ])
        prompt = (
            f"Context:\n{build_context(hits)}\n\n"
            f"Question: {question}\n\n{STYLES[settings['style']]}"
        )
        try:
            answer = "".join(stream_llm(cfg, SYSTEM_PROMPT, history, prompt)).strip()
            if not answer:
                raise LLMError("The model returned an empty answer.")
            for match in re.findall(r"\[(\d{1,2})\]", answer):
                number = int(match)
                if 1 <= number <= len(hits):
                    cited.append(number)
            cited = sorted(set(cited))
        except LLMError as exc:
            error = f"Model request failed: {exc}. Showing extracted passages instead."
            answer, cited = extractive_answer(ss.index, effective, hits)
    else:
        answer, cited = extractive_answer(ss.index, effective, hits)

    t_gen = (time.perf_counter() - gen_start) * 1000
    message = {
        "id": uuid.uuid4().hex[:10],
        "q": question,
        "effective_q": effective,
        "answer": answer,
        "hits": hits,
        "cited": cited if cited else None,
        "terms": re.findall(r"[\w\u0900-\u0DFF]+", effective, re.UNICODE),
        "evidence": evidence,
        "engine": cfg.get("model", "Extractive") if live and not error else "Extractive",
        "t_ret": t_ret,
        "t_gen": t_gen,
        "error": error,
    }
    ss.messages.append(message)
    ss.trace = message

def onboarding():
    cols = st.columns(3)
    steps = [
        ("01", "Add documents", "Upload PDF, Word, text or CSV files from the sidebar, or paste text."),
        ("02", "Choose a model", "Use extractive answers without a key, or connect an LLM provider."),
        ("03", "Ask and verify", "Ask a question and inspect the source passages behind the answer."),
    ]
    for col, (number, title, desc) in zip(cols, steps):
        col.markdown(
            f'<div class="step"><div class="step-n">{number}</div><b>{title}</b><p>{desc}</p></div>',
            unsafe_allow_html=True,
        )
    st.write("")
    if st.button("Try a sample document", type="primary"):
        add_document(SAMPLE_NAME, SAMPLE_TEXT.encode(), [(None, SAMPLE_TEXT)])
        st.rerun()

def tab_ask(settings):
    ss = st.session_state
    ready = bool(ss.index and ss.index.chunks and (ss.scope or ss.docs))
    with st.form("ask_form", clear_on_submit=True):
        question = st.text_input(
            "Question",
            placeholder="Ask something about your documents",
            disabled=not ready,
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Ask", type="primary", disabled=not ready)
    job = ss.job
    ss.job = None
    if submitted and question.strip():
        job = {"q": question.strip(), "k": None}
    if not ss.docs:
        onboarding()
        return
    if job and ready:
        with st.spinner("Searching documents and preparing your answer..."):
            run_turn(job, settings)
        st.rerun()
    if ss.messages:
        render_message(ss.messages[-1], latest=True)
        if len(ss.messages) > 1:
            st.markdown('<div class="section-h">Earlier questions</div>', unsafe_allow_html=True)
            for msg in reversed(ss.messages[:-1]):
                with st.expander(msg["q"]):
                    render_message(msg)
        c1, c2, _ = st.columns([1, 1, 4])
        export_text = "# Passage session\n\n" + "\n\n".join(
            f"## {m['q']}\n\n{m['answer']}" for m in ss.messages
        )
        c1.download_button("Export session", export_text, "passage_session.md", "text/markdown")
        if c2.button("Clear questions"):
            ss.messages = []
            ss.trace = None
            st.rerun()
    else:
        st.caption("Your documents are indexed. Ask a question to begin.")

def tab_library():
    ss = st.session_state
    if not ss.docs or not ss.index:
        st.info("Your library is empty. Add documents from the sidebar.")
        return
    chunks = ss.index.chunks
    cols = st.columns(4)
    cols[0].metric("Documents", len(ss.docs))
    cols[1].metric("Passages", len(chunks))
    cols[2].metric("Characters", f"{sum(d['chars'] for d in ss.docs.values()):,}")
    cols[3].metric("Average passage", f"{int(np.mean([len(c.text) for c in chunks])) if chunks else 0} chars")
    st.markdown('<div class="section-h">Documents</div>', unsafe_allow_html=True)
    for doc in list(ss.docs.values()):
        a, b, c, d = st.columns([4, 1, 1, 1])
        a.write(doc["name"])
        b.write(doc["type"].upper())
        c.write(f"{doc['n_chunks']} passages")
        if d.button("Remove", key=f"remove_{doc['id']}"):
            ss.remove_id = doc["id"]
            st.rerun()
    st.markdown('<div class="section-h">Browse passages</div>', unsafe_allow_html=True)
    names = {f"{d['name']} ({d['id'][:5]})": d["id"] for d in ss.docs.values()}
    selected = st.selectbox("Document", list(names))
    selected_id = names[selected]
    table = [
        {"Passage": ch.order + 1, "Page": ch.page, "Characters": len(ch.text), "Text": ch.text}
        for ch in chunks if ch.doc_id == selected_id
    ]
    st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)

def tab_inspector():
    trace = st.session_state.trace
    if not trace:
        st.info("Ask a question to inspect retrieval and ranking.")
        return
    cols = st.columns(4)
    cols[0].metric("Retrieval", f"{trace['t_ret']:.0f} ms")
    cols[1].metric("Generation", f"{trace['t_gen']:.0f} ms")
    cols[2].metric("Evidence", trace["evidence"])
    cols[3].metric("Retrieved", len(trace["hits"]))
    st.markdown("**Question**")
    st.write(trace["q"])
    if trace["effective_q"] != trace["q"]:
        st.caption(f"Search query: {trace['effective_q']}")
    rows = []
    for i, hit in enumerate(trace["hits"], 1):
        ch = hit.chunk
        rows.append({
            "Rank": i, "Document": ch.doc_name, "Page": ch.page,
            "Relevance": hit.rel, "BM25": round(hit.bm25, 3),
            "TF-IDF": round(hit.tfidf, 3), "Semantic": hit.dense,
            "Cited": i in (trace["cited"] or []), "Preview": ch.text[:150],
        })
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

def main():
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    handle_removals()
    settings = sidebar()
    sync_index(settings)

    ss = st.session_state
    docs_count = len(ss.docs)
    chunks_count = len(ss.index.chunks) if ss.index else 0
    cfg = settings["cfg"]
    model_status = f"Model: {cfg.get('model')}" if llm_ready(cfg) else "Mode: extractive (no model)"
    st.markdown(
        f'<div class="masthead"><div><div class="brand">Passage</div>'
        f'<div class="tagline">Ask questions of your documents. Every answer shows its sources.</div></div>'
        f'<div class="status"><b>{docs_count}</b> documents · <b>{chunks_count}</b> passages<br>{html.escape(model_status)}</div></div>',
        unsafe_allow_html=True,
    )
    ask_tab, library_tab, inspector_tab = st.tabs(["Ask", "Library", "Retrieval inspector"])
    with ask_tab:
        tab_ask(settings)
    with library_tab:
        tab_library()
    with inspector_tab:
        tab_inspector()

if __name__ == "__main__":
    main()
