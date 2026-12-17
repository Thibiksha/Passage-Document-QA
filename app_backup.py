"""
Passage - a document question-answering workbench (Retrieval-Augmented Generation).

Run locally:
    pip install streamlit pypdf scikit-learn numpy pandas requests
    streamlit run app.py

Optional (semantic matching, including multilingual):
    pip install sentence-transformers

Optional theme file, .streamlit/config.toml (keeps widgets consistent with the design):
    [theme]
    base = "light"
    primaryColor = "#0E6B63"
    backgroundColor = "#F4F6F8"
    secondaryBackgroundColor = "#EAEEF3"
    textColor = "#17233C"

Pipeline
    1. Ingest    PDF, DOCX, TXT, MD, CSV or pasted text, cleaned and split by page.
    2. Chunk     Sentence-aware passages with configurable size and overlap.
    3. Index     BM25 + TF-IDF (unigram and bigram), plus optional dense embeddings.
    4. Retrieve  Reciprocal Rank Fusion across rankers, then MMR for diversity.
    5. Answer    Streaming LLM answer with numbered citations, or an extractive
                 fallback that needs no API key.
    6. Verify    Evidence strength check, citation tracking, retrieval inspector.
"""

from __future__ import annotations

import csv
import hashlib
import html
import importlib.util
import io
import json
import math
import os
import re
import time
import uuid
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Iterator, Optional

import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

APP_NAME = "Passage"
RRF_K = 60
RRF_DEPTH = 80
PREVIEW_CHARS = 170
MAX_FILE_MB = 30
DENSE_AVAILABLE = importlib.util.find_spec("sentence_transformers") is not None

EMBEDDERS = {
    "MiniLM, English (fast)": "sentence-transformers/all-MiniLM-L6-v2",
    "MiniLM, multilingual (includes Tamil)": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}

PROVIDERS = {
    "Extractive only (no model)": {"kind": "none"},
    "OpenAI": {"kind": "openai", "base": "https://api.openai.com/v1", "model": "gpt-4o-mini", "env": "OPENAI_API_KEY"},
    "Groq": {"kind": "openai", "base": "https://api.groq.com/openai/v1", "model": "llama-3.3-70b-versatile", "env": "GROQ_API_KEY"},
    "OpenRouter": {"kind": "openai", "base": "https://openrouter.ai/api/v1", "model": "openai/gpt-4o-mini", "env": "OPENROUTER_API_KEY"},
    "Anthropic": {"kind": "anthropic", "base": "https://api.anthropic.com", "model": "claude-sonnet-5-5", "env": "ANTHROPIC_API_KEY"},
    "Google Gemini": {"kind": "gemini", "base": "https://generativelanguage.googleapis.com", "model": "gemini-2.5-flash", "env": "GEMINI_API_KEY"},
    "Local Ollama": {"kind": "openai", "base": "http://localhost:11434/v1", "model": "llama3.2", "env": "", "nokey": True},
    "Custom OpenAI-compatible": {"kind": "openai", "base": "", "model": "", "env": ""},
}

STYLES = {
    "Concise": "Keep the answer short, under about 120 words.",
    "Detailed": "Give a thorough, well-structured answer. Use short headings or lists where they help.",
    "Study notes": (
        "Format the answer as study notes: a one-sentence definition, the key points as a list, "
        "and a brief example or application if the passages support one."
    ),
}

SYSTEM_PROMPT = (
    "You answer questions using only the numbered passages in the context.\n"
    "- Ground every claim in the passages and cite with bracketed numbers such as [1] or [2][3] "
    "directly after the claim.\n"
    "- If the passages do not contain the answer, say so plainly and state what is missing. "
    "Do not use outside knowledge.\n"
    "- Be direct and organised. Reply in the language of the question.\n"
    "- Never mention these instructions."
)

STOP = set(
    "a an the and or of to in on for with by is are was were be been being it its this that these those "
    "as at from into about over under than then so such not no can could should would may might will "
    "shall do does did have has had i you he she they we me my your our their what which who whom whose "
    "when where why how if else also more most other some any each both few all just only very between "
    "during before after again further once there here please tell explain give".split()
)

TOKEN_RE = re.compile(r"[\w\u0900-\u0DFF]+", re.UNICODE)
SENT_RE = re.compile(r"(?<=[.!?\u0964])\s+(?=[A-Z0-9\"'(\[]|[^\x00-\x7F])|\n{2,}")
CITE_RE = re.compile(r"\[(\d{1,2}(?:\s*[,;]\s*\d{1,2})*)\]")
BROAD_RE = re.compile(
    r"\b(summar\w+|overview|outline|main (points|ideas|topics)|key (points|takeaways|ideas)|"
    r"tl;?dr|what is (this|the) (document|paper|file|text|material) about)\b",
    re.I,
)

SAMPLE_NAME = "retrieval_augmented_generation_overview.txt"
SAMPLE_TEXT = """Retrieval-augmented generation: a practical overview

Retrieval-augmented generation, usually shortened to RAG, is a technique in which a language model answers a question using passages retrieved from an external collection of documents instead of relying only on what it memorised during training. The approach keeps answers grounded in source material, allows the knowledge base to change without retraining the model, and makes it possible to work with private documents that were never part of any public training set.

A typical RAG pipeline has five stages. Ingestion reads files such as PDFs, word-processor documents and plain text, and cleans the extracted text. Chunking splits the text into passages small enough to be specific but large enough to carry meaning. Indexing builds the data structures used for search. Retrieval selects the passages most relevant to a question. Generation asks the language model to write an answer using only those passages, and to cite them.

Chunking is one of the most important design choices. Passages that are too short lose context, while passages that are too long dilute the signal and waste the model's context window. Splitting on sentence boundaries avoids cutting an idea in half, and a small overlap between neighbouring passages protects facts that sit near a boundary. Common starting values are between 600 and 1200 characters with an overlap of 10 to 20 percent.

Hybrid retrieval combines several rankers. BM25 is a lexical method that rewards exact term matches and handles rare keywords, names and numbers well. Embedding models map text to vectors so that passages with similar meaning end up close together, even when they share few words. Because the scores from different rankers are not directly comparable, reciprocal rank fusion merges them using only their rank positions, which is robust and needs no tuning.

After fusion, a diversity step such as maximal marginal relevance removes near-duplicate passages so that the limited context window is spent on distinct evidence. Some systems also add a cross-encoder reranker, which reads the question and each candidate together and produces a more accurate ordering at a higher computational cost.

Good RAG systems make their evidence visible. Each claim in the answer should carry a citation that points to a passage, and the interface should let the reader open that passage and check it. When the retrieved passages do not support an answer, the system should say so instead of guessing. This behaviour, called abstention, is often more valuable to users than a fluent but unsupported reply.

Evaluation looks at both halves of the system. Retrieval is measured with recall at k, which asks whether the needed passage appears among the top results. Generation is measured with faithfulness, which asks whether every statement is supported by the passages, and with answer relevance, which asks whether the question was actually addressed. Common failure modes include stale indexes, poor chunking, ambiguous questions, and scanned PDFs that contain no extractable text.
"""

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400;500;600;700&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&display=swap');

:root {
  --ink: #17233C;
  --ink-2: #44546A;
  --muted: #5F6E80;
  --paper: #F4F6F8;
  --surface: #FFFFFF;
  --side: #EAEEF3;
  --rule: #D9DFE6;
  --accent: #0E6B63;
  --accent-soft: #E0F0EE;
  --mark: #FFE7A3;
  --warn: #7A4B00;
  --warn-soft: #FFF1D1;
  --bad: #9B2C2C;
  --bad-soft: #FBE6E6;
  --sans: 'Hanken Grotesk', system-ui, -apple-system, 'Segoe UI', sans-serif;
  --serif: 'Newsreader', Georgia, 'Times New Roman', serif;
}

html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"] {
  background: var(--paper);
  color: var(--ink);
  font-family: var(--sans);
}
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 4rem; }

[data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--rule); }
[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { font-family: var(--sans); font-size: 0.95rem; font-weight: 700; }

p, li, label, .stMarkdown, [data-testid="stCaptionContainer"] { font-family: var(--sans); }
[data-testid="stCaptionContainer"] { color: var(--muted); }

/* Masthead */
.masthead { display: flex; justify-content: space-between; align-items: flex-end; gap: 2rem;
  padding-bottom: 1.1rem; border-bottom: 1px solid var(--rule); margin-bottom: 1rem; flex-wrap: wrap; }
.brand { font-family: var(--serif); font-size: 2.5rem; font-weight: 600; letter-spacing: -0.015em; line-height: 1; color: var(--ink); }
.tagline { margin-top: .5rem; color: var(--ink-2); font-size: 1rem; max-width: 46ch; line-height: 1.45; }
.status { text-align: right; font-size: .86rem; color: var(--muted); line-height: 1.6; }
.status b { color: var(--ink); font-weight: 600; }

/* Tabs */
[data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid var(--rule); }
button[data-baseweb="tab"] { padding: .6rem 0; font-family: var(--sans); font-weight: 600; color: var(--muted); background: transparent; }
button[data-baseweb="tab"][aria-selected="true"] { color: var(--accent); }
[data-baseweb="tab-highlight"] { background: var(--accent); height: 2px; }
[data-baseweb="tab-border"] { display: none; }

/* Inputs and buttons */
[data-testid="stForm"] { border: none; padding: 0; background: transparent; }
[data-testid="stForm"] input { height: 3rem; font-size: 1.02rem; background: var(--surface); border-radius: 8px; }
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea, [data-baseweb="select"] > div {
  background: var(--surface); border-color: var(--rule); border-radius: 8px; }
[data-testid="stTextInput"] input:focus-visible, [data-testid="stTextArea"] textarea:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
[data-testid="stFormSubmitButton"] button { width: 100%; height: 3rem; }
[data-testid^="stBaseButton-primary"] { background: var(--accent); border: 1px solid var(--accent); color: #fff; border-radius: 8px; font-weight: 600; }
[data-testid^="stBaseButton-primary"]:hover { background: #0B544E; border-color: #0B544E; color: #fff; }
[data-testid^="stBaseButton-secondary"] { background: var(--surface); border: 1px solid var(--rule); color: var(--ink); border-radius: 8px; font-weight: 500; }
[data-testid^="stBaseButton-secondary"]:hover { border-color: var(--accent); color: var(--accent); }
button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

[data-testid="stExpander"] > details { background: var(--surface); border: 1px solid var(--rule); border-radius: 8px; }
[data-testid="stMetric"] { background: var(--surface); border: 1px solid var(--rule); border-radius: 8px; padding: .8rem 1rem; }
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stFileUploaderDropzone"] { background: var(--surface); border: 1px dashed #B5C0CC; border-radius: 8px; }

/* Turn: question as headline, answer in a reading column */
.turn-q { font-family: var(--serif); font-size: 1.75rem; font-weight: 500; line-height: 1.25; margin: 1.6rem 0 1rem; letter-spacing: -0.005em; max-width: 34ch; }
[class*="st-key-answer"] { max-width: 68ch; }
[class*="st-key-answer"] p, [class*="st-key-answer"] li { font-family: var(--serif); font-size: 1.12rem; line-height: 1.72; color: var(--ink); }
[class*="st-key-answer"] ul, [class*="st-key-answer"] ol { padding-left: 1.3rem; }
[class*="st-key-answer"] h1, [class*="st-key-answer"] h2, [class*="st-key-answer"] h3 { font-family: var(--serif); font-size: 1.2rem; font-weight: 600; margin: 1rem 0 .3rem; }
.cite { font-family: var(--sans); font-size: .7rem; font-weight: 700; color: var(--accent); background: var(--accent-soft);
  border-radius: 4px; padding: .05rem .38rem; margin: 0 .12rem; position: relative; top: -.12em; white-space: nowrap; }

.meta { display: flex; flex-wrap: wrap; gap: .4rem 1.1rem; font-size: .82rem; color: var(--muted); margin: .4rem 0 .8rem; align-items: center; }
.chip { font-weight: 600; padding: .12rem .55rem; border-radius: 999px; border: 1px solid transparent; }
.chip-strong { background: var(--accent-soft); color: var(--accent); }
.chip-partial { background: var(--warn-soft); color: var(--warn); }
.chip-weak, .chip-none { background: var(--bad-soft); color: var(--bad); }
.chip-overview { background: var(--side); color: var(--ink-2); border-color: var(--rule); }

/* Evidence rail */
.rail-h { display: flex; justify-content: space-between; align-items: baseline; margin: .4rem 0 .7rem; font-weight: 700; font-size: .98rem; }
.rail-sub { font-weight: 400; font-size: .8rem; color: var(--muted); }
.rail-empty { font-size: .92rem; color: var(--muted); padding: .8rem 0; }
.ev { background: var(--surface); border: 1px solid var(--rule); border-left: 3px solid #B9C3CE; border-radius: 6px; margin: 0 0 .6rem; }
.ev.cited { border-left-color: var(--accent); }
.ev.uncited { background: transparent; }
.ev summary { list-style: none; cursor: pointer; padding: .65rem .8rem; display: block; border-radius: 6px; }
.ev summary::-webkit-details-marker { display: none; }
.ev summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
.ev-head { display: flex; align-items: center; gap: .55rem; font-size: .84rem; font-weight: 600; }
.ev-n { flex: none; min-width: 1.4rem; height: 1.4rem; border-radius: 50%; background: var(--accent); color: #fff; font-size: .72rem;
  display: inline-flex; align-items: center; justify-content: center; }
.ev.uncited .ev-n { background: var(--surface); color: var(--muted); border: 1px solid #B9C3CE; }
.ev-title { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ev-pg { font-weight: 400; color: var(--muted); margin-left: .4rem; }
.ev-pct { flex: none; font-weight: 500; color: var(--muted); font-variant-numeric: tabular-nums; }
.ev-tag { flex: none; font-weight: 500; color: var(--muted); font-size: .76rem; }
.ev-bar { display: block; height: 3px; background: var(--rule); border-radius: 2px; margin: .5rem 0 .5rem; overflow: hidden; }
.ev-bar i { display: block; height: 100%; background: var(--accent); }
.ev-prev, .ev-full { font-family: var(--serif); font-size: .95rem; line-height: 1.55; color: var(--ink-2); margin-top: .4rem; }
.ev-full { display: none; padding: 0 .8rem .8rem; margin-top: 0; }
.ev details[open] .ev-prev { display: none; }
.ev details[open] .ev-full { display: block; }
mark { background: var(--mark); color: inherit; padding: 0 .08em; border-radius: 2px; }

/* Onboarding */
.step { background: var(--surface); border: 1px solid var(--rule); border-radius: 8px; padding: 1rem 1.1rem; height: 100%; }
.step-n { font-family: var(--serif); font-size: 1.7rem; font-weight: 600; color: var(--accent); line-height: 1; }
.step-t { font-weight: 700; margin: .45rem 0 .25rem; }
.step-d { color: var(--ink-2); font-size: .92rem; line-height: 1.5; }
.section-h { font-family: var(--serif); font-size: 1.25rem; font-weight: 600; margin: 2rem 0 .6rem; }
.hint { color: var(--muted); font-size: .88rem; margin: .35rem 0 .9rem; }

@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; scroll-behavior: auto !important; } }
@media (max-width: 800px) { .brand { font-size: 2rem; } .turn-q { font-size: 1.45rem; } .status { text-align: left; } }
</style>
"""

# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_name: str
    page: Optional[int]
    text: str
    order: int


@dataclass
class Hit:
    chunk: Chunk
    rank: int
    fused: float
    rel: Optional[float]
    bm25: float = 0.0
    tfidf: float = 0.0
    dense: Optional[float] = None


class LLMError(Exception):
    pass


# --------------------------------------------------------------------------- #
# Text processing
# --------------------------------------------------------------------------- #


def esc(text: str) -> str:
    """HTML-escape and neutralise characters that Markdown or math rendering would reinterpret."""
    return html.escape(text, quote=True).replace("$", "&#36;")


def stem(t: str) -> str:
    if not t.isascii() or len(t) <= 4 or t.isdigit():
        return t
    for suf in ("ingly", "edly", "ing", "ed", "es", "s", "ly"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            return t[: -len(suf)]
    return t


def _keep(t: str) -> bool:
    return t not in STOP and not (len(t) == 1 and t.isascii())


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in TOKEN_RE.findall(text.lower()) if _keep(t)]


def features(tokens: list[str]) -> list[str]:
    return tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    return [p.strip() for p in SENT_RE.split(text) if p and p.strip()]


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    sents: list[str] = []
    for s in split_sentences(text):
        while len(s) > size:
            cut = s.rfind(" ", 0, size)
            if cut < size * 0.5:
                cut = size
            sents.append(s[:cut].strip())
            s = s[cut:].strip()
        if s:
            sents.append(s)
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for s in sents:
        if cur and cur_len + len(s) + 1 > size:
            chunks.append(" ".join(cur))
            keep: list[str] = []
            total = 0
            for prev in reversed(cur):
                if total + len(prev) > overlap:
                    break
                keep.insert(0, prev)
                total += len(prev) + 1
            cur = keep
            cur_len = sum(len(x) + 1 for x in cur)
        cur.append(s)
        cur_len += len(s) + 1
    if cur:
        chunks.append(" ".join(cur))
    chunks = [re.sub(r"\s+", " ", c).strip() for c in chunks]
    return [c for c in chunks if len(c) >= 25 or len(chunks) == 1]


# --------------------------------------------------------------------------- #
# File extraction
# --------------------------------------------------------------------------- #


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16"):
        try:
            return data.decode(enc)
        except UnicodeError:
            continue
    return data.decode("latin-1", errors="replace")


def read_pdf(data: bytes) -> list[tuple[Optional[int], str]]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # noqa: BLE001
            raise ValueError("This PDF is password protected.") from exc
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        txt = clean_text(page.extract_text() or "")
        if txt:
            pages.append((i, txt))
    if sum(len(t) for _, t in pages) < 50:
        raise ValueError("No extractable text found. This looks like a scanned PDF; run OCR on it first.")
    return pages


def read_docx(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        xml = z.read("word/document.xml").decode("utf-8", "ignore")
    paras = []
    for p in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
        p = re.sub(r"<w:tab/>", "\t", p)
        p = re.sub(r"<w:br[^>]*/>", "\n", p)
        t = "".join(re.findall(r"<w:t(?: [^>]*)?>(.*?)</w:t>", p, flags=re.S))
        t = html.unescape(t).strip()
        if t:
            paras.append(t)
    return "\n\n".join(paras)


def read_csv(data: bytes) -> str:
    text = _decode(data)
    try:
        rows = list(csv.reader(io.StringIO(text)))
        header = [h.strip() or f"column {i + 1}" for i, h in enumerate(rows[0])]
        lines = []
        for r in rows[1:20001]:
            parts = [f"{h}: {v.strip()}" for h, v in zip(header, r) if v.strip()]
            if parts:
                lines.append("; ".join(parts) + ".")
        return "\n\n".join(lines) or text
    except Exception:  # noqa: BLE001
        return text


def extract(name: str, data: bytes) -> list[tuple[Optional[int], str]]:
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else "txt"
    if ext == "pdf":
        return read_pdf(data)
    if ext == "docx":
        text = clean_text(read_docx(data))
    elif ext == "csv":
        text = clean_text(read_csv(data))
    else:
        text = clean_text(_decode(data))
    if len(text) < 20:
        raise ValueError("The file contains almost no readable text.")
    return [(None, text)]


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.dl = np.array([len(d) for d in docs], dtype=float)
        self.avg = float(self.dl.mean()) if self.n else 1.0
        self.inv: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for term, c in Counter(d).items():
                self.inv[term].append((i, c))
        self.idf = {
            t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.inv.items()
        }

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(self.n)
        for t in set(query):
            if t not in self.inv:
                continue
            idf = self.idf[t]
            for i, c in self.inv[t]:
                s[i] += idf * c * (self.k1 + 1) / (c + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avg))
        return s


@st.cache_resource(show_spinner=False)
def load_embedder(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


class RagIndex:
    def __init__(self, chunks: list[Chunk], embedder: Optional[str] = None):
        self.chunks = chunks
        self.embedder = embedder
        self.tokens: list[list[str]] = []
        surface: dict[str, Counter] = defaultdict(Counter)
        for c in chunks:
            raws = [t for t in TOKEN_RE.findall(c.text.lower()) if _keep(t)]
            toks = [stem(t) for t in raws]
            self.tokens.append(toks)
            for s_, r_ in zip(toks, raws):
                surface[s_][r_] += 1
        self.surface = {k: v.most_common(1)[0][0] for k, v in surface.items()}
        self.bm25 = BM25(self.tokens)
        self.tfidf: Optional[TfidfVectorizer] = None
        self.X = None
        try:
            self.tfidf = TfidfVectorizer(analyzer=lambda x: x, sublinear_tf=True)
            self.X = self.tfidf.fit_transform([features(t) for t in self.tokens])
        except ValueError:
            self.tfidf, self.X = None, None
        self.emb: Optional[np.ndarray] = None
        if embedder:
            model = load_embedder(embedder)
            self.emb = np.asarray(
                model.encode([c.text for c in chunks], batch_size=32, normalize_embeddings=True, show_progress_bar=False),
                dtype=np.float32,
            )

    def tfidf_scores(self, qtok: list[str]) -> Optional[np.ndarray]:
        if self.tfidf is None or self.X is None:
            return None
        q = self.tfidf.transform([features(qtok)])
        return np.asarray((self.X @ q.T).todense()).ravel()

    def dense_scores(self, query: str) -> Optional[np.ndarray]:
        if self.emb is None or not self.embedder:
            return None
        qv = load_embedder(self.embedder).encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        return self.emb @ qv

    def top_terms(self, n: int = 8) -> list[str]:
        if self.tfidf is None or self.X is None:
            return []
        weights = np.asarray(self.X.sum(axis=0)).ravel()
        names = self.tfidf.get_feature_names_out()
        out = []
        for i in np.argsort(-weights):
            term = names[i]
            if "_" in term or len(term) < 4 or term.isdigit():
                continue
            out.append(self.surface.get(term, term))
            if len(out) >= n:
                break
        return out


def build_chunks(docs: dict, size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for d in docs.values():
        n = 0
        for page, text in d["pages"]:
            for piece in chunk_text(text, size, overlap):
                chunks.append(Chunk(f"{d['id']}:{n}", d["id"], d["name"], page, piece, n))
                n += 1
        d["n_chunks"] = n
    return chunks


def search(
    index: RagIndex,
    query: str,
    *,
    top_k: int,
    diversity: float,
    allowed: set[str],
    use_dense: bool,
    sem_weight: float,
) -> list[Hit]:
    n = len(index.chunks)
    if n == 0:
        return []
    mask = np.array([c.doc_id in allowed for c in index.chunks], dtype=bool)
    qtok = tokenize(query)
    methods: dict[str, tuple[np.ndarray, float]] = {"bm25": (index.bm25.scores(qtok), 1.0)}
    tf = index.tfidf_scores(qtok)
    if tf is not None:
        methods["tfidf"] = (tf, 1.0)
    de = index.dense_scores(query) if use_dense else None
    if de is not None:
        methods["dense"] = (de, sem_weight)

    fused = np.zeros(n)
    for name, (arr, w) in methods.items():
        a = np.where(mask, arr, -np.inf)
        floor = 0.2 if name == "dense" else 0.0
        for r, i in enumerate(np.argsort(-a)[:RRF_DEPTH]):
            if not np.isfinite(a[i]) or a[i] <= floor:
                break
            fused[i] += w / (RRF_K + r + 1)
    best = sum(w for _, w in methods.values()) / (RRF_K + 1)

    pool = [int(i) for i in np.argsort(-fused)[: max(top_k * 3, 12)] if fused[i] > 0]
    if not pool:
        return []

    lam = 1.0 - diversity
    selected: list[int] = []
    rel = {i: fused[i] / fused[pool[0]] for i in pool}
    remaining = list(pool)
    while remaining and len(selected) < top_k:
        if not selected or index.X is None or lam >= 0.999:
            pick = remaining[0]
        else:
            sims = np.asarray((index.X[remaining] @ index.X[selected].T).todense()).max(axis=1)
            scores = [lam * rel[i] - (1 - lam) * sims[j] for j, i in enumerate(remaining)]
            pick = remaining[int(np.argmax(scores))]
        selected.append(pick)
        remaining.remove(pick)

    hits = []
    for rank, i in enumerate(selected, start=1):
        hits.append(
            Hit(
                chunk=index.chunks[i],
                rank=rank,
                fused=float(fused[i]),
                rel=float(min(1.0, fused[i] / best)) if best else 0.0,
                bm25=float(methods["bm25"][0][i]),
                tfidf=float(methods["tfidf"][0][i]) if "tfidf" in methods else 0.0,
                dense=float(methods["dense"][0][i]) if "dense" in methods else None,
            )
        )
    return hits


def broad_hits(index: RagIndex, allowed: set[str], k: int) -> list[Hit]:
    """For overview questions, sample passages evenly across each selected document."""
    by_doc: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(index.chunks):
        if c.doc_id in allowed:
            by_doc[c.doc_id].append(i)
    if not by_doc:
        return []
    total = min(k + 2, sum(len(v) for v in by_doc.values()))
    per_doc = max(1, round(total / len(by_doc)))
    picks: list[int] = []
    for ids in by_doc.values():
        m = min(per_doc, len(ids))
        picks += [ids[int(j)] for j in np.linspace(0, len(ids) - 1, m).round()]
    picks = list(dict.fromkeys(picks))[:total]
    return [Hit(index.chunks[i], r, 0.0, None) for r, i in enumerate(picks, start=1)]


def assess_evidence(question: str, hits: list[Hit], index: RagIndex, broad: bool) -> str:
    if not hits:
        return "None"
    if broad:
        return "Overview"
    q = set(tokenize(question))
    if not q:
        return "Partial"
    seen = set()
    for h in hits:
        seen.update(tokenize(h.chunk.text))
    coverage = len(q & seen) / len(q)
    top = hits[0].rel or 0.0
    if coverage >= 0.75 and top >= 0.45:
        return "Strong"
    if coverage >= 0.4:
        return "Partial"
    return "Weak"


def highlight(text: str, terms: list[str]) -> str:
    terms = [t for t in dict.fromkeys(terms) if t]
    if not terms:
        return esc(text)
    pat = re.compile(
        r"(?<![\w])(?:" + "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)[:14]) + r")[\w]*",
        re.I,
    )
    out, pos = [], 0
    for m in pat.finditer(text):
        out.append(esc(text[pos : m.start()]))
        out.append(f"<mark>{esc(m.group())}</mark>")
        pos = m.end()
    out.append(esc(text[pos:]))
    return "".join(out)


def extractive_answer(index: RagIndex, question: str, hits: list[Hit]) -> tuple[str, list[int]]:
    qset = set(tokenize(question))
    idf = index.bm25.idf
    scored = []
    for ci, h in enumerate(hits, start=1):
        for pos, s in enumerate(split_sentences(h.chunk.text)):
            toks = set(tokenize(s))
            if not toks:
                continue
            overlap = sum(idf.get(t, 0.0) for t in toks & qset)
            if overlap <= 0 and qset:
                continue
            score = overlap / math.sqrt(len(toks)) * (1 + 0.15 * (len(hits) - ci) / max(1, len(hits)))
            scored.append((score, ci, pos, s))
    if not scored:
        return "No passage in the selected documents addresses this question.", []
    best = sorted(scored, key=lambda x: -x[0])[:4]
    best.sort(key=lambda x: (x[1], x[2]))
    lines = [f"- {esc(s)} [{ci}]" for _, ci, _, s in best]
    cited = sorted({ci for _, ci, _, _ in best})
    return "The most relevant sentences from your documents:\n\n" + "\n".join(lines), cited


# --------------------------------------------------------------------------- #
# Language model clients (streaming over plain HTTP)
# --------------------------------------------------------------------------- #


def _sse(resp: requests.Response) -> Iterator[str]:
    resp.encoding = "utf-8"
    for line in resp.iter_lines(decode_unicode=True):
        if line and line.startswith("data:"):
            yield line[5:].strip()


def _raise_for(resp: requests.Response) -> None:
    if resp.status_code >= 400:
        try:
            detail = resp.json()
            detail = detail.get("error", detail)
            detail = detail.get("message", detail) if isinstance(detail, dict) else detail
        except Exception:  # noqa: BLE001
            detail = resp.text[:300]
        raise LLMError(f"HTTP {resp.status_code}: {str(detail)[:300]}")


def stream_openai(cfg: dict, system: str, history: list[dict], user: str) -> Iterator[str]:
    url = cfg["base"].rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if cfg.get("key"):
        headers["Authorization"] = f"Bearer {cfg['key']}"
    payload = {
        "model": cfg["model"],
        "messages": [{"role": "system", "content": system}, *history, {"role": "user", "content": user}],
        "temperature": cfg["temperature"],
        "max_tokens": cfg["max_tokens"],
        "stream": True,
    }
    with requests.post(url, headers=headers, json=payload, stream=True, timeout=(10, 120)) as r:
        _raise_for(r)
        for data in _sse(r):
            if data == "[DONE]":
                break
            try:
                delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
            except (ValueError, KeyError, IndexError):
                continue
            if delta:
                yield delta


def stream_anthropic(cfg: dict, system: str, history: list[dict], user: str) -> Iterator[str]:
    url = cfg["base"].rstrip("/") + "/v1/messages"
    headers = {"Content-Type": "application/json", "x-api-key": cfg.get("key", ""), "anthropic-version": "2023-06-01"}
    payload = {
        "model": cfg["model"],
        "system": system,
        "messages": [*history, {"role": "user", "content": user}],
        "max_tokens": cfg["max_tokens"],
        "temperature": min(cfg["temperature"], 1.0),
        "stream": True,
    }
    with requests.post(url, headers=headers, json=payload, stream=True, timeout=(10, 120)) as r:
        _raise_for(r)
        for data in _sse(r):
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            if obj.get("type") == "content_block_delta":
                text = obj.get("delta", {}).get("text")
                if text:
                    yield text


def stream_gemini(cfg: dict, system: str, history: list[dict], user: str) -> Iterator[str]:
    url = f"{cfg['base'].rstrip('/')}/v1beta/models/{cfg['model']}:streamGenerateContent?alt=sse"
    headers = {"Content-Type": "application/json", "x-goog-api-key": cfg.get("key", "")}
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]} for m in history
    ]
    contents.append({"role": "user", "parts": [{"text": user}]})
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": contents,
        "generationConfig": {"temperature": cfg["temperature"], "maxOutputTokens": cfg["max_tokens"]},
    }
    with requests.post(url, headers=headers, json=payload, stream=True, timeout=(10, 120)) as r:
        _raise_for(r)
        for data in _sse(r):
            try:
                parts = json.loads(data)["candidates"][0]["content"]["parts"]
            except (ValueError, KeyError, IndexError):
                continue
            for p in parts:
                if p.get("text"):
                    yield p["text"]


def stream_llm(cfg: dict, system: str, history: list[dict], user: str) -> Iterator[str]:
    fn = {"openai": stream_openai, "anthropic": stream_anthropic, "gemini": stream_gemini}[cfg["kind"]]
    try:
        yield from fn(cfg, system, history, user)
    except requests.RequestException as exc:
        raise LLMError(f"Could not reach the model endpoint: {exc.__class__.__name__}") from exc


def complete(cfg: dict, system: str, user: str, max_tokens: int = 160) -> str:
    small = {**cfg, "max_tokens": max_tokens, "temperature": 0.0}
    return "".join(stream_llm(small, system, [], user)).strip()


def llm_ready(cfg: dict) -> bool:
    if cfg["kind"] == "none":
        return False
    if not cfg.get("model") or not cfg.get("base"):
        return False
    return bool(cfg.get("key")) or cfg.get("nokey", False)


def condense_question(cfg: dict, question: str, messages: list[dict]) -> str:
    recent = messages[-3:]
    convo = "\n".join(f"Q: {m['q']}\nA: {m['answer'][:400]}" for m in recent)
    system = (
        "Rewrite the final question so it can be understood without the conversation. "
        "Resolve pronouns and references. Output only the rewritten question, in the same language."
    )
    try:
        out = complete(cfg, system, f"Conversation:\n{convo}\n\nFinal question: {question}")
        return out.strip().strip('"') or question
    except LLMError:
        return question


def heuristic_condense(question: str, messages: list[dict]) -> str:
    if messages and len(tokenize(question)) <= 3:
        return f"{messages[-1]['q']} {question}"
    return question


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for n, h in enumerate(hits, start=1):
        c = h.chunk
        where = f"{c.doc_name}, page {c.page}" if c.page else c.doc_name
        blocks.append(f"[{n}] ({where})\n{c.text}")
    return "\n\n".join(blocks)


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #


def render_cites(text: str) -> str:
    return CITE_RE.sub(lambda m: f'<span class="cite">{m.group(1)}</span>', text)


def cited_numbers(text: str, n_hits: int) -> list[int]:
    nums: set[int] = set()
    for m in CITE_RE.finditer(text):
        for part in re.split(r"[,;]", m.group(1)):
            v = int(part.strip())
            if 1 <= v <= n_hits:
                nums.add(v)
    return sorted(nums)


def evidence_html(hits: list[Hit], cited: Optional[list[int]], terms: list[str]) -> str:
    if not hits:
        return '<div class="rail-empty">No passages matched this question in the selected documents.</div>'
    known = cited is not None
    cset = set(cited or [])
    order = sorted(range(len(hits)), key=lambda i: (0 if (i + 1) in cset else 1, i)) if known and cset else range(len(hits))
    sub = f"{len(hits)} retrieved" + (f", {len(cset)} cited" if known else "")
    out = [f'<div class="rail"><div class="rail-h"><span>Sources</span><span class="rail-sub">{sub}</span></div>']
    for i in order:
        h = hits[i]
        n = i + 1
        c = h.chunk
        cls = "cited" if n in cset else ("uncited" if known and cset else "")
        page = f'<span class="ev-pg">page {c.page}</span>' if c.page else ""
        right = ""
        bar = ""
        if h.rel is not None:
            pct = int(round(h.rel * 100))
            right = f'<span class="ev-pct">{pct}%</span>'
            bar = f'<span class="ev-bar" role="img" aria-label="Relevance {pct} percent"><i style="width:{pct}%"></i></span>'
        if known and cset and n not in cset:
            right += '<span class="ev-tag">not cited</span>'
        prev = c.text[:PREVIEW_CHARS] + ("..." if len(c.text) > PREVIEW_CHARS else "")
        out.append(
            f'<div class="ev {cls}"><details><summary>'
            f'<span class="ev-head"><span class="ev-n">{n}</span>'
            f'<span class="ev-title">{esc(c.doc_name)}{page}</span>{right}</span>'
            f"{bar}"
            f'<div class="ev-prev">{highlight(prev, terms)}</div></summary>'
            f'<div class="ev-full">{highlight(c.text, terms)}</div></details></div>'
        )
    out.append("</div>")
    return "".join(out)


def meta_html(msg: dict) -> str:
    ev = msg["evidence"]
    items = [f'<span class="chip chip-{ev.lower()}">Evidence: {ev.lower()}</span>']
    items.append(f"<span>{len(msg['hits'])} passages</span>")
    items.append(f"<span>{esc(msg['engine'])}</span>")
    items.append(f"<span>{(msg['t_ret'] + msg['t_gen']) / 1000:.1f} s</span>")
    return '<div class="meta">' + "".join(items) + "</div>"


def query_terms(question: str) -> list[str]:
    return [t for t in tokenize(question) if len(t) >= 3 or not t.isascii()]


def export_markdown(messages: list[dict]) -> str:
    lines = [f"# {APP_NAME} session", f"Exported {datetime.now():%Y-%m-%d %H:%M}", ""]
    for m in messages:
        lines += [f"## {m['q']}", "", re.sub(r"<[^>]+>", "", m["answer"]), "", "Sources:"]
        for n, h in enumerate(m["hits"], start=1):
            c = h.chunk
            where = f"{c.doc_name}, page {c.page}" if c.page else c.doc_name
            lines.append(f"{n}. {where}: {c.text[:220]}")
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# State and sidebar
# --------------------------------------------------------------------------- #


def get_secret(name: str) -> str:
    if not name:
        return ""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # noqa: BLE001
        pass
    return os.environ.get(name, "")


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("docs", {})
    ss.setdefault("messages", [])
    ss.setdefault("index", None)
    ss.setdefault("index_sig", None)
    ss.setdefault("up_n", 0)
    ss.setdefault("scope", [])
    ss.setdefault("errors", {})
    ss.setdefault("trace", None)


def add_document(name: str, data: bytes, pages: list) -> str:
    ss = st.session_state
    did = hashlib.sha1(data + name.encode()).hexdigest()[:10]
    if did in ss.docs:
        return did
    ss.docs[did] = {
        "id": did,
        "name": name,
        "pages": pages,
        "size": len(data),
        "type": name.rsplit(".", 1)[-1].lower() if "." in name else "txt",
        "chars": sum(len(t) for _, t in pages),
        "n_pages": len([p for p, _ in pages if p]) or None,
        "added": datetime.now().strftime("%H:%M"),
        "n_chunks": 0,
    }
    ss.scope = list(ss.scope) + [did]
    return did


def handle_removals() -> None:
    ss = st.session_state
    rid = ss.pop("remove_id", None)
    if rid and rid in ss.docs:
        del ss.docs[rid]
        ss.scope = [d for d in ss.scope if d != rid]
    if ss.pop("clear_all", False):
        ss.docs, ss.scope, ss.messages, ss.trace = {}, [], [], None
        ss.up_n += 1
        ss.errors = {}


def sidebar() -> dict:
    ss = st.session_state
    S: dict = {}
    with st.sidebar:
        st.markdown("### Workspace")
        with st.expander("Documents", expanded=True):
            files = st.file_uploader(
                "Add files",
                type=["pdf", "docx", "txt", "md", "csv"],
                accept_multiple_files=True,
                key=f"uploader_{ss.up_n}",
                label_visibility="collapsed",
                help=f"PDF, DOCX, TXT, MD or CSV, up to {MAX_FILE_MB} MB each.",
            )
            for f in files or []:
                data = f.getvalue()
                fid = hashlib.sha1(data + f.name.encode()).hexdigest()[:10]
                if fid in ss.docs or fid in ss.errors:
                    continue
                if len(data) > MAX_FILE_MB * 1024 * 1024:
                    ss.errors[fid] = f"{f.name}: larger than {MAX_FILE_MB} MB."
                    continue
                try:
                    add_document(f.name, data, extract(f.name, data))
                except Exception as exc:  # noqa: BLE001
                    ss.errors[fid] = f"{f.name}: {exc}"
            for msg in ss.errors.values():
                st.error(msg)
            c1, c2 = st.columns(2)
            if c1.button("Load sample", key="sample_side", help="Add a short built-in document to try the app."):
                add_document(SAMPLE_NAME, SAMPLE_TEXT.encode(), [(None, clean_text(SAMPLE_TEXT))])
                st.rerun()
            if ss.docs and c2.button("Clear all", key="clear_side"):
                ss.clear_all = True
                st.rerun()
            with st.popover("Paste text"):
                title = st.text_input("Title", value="Pasted notes", key="paste_title")
                body = st.text_area("Text", height=160, key="paste_body")
                if st.button("Add text", key="paste_add") and len(body.strip()) >= 20:
                    name = (title.strip() or "Pasted notes") + ".txt"
                    add_document(name, body.encode(), [(None, clean_text(body))])
                    st.rerun()

        with st.expander("Model", expanded=False):
            provider = st.selectbox("Provider", list(PROVIDERS), key="provider")
            preset = PROVIDERS[provider]
            cfg = {"kind": preset["kind"], "nokey": preset.get("nokey", False)}
            if preset["kind"] != "none":
                cfg["base"] = st.text_input("Endpoint", value=preset["base"], key=f"base_{provider}")
                cfg["model"] = st.text_input("Model", value=preset["model"], key=f"model_{provider}")
                env_key = get_secret(preset.get("env", ""))
                typed = ""
                if not preset.get("nokey"):
                    typed = st.text_input(
                        "API key",
                        type="password",
                        key=f"key_{provider}",
                        placeholder="Loaded from secrets" if env_key else "Paste your key",
                        help="Kept in memory for this session only. You can also set it in Streamlit secrets or an environment variable.",
                    )
                cfg["key"] = typed or env_key
                cfg["temperature"] = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05, key="temp")
                cfg["max_tokens"] = st.slider("Maximum answer length (tokens)", 200, 2000, 800, 50, key="maxtok")
                if st.button("Test connection", key="test_conn"):
                    if not llm_ready(cfg):
                        st.warning("Enter an endpoint, model and API key first.")
                    else:
                        try:
                            reply = complete(cfg, "Reply with the single word: ready", "Status check", 10)
                            st.success(f"Connected. Model replied: {reply[:40]}")
                        except LLMError as exc:
                            st.error(str(exc))
            else:
                st.caption("Answers are built from the most relevant sentences. Choose a provider for written answers.")
            S["style"] = st.selectbox("Answer style", list(STYLES), key="style")
            S["rewrite"] = st.checkbox("Resolve follow-up questions using chat history", value=True, key="rewrite")
        S["cfg"] = cfg

        with st.expander("Retrieval", expanded=False):
            S["top_k"] = st.slider("Passages per question", 3, 12, 6, key="topk")
            S["size"] = st.slider("Passage length (characters)", 400, 2000, 900, 50, key="size")
            S["overlap"] = st.slider("Overlap (characters)", 0, 400, 150, 10, key="overlap")
            S["diversity"] = st.slider(
                "Diversity", 0.0, 1.0, 0.3, 0.05, key="div", help="Higher values avoid near-duplicate passages."
            )
            use_dense = False
            S["embedder"] = None
            S["sem_weight"] = 1.0
            if DENSE_AVAILABLE:
                use_dense = st.checkbox("Semantic matching (embeddings)", value=False, key="dense")
                if use_dense:
                    label = st.selectbox("Embedding model", list(EMBEDDERS), key="embedder_label")
                    S["embedder"] = EMBEDDERS[label]
                    S["sem_weight"] = st.slider("Semantic weight", 0.0, 2.0, 1.0, 0.1, key="semw")
            else:
                st.caption("Install sentence-transformers to enable semantic matching.")
            S["use_dense"] = use_dense

        if ss.docs:
            with st.expander("Search scope", expanded=False):
                st.multiselect(
                    "Documents to search",
                    options=list(ss.docs),
                    format_func=lambda d: ss.docs[d]["name"],
                    key="scope",
                    label_visibility="collapsed",
                )
        st.caption("Documents stay in this session. Passages are sent to the selected provider only when an answer is written.")
    return S


def sync_index(S: dict) -> None:
    ss = st.session_state
    if not ss.docs:
        ss.index, ss.index_sig = None, None
        return
    sig = (tuple(ss.docs), S["size"], S["overlap"], S["embedder"] if S["use_dense"] else None)
    if sig == ss.index_sig and ss.index is not None:
        return
    with st.spinner("Indexing documents"):
        chunks = build_chunks(ss.docs, S["size"], S["overlap"])
        try:
            ss.index = RagIndex(chunks, sig[3])
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Semantic matching could not start ({exc.__class__.__name__}). Using keyword retrieval only.")
            ss.index = RagIndex(chunks, None)
        ss.index_sig = sig


# --------------------------------------------------------------------------- #
# Turn execution and display
# --------------------------------------------------------------------------- #


def render_turn(msg: dict, *, latest: bool, title: bool = True) -> None:
    if title:
        st.markdown(f'<div class="turn-q">{esc(msg["q"])}</div>', unsafe_allow_html=True)
    left, right = st.columns([5, 3], gap="large")
    with left:
        with st.container(key=f"answer_{msg['id']}"):
            st.markdown(render_cites(msg["answer"]), unsafe_allow_html=True)
        st.markdown(meta_html(msg), unsafe_allow_html=True)
        if msg.get("error"):
            st.warning(msg["error"])
        if latest and msg["hits"] and msg["mode"] == "search":
            if st.button("Search with more passages", key=f"more_{msg['id']}"):
                st.session_state.job = {"q": msg["q"], "k": min(len(msg["hits"]) + 4, 16)}
                st.rerun()
    with right:
        st.markdown(evidence_html(msg["hits"], msg["cited"], query_terms(msg["effective_q"])), unsafe_allow_html=True)


def run_turn(job: dict, S: dict) -> None:
    ss = st.session_state
    index: RagIndex = ss.index
    cfg = S["cfg"]
    live = llm_ready(cfg)
    question = job["q"]
    top_k = job.get("k") or S["top_k"]
    allowed = set(ss.scope) or set(ss.docs)
    mid = uuid.uuid4().hex[:8]

    st.markdown(f'<div class="turn-q">{esc(question)}</div>', unsafe_allow_html=True)
    left, right = st.columns([5, 3], gap="large")
    with left:
        with st.container(key=f"answer_{mid}"):
            ans_ph = st.empty()
        meta_ph = st.empty()
        err_ph = st.empty()
    with right:
        rail_ph = st.empty()

    ans_ph.markdown("Searching your documents...")

    t0 = time.perf_counter()
    effective = question
    if ss.messages:
        if live and S["rewrite"]:
            effective = condense_question(cfg, question, ss.messages)
        else:
            effective = heuristic_condense(question, ss.messages)
    broad = bool(BROAD_RE.search(question))
    if broad:
        hits = broad_hits(index, allowed, top_k)
    else:
        hits = search(
            index,
            effective,
            top_k=top_k,
            diversity=S["diversity"],
            allowed=allowed,
            use_dense=S["use_dense"],
            sem_weight=S["sem_weight"],
        )
    evidence = assess_evidence(effective, hits, index, broad)
    t_ret = (time.perf_counter() - t0) * 1000
    terms = query_terms(effective)
    rail_ph.markdown(evidence_html(hits, None, terms), unsafe_allow_html=True)

    answer, error, cited = "", None, []
    t1 = time.perf_counter()
    if not hits:
        answer = "The selected documents do not contain passages that match this question. Try different wording or widen the search scope."
        ans_ph.markdown(answer)
    elif live and evidence != "None":
        history = []
        for m in ss.messages[-3:]:
            if not m.get("error"):
                history += [{"role": "user", "content": m["q"]}, {"role": "assistant", "content": re.sub(r"<[^>]+>", "", m["answer"])}]
        user_msg = f"Context:\n{build_context(hits)}\n\nQuestion: {question}\n\n{STYLES[S['style']]}"
        try:
            for piece in stream_llm(cfg, SYSTEM_PROMPT, history, user_msg):
                answer += piece
                ans_ph.markdown(render_cites(answer) + " \u258d", unsafe_allow_html=True)
            if not answer.strip():
                raise LLMError("The model returned an empty response.")
            cited = cited_numbers(answer, len(hits))
        except LLMError as exc:
            error = f"The model request failed ({exc}). Showing extracted passages instead."
            answer, cited = extractive_answer(index, effective, hits)
    else:
        answer, cited = extractive_answer(index, effective, hits)
    t_gen = (time.perf_counter() - t1) * 1000

    msg = {
        "id": mid,
        "q": question,
        "effective_q": effective,
        "answer": answer,
        "hits": hits,
        "cited": cited if cited else None,
        "evidence": evidence,
        "mode": "overview" if broad else "search",
        "engine": cfg["model"] if live and not error else "Extractive",
        "t_ret": t_ret,
        "t_gen": t_gen,
        "error": error,
    }
    ss.messages.append(msg)
    ss.trace = msg
    ans_ph.markdown(render_cites(answer), unsafe_allow_html=True)
    meta_ph.markdown(meta_html(msg), unsafe_allow_html=True)
    if error:
        err_ph.warning(error)
    rail_ph.markdown(evidence_html(hits, msg["cited"], terms), unsafe_allow_html=True)
    st.rerun()


# --------------------------------------------------------------------------- #
# Views
# --------------------------------------------------------------------------- #


def masthead(S: dict) -> None:
    ss = st.session_state
    n_docs = len(ss.docs)
    n_chunks = len(ss.index.chunks) if ss.index else 0
    live = llm_ready(S["cfg"])
    left = f"<b>{n_docs}</b> document{'s' if n_docs != 1 else ''} indexed, <b>{n_chunks}</b> passages" if n_docs else "No documents yet"
    right = f"Model: <b>{esc(S['cfg']['model'])}</b>" if live else "Mode: <b>extractive</b> (no model connected)"
    st.markdown(
        f'<div class="masthead"><div><div class="brand">{APP_NAME}</div>'
        f'<div class="tagline">Ask questions of your documents. Every answer shows the passages behind it.</div></div>'
        f'<div class="status">{left}<br>{right}</div></div>',
        unsafe_allow_html=True,
    )


def onboarding() -> None:
    cols = st.columns(3, gap="medium")
    steps = [
        ("1", "Add documents", "Upload PDF, Word, text or CSV files from the sidebar, or paste text. Nothing is stored after you close the session."),
        ("2", "Choose how answers are written", "Connect a model for written answers with citations, or stay in extractive mode, which needs no key."),
        ("3", "Ask and verify", "Each answer links to the exact passages it used, with your key terms highlighted so you can check them."),
    ]
    for col, (n, t, d) in zip(cols, steps):
        col.markdown(
            f'<div class="step"><div class="step-n">{n}</div><div class="step-t">{t}</div><div class="step-d">{d}</div></div>',
            unsafe_allow_html=True,
        )
    st.write("")
    if st.button("Try it with a sample document", type="primary", key="sample_main"):
        add_document(SAMPLE_NAME, SAMPLE_TEXT.encode(), [(None, clean_text(SAMPLE_TEXT))])
        st.rerun()


def starters() -> None:
    ss = st.session_state
    terms = ss.index.top_terms(6) if ss.index else []
    prompts = ["Summarize the main points"]
    if len(terms) >= 1:
        prompts.append(f"What does the material say about {terms[0]}?")
    if len(terms) >= 3:
        prompts.append(f"Explain {terms[2]} in simple terms")
    st.markdown('<div class="hint">Suggested questions, based on your documents</div>', unsafe_allow_html=True)
    cols = st.columns(len(prompts))
    for i, (col, p) in enumerate(zip(cols, prompts)):
        if col.button(p, key=f"starter_{i}"):
            ss.job = {"q": p, "k": None}
            st.rerun()


def tab_ask(S: dict) -> None:
    ss = st.session_state
    ready = bool(ss.index and ss.index.chunks and ss.scope)
    with st.form("ask_form", clear_on_submit=True):
        c1, c2 = st.columns([6, 1], gap="small")
        q = c1.text_input(
            "Question",
            placeholder="Ask a question about your documents" if ready else "Add a document to begin",
            label_visibility="collapsed",
            disabled=not ready,
        )
        go = c2.form_submit_button("Ask", type="primary", disabled=not ready)
    job = ss.pop("job", None)
    if go and q.strip():
        job = {"q": q.strip(), "k": None}
    if job and ready:
        run_turn(job, S)
        return
    if not ss.docs:
        onboarding()
        return
    if not ss.messages:
        starters()
        return
    render_turn(ss.messages[-1], latest=True)
    older = ss.messages[:-1]
    if older:
        st.markdown('<div class="section-h">Earlier questions</div>', unsafe_allow_html=True)
        for m in reversed(older):
            label = m["q"] if len(m["q"]) < 90 else m["q"][:87] + "..."
            with st.expander(label):
                render_turn(m, latest=False, title=False)
    st.write("")
    c1, c2, _ = st.columns([1, 1, 4])
    c1.download_button(
        "Export session", export_markdown(ss.messages), file_name="passage_session.md", mime="text/markdown", key="export"
    )
    if c2.button("Clear questions", key="clear_msgs"):
        ss.messages, ss.trace = [], None
        st.rerun()


def tab_library() -> None:
    ss = st.session_state
    if not ss.docs or not ss.index:
        st.markdown('<div class="hint">Your library is empty. Add files from the sidebar.</div>', unsafe_allow_html=True)
        return
    lengths = [len(c.text) for c in ss.index.chunks]
    total_chars = sum(d["chars"] for d in ss.docs.values())
    m = st.columns(4)
    m[0].metric("Documents", len(ss.docs))
    m[1].metric("Passages", len(ss.index.chunks))
    m[2].metric("Characters", f"{total_chars:,}")
    m[3].metric("Average passage", f"{int(np.mean(lengths)) if lengths else 0} chars")

    st.markdown('<div class="section-h">Documents</div>', unsafe_allow_html=True)
    head = st.columns([4, 1, 1, 1, 1, 1])
    for col, label in zip(head, ["Name", "Type", "Pages", "Passages", "Size", ""]):
        col.caption(label)
    for d in list(ss.docs.values()):
        row = st.columns([4, 1, 1, 1, 1, 1])
        row[0].write(d["name"])
        row[1].write(d["type"].upper())
        row[2].write(d["n_pages"] or "-")
        row[3].write(d["n_chunks"])
        row[4].write(f"{d['size'] / 1024:.0f} KB")
        if row[5].button("Remove", key=f"rm_{d['id']}"):
            ss.remove_id = d["id"]
            st.rerun()

    st.markdown('<div class="section-h">Passage length distribution</div>', unsafe_allow_html=True)
    counts, edges = np.histogram(lengths, bins=min(12, max(3, len(set(lengths)))))
    st.bar_chart(pd.DataFrame({"passages": counts}, index=[f"{int(e)}" for e in edges[:-1]]))

    st.markdown('<div class="section-h">Browse passages</div>', unsafe_allow_html=True)
    labels = {f"{d['name']} ({d['id'][:4]})": d["id"] for d in ss.docs.values()}
    pick = labels[st.selectbox("Document", list(labels), key="browse_doc")]
    rows = [
        {"Passage": c.order + 1, "Page": c.page, "Characters": len(c.text), "Text": c.text}
        for c in ss.index.chunks
        if c.doc_id == pick
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def tab_inspector() -> None:
    t = st.session_state.trace
    if not t:
        st.markdown('<div class="hint">Ask a question to see how its passages were found and ranked.</div>', unsafe_allow_html=True)
        return
    m = st.columns(4)
    m[0].metric("Retrieval", f"{t['t_ret']:.0f} ms")
    m[1].metric("Generation", f"{t['t_gen']:.0f} ms")
    m[2].metric("Evidence", t["evidence"])
    m[3].metric("Mode", "Overview sampling" if t["mode"] == "overview" else "Hybrid search")
    st.markdown('<div class="section-h">Query</div>', unsafe_allow_html=True)
    st.write(f"Asked: {t['q']}")
    if t["effective_q"] != t["q"]:
        st.write(f"Used for search: {t['effective_q']}")
    st.code(", ".join(tokenize(t["effective_q"])) or "(no searchable terms)", language=None)
    st.markdown('<div class="section-h">Ranked passages</div>', unsafe_allow_html=True)
    rows = []
    for n, h in enumerate(t["hits"], start=1):
        c = h.chunk
        rows.append(
            {
                "Source": n,
                "Document": c.doc_name,
                "Page": c.page,
                "Relevance": (h.rel or 0.0),
                "BM25": round(h.bm25, 3),
                "TF-IDF": round(h.tfidf, 3),
                "Semantic": None if h.dense is None else round(h.dense, 3),
                "Cited": n in (t["cited"] or []),
                "Preview": c.text[:140],
            }
        )
    if rows:
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            column_config={
                "Relevance": st.column_config.ProgressColumn("Relevance", min_value=0.0, max_value=1.0, format="%.2f"),
            },
        )
    else:
        st.write("No passages were retrieved.")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main() -> None:
    st.set_page_config(page_title=f"{APP_NAME} - document question answering", page_icon=None, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    handle_removals()
    S = sidebar()
    sync_index(S)
    masthead(S)
    t_ask, t_lib, t_ins = st.tabs(["Ask", "Library", "Retrieval inspector"])
    with t_ask:
        tab_ask(S)
    with t_lib:
        tab_library()
    with t_ins:
        tab_inspector()


if __name__ == "__main__":
    main()
