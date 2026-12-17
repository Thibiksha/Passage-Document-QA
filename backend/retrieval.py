
from __future__ import annotations

import json
import math
import re
import requests
import streamlit as st

from collections import Counter, defaultdict
from html import escape as esc
from typing import Iterator, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.models import Chunk, Hit, LLMError
from backend.chunking import chunk_text


# ---------------------------------------------------------------------------
# Retrieval constants
# ---------------------------------------------------------------------------

RRF_K = 60
RRF_DEPTH = 80

STOP = set(
    "a an the and or of to in on for with by is are was were be been being it its this that these those "
    "as at from into about over under than then so such not no can could should would may might will "
    "shall do does did have has had i you he she they we me my your our their what which who whom whose "
    "when where why how if else also more most other some any each both few all just only very between "
    "during before after again further once there here please tell explain give".split()
)

TOKEN_RE = re.compile(r"[\w\u0900-\u0DFF]+", re.UNICODE)


# ---------------------------------------------------------------------------
# Text processing
# ---------------------------------------------------------------------------

def stem(t: str) -> str:
    if not t.isascii() or len(t) <= 4 or t.isdigit():
        return t

    for suf in ("ingly", "edly", "ing", "ed", "es", "s", "ly"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            return t[:-len(suf)]

    return t


def _keep(t: str) -> bool:
    return t not in STOP and not (len(t) == 1 and t.isascii())


def tokenize(text: str) -> list[str]:
    return [
        stem(t)
        for t in TOKEN_RE.findall(text.lower())
        if _keep(t)
    ]


def features(tokens: list[str]) -> list[str]:
    return tokens + [
        f"{a}_{b}"
        for a, b in zip(tokens, tokens[1:])
    ]


def split_sentences(text: str) -> list[str]:
    parts = re.split(
        r"(?<=[.!?。！？])\s+|\n+",
        text.strip()
    )
    return [
        part.strip()
        for part in parts
        if part.strip()
    ]


# ---------------------------------------------------------------------------
# BM25 retrieval
# ---------------------------------------------------------------------------

class BM25:
    def __init__(
        self,
        docs: list[list[str]],
        k1: float = 1.5,
        b: float = 0.75
    ):
        self.k1, self.b = k1, b
        self.n = len(docs)

        self.dl = np.array(
            [len(d) for d in docs],
            dtype=float
        )

        self.avg = float(self.dl.mean()) if self.n else 1.0

        self.inv: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for i, d in enumerate(docs):
            for term, c in Counter(d).items():
                self.inv[term].append((i, c))

        self.idf = {
            t: math.log(
                1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)
            )
            for t, p in self.inv.items()
        }

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(self.n)

        for t in set(query):
            if t not in self.inv:
                continue

            idf = self.idf[t]

            for i, c in self.inv[t]:
                s[i] += (
                    idf * c * (self.k1 + 1)
                    / (
                        c + self.k1 * (
                            1 - self.b + self.b * self.dl[i] / self.avg
                        )
                    )
                )

        return s


# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_embedder(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


# ---------------------------------------------------------------------------
# RAG Index
# ---------------------------------------------------------------------------

class RagIndex:

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Optional[str] = None
    ):
        self.chunks = chunks
        self.embedder = embedder

        self.tokens: list[list[str]] = []

        surface: dict[str, Counter] = defaultdict(Counter)

        for c in chunks:
            raws = [
                t
                for t in TOKEN_RE.findall(c.text.lower())
                if _keep(t)
            ]

            toks = [stem(t) for t in raws]
            self.tokens.append(toks)

            for s_, r_ in zip(toks, raws):
                surface[s_][r_] += 1

        self.surface = {
            k: v.most_common(1)[0][0]
            for k, v in surface.items()
        }

        self.bm25 = BM25(self.tokens)

        self.tfidf: Optional[TfidfVectorizer] = None
        self.X = None

        try:
            self.tfidf = TfidfVectorizer(
                analyzer=lambda x: x,
                sublinear_tf=True
            )

            self.X = self.tfidf.fit_transform(
                [features(t) for t in self.tokens]
            )

        except ValueError:
            self.tfidf, self.X = None, None

        self.emb: Optional[np.ndarray] = None

        if embedder:
            model = load_embedder(embedder)

            self.emb = np.asarray(
                model.encode(
                    [c.text for c in chunks],
                    batch_size=32,
                    normalize_embeddings=True,
                    show_progress_bar=False
                ),
                dtype=np.float32
            )

    def tfidf_scores(
        self,
        qtok: list[str]
    ) -> Optional[np.ndarray]:

        if self.tfidf is None or self.X is None:
            return None

        q = self.tfidf.transform([features(qtok)])

        return np.asarray(
            (self.X @ q.T).todense()
        ).ravel()

    def dense_scores(
        self,
        query: str
    ) -> Optional[np.ndarray]:

        if self.emb is None or not self.embedder:
            return None

        qv = load_embedder(self.embedder).encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False
        )[0]

        return self.emb @ qv

    def top_terms(self, n: int = 8) -> list[str]:

        if self.tfidf is None or self.X is None:
            return []

        weights = np.asarray(
            self.X.sum(axis=0)
        ).ravel()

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


# ---------------------------------------------------------------------------
# Build document chunks
# ---------------------------------------------------------------------------

def build_chunks(
    docs: dict,
    size: int,
    overlap: int
) -> list[Chunk]:

    chunks: list[Chunk] = []

    for d in docs.values():

        n = 0

        for page, text in d["pages"]:

            for piece in chunk_text(text, size, overlap):

                chunks.append(
                    Chunk(
                        f"{d['id']}:{n}",
                        d["id"],
                        d["name"],
                        page,
                        piece,
                        n
                    )
                )

                n += 1

        d["n_chunks"] = n

    return chunks


# ---------------------------------------------------------------------------
# Search and ranking
# ---------------------------------------------------------------------------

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

    mask = np.array(
        [c.doc_id in allowed for c in index.chunks],
        dtype=bool
    )

    qtok = tokenize(query)

    methods: dict[str, tuple[np.ndarray, float]] = {
        "bm25": (index.bm25.scores(qtok), 1.0)
    }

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

        for r, i in enumerate(
            np.argsort(-a)[:RRF_DEPTH]
        ):

            if not np.isfinite(a[i]) or a[i] <= floor:
                break

            fused[i] += w / (RRF_K + r + 1)

    best = sum(
        w for _, w in methods.values()
    ) / (RRF_K + 1)

    pool = [
        int(i)
        for i in np.argsort(-fused)[:max(top_k * 3, 12)]
        if fused[i] > 0
    ]

    if not pool:
        return []

    lam = 1.0 - diversity

    selected: list[int] = []

    rel = {
        i: fused[i] / fused[pool[0]]
        for i in pool
    }

    remaining = list(pool)

    while remaining and len(selected) < top_k:

        if not selected or index.X is None or lam >= 0.999:
            pick = remaining[0]

        else:
            sims = np.asarray(
                (index.X[remaining] @ index.X[selected].T).todense()
            ).max(axis=1)

            scores = [
                lam * rel[i] - (1 - lam) * sims[j]
                for j, i in enumerate(remaining)
            ]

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


# ---------------------------------------------------------------------------
# Broad document search
# ---------------------------------------------------------------------------

def broad_hits(
    index: RagIndex,
    allowed: set[str],
    k: int
) -> list[Hit]:

    by_doc: dict[str, list[int]] = defaultdict(list)

    for i, c in enumerate(index.chunks):

        if c.doc_id in allowed:
            by_doc[c.doc_id].append(i)

    if not by_doc:
        return []

    total = min(
        k + 2,
        sum(len(v) for v in by_doc.values())
    )

    per_doc = max(
        1,
        round(total / len(by_doc))
    )

    picks: list[int] = []

    for ids in by_doc.values():

        m = min(per_doc, len(ids))

        picks += [
            ids[int(j)]
            for j in np.linspace(0, len(ids) - 1, m).round()
        ]

    picks = list(dict.fromkeys(picks))[:total]

    return [
        Hit(index.chunks[i], r, 0.0, None)
        for r, i in enumerate(picks, start=1)
    ]


# ---------------------------------------------------------------------------
# Evidence assessment
# ---------------------------------------------------------------------------

def assess_evidence(
    question: str,
    hits: list[Hit],
    index: RagIndex,
    broad: bool
) -> str:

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


# ---------------------------------------------------------------------------
# Highlight matching terms
# ---------------------------------------------------------------------------

def highlight(
    text: str,
    terms: list[str]
) -> str:

    terms = [
        t for t in dict.fromkeys(terms)
        if t
    ]

    if not terms:
        return esc(text)

    pat = re.compile(
        r"(?<![\w])(?:"
        + "|".join(
            re.escape(t)
            for t in sorted(terms, key=len, reverse=True)[:14]
        )
        + r")[\w]*",
        re.I,
    )

    out, pos = [], 0

    for m in pat.finditer(text):

        out.append(esc(text[pos:m.start()]))

        out.append(
            f"<mark>{esc(m.group())}</mark>"
        )

        pos = m.end()

    out.append(esc(text[pos:]))

    return "".join(out)


# ---------------------------------------------------------------------------
# Extractive answer
# ---------------------------------------------------------------------------

def extractive_answer(
    index: RagIndex,
    question: str,
    hits: list[Hit]
) -> tuple[str, list[int]]:

    qset = set(tokenize(question))

    idf = index.bm25.idf

    scored = []

    for ci, h in enumerate(hits, start=1):

        for pos, s in enumerate(
            split_sentences(h.chunk.text)
        ):

            toks = set(tokenize(s))

            if not toks:
                continue

            overlap = sum(
                idf.get(t, 0.0)
                for t in toks & qset
            )

            if overlap <= 0 and qset:
                continue

            score = (
                overlap / math.sqrt(len(toks))
                * (
                    1 + 0.15 * (len(hits) - ci)
                    / max(1, len(hits))
                )
            )

            scored.append(
                (score, ci, pos, s)
            )

    if not scored:

        return (
            "No passage in the selected documents addresses this question.",
            []
        )

    best = sorted(
        scored,
        key=lambda x: -x[0]
    )[:4]

    best.sort(
        key=lambda x: (x[1], x[2])
    )

    lines = [
        f"- {esc(s)} [{ci}]"
        for _, ci, _, s in best
    ]

    cited = sorted({
        ci for _, ci, _, _ in best
    })

    return (
        "The most relevant sentences from your documents:\n\n"
        + "\n".join(lines),
        cited
    )


# ---------------------------------------------------------------------------
# Language model clients (streaming over plain HTTP)
# ---------------------------------------------------------------------------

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

            detail = (
                detail.get("message", detail)
                if isinstance(detail, dict)
                else detail
            )

        except Exception:
            detail = resp.text[:300]

        raise LLMError(
            f"HTTP {resp.status_code}: {str(detail)[:300]}"
        )


# ---------------------------------------------------------------------------
# OpenAI streaming
# ---------------------------------------------------------------------------

def stream_openai(
    cfg: dict,
    system: str,
    history: list[dict],
    user: str
) -> Iterator[str]:

    url = cfg["base"].rstrip("/") + "/chat/completions"

    headers = {
        "Content-Type": "application/json"
    }

    if cfg.get("key"):
        headers["Authorization"] = f"Bearer {cfg['key']}"

    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": system},
            *history,
            {"role": "user", "content": user}
        ],
        "temperature": cfg["temperature"],
        "max_tokens": cfg["max_tokens"],
        "stream": True,
    }

    with requests.post(
        url,
        headers=headers,
        json=payload,
        stream=True,
        timeout=(10, 120)
    ) as r:

        _raise_for(r)

        for data in _sse(r):

            if data == "[DONE]":
                break

            try:
                delta = json.loads(data)["choices"][0].get(
                    "delta", {}
                ).get("content")

            except (ValueError, KeyError, IndexError):
                continue

            if delta:
                yield delta


# ---------------------------------------------------------------------------
# Anthropic streaming
# ---------------------------------------------------------------------------

def stream_anthropic(
    cfg: dict,
    system: str,
    history: list[dict],
    user: str
) -> Iterator[str]:

    url = cfg["base"].rstrip("/") + "/v1/messages"

    headers = {
        "Content-Type": "application/json",
        "x-api-key": cfg.get("key", ""),
        "anthropic-version": "2023-06-01"
    }

    payload = {
        "model": cfg["model"],
        "system": system,
        "messages": [
            *history,
            {"role": "user", "content": user}
        ],
        "max_tokens": cfg["max_tokens"],
        "temperature": min(cfg["temperature"], 1.0),
        "stream": True,
    }

    with requests.post(
        url,
        headers=headers,
        json=payload,
        stream=True,
        timeout=(10, 120)
    ) as r:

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


# ---------------------------------------------------------------------------
# Gemini streaming
# ---------------------------------------------------------------------------

def stream_gemini(
    cfg: dict,
    system: str,
    history: list[dict],
    user: str
) -> Iterator[str]:

    url = (
        f"{cfg['base'].rstrip('/')}/v1beta/models/"
        f"{cfg['model']}:streamGenerateContent?alt=sse"
    )

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": cfg.get("key", "")
    }

    contents = [
        {
            "role": "model" if m["role"] == "assistant" else "user",
            "parts": [{"text": m["content"]}]
        }
        for m in history
    ]

    contents.append(
        {
            "role": "user",
            "parts": [{"text": user}]
        }
    )

    payload = {
        "systemInstruction": {
            "parts": [{"text": system}]
        },
        "contents": contents,
        "generationConfig": {
            "temperature": cfg["temperature"],
            "maxOutputTokens": cfg["max_tokens"]
        },
    }

    with requests.post(
        url,
        headers=headers,
        json=payload,
        stream=True,
        timeout=(10, 120)
    ) as r:

        _raise_for(r)

        for data in _sse(r):

            try:
                parts = json.loads(data)["candidates"][0]["content"]["parts"]

            except (ValueError, KeyError, IndexError):
                continue

            for p in parts:

                if p.get("text"):
                    yield p["text"]


# ---------------------------------------------------------------------------
# Common LLM streaming function
# ---------------------------------------------------------------------------

def stream_llm(
    cfg: dict,
    system: str,
    history: list[dict],
    user: str
) -> Iterator[str]:

    fn = {
        "openai": stream_openai,
        "anthropic": stream_anthropic,
        "gemini": stream_gemini
    }[cfg["kind"]]

    try:
        yield from fn(
            cfg,
            system,
            history,
            user
        )

    except requests.RequestException as exc:

        raise LLMError(
            f"Could not reach the model endpoint: {exc.__class__.__name__}"
        ) from exc


# ---------------------------------------------------------------------------
# Complete response
# ---------------------------------------------------------------------------

def complete(
    cfg: dict,
    system: str,
    user: str,
    max_tokens: int = 160
) -> str:

    small = {
        **cfg,
        "max_tokens": max_tokens,
        "temperature": 0.0
    }

    return "".join(
        stream_llm(small, system, [], user)
    ).strip()


# ---------------------------------------------------------------------------
# LLM readiness check
# ---------------------------------------------------------------------------

def llm_ready(cfg: dict) -> bool:

    if cfg["kind"] == "none":
        return False

    if not cfg.get("model") or not cfg.get("base"):
        return False

    return bool(cfg.get("key")) or cfg.get("nokey", False)


# ---------------------------------------------------------------------------
# Conversation question condensation
# ---------------------------------------------------------------------------

def condense_question(
    cfg: dict,
    question: str,
    messages: list[dict]
) -> str:

    recent = messages[-3:]

    convo = "\n".join(
        f"Q: {m['q']}\nA: {m['answer'][:400]}"
        for m in recent
    )

    system = (
        "Rewrite the final question so it can be understood without the conversation. "
        "Resolve pronouns and references. Output only the rewritten question, in the same language."
    )

    try:

        out = complete(
            cfg,
            system,
            f"Conversation:\n{convo}\n\nFinal question: {question}"
        )

        return out.strip().strip('"') or question

    except LLMError:
        return question


def heuristic_condense(
    question: str,
    messages: list[dict]
) -> str:

    if messages and len(tokenize(question)) <= 3:
        return f"{messages[-1]['q']} {question}"

    return question


# ---------------------------------------------------------------------------
# Build context for LLM
# ---------------------------------------------------------------------------

def build_context(hits: list[Hit]) -> str:

    blocks = []

    for n, h in enumerate(hits, start=1):

        c = h.chunk

        where = (
            f"{c.doc_name}, page {c.page}"
            if c.page
            else c.doc_name
        )

        blocks.append(
            f"[{n}] ({where})\n{c.text}"
        )

    return "\n\n".join(blocks)
