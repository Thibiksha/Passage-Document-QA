from dataclasses import dataclass
from typing import Optional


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