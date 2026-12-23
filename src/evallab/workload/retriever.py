"""Okapi BM25 retriever over the knowledge base (title + text).

Pure Python on purpose: the KB is tiny, results must be bit-for-bit reproducible, and ``top_k``
is a comparison axis. Ties are broken by passage id so ordering never depends on dict order.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from evallab.domain.models import Passage
from evallab.domain.text import content_tokens


@dataclass(frozen=True)
class ScoredPassage:
    passage: Passage
    score: float


class BM25Retriever:
    def __init__(self, passages: tuple[Passage, ...], *, k1: float = 1.5, b: float = 0.75) -> None:
        if not passages:
            raise ValueError("cannot build a retriever over an empty knowledge base")
        self._passages = passages
        self._k1, self._b = k1, b
        self._docs = [Counter(content_tokens(f"{p.title} {p.text}")) for p in passages]
        self._lengths = [sum(d.values()) for d in self._docs]
        self._avg_len = sum(self._lengths) / len(self._lengths)
        df: Counter[str] = Counter()
        for doc in self._docs:
            df.update(doc.keys())
        n = len(passages)
        # BM25+ style idf floor at 0 avoids negative weights for very common terms.
        self._idf = {t: max(0.0, math.log((n - f + 0.5) / (f + 0.5) + 1.0)) for t, f in df.items()}

    def search(self, query: str, top_k: int) -> list[ScoredPassage]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        terms = content_tokens(query)
        scored = []
        for passage, doc, length in zip(self._passages, self._docs, self._lengths, strict=True):
            score = 0.0
            for term in terms:
                tf = doc.get(term, 0)
                if tf:
                    denom = tf + self._k1 * (1 - self._b + self._b * length / self._avg_len)
                    score += self._idf.get(term, 0.0) * tf * (self._k1 + 1) / denom
            scored.append(ScoredPassage(passage, round(score, 9)))
        scored.sort(key=lambda s: (-s.score, s.passage.id))
        return scored[:top_k]
