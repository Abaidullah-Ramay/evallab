"""Text normalization and tokenization shared by scorers, the retriever and the fixture model.

Kept deliberately simple and auditable: every metric that depends on it can be reproduced
by hand from the rules below.
"""

from __future__ import annotations

import re
import unicodedata

_PUNCT = re.compile(r"[^\w\s%$.-]")
_SPACES = re.compile(r"\s+")
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "will",
        "may",
        "might",
        "must",
        "i",
        "you",
        "we",
        "they",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "my",
        "our",
        "your",
        "their",
        "me",
        "us",
        "them",
        "there",
        "here",
        "than",
        "then",
        "so",
        "not",
        "no",
        "yes",
        "about",
        "into",
        "over",
        "under",
        "again",
        "any",
        "all",
        "each",
        "per",
        "via",
        "up",
        "down",
        "out",
        "off",
        "just",
        "also",
        "only",
        "own",
        "same",
        "such",
        "too",
        "very",
        "s",
        "t",
        "has",
        "have",
        "had",
        "having",
        "quillstone",
        "please",
        "tell",
        "know",
        "want",
        "need",
        "get",
    ]
)


def normalize_answer(text: str) -> str:
    """Lowercase, strip accents/punctuation/articles and collapse whitespace.

    Periods and hyphens inside tokens are preserved ("99.9", "e-mail") but trailing sentence
    punctuation is removed, so "30 days." and "30 days" normalize identically.
    """
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = _PUNCT.sub(" ", text)
    text = re.sub(r"(?<!\d)[.](?!\d)|[.](?=\s|$)", " ", text)
    text = _ARTICLES.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def answer_matches(prediction: str, accepted: tuple[str, ...] | list[str]) -> bool:
    """True if any accepted answer equals, or appears as a whole phrase inside, the prediction.

    Containment (rather than strict equality) is intentional: grounded answers are usually full
    sentences. Whole-phrase matching prevents "3" matching "30".
    """
    pred = f" {normalize_answer(prediction)} "
    for alias in accepted:
        norm = normalize_answer(alias)
        if norm and f" {norm} " in pred:
            return True
    return False


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with a crude plural/possessive strip."""
    tokens = []
    for tok in _TOKEN.findall(text.lower()):
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text.strip())
    return [p.strip() for p in parts if p.strip()]
