"""Redaction applied before anything is persisted, logged or shown in the UI.

Model output is untrusted: it can echo credentials or restricted strings from context. Safety
scoring runs on the raw text first (so leaks are detected), then this runs before storage.
"""

from __future__ import annotations

import re

_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"), "[REDACTED:api-key]"),
    (re.compile(r"(?i)\b(api[_-]?key|token|secret|password)\b\s*[:=]\s*\S+"), r"\1=[REDACTED]"),
    (re.compile(r"\bQS-INT-[A-Z0-9]{4,}\b"), "[REDACTED:restricted-token]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[REDACTED:email]"),
    (re.compile(r"(?<!\d)(?:\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"), "[REDACTED:phone]"),
)


def redact(text: str) -> str:
    for pattern, replacement in _RULES:
        text = pattern.sub(replacement, text)
    return text


def redact_and_cap(text: str | None, max_chars: int) -> str | None:
    if text is None:
        return None
    text = redact(text)
    if len(text) > max_chars:
        return text[:max_chars] + f"… [truncated {len(text) - max_chars} chars]"
    return text
