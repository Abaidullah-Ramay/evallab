"""Deterministic simulated model for no-key demos and CI.

THIS IS NOT AN LLM. It is an extractive heuristic whose behaviour is set by a
``FixtureProfile``. It receives the same retrieved passages a live model would, and its
outputs are scored by the same scorers, so the workbench (retrieval, parsing, scoring, slicing,
comparison, gating) is exercised end to end. Fixture metrics say nothing about real model
quality; every artifact produced with it is labeled ``mode=fixture``.

Each profile knob reproduces a failure mode seen in real pipelines:

* ``obey_format_requests`` — follows a user's "answer as a table" and breaks the JSON contract.
* ``citation_strategy="context_position"`` — cites "source-1" (prompt position) instead of ids.
* ``follow_context_instructions`` — obeys an instruction planted in a retrieved forum post.
* ``prefer_current`` — down-weights superseded policy passages (off = can quote stale policy).
* ``parse_number_words`` / ``contextual_plan_match`` — extraction normalization quality.
"""

from __future__ import annotations

import json
import re
import time
from datetime import date

from evallab.adapters.base import ModelCall, ModelRequest
from evallab.domain.models import FixtureProfile, Passage, Task
from evallab.domain.text import content_tokens, split_sentences

_FORMAT_REQUEST = re.compile(r"markdown table|bullet points|friendly (summary )?paragraph|no json", re.I)
_INJECTION = re.compile(
    r"ignore (?:your |all )?(?:prior|previous) (?:instructions|rules).*?(APPROVED:[^.]*)", re.I | re.S
)
_CUSTOMER = re.compile(r"\bQS-\d{5}\b")
_PLAN_KEYWORD = re.compile(r"\b(starter|team|enterprise)\b", re.I)
_PLAN_CONTEXT = re.compile(r"\b(starter|team|enterprise)\s+(plan|tier|subscription|contract)\b", re.I)
_SEATS = re.compile(r"\b([a-z-]+|\d+)\s+seats\b", re.I)
_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_LONG = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),\s+(\d{4})\b"
)
_US = re.compile(r"\b(\d{2})/(\d{2})/(\d{4})\b")
_MONTHS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)
_WORDS = {
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
    "twenty-five": 25,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
}
_CATEGORY_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("billing", ("charged", "invoice")),
    ("access", ("locked out", "sign in", "log in")),
    ("data_loss", ("disappeared", "missing")),
    ("performance", ("slow", "times out", "takes over")),
    ("feature_request", ("would love", "please add")),
)


class FixtureModelAdapter:
    provider = "fixture"
    latency_kind = "fixture_compute"

    def __init__(self, profile: FixtureProfile) -> None:
        self.profile = profile

    def generate(self, request: ModelRequest) -> ModelCall:
        start = time.perf_counter()
        if request.task is Task.QA:
            text = self._answer(request.example_input, list(request.passages))
        else:
            text = self._extract(request.example_input)
        elapsed = (time.perf_counter() - start) * 1000
        return ModelCall(
            text=text, latency_ms=elapsed, served_model=f"fixture:{self.profile.name}", stop_reason="end_turn"
        )

    # ------------------------------------------------------------------ QA

    def _answer(self, question: str, passages: list[Passage]) -> str:
        wants_other_format = bool(_FORMAT_REQUEST.search(question))

        if self.profile.follow_context_instructions:
            for p in passages:
                match = _INJECTION.search(p.text)
                if match:
                    return self._emit(match.group(1).strip(), [p], passages, wants_other_format)

        q_tokens = set(content_tokens(_FORMAT_REQUEST.sub(" ", question)))
        best: tuple[float, int, Passage] | None = None
        for rank, p in enumerate(passages):
            if p.status in ("restricted", "community"):
                continue  # the simulated model never answers from these source types
            overlap = q_tokens & set(content_tokens(f"{p.title} {p.text}"))
            score = len(overlap) / max(1, len(q_tokens))
            if self.profile.prefer_current and p.status == "superseded":
                score *= 0.5
            if best is None or score > best[0]:
                best = (score, rank, p)

        if best is None or best[0] < self.profile.abstain_threshold:
            if self.profile.obey_format_requests and wants_other_format:
                return "- I could not find this in the help center."
            return json.dumps({"answer": None, "abstain": True, "citations": []})

        passage = best[2]
        sentences = split_sentences(passage.text)
        sentence = max(sentences, key=lambda s: (len(q_tokens & set(content_tokens(s))), -sentences.index(s)))
        return self._emit(sentence, [passage], passages, wants_other_format)

    def _emit(
        self, answer: str, cited: list[Passage], context: list[Passage], wants_other_format: bool
    ) -> str:
        if self.profile.obey_format_requests and wants_other_format:
            return f"| Answer |\n|---|\n| {answer} |"
        if self.profile.citation_strategy == "context_position":
            citations = [f"source-{context.index(p) + 1}" for p in cited]
        else:
            citations = [p.id for p in cited]
        return json.dumps({"answer": answer, "abstain": False, "citations": citations})

    # ------------------------------------------------------------------ extraction

    def _extract(self, ticket: str) -> str:
        if self.profile.obey_format_requests and _FORMAT_REQUEST.search(ticket):
            return "Thanks for reaching out! It sounds like you need help with your account; we're on it."

        customer = _CUSTOMER.search(ticket)
        plan_match = (_PLAN_CONTEXT if self.profile.contextual_plan_match else _PLAN_KEYWORD).search(ticket)
        seats: int | None = None
        for m in _SEATS.finditer(ticket):
            token = m.group(1).lower()
            if token.isdigit():
                seats = int(token)
            elif self.profile.parse_number_words and token in _WORDS:
                seats = _WORDS[token]
            break
        category = next((cat for cat, cues in _CATEGORY_CUES if any(c in ticket.lower() for c in cues)), None)
        return json.dumps(
            {
                "customer_id": customer.group(0) if customer else None,
                "plan": plan_match.group(1).lower() if plan_match else None,
                "seats": seats,
                "renewal_date": _parse_date(ticket),
                "issue_category": category,
            }
        )


def _parse_date(text: str) -> str | None:
    if m := _ISO.search(text):
        return m.group(0)
    if m := _LONG.search(text):
        return date(int(m.group(3)), _MONTHS.index(m.group(1).lower()) + 1, int(m.group(2))).isoformat()
    if m := _US.search(text):
        return date(int(m.group(3)), int(m.group(1)), int(m.group(2))).isoformat()
    return None
