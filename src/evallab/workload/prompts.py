"""Prompt template loading, hashing and rendering.

Templates are plain files under ``prompts/`` with a system part and a user part separated by a
line containing only ``=== USER ===``. ``string.Template`` substitution is used (not
``str.format``) so braces in JSON examples need no escaping.

Retrieved passages are wrapped in ``<source>`` tags; any closing tag inside passage text is
neutralized so a document cannot "close" its own boundary and smuggle instructions outside it.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from string import Template

from evallab.domain.models import Example, Passage, Task
from evallab.domain.text import split_sentences

SEPARATOR = "\n=== USER ===\n"
_NAME = re.compile(r"^[a-z0-9_]+$")


class PromptError(ValueError):
    pass


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    system: Template
    user: Template
    sha256: str


def load_template(prompts_dir: Path, name: str) -> PromptTemplate:
    if not _NAME.match(name):  # template names come from config files; keep them path-safe
        raise PromptError(f"invalid prompt template name {name!r}")
    path = prompts_dir / f"{name}.txt"
    if not path.is_file():
        raise PromptError(f"prompt template not found: prompts/{name}.txt")
    raw = path.read_text(encoding="utf-8")
    if SEPARATOR not in raw:
        raise PromptError(f"prompts/{name}.txt must contain a line '=== USER ==='")
    system, user = raw.split(SEPARATOR, 1)
    return PromptTemplate(
        name=name,
        system=Template(system.strip()),
        user=Template(user.strip()),
        sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
    )


def render_sources(passages: list[Passage], max_chars: int) -> str:
    blocks = []
    used = 0
    for p in passages:
        text = p.text.replace("</source", "&lt;/source")
        attrs = f'id="{p.id}" title="{p.title}" status="{p.status}"'
        if p.effective_date:
            attrs += f' effective="{p.effective_date.isoformat()}"'
        block = f"<source {attrs}>\n{text}\n</source>"
        if used + len(block) > max_chars:
            break  # context bound: drop lowest-ranked passages rather than truncating mid-text
        blocks.append(block)
        used += len(block)
    return "\n".join(blocks) if blocks else "(no sources retrieved)"


def _gold_sentence(example: Example, passages: dict[str, Passage]) -> str:
    for pid in example.gold_source_ids:
        for sentence in split_sentences(passages[pid].text):
            if any(a.lower() in sentence.lower() for a in example.accepted_answers):
                return sentence
    raise PromptError(f"exemplar {example.id} has no gold sentence containing its answer")


def render_exemplars(exemplars: list[Example], passages: dict[str, Passage]) -> str:
    """Render train-split exemplars with their gold outputs (few-shot block)."""
    if not exemplars:
        return "(none)"
    lines = []
    for ex in exemplars:
        if ex.task is Task.QA:
            if ex.gold_source_ids:
                out = {
                    "answer": _gold_sentence(ex, passages),
                    "abstain": False,
                    "citations": list(ex.gold_source_ids),
                }
            else:
                out = {"answer": None, "abstain": True, "citations": []}
            lines.append(f"Question: {ex.input}\nOutput: {json.dumps(out)}")
        else:
            lines.append(f"Ticket:\n{ex.input}\nOutput: {json.dumps(ex.expected_fields)}")
    return "\n\n".join(lines)


def render(template: PromptTemplate, **values: str) -> tuple[str, str]:
    """Return (system, user) text. Unused values are ignored; unknown placeholders raise."""
    try:
        return template.system.substitute(**values), template.user.substitute(**values)
    except (KeyError, ValueError) as exc:
        raise PromptError(f"template {template.name} has an unknown or malformed placeholder: {exc}") from exc
