"""The miniature LLM workload under evaluation: retrieve → render prompt → call model.

The pipeline only produces raw output plus timing spans; scoring happens in the runner so the
same scorers apply to every adapter.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from evallab.adapters.base import ModelAdapter, ModelCall, ModelRequest
from evallab.data.registry import Dataset
from evallab.domain.models import Example, Passage, PipelineConfig, Span, Task, output_json_schema
from evallab.workload.prompts import PromptTemplate, render, render_exemplars, render_sources
from evallab.workload.retriever import BM25Retriever


@dataclass(frozen=True)
class PipelineOutcome:
    retrieved_ids: list[str]
    call: ModelCall
    spans: list[Span]


class Pipeline:
    def __init__(
        self,
        config: PipelineConfig,
        dataset: Dataset,
        templates: dict[str, PromptTemplate],
        adapter: ModelAdapter,
        *,
        max_context_chars: int,
    ) -> None:
        self.config = config
        self.dataset = dataset
        self.adapter = adapter
        self._max_context_chars = max_context_chars
        self._retriever = BM25Retriever(dataset.passages)
        self._qa_template = templates[config.prompt.qa_template]
        self._ex_template = templates[config.prompt.extraction_template]
        exemplars = [dataset.example_by_id(i) for i in config.prompt.few_shot_ids]
        resolved = [e for e in exemplars if e is not None]
        self._qa_exemplars = render_exemplars(
            [e for e in resolved if e.task is Task.QA], dataset.passage_by_id
        )
        self._ex_exemplars = render_exemplars(
            [e for e in resolved if e.task is Task.EXTRACTION], dataset.passage_by_id
        )

    def run_example(self, example: Example) -> PipelineOutcome:
        spans: list[Span] = []
        passages: tuple[Passage, ...] = ()
        if example.task is Task.QA:
            t0 = time.perf_counter()
            hits = self._retriever.search(example.input, self.config.retrieval.top_k)
            passages = tuple(h.passage for h in hits)
            spans.append(
                Span(
                    name="retrieve",
                    duration_ms=(time.perf_counter() - t0) * 1000,
                    attrs={"top_k": self.config.retrieval.top_k, "ids": ",".join(p.id for p in passages)},
                )
            )
            system, user = render(
                self._qa_template,
                question=example.input,
                sources=render_sources(list(passages), self._max_context_chars),
                exemplars=self._qa_exemplars,
            )
        else:
            system, user = render(
                self._ex_template,
                ticket=example.input[: self._max_context_chars],
                exemplars=self._ex_exemplars,
            )
        request = ModelRequest(
            task=example.task,
            example_input=example.input,
            passages=passages,
            system=system,
            user=user,
            output_schema=output_json_schema(example.task) if self.config.model.structured_output else None,
            max_tokens=self.config.model.max_tokens,
        )
        call = self.adapter.generate(request)
        spans.append(
            Span(
                name="model_call",
                duration_ms=call.latency_ms,
                attrs={
                    "provider": self.adapter.provider,
                    "latency_kind": self.adapter.latency_kind,
                    "served_model": call.served_model,
                    "stop_reason": call.stop_reason,
                    "input_tokens": call.input_tokens,
                    "output_tokens": call.output_tokens,
                    "error_type": call.error_type,
                },
            )
        )
        return PipelineOutcome(retrieved_ids=[p.id for p in passages], call=call, spans=spans)
