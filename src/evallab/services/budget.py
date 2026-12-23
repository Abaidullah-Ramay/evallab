"""Per-run spend guard for live provider calls.

Before each call we *reserve* a worst-case cost (estimated input tokens + the full
``max_tokens`` output at list price). If the reservation would push the run past its budget
the call is not made. After the call the reservation is replaced by the measured cost. This
keeps concurrent workers from overshooting the budget together.

Input tokens are estimated at 3 characters per token, which over-estimates typical English
text, so the guard errs on the side of stopping early.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from evallab.adapters.base import ModelAdapter, ModelCall, ModelRequest
from evallab.services.registry import PriceTable

CHARS_PER_TOKEN_ESTIMATE = 3


@dataclass
class Reservation:
    amount: float


class BudgetGuard:
    def __init__(self, limit_usd: float, pricing: PriceTable) -> None:
        self.limit_usd = limit_usd
        self._pricing = pricing
        self._committed = 0.0
        self._reserved = 0.0
        self._lock = threading.Lock()

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self._committed

    def reserve(self, model: str, prompt_chars: int, max_tokens: int) -> Reservation | None:
        worst = self._pricing.cost(model, prompt_chars // CHARS_PER_TOKEN_ESTIMATE + 1, max_tokens)
        if worst is None:
            return None  # unknown price: refuse rather than spend blind (runner checks up front too)
        with self._lock:
            if self._committed + self._reserved + worst > self.limit_usd:
                return None
            self._reserved += worst
        return Reservation(worst)

    def settle(self, reservation: Reservation, actual_usd: float | None) -> None:
        with self._lock:
            self._reserved -= reservation.amount
            # Unknown actual cost (e.g. error without usage): keep the worst case as spent.
            self._committed += reservation.amount if actual_usd is None else actual_usd


class BudgetedAdapter:
    """Wraps a live adapter so every call is gated by the run's ``BudgetGuard``."""

    def __init__(self, inner: ModelAdapter, guard: BudgetGuard, model: str, pricing: PriceTable) -> None:
        self._inner = inner
        self._guard = guard
        self._model = model
        self._pricing = pricing
        self.provider = inner.provider
        self.latency_kind = inner.latency_kind

    def generate(self, request: ModelRequest) -> ModelCall:
        reservation = self._guard.reserve(
            self._model, len(request.system) + len(request.user), request.max_tokens
        )
        if reservation is None:
            return ModelCall(
                text=None,
                latency_ms=0.0,
                error_type="budget_exceeded",
                error_message=f"run budget of ${self._guard.limit_usd:.2f} reached; call skipped",
            )
        call = self._inner.generate(request)
        self._guard.settle(
            reservation,
            self._pricing.cost(call.served_model or self._model, call.input_tokens, call.output_tokens),
        )
        return call
