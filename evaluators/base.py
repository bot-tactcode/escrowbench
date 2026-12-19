"""Evaluator interface. ERC-8183 adapters can wrap the same VerdictResult."""

from __future__ import annotations

from abc import ABC, abstractmethod

from escrowbench.models import Task, VerdictResult


class Evaluator(ABC):
    name: str = "base"
    estimated_cost_usd: float = 0.0

    @abstractmethod
    def evaluate(self, task: Task) -> VerdictResult:
        """Return a verdict for one labelled task."""
