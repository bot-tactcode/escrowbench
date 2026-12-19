"""Hard spend cap for paid evaluators."""

from __future__ import annotations


class SpendCapExceeded(RuntimeError):
    pass


class SpendCap:
    def __init__(self, max_cost_usd: float) -> None:
        if max_cost_usd < 0:
            raise ValueError("max_cost_usd must be >= 0")
        self.max_cost_usd = float(max_cost_usd)
        self.spent_usd = 0.0

    def remaining(self) -> float:
        return max(0.0, self.max_cost_usd - self.spent_usd)

    def can_afford(self, estimated_cost_usd: float) -> bool:
        return (self.spent_usd + max(0.0, estimated_cost_usd)) <= self.max_cost_usd + 1e-12

    def reserve_or_halt(self, estimated_cost_usd: float) -> None:
        if not self.can_afford(estimated_cost_usd):
            raise SpendCapExceeded(
                f"spend cap ${self.max_cost_usd:.4f} would be exceeded "
                f"(spent ${self.spent_usd:.4f}, next estimate ${estimated_cost_usd:.4f})"
            )

    def add(self, actual_cost_usd: float) -> None:
        self.spent_usd += max(0.0, float(actual_cost_usd))
        if self.spent_usd - self.max_cost_usd > 1e-9:
            raise SpendCapExceeded(
                f"spend cap ${self.max_cost_usd:.4f} exceeded after charge "
                f"(spent ${self.spent_usd:.4f})"
            )
