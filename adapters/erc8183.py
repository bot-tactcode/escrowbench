"""Offline ERC-8183 mapping stub for v0.2.

ERC-8183 evaluators call complete() or reject(). This module only maps an
escrowbench VerdictResult onto those two outcomes. It never talks to a chain.
INDETERMINATE is left unmapped so a v0.2 adapter can expire or escalate
instead of forcing a binary settlement.
"""

from __future__ import annotations

from escrowbench.models import VerdictResult


def map_verdict_to_erc8183(result: VerdictResult) -> str | None:
    if result.status != "VERDICT":
        return None
    if result.payout_bps >= 10000:
        return "complete"
    return "reject"
