"""Token counts to money. Amounts are kept as integer micro-dollars so Redis counters stay exact."""

from __future__ import annotations

from tollgate.config import Price
from tollgate.schemas import Usage

MICRO = 1_000_000


def cost_micro_usd(prices: dict[str, Price], model: str, usage: Usage) -> int:
    """Cost of one call in micro-dollars. A model without a price costs 0 (e.g. a self-hosted one)."""
    price = prices.get(model)
    if price is None:
        return 0
    # price is USD per 1M tokens, so USD per token * 1e6 micro = price per token in micro-dollars
    micro = usage.prompt_tokens * price.input + usage.completion_tokens * price.output
    return int(round(micro))


def worst_case_micro_usd(prices: dict[str, Price], models: list[str], prompt_tokens: int, output_cap: int) -> int:
    """Upper bound across every model the request might fall back to."""
    usage = Usage(prompt_tokens=prompt_tokens, completion_tokens=output_cap)
    return max((cost_micro_usd(prices, m, usage) for m in models), default=0)


def to_usd(micro: int) -> float:
    return micro / MICRO
