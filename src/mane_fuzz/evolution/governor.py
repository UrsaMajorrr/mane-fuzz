"""Token, spend, and evaluation budget governor with soft/hard caps."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field


# Approximate blended USD per 1M tokens (input, output) for common models.
DEFAULT_MODEL_PRICING: dict[str, tuple[float, float]] = {
    "mock": (0.0, 0.0),
    "gemini-flash-latest": (0.15, 0.60),
    "gemini-3-flash": (0.15, 0.60),
    "gemini-3-flash-preview": (0.15, 0.60),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = DEFAULT_MODEL_PRICING.get(model, (0.30, 1.20))
    return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0


@dataclass
class BudgetGovernor:
    """Tracks cumulative tokens, USD spend, and episode counts across async workers."""

    max_spend_usd: float = 2.00
    max_evals: int = 120
    soft_cap_ratio: float = 0.85

    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    total_evals: int = 0
    role_costs: dict[str, float] = field(default_factory=dict)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def soft_cap_reached(self) -> bool:
        return (
            self.total_cost_usd >= self.max_spend_usd * self.soft_cap_ratio
            or self.total_evals >= int(self.max_evals * self.soft_cap_ratio)
        )

    @property
    def spend_cap_reached(self) -> bool:
        return self.total_cost_usd >= self.max_spend_usd

    @property
    def hard_cap_reached(self) -> bool:
        return self.spend_cap_reached or self.total_evals >= self.max_evals

    @property
    def stop_reason(self) -> str:
        if self.total_cost_usd >= self.max_spend_usd:
            return f"max_spend_usd (${self.max_spend_usd:.2f}) reached"
        if self.total_evals >= self.max_evals:
            return f"max_evals ({self.max_evals}) reached"
        return "completed"

    async def record_usage(
        self,
        role: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float | None = None,
    ) -> float:
        cost = (
            float(cost_usd)
            if cost_usd is not None
            else estimate_cost_usd(model, input_tokens, output_tokens)
        )
        async with self._lock:
            self.total_input_tokens += int(input_tokens)
            self.total_output_tokens += int(output_tokens)
            self.total_cost_usd += cost
            self.role_costs[role] = self.role_costs.get(role, 0.0) + cost
        return cost

    async def increment_eval(self) -> int:
        async with self._lock:
            self.total_evals += 1
            return self.total_evals
