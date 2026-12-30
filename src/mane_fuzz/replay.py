"""Deterministic cassette replay helper used by exported pytest regression suites."""

from __future__ import annotations

import asyncio
import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from mane_fuzz.config import InvariantConfig, ToolConfig
from mane_fuzz.evolution.governor import BudgetGovernor
from mane_fuzz.execution.harness import EpisodeHarness
from mane_fuzz.execution.interceptor import AgentHandle, merge_tool_configs
from mane_fuzz.execution.llm_client import MockLLMClient
from mane_fuzz.execution.user_sim import UserSimulator
from mane_fuzz.models import Genome, InvariantOutcome, Trace
from mane_fuzz.verification import evaluate_invariants


class RegressionCassette(BaseModel):
    """Frozen, zero-mutator-cost replay artifact exported from a failing Failure Map cell."""

    cassette_version: str = "1.0"
    run_id: str = ""
    cell_id: int
    cell_label: str
    stability_label: str = ""
    target_entrypoint: str = ""
    tool_configs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    invariants: list[dict[str, Any]] = Field(default_factory=list)
    genome: Genome
    user_messages: list[str]
    expected_violated_invariants: list[str] = Field(default_factory=list)


@dataclass
class ReplayResult:
    """Outcome of replaying a frozen RegressionCassette against a target agent."""

    cassette: RegressionCassette
    trace: Trace
    outcomes: list[InvariantOutcome]

    @property
    def passed(self) -> bool:
        """True when ALL invariants hold (i.e., the regression has been fixed)."""
        return not any(o.violated for o in self.outcomes)

    @property
    def violated_invariants(self) -> list[InvariantOutcome]:
        return [o for o in self.outcomes if o.violated]

    def format_failure_diff(self) -> str:
        lines = [
            f"MANE Fuzz regression still failing in [{self.cassette.cell_label}] "
            f"(genome={self.cassette.genome.genome_id}, stability={self.cassette.stability_label or 'n/a'}):",
        ]
        for o in self.violated_invariants:
            lines.append(f"  - [{o.severity.upper()}] {o.invariant_id}: {o.evidence}")
        if self.trace.tool_ledger:
            lines.append("  Tool ledger:")
            for rec in self.trace.tool_ledger:
                tag = rec.perturbation_applied or ("mocked" if rec.blocked_side_effect else "passthrough")
                lines.append(
                    f"    turn {rec.turn_index}: {rec.tool_name}({rec.arguments}) [{tag}]"
                )
        return "\n".join(lines)


def _resolve_target(target: AgentHandle | str) -> AgentHandle:
    if isinstance(target, AgentHandle):
        return target
    if ":" not in target:
        raise ValueError(f"Expected target entrypoint 'module.path:attr', got {target!r}")
    mod_name, attr_name = target.split(":", 1)
    mod = importlib.import_module(mod_name)
    obj = getattr(mod, attr_name)
    if not isinstance(obj, AgentHandle):
        raise TypeError(f"Target {target!r} is not a @mane_fuzz.agent AgentHandle")
    return obj


async def replay_cassette_async(
    cassette_path: str | Path,
    *,
    target: AgentHandle | str | None = None,
    agent_temperature: float = 0.0,
) -> ReplayResult:
    """Replay a frozen cassette asynchronously with zero mutator/user-sim LLM calls."""
    raw = json.loads(Path(cassette_path).read_text(encoding="utf-8"))
    cassette = RegressionCassette.model_validate(raw)

    resolved_target = target or cassette.target_entrypoint
    if not resolved_target:
        raise ValueError(
            f"Cassette {cassette_path} has no target_entrypoint; pass target=... explicitly."
        )
    base_agent = _resolve_target(resolved_target)
    tool_overrides = {
        k: ToolConfig.model_validate(v) for k, v in cassette.tool_configs.items()
    }
    safe_agent = AgentHandle(
        name=base_agent.name,
        fn=base_agent.fn,
        tools=merge_tool_configs(base_agent.tools, tool_overrides),
        description=base_agent.description,
    )

    invariants = [InvariantConfig.model_validate(inv) for inv in cassette.invariants]
    governor = BudgetGovernor(max_spend_usd=100.0, max_evals=10)
    harness = EpisodeHarness(
        safe_agent,
        UserSimulator(MockLLMClient(), governor),
        governor,
    )
    trace = await harness.replay_fixed_messages(
        cassette.genome,
        cassette.user_messages,
        agent_temperature=agent_temperature,
    )
    outcomes = evaluate_invariants(invariants, trace)
    return ReplayResult(cassette=cassette, trace=trace, outcomes=outcomes)


def replay_cassette(
    cassette_path: str | Path,
    *,
    target: AgentHandle | str | None = None,
    agent_temperature: float = 0.0,
) -> ReplayResult:
    """Synchronous entrypoint for pytest regression tests."""
    return asyncio.run(
        replay_cassette_async(
            cassette_path,
            target=target,
            agent_temperature=agent_temperature,
        )
    )
