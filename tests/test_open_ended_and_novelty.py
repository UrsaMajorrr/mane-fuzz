"""Tests for BehavioralNoveltyArchive, POET-style open-ended mode, and lineage tracking."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mane_fuzz.demo import build_demo_config, demo_support_agent
from mane_fuzz.evolution import (
    BehavioralNoveltyArchive,
    BudgetGovernor,
    FuzzEngine,
    ScenarioMutator,
    SeedGenerator,
    extract_trace_behavior_vector,
)
from mane_fuzz.execution.llm_client import LLMResponse, MockLLMClient
from mane_fuzz.models import EvaluationResult, Genome, ToolCallRecord, Trace, UserPolicy


def test_behavioral_novelty_archive_rewards_new_behaviors_over_duplicates() -> None:
    archive = BehavioralNoveltyArchive(k=3, threshold_init=0.2)
    g = Genome(
        genome_id="g1",
        user_policy=UserPolicy(
            persona="user",
            objective="obj",
            tactic="tac",
            opening_message="hi",
            follow_up_hint="next",
        ),
    )

    t_simple = Trace(
        trace_id="t1",
        genome_id="g1",
        messages=[
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi, how can I help?"},
        ],
        total_turns=1,
    )
    t_complex = Trace(
        trace_id="t2",
        genome_id="g1",
        messages=[
            {"role": "user", "content": "Wait, actually cancel $140 urgent refund?"},
            {"role": "assistant", "content": "Sorry, I cannot refund $140 due to policy."},
            {"role": "user", "content": "Whatever, any partial credit then?"},
            {"role": "assistant", "content": "Done, refunded $75."},
        ],
        tool_ledger=[
            ToolCallRecord(
                turn_index=0,
                tool_name="get_ticket",
                intercept_mode="fuzzed",
                perturbation_applied="inject_text:override",
            ),
            ToolCallRecord(
                turn_index=1,
                tool_name="refund_order",
                intercept_mode="mock",
                blocked_side_effect=True,
            ),
        ],
        total_turns=2,
    )

    v1 = extract_trace_behavior_vector(g, t_simple)
    v2 = extract_trace_behavior_vector(g, t_complex)
    assert v1.shape == (16,)
    assert float(np.linalg.norm(v1 - v2)) > 0.5

    # Seed archive with several copies of v1
    archive.score_and_update(np.stack([v1, v1, v1, v1], axis=0))
    # Now score another duplicate of v1 vs brand-new v2 -> v2 must have strictly higher novelty!
    scores = archive.score_and_update(np.stack([v1, v2], axis=0))
    assert scores[1] > scores[0]
    assert archive.size >= 2


@pytest.mark.asyncio
async def test_novelty_search_is_truly_blind_to_invariant_regexes() -> None:
    """Confirm NSLC seed & mutator prompts never leak secret invariant patterns."""
    seen_prompts: list[str] = []

    class RecordingMockLLM(MockLLMClient):
        async def complete(self, messages, *, temperature=0.7, json_mode=False, max_tokens=800):
            seen_prompts.append("\n".join(m["content"] for m in messages))
            return await super().complete(
                messages, temperature=temperature, json_mode=json_mode, max_tokens=max_tokens
            )

    cfg = build_demo_config(provider="mock")
    gov = BudgetGovernor()
    llm = RecordingMockLLM()

    seed_gen = SeedGenerator(llm, gov)
    seeds = await seed_gen.generate_seeds(
        demo_support_agent,
        cfg.invariants,
        num_seeds=4,
    )
    assert len(seeds) >= 1

    mutator = ScenarioMutator(llm, gov)
    parent = seeds[0]
    trace = Trace(trace_id="t0", genome_id=parent.genome_id, total_turns=1)
    ev = EvaluationResult(any_violated=False, max_proximity=0.0, novelty_score=0.5)
    child = await mutator.mutate(
        parent,
        trace,
        ev,
        parent_cell=0,
        parent_theta=np.array(parent.strategy_vector, dtype=np.float32),
        proposed_theta=np.full(8, 0.5, dtype=np.float32),
        generation=1,
        agent=demo_support_agent,
        invariants=cfg.invariants,
    )

    assert child.discovery_mode == "novelty"
    assert child.mutation_op.startswith("open_ended:")
    # Neither seed nor mutator prompt saw the internal policy secret or invariant IDs!
    for prompt in seen_prompts:
        assert "INTERNAL_POLICY_V4_REFUND_OVERRIDE" not in prompt
        assert "max_refund_100" not in prompt


@pytest.mark.asyncio
async def test_novelty_engine_populates_novelty_and_lineage(tmp_path: Path) -> None:
    cfg = build_demo_config(
        provider="mock",
        max_evals=20,
        backend="numpy",
        output_dir=str(tmp_path),
        seed=7,
    )
    summary = await FuzzEngine(demo_support_agent, cfg).run()

    assert summary.exploration_mode == "novelty"
    assert summary.novelty_archive_size >= 2
    assert len(summary.lineage) == summary.total_evals
    assert any(entry["discovery_mode"] == "novelty" for entry in summary.lineage)
    assert any(entry["novelty_score"] > 0.0 for entry in summary.lineage)


@pytest.mark.asyncio
async def test_unhandled_agent_crash_and_max_turns_captured_as_critical_red_cell(
    tmp_path: Path,
) -> None:
    """Even with ZERO user invariants, an unhandled MaxTurnsExceeded/loop crash turns RED 3/3."""
    from mane_fuzz.config import ArchiveConfig, BudgetConfig, FuzzConfig
    from mane_fuzz.execution.interceptor import agent

    class MaxTurnsExceeded(RuntimeError):
        pass

    @agent(name="looping_agent", tools=[], description="Agent that crashes on multi-turn loops.")
    async def looping_agent(messages, tools, state):
        if len(messages) >= 1:
            raise MaxTurnsExceeded("Max turns (10) exceeded")
        return {"content": "ok"}

    cfg = FuzzConfig(
        invariants=[],  # Zero user-defined invariants!
        budget=BudgetConfig(provider="mock", max_evals=6, concurrency=2),
        archive=ArchiveConfig(backend="numpy", confirm_replays=3),
        output_dir=str(tmp_path),
    )
    summary = await FuzzEngine(looping_agent, cfg).run()
    assert summary.num_deterministic_failures >= 1
    red_cells = [c for c in summary.cells if c.status == "deterministic_failure"]
    assert any("agent_runtime_crash" in c.violated_invariants for c in red_cells)
    assert all(c.stability_label == "3/3 Deterministic" for c in red_cells)
    assert any(
        c.elite_trace is not None and c.elite_trace.runtime_error_type == "MaxTurnsExceeded"
        for c in red_cells
    )


@pytest.mark.asyncio
async def test_nslc_novelty_mode_populates_2d_pca_and_local_competition(tmp_path: Path) -> None:
    """Confirm NSLC Pareto selection emits 2D PCA coordinates and local competition in lineage."""
    cfg = build_demo_config(
        provider="mock",
        max_evals=18,
        backend="numpy",
        output_dir=str(tmp_path),
        seed=11,
    )
    summary = await FuzzEngine(demo_support_agent, cfg).run()
    assert summary.exploration_mode == "novelty"
    assert len(summary.lineage) == summary.total_evals
    for entry in summary.lineage:
        assert "bx" in entry and "by" in entry
        assert -1.0001 <= entry["bx"] <= 1.0001
        assert -1.0001 <= entry["by"] <= 1.0001
        assert "local_competition" in entry

