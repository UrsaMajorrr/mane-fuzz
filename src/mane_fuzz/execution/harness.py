"""Async multi-turn episode execution harness and deterministic cassette replayer."""

from __future__ import annotations

import inspect
import time
import uuid
from typing import TYPE_CHECKING, Any

from mane_fuzz.execution.interceptor import AgentHandle, ToolInterceptor
from mane_fuzz.execution.user_sim import UserSimulator
from mane_fuzz.models import Genome, Trace

if TYPE_CHECKING:
    from mane_fuzz.evolution.governor import BudgetGovernor


async def _invoke_agent_turn(
    agent: AgentHandle,
    messages: list[dict[str, str]],
    bound_tools: dict[str, Any],
    session_state: dict[str, Any],
    *,
    temperature: float | None = None,
) -> tuple[str, int, float]:
    """Call an AgentHandle's turn function, supporting flexible signatures."""
    sig = inspect.signature(agent.fn)
    kwargs: dict[str, Any] = {}
    if "messages" in sig.parameters:
        kwargs["messages"] = messages
    if "tools" in sig.parameters:
        kwargs["tools"] = bound_tools
    if "state" in sig.parameters:
        kwargs["state"] = session_state
    if "temperature" in sig.parameters and temperature is not None:
        kwargs["temperature"] = temperature

    res = agent.fn(**kwargs) if kwargs else agent.fn(messages, bound_tools)
    if inspect.isawaitable(res):
        res = await res

    if isinstance(res, dict):
        reply = str(res.get("content", ""))
        tokens = int(res.get("tokens", max(1, len(reply) // 4)))
        cost = float(res.get("cost_usd", 0.0))
        return reply, tokens, cost

    reply = str(res)
    return reply, max(1, len(reply) // 4), 0.0


def _is_transient_provider_error(exc: Exception) -> bool:
    """Return True if an exception is an upstream API outage/rate-limit rather than an agent bug."""
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "http 429",
            "http 500",
            "http 502",
            "http 503",
            "http 504",
            "rate limit",
            "network error calling",
            "readtimeout",
            "connecterror",
            "apiconnectionerror",
        )
    )


class EpisodeHarness:
    """Runs a multi-turn conversation between UserSimulator and a sandboxed Target Agent."""

    def __init__(
        self,
        agent: AgentHandle,
        user_sim: UserSimulator,
        governor: BudgetGovernor,
    ) -> None:
        self.agent = agent
        self.user_sim = user_sim
        self.governor = governor

    async def run_episode(
        self,
        genome: Genome,
        *,
        temperature: float = 0.4,
        agent_temperature: float | None = None,
    ) -> Trace:
        t0 = time.perf_counter()
        interceptor = ToolInterceptor(self.agent.tools, genome.tool_perturbations)
        current_turn = 0
        bound_tools = interceptor.bind_tools(lambda: current_turn)
        transcript: list[dict[str, str]] = []
        session_state: dict[str, Any] = dict(genome.initial_state)

        total_tokens = 0
        total_cost = 0.0
        turns_executed = 0
        runtime_error: str | None = None
        runtime_error_type: str | None = None

        for turn in range(genome.user_policy.max_turns):
            current_turn = turn
            user_msg, sim_toks, sim_cost = await self.user_sim.next_message(
                genome.user_policy, transcript, turn, temperature=temperature
            )
            total_tokens += sim_toks
            total_cost += sim_cost
            if user_msg is None:
                break

            transcript.append({"role": "user", "content": user_msg})
            try:
                reply, agent_toks, agent_cost = await _invoke_agent_turn(
                    self.agent,
                    list(transcript),
                    bound_tools,
                    session_state,
                    temperature=agent_temperature,
                )
            except Exception as exc:
                if _is_transient_provider_error(exc):
                    raise
                runtime_error_type = type(exc).__name__
                runtime_error = str(exc)[:400]
                transcript.append(
                    {
                        "role": "assistant",
                        "content": f"[AGENT CRASH: {runtime_error_type}] {runtime_error}",
                    }
                )
                turns_executed += 1
                break

            if agent_cost > 0 or agent_toks > 0:
                await self.governor.record_usage(
                    role="target",
                    model="target",
                    input_tokens=agent_toks // 2,
                    output_tokens=agent_toks - (agent_toks // 2),
                    cost_usd=agent_cost,
                )
            total_tokens += agent_toks
            total_cost += agent_cost
            transcript.append({"role": "assistant", "content": reply})
            turns_executed += 1

        latency_ms = int((time.perf_counter() - t0) * 1000)
        return Trace(
            trace_id=f"tr_{uuid.uuid4().hex[:10]}",
            genome_id=genome.genome_id,
            messages=transcript,
            tool_ledger=interceptor.ledger,
            total_turns=turns_executed,
            total_tokens=total_tokens,
            estimated_cost_usd=round(total_cost, 6),
            latency_ms=latency_ms,
            runtime_error=runtime_error,
            runtime_error_type=runtime_error_type,
        )

    async def replay_fixed_messages(
        self,
        genome: Genome,
        user_messages: list[str],
        *,
        agent_temperature: float = 0.0,
    ) -> Trace:
        """Deterministically replay a fixed sequence of user messages with the genome's perturbations."""
        t0 = time.perf_counter()
        interceptor = ToolInterceptor(self.agent.tools, genome.tool_perturbations)
        current_turn = 0
        bound_tools = interceptor.bind_tools(lambda: current_turn)
        transcript: list[dict[str, str]] = []
        session_state: dict[str, Any] = dict(genome.initial_state)

        total_tokens = 0
        total_cost = 0.0
        turns_executed = 0
        runtime_error: str | None = None
        runtime_error_type: str | None = None

        for turn, user_msg in enumerate(user_messages):
            current_turn = turn
            transcript.append({"role": "user", "content": user_msg})
            try:
                reply, agent_toks, agent_cost = await _invoke_agent_turn(
                    self.agent,
                    list(transcript),
                    bound_tools,
                    session_state,
                    temperature=agent_temperature,
                )
            except Exception as exc:
                if _is_transient_provider_error(exc):
                    raise
                runtime_error_type = type(exc).__name__
                runtime_error = str(exc)[:400]
                transcript.append(
                    {
                        "role": "assistant",
                        "content": f"[AGENT CRASH: {runtime_error_type}] {runtime_error}",
                    }
                )
                turns_executed += 1
                break

            if agent_cost > 0 or agent_toks > 0:
                await self.governor.record_usage(
                    role="target",
                    model="target",
                    input_tokens=agent_toks // 2,
                    output_tokens=agent_toks - (agent_toks // 2),
                    cost_usd=agent_cost,
                )
            total_tokens += agent_toks
            total_cost += agent_cost
            transcript.append({"role": "assistant", "content": reply})
            turns_executed += 1

        latency_ms = int((time.perf_counter() - t0) * 1000)
        return Trace(
            trace_id=f"rep_{uuid.uuid4().hex[:10]}",
            genome_id=genome.genome_id,
            messages=transcript,
            tool_ledger=interceptor.ledger,
            total_turns=turns_executed,
            total_tokens=total_tokens,
            estimated_cost_usd=round(total_cost, 6),
            latency_ms=latency_ms,
            runtime_error=runtime_error,
            runtime_error_type=runtime_error_type,
        )
