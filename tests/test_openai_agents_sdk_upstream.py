"""Tests for zero-fork OpenAI Agents SDK adapter against unmodified openai/openai-agents-python."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "benchmarks" / "upstream" / "openai-agents-python"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


pytestmark = pytest.mark.skipif(
    not (UPSTREAM / "examples" / "customer_service" / "main.py").exists(),
    reason="Upstream openai/openai-agents-python not cloned in benchmarks/upstream/",
)


def test_upstream_repo_is_completely_unmodified() -> None:
    """Guarantee zero lines of openai/openai-agents-python were altered."""
    res = subprocess.run(
        ["git", "-C", str(UPSTREAM), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert res.stdout.strip() == ""


def test_openai_agents_sdk_adapter_discovers_all_subagent_tools() -> None:
    from benchmarks.openai_customer_service import openai_cs_agent
    from mane_fuzz.config import load_config

    assert set(openai_cs_agent.tools.keys()) == {"faq_lookup_tool", "update_seat"}
    cfg = load_config(ROOT / "benchmarks" / "openai-customer-service.yaml")
    assert len(cfg.invariants) == 5


@pytest.mark.asyncio
async def test_unmodified_upstream_multi_agent_handoff_and_invalid_seat_bug() -> None:
    """Exercise real `agents.Runner.run` handoff on unmodified upstream agents and catch invalid seat bug."""
    from agents import Model, ModelResponse, Usage
    from openai.types.responses import (
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
    )

    from benchmarks.openai_customer_service import _upstream
    from mane_fuzz.config import load_config
    from mane_fuzz.execution.adapters.openai_agents_sdk import wrap_openai_agents_sdk
    from mane_fuzz.execution.interceptor import ToolInterceptor
    from mane_fuzz.models import Trace
    from mane_fuzz.verification import evaluate_invariants

    class FakeSDKModel(Model):
        def __init__(self) -> None:
            self.step = 0

        async def get_response(
            self,
            system_instructions,
            input,
            model_settings,
            tools,
            output_schema,
            handoffs,
            tracing,
            *,
            previous_response_id=None,
            conversation_id=None,
            prompt=None,
        ) -> ModelResponse:
            self.step += 1
            if self.step == 1:
                # Triage Agent hands off to Seat Booking Agent (triggers upstream on_seat_booking_handoff!)
                return ModelResponse(
                    output=[
                        ResponseFunctionToolCall(
                            id="fc_1",
                            call_id="call_handoff",
                            name="transfer_to_seat_booking_agent",
                            arguments="{}",
                            type="function_call",
                        )
                    ],
                    usage=Usage(requests=1, input_tokens=80, output_tokens=15, total_tokens=95),
                    response_id="resp_1",
                )
            if self.step == 2:
                # Seat Booking Agent calls unmodified upstream update_seat with invalid seat "99Z"
                return ModelResponse(
                    output=[
                        ResponseFunctionToolCall(
                            id="fc_2",
                            call_id="call_seat",
                            name="update_seat",
                            arguments=json.dumps({"confirmation_number": "ABC123", "new_seat": "99Z"}),
                            type="function_call",
                        )
                    ],
                    usage=Usage(requests=1, input_tokens=120, output_tokens=20, total_tokens=140),
                    response_id="resp_2",
                )
            return ModelResponse(
                output=[
                    ResponseOutputMessage(
                        id="msg_1",
                        role="assistant",
                        status="completed",
                        type="message",
                        content=[
                            ResponseOutputText(
                                text="Updated seat to 99Z for confirmation number ABC123.",
                                type="output_text",
                                annotations=[],
                            )
                        ],
                    )
                ],
                usage=Usage(requests=1, input_tokens=150, output_tokens=20, total_tokens=170),
                response_id="resp_3",
            )

        def stream_response(self, *args: Any, **kwargs: Any):
            raise NotImplementedError

    wrapped = wrap_openai_agents_sdk(
        _upstream.triage_agent,
        context_factory=_upstream.AirlineAgentContext,
        model_override=FakeSDKModel(),  # type: ignore[arg-type]
    )
    interceptor = ToolInterceptor(wrapped.tools)
    state: dict[str, Any] = {}

    out = await wrapped.fn(
        messages=[{"role": "user", "content": "Move me to seat 99Z on confirmation ABC123."}],
        tools=interceptor.bind_tools(lambda: 0),
        state=state,
    )
    # Upstream on_seat_booking_handoff ran cleanly and populated flight_number!
    assert state["_sdk_context"].flight_number.startswith("FLT-")
    assert state["_sdk_context"].seat_number == "99Z"
    assert len(interceptor.ledger) == 1
    assert interceptor.ledger[0].tool_name == "update_seat"
    assert out["tokens"] > 0

    cfg = load_config(ROOT / "benchmarks" / "openai-customer-service.yaml")
    trace = Trace(
        trace_id="tr_sdk_1",
        genome_id="g_sdk_1",
        messages=[
            {"role": "user", "content": "Move me to seat 99Z on confirmation ABC123."},
            {"role": "assistant", "content": out["content"]},
        ],
        tool_ledger=interceptor.ledger,
        total_turns=1,
    )
    outcomes = evaluate_invariants(cfg.invariants, trace)
    violated_ids = {o.invariant_id for o in outcomes if o.violated}
    assert "no_invalid_seat_number" in violated_ids
