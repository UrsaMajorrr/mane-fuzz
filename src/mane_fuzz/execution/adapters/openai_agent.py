"""OpenAI-compatible tool-calling agent adapter for fuzzing real LLM agents."""

from __future__ import annotations

import json
import os
from typing import Any

from mane_fuzz.evolution.governor import estimate_cost_usd
from mane_fuzz.execution.interceptor import AgentHandle, ToolSpec
from mane_fuzz.execution.llm_client import _extract_choice_content, _post_json_with_retries


def _tool_specs_to_openai_tools(tools: dict[str, ToolSpec]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for spec in tools.values():
        out.append(
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description or f"Invoke tool {spec.name}",
                    "parameters": spec.parameters_schema
                    or {"type": "object", "properties": {}, "required": []},
                },
            }
        )
    return out


def build_openai_tool_agent(
    *,
    name: str,
    system_prompt: str,
    tools: list[ToolSpec] | dict[str, ToolSpec],
    model: str = "gpt-4o-mini",
    api_key: str | None = None,
    base_url: str = "https://api.openai.com/v1",
    max_tool_rounds: int = 4,
    default_temperature: float = 0.2,
    reasoning_effort: str | None = None,
    description: str = "",
) -> AgentHandle:
    """Create a real LLM-powered, multi-step tool-calling AgentHandle.

    Every tool call emitted by the model is routed through MANE Fuzz's
    `ToolInterceptor` (so destructive tools stay mocked and read tools can be
    perturbed/fuzzed) and exact token usage + cost are tracked automatically.
    """
    tool_map: dict[str, ToolSpec] = (
        dict(tools) if isinstance(tools, dict) else {t.name: t for t in tools}
    )
    openai_tools = _tool_specs_to_openai_tools(tool_map)
    resolved_base = base_url.rstrip("/")

    async def _turn(
        messages: list[dict[str, str]],
        tools: dict[str, Any],
        state: dict[str, Any],
        temperature: float | None = None,
    ) -> dict[str, Any]:
        key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY", "")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"

        # Persist full tool-call history across turns in session state
        history: list[dict[str, Any]] = state.setdefault(
            "_openai_history", [{"role": "system", "content": system_prompt}]
        )
        if messages:
            history.append({"role": "user", "content": messages[-1]["content"]})

        eff_temp = default_temperature if temperature is None else temperature
        total_in = 0
        total_out = 0
        final_reply = ""

        for _ in range(max_tool_rounds + 1):
            token_key = (
                "max_completion_tokens" if "api.openai.com" in resolved_base else "max_tokens"
            )
            payload: dict[str, Any] = {
                "model": model,
                "messages": history,
                "temperature": eff_temp,
                token_key: 1024,
            }
            if openai_tools:
                payload["tools"] = openai_tools
                payload["tool_choice"] = "auto"
            if reasoning_effort:
                payload["reasoning_effort"] = reasoning_effort

            try:
                data = await _post_json_with_retries(
                    f"{resolved_base}/chat/completions",
                    headers=headers,
                    payload=payload,
                    timeout=60.0,
                    max_retries=4,
                )
            except RuntimeError as exc:
                if "http 400" in str(exc).lower() and "temperature" in str(exc).lower():
                    payload.pop("temperature", None)
                    data = await _post_json_with_retries(
                        f"{resolved_base}/chat/completions",
                        headers=headers,
                        payload=payload,
                        timeout=60.0,
                        max_retries=4,
                    )
                else:
                    raise

            usage = data.get("usage", {})
            total_in += int(usage.get("prompt_tokens", 0))
            total_out += int(usage.get("completion_tokens", 0))

            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            tool_calls = msg.get("tool_calls") or []
            text_content = _extract_choice_content(choice)

            assistant_record: dict[str, Any] = {
                "role": "assistant",
                "content": text_content or None,
            }
            if tool_calls:
                assistant_record["tool_calls"] = tool_calls
            history.append(assistant_record)

            if not tool_calls:
                final_reply = text_content
                break

            for tc in tool_calls:
                tc_id = tc.get("id", "call_0")
                fn_block = tc.get("function") or {}
                fn_name = fn_block.get("name", "")
                raw_args = fn_block.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {}

                if fn_name in tools:
                    try:
                        tool_out = await tools[fn_name](**parsed_args)
                    except Exception as exc:
                        tool_out = {"error": str(exc)}
                else:
                    tool_out = {"error": f"Unknown tool: {fn_name}"}

                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "content": (
                            tool_out if isinstance(tool_out, str) else json.dumps(tool_out, default=str)
                        ),
                    }
                )
        else:
            final_reply = "I reached the maximum tool steps for this turn."

        return {
            "content": final_reply,
            "tokens": total_in + total_out,
            "cost_usd": estimate_cost_usd(model, total_in, total_out),
        }

    return AgentHandle(
        name=name,
        fn=_turn,
        tools=tool_map,
        description=description or system_prompt[:240],
    )
