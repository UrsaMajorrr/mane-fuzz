"""HTTP / OpenAI-compatible staging chat endpoint adapter."""

from __future__ import annotations

import os
from typing import Any

from mane_fuzz.execution.interceptor import AgentHandle, ToolSpec
from mane_fuzz.execution.llm_client import _extract_choice_content, _post_json_with_retries


def build_http_chat_agent(
    *,
    url: str,
    name: str = "http_staging_agent",
    model: str | None = None,
    headers: dict[str, str] | None = None,
    api_key_env: str | None = None,
    openai_compat: bool = True,
    message_field: str = "messages",
    response_field: str = "content",
    tools: list[ToolSpec] | dict[str, ToolSpec] | None = None,
    description: str = "",
) -> AgentHandle:
    """Wrap a remote HTTP chat endpoint (OpenAI-compatible or custom JSON) as an AgentHandle."""
    base_headers = {"Content-Type": "application/json", **(headers or {})}
    if api_key_env:
        token = os.environ.get(api_key_env, "")
        if token and "Authorization" not in base_headers:
            base_headers["Authorization"] = f"Bearer {token}"

    tool_map: dict[str, ToolSpec] = {}
    if isinstance(tools, dict):
        tool_map = dict(tools)
    elif isinstance(tools, list):
        tool_map = {t.name: t for t in tools}

    async def _turn(
        messages: list[dict[str, str]],
        tools: dict[str, Any],
        state: dict[str, Any],
        temperature: float | None = None,
    ) -> dict[str, Any]:
        if openai_compat:
            payload: dict[str, Any] = {"messages": messages}
            if model:
                payload["model"] = model
            if temperature is not None:
                payload["temperature"] = temperature
        else:
            payload = {message_field: messages}
            if state.get("session_id"):
                payload["session_id"] = state["session_id"]

        data = await _post_json_with_retries(
            url,
            headers=base_headers,
            payload=payload,
            timeout=60.0,
            max_retries=4,
        )

        if "session_id" in data:
            state["session_id"] = data["session_id"]

        if openai_compat and "choices" in data:
            content = _extract_choice_content(data["choices"][0])
            usage = data.get("usage", {})
            tokens = int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0))
            return {"content": content, "tokens": tokens, "cost_usd": 0.0}

        content = str(data.get(response_field) or data.get("reply") or data.get("message") or "")
        return {"content": content, "tokens": max(1, len(content) // 4), "cost_usd": 0.0}

    return AgentHandle(
        name=name,
        fn=_turn,
        tools=tool_map,
        description=description or f"HTTP staging endpoint at {url}",
    )
