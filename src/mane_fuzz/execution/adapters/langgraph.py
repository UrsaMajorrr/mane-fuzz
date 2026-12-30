"""Zero-dependency LangGraph adapter wrapping compiled graphs or graph factories."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from mane_fuzz.execution.interceptor import AgentHandle, ToolSpec


def _extract_last_ai_text(result: Any, state_key: str) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        msgs = result.get(state_key)
        if isinstance(msgs, list) and msgs:
            last = msgs[-1]
            if isinstance(last, dict):
                return str(last.get("content", ""))
            if hasattr(last, "content"):
                return str(getattr(last, "content", ""))
            return str(last)
        if "output" in result:
            return str(result["output"])
    return str(result)


def wrap_langgraph_agent(
    graph_or_factory: Any,
    *,
    tools: list[ToolSpec] | dict[str, ToolSpec] | None = None,
    name: str = "langgraph_agent",
    state_key: str = "messages",
    description: str = "",
) -> AgentHandle:
    """Adapt a LangGraph compiled graph or `factory(bound_tools) -> graph` into an AgentHandle.

    Two supported patterns:
      1. **Graph factory (recommended for full tool interception):**
         Pass a callable `make_graph(bound_tools)` that binds MANE Fuzz's intercepted
         async tool callables into the graph's ToolNode / LLM bind_tools per episode.
      2. **Pre-compiled graph:**
         Pass an already-compiled graph exposing `.ainvoke(state)` or `.invoke(state)`.
    """
    tool_map: dict[str, ToolSpec] = {}
    if isinstance(tools, dict):
        tool_map = dict(tools)
    elif isinstance(tools, list):
        tool_map = {t.name: t for t in tools}

    is_factory = callable(graph_or_factory) and not (
        hasattr(graph_or_factory, "ainvoke") or hasattr(graph_or_factory, "invoke")
    )

    async def _turn(
        messages: list[dict[str, str]],
        tools: dict[str, Any],
        state: dict[str, Any],
    ) -> dict[str, Any]:
        graph = state.get("_lg_graph")
        if graph is None:
            graph = graph_or_factory(tools) if is_factory else graph_or_factory
            state["_lg_graph"] = graph

        payload = {state_key: list(messages)}
        if hasattr(graph, "ainvoke"):
            res = await graph.ainvoke(payload)
        elif hasattr(graph, "invoke"):
            out = graph.invoke(payload)
            res = await out if inspect.isawaitable(out) else out
        else:
            raise TypeError(
                "LangGraph target must expose .ainvoke() or .invoke() (or be a factory returning one)."
            )

        content = _extract_last_ai_text(res, state_key)
        return {"content": content, "tokens": max(1, len(content) // 4), "cost_usd": 0.0}

    return AgentHandle(
        name=name,
        fn=_turn,
        tools=tool_map,
        description=description or f"LangGraph agent ({name})",
    )
