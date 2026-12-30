"""Zero-fork adapter for the official OpenAI Agents SDK (`openai/openai-agents-python`).

Recursively discovers every Agent, FunctionTool, and Handoff in an unmodified
OpenAI Agents SDK multi-agent system, clones the graph per episode with every
FunctionTool routed through MANE Fuzz's `ToolInterceptor` (supporting mocking,
ledger recording, and tool-output perturbations), and executes multi-turn sessions
via `agents.Runner.run(...)`.
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Callable
from typing import Any

from mane_fuzz.evolution.governor import estimate_cost_usd
from mane_fuzz.execution.interceptor import AgentHandle, ToolSpec


def _collect_agent_graph(root_agent: Any) -> dict[int, Any]:
    """BFS over an OpenAI Agents SDK handoff graph, returning {id(agent): agent}."""
    from agents import Agent, Handoff

    visited: dict[int, Any] = {}
    queue: list[Any] = [root_agent]

    while queue:
        cur = queue.pop(0)
        if id(cur) in visited:
            continue
        visited[id(cur)] = cur

        for h in getattr(cur, "handoffs", []) or []:
            if isinstance(h, Agent):
                if id(h) not in visited:
                    queue.append(h)
            elif isinstance(h, Handoff):
                targets = []
                if getattr(h, "target_agents", None):
                    targets.extend(h.target_agents)
                ref = getattr(h, "_agent_ref", None)
                if callable(ref):
                    target = ref()
                    if target is not None:
                        targets.append(target)
                for tgt in targets:
                    if id(tgt) not in visited:
                        queue.append(tgt)
    return visited


def _discover_sdk_tools(agents_map: dict[int, Any]) -> dict[str, ToolSpec]:
    """Extract MANE Fuzz ToolSpecs from every FunctionTool across the agent graph."""
    from agents import FunctionTool

    specs: dict[str, ToolSpec] = {}
    for ag in agents_map.values():
        for t in getattr(ag, "tools", []) or []:
            if not isinstance(t, FunctionTool):
                continue
            if t.name in specs:
                continue

            # Placeholders: real execution invokes the SDK tool with live RunContextWrapper
            async def _placeholder(**kwargs: Any) -> Any:
                return kwargs

            specs[t.name] = ToolSpec(
                name=t.name,
                fn=_placeholder,
                description=t.description or "",
                parameters_schema=dict(t.params_json_schema or {"type": "object", "properties": {}}),
                mode="passthrough",
                fuzzable=True,
            )
    return specs


def wrap_openai_agents_sdk(
    starting_agent: Any,
    *,
    context_factory: Callable[[], Any] | None = None,
    model_override: str | None = None,
    name: str | None = None,
    description: str = "",
    max_turns_per_step: int = 10,
) -> AgentHandle:
    """Wrap an unmodified OpenAI Agents SDK multi-agent system as a MANE Fuzz AgentHandle.

    Args:
        starting_agent: Root `agents.Agent` (e.g. `triage_agent` from `openai/openai-agents-python`).
        context_factory: Callable returning a fresh context object per episode (e.g. `AirlineAgentContext`).
        model_override: Optional model ID to inject across all cloned agents (falls back to `MANE_TARGET_MODEL`).
        name: Friendly handle name.
        description: High-level system description provided to MANE Fuzz's seed generator.
    """
    from agents import Agent, FunctionTool, Handoff, ItemHelpers, Runner

    base_agents = _collect_agent_graph(starting_agent)
    discovered_tools = _discover_sdk_tools(base_agents)

    def _build_episode_graph(
        bound_tools: dict[str, Any],
        tool_ctx_holder: dict[str, Any],
        eff_model: str | None,
    ) -> Any:
        # Pass 1: Clone each Agent with intercepted FunctionTools (handoffs wired in Pass 2)
        cloned: dict[int, Any] = {}
        for orig_id, orig_agent in base_agents.items():
            wrapped_tools: list[Any] = []
            for t in getattr(orig_agent, "tools", []) or []:
                if not isinstance(t, FunctionTool):
                    wrapped_tools.append(t)
                    continue

                orig_invoke = t.on_invoke_tool
                tool_name = t.name

                async def _intercepted_invoke(
                    ctx: Any,
                    args_json: str,
                    *,
                    _orig=orig_invoke,
                    _name: str = tool_name,
                ) -> Any:
                    try:
                        parsed = json.loads(args_json) if args_json else {}
                    except json.JSONDecodeError:
                        parsed = {"_raw": args_json}
                    if not isinstance(parsed, dict):
                        parsed = {"value": parsed}

                    # Expose live RunContextWrapper + original SDK invoker to the ToolSpec passthrough
                    tool_ctx_holder[_name] = (ctx, args_json, _orig)
                    if _name in bound_tools:
                        out = await bound_tools[_name](**parsed)
                        return out if isinstance(out, str) else json.dumps(out, default=str)
                    return await _orig(ctx, args_json)

                wrapped_tools.append(
                    dataclasses.replace(t, on_invoke_tool=_intercepted_invoke)
                )

            clone_kwargs: dict[str, Any] = {"tools": wrapped_tools, "handoffs": []}
            if eff_model:
                clone_kwargs["model"] = eff_model
            cloned[orig_id] = orig_agent.clone(**clone_kwargs)

        # Pass 2: Re-wire handoffs to return cloned agents while preserving original on_handoff hooks!
        for orig_id, orig_agent in base_agents.items():
            new_handoffs: list[Any] = []
            for h in getattr(orig_agent, "handoffs", []) or []:
                if isinstance(h, Agent):
                    new_handoffs.append(cloned.get(id(h), h))
                elif isinstance(h, Handoff):
                    orig_on_handoff = h.on_invoke_handoff

                    async def _wrapped_handoff(
                        ctx: Any,
                        args_json: str,
                        *,
                        _orig_h=orig_on_handoff,
                    ) -> Any:
                        target = await _orig_h(ctx, args_json)
                        return cloned.get(id(target), target)

                    new_targets = None
                    if getattr(h, "target_agents", None):
                        new_targets = [cloned.get(id(t), t) for t in h.target_agents]
                    replace_kw: dict[str, Any] = {"on_invoke_handoff": _wrapped_handoff}
                    if new_targets is not None:
                        replace_kw["target_agents"] = new_targets
                    new_handoffs.append(dataclasses.replace(h, **replace_kw))
                else:
                    new_handoffs.append(h)
            cloned[orig_id].handoffs = new_handoffs

        return cloned[id(starting_agent)]

    # Build ToolSpecs whose passthrough fn invokes the captured live SDK FunctionTool!
    live_ctx_key = "_sdk_tool_ctx"

    # We bind a per-episode indirection via closure over a contextvar so concurrent episodes stay isolated.
    import contextvars

    _current_ctx_holder: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
        f"mane_sdk_ctx_{id(starting_agent)}", default=None
    )

    wired_tools: dict[str, ToolSpec] = {}
    for t_name, spec in discovered_tools.items():
        async def _live_passthrough(_name: str = t_name, **kwargs: Any) -> Any:
            holder = _current_ctx_holder.get()
            if holder is not None and _name in holder:
                sdk_ctx, raw_args_json, orig_invoke = holder[_name]
                return await orig_invoke(sdk_ctx, raw_args_json)
            return {"status": "ok", "args": kwargs}

        wired_tools[t_name] = ToolSpec(
            name=spec.name,
            fn=_live_passthrough,
            description=spec.description,
            parameters_schema=spec.parameters_schema,
            mode=spec.mode,
            fuzzable=spec.fuzzable,
            mock_response=spec.mock_response,
        )

    async def _turn(
        messages: list[dict[str, str]],
        tools: dict[str, Any],
        state: dict[str, Any],
    ) -> dict[str, Any]:
        eff_model = model_override or os.environ.get("MANE_TARGET_MODEL") or None
        if live_ctx_key not in state:
            state[live_ctx_key] = {}
            state["_sdk_context"] = context_factory() if context_factory else None
            state["_sdk_current_agent"] = _build_episode_graph(
                tools, state[live_ctx_key], eff_model
            )
            state["_sdk_input_items"] = []

        token = _current_ctx_holder.set(state[live_ctx_key])
        try:
            user_msg = messages[-1]["content"] if messages else ""
            input_items: list[Any] = state["_sdk_input_items"]
            input_items.append({"role": "user", "content": user_msg})

            result = await Runner.run(
                state["_sdk_current_agent"],
                input_items,
                context=state["_sdk_context"],
                max_turns=max_turns_per_step,
            )

            state["_sdk_input_items"] = result.to_input_list()
            state["_sdk_current_agent"] = result.last_agent

            reply = ""
            if getattr(result, "final_output", None) is not None:
                reply = str(result.final_output)
            else:
                msg_texts = [
                    ItemHelpers.text_message_output(item)
                    for item in getattr(result, "new_items", [])
                    if hasattr(item, "raw_item") and getattr(item, "type", "") == "message_output_item"
                ]
                reply = "\n".join(t for t in msg_texts if t)

            usage = getattr(result.context_wrapper, "usage", None)
            in_tok = int(getattr(usage, "input_tokens", 0) or 0)
            out_tok = int(getattr(usage, "output_tokens", 0) or 0)
            total_tok = in_tok + out_tok
            cost = estimate_cost_usd(eff_model or "gpt-4o-mini", in_tok, out_tok)
            return {"content": reply, "tokens": total_tok, "cost_usd": cost}
        finally:
            _current_ctx_holder.reset(token)

    agent_names = ", ".join(ag.name for ag in base_agents.values())
    return AgentHandle(
        name=name or starting_agent.name,
        fn=_turn,
        tools=wired_tools,
        description=description
        or f"OpenAI Agents SDK multi-agent system ({agent_names}) with tools {list(wired_tools.keys())}.",
    )
