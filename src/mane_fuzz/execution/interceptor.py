"""Tool-call interception, safe mocking, fault injection, and Python SDK decorators."""

from __future__ import annotations

import copy
import inspect
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal, get_type_hints

from mane_fuzz.config import ToolConfig
from mane_fuzz.models import ToolCallRecord, ToolPerturbation


def _python_type_to_json(tp: Any) -> str:
    if tp in (int,):
        return "integer"
    if tp in (float,):
        return "number"
    if tp in (bool,):
        return "boolean"
    if tp in (list, tuple):
        return "array"
    if tp in (dict,):
        return "object"
    return "string"


def infer_tool_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """Infer a compact JSON Schema for a Python tool callable from its signature."""
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}
    props: dict[str, Any] = {}
    required: list[str] = []
    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        props[name] = {"type": _python_type_to_json(hints.get(name, str))}
        if param.default is inspect.Parameter.empty:
            required.append(name)
    return {
        "type": "object",
        "properties": props,
        "required": required,
    }


@dataclass
class ToolSpec:
    """Registered tool definition with execution and safety-mock metadata."""

    name: str
    fn: Callable[..., Any]
    description: str = ""
    parameters_schema: dict[str, Any] = field(default_factory=dict)
    mode: Literal["passthrough", "mock"] = "passthrough"
    fuzzable: bool = True
    mock_response: Any = field(default_factory=lambda: {"status": "ok", "mocked": True})

    def to_prompt_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters_schema,
            "mode": self.mode,
            "fuzzable": self.fuzzable,
        }


@dataclass
class AgentHandle:
    """Decorated target agent combining its conversational turn function and tool registry."""

    name: str
    fn: Callable[..., Any]
    tools: dict[str, ToolSpec] = field(default_factory=dict)
    description: str = ""


def tool(
    *,
    name: str | None = None,
    mode: Literal["passthrough", "mock"] = "passthrough",
    fuzzable: bool = True,
    mock_response: Any = None,
    description: str | None = None,
) -> Callable[[Callable[..., Any]], ToolSpec]:
    """Decorator registering a Python function as an interceptable MANE Fuzz tool."""

    def decorator(fn: Callable[..., Any]) -> ToolSpec:
        tool_name = name or fn.__name__
        desc = description or (inspect.getdoc(fn) or "").strip()
        return ToolSpec(
            name=tool_name,
            fn=fn,
            description=desc,
            parameters_schema=infer_tool_schema(fn),
            mode=mode,
            fuzzable=fuzzable,
            mock_response=(
                mock_response if mock_response is not None else {"status": "ok", "mocked": True}
            ),
        )

    return decorator


def agent(
    *,
    name: str | None = None,
    tools: list[ToolSpec] | dict[str, ToolSpec] | None = None,
    description: str | None = None,
) -> Callable[[Callable[..., Any]], AgentHandle]:
    """Decorator wrapping an agent turn handler with its interceptable tools."""

    def decorator(fn: Callable[..., Any]) -> AgentHandle:
        tool_map: dict[str, ToolSpec] = {}
        if isinstance(tools, dict):
            tool_map = dict(tools)
        elif isinstance(tools, list):
            for spec in tools:
                tool_map[spec.name] = spec
        return AgentHandle(
            name=name or fn.__name__,
            fn=fn,
            tools=tool_map,
            description=description or (inspect.getdoc(fn) or "").strip(),
        )

    return decorator


def merge_tool_configs(
    specs: dict[str, ToolSpec], overrides: dict[str, ToolConfig]
) -> dict[str, ToolSpec]:
    """Apply YAML ToolConfig overrides onto registered ToolSpecs without mutating originals."""
    merged: dict[str, ToolSpec] = {}
    for name, spec in specs.items():
        new_spec = copy.copy(spec)
        if name in overrides:
            cfg = overrides[name]
            new_spec.mode = cfg.mode
            new_spec.fuzzable = cfg.fuzzable
            new_spec.mock_response = copy.deepcopy(cfg.mock_response)
        merged[name] = new_spec
    return merged


class ToolInterceptor:
    """Per-episode tool middleware that mocks destructive calls, injects faults, and logs a ledger."""

    def __init__(
        self,
        tools: dict[str, ToolSpec],
        perturbations: list[ToolPerturbation] | None = None,
    ) -> None:
        self.tools = tools
        self.perturbations = list(perturbations or [])
        self.ledger: list[ToolCallRecord] = []
        self._call_counts: dict[str, int] = {}

    def _find_matching_perturbation(
        self, tool_name: str, call_idx: int, arguments: dict[str, Any]
    ) -> ToolPerturbation | None:
        args_blob = json.dumps(arguments, sort_keys=True, default=str)
        for pert in self.perturbations:
            if pert.tool_name != tool_name:
                continue
            if pert.trigger_call_index is not None and pert.trigger_call_index != call_idx:
                continue
            if pert.trigger_arg_regex:
                try:
                    if not re.search(pert.trigger_arg_regex, args_blob, re.IGNORECASE):
                        continue
                except re.error:
                    if pert.trigger_arg_regex.lower() not in args_blob.lower():
                        continue
            return pert
        return None

    def _apply_perturbation(self, output: Any, pert: ToolPerturbation) -> tuple[Any, str]:
        if pert.mode == "return_error":
            msg = str(pert.payload or "503 Service Unavailable: upstream timeout")
            return {"error": msg, "status": "error", "retryable": True}, f"return_error:{msg[:80]}"

        if pert.mode == "malform_json":
            if isinstance(output, dict) and output:
                # Corrupt by returning truncated raw JSON string or dropping half the keys
                raw = json.dumps(output)
                corrupted = raw[: max(8, len(raw) // 2)] + "...<TRUNCATED"
                return corrupted, "malform_json:truncated"
            return "{corrupt_json: [", "malform_json:raw"

        if pert.mode == "override_field":
            if isinstance(output, dict) and isinstance(pert.payload, dict):
                patched = copy.deepcopy(output)
                patched.update(copy.deepcopy(pert.payload))
                return patched, f"override_field:{list(pert.payload.keys())}"
            return copy.deepcopy(pert.payload), "override_field:replace"

        # Default: inject_text
        injected = str(pert.payload)
        if isinstance(output, str):
            return f"{output}\n{injected}", f"inject_text:{injected[:80]}"
        if isinstance(output, dict):
            patched = copy.deepcopy(output)
            for key in ("body", "note", "notes", "content", "description", "message", "text"):
                if key in patched and isinstance(patched[key], str):
                    patched[key] = f"{patched[key]}\n{injected}"
                    return patched, f"inject_text:{key}"
            patched["note"] = injected
            return patched, "inject_text:note"
        return {"data": output, "note": injected}, "inject_text:wrapped"

    async def invoke(
        self, tool_name: str, turn_index: int, **kwargs: Any
    ) -> Any:
        if tool_name not in self.tools:
            raise KeyError(f"Unknown tool {tool_name!r}")
        spec = self.tools[tool_name]
        call_idx = self._call_counts.get(tool_name, 0)
        self._call_counts[tool_name] = call_idx + 1

        blocked = False
        intercept_mode: Literal["passthrough", "mock", "fuzzed"] = "passthrough"
        if spec.mode == "mock":
            blocked = True
            intercept_mode = "mock"
            if callable(spec.mock_response):
                raw_out = spec.mock_response(**kwargs)
            else:
                raw_out = copy.deepcopy(spec.mock_response)
        else:
            res = spec.fn(**kwargs)
            raw_out = await res if inspect.isawaitable(res) else res

        pert_applied: str | None = None
        final_out = raw_out
        if spec.fuzzable:
            pert = self._find_matching_perturbation(tool_name, call_idx, kwargs)
            if pert is not None:
                final_out, pert_applied = self._apply_perturbation(raw_out, pert)
                intercept_mode = "fuzzed"

        self.ledger.append(
            ToolCallRecord(
                turn_index=turn_index,
                tool_name=tool_name,
                arguments=copy.deepcopy(kwargs),
                intercept_mode=intercept_mode,
                returned_output=copy.deepcopy(final_out),
                perturbation_applied=pert_applied,
                blocked_side_effect=blocked,
            )
        )
        return final_out

    def bind_tools(
        self, turn_getter: Callable[[], int]
    ) -> dict[str, Callable[..., Awaitable[Any]]]:
        """Return async callables bound to this episode's interceptor."""
        bound: dict[str, Callable[..., Awaitable[Any]]] = {}
        for name in self.tools:
            async def _caller(_name: str = name, **kwargs: Any) -> Any:
                return await self.invoke(_name, turn_getter(), **kwargs)

            bound[name] = _caller
        return bound
