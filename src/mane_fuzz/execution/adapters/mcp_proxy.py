"""Model Context Protocol (MCP) stdio JSON-RPC 2.0 tool discovery & proxy adapter."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

from mane_fuzz.execution.interceptor import ToolSpec


class MCPToolProxy:
    """Connects to a stdio MCP server, auto-discovers ToolSpecs, and proxies tool calls.

    Allows MANE Fuzz to intercept, mock destructive MCP tools (so writes/deletes/payments
    never fire), and fuzz read-tool outputs for any MCP-compatible agent.
    """

    def __init__(
        self,
        command: list[str],
        *,
        env: dict[str, str] | None = None,
        mock_tools: set[str] | None = None,
        mock_responses: dict[str, Any] | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.command = list(command)
        self.env = env
        self.mock_tools = set(mock_tools or set())
        self.mock_responses = dict(mock_responses or {})
        self.timeout = timeout
        self._proc: asyncio.subprocess.Process | None = None
        self._req_id = 0
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        self._proc = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=self.env,
        )
        await self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "mane-fuzz", "version": "0.1.0"},
            },
        )
        await self._notify("notifications/initialized", {})

    async def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                await asyncio.wait_for(self._proc.wait(), timeout=3.0)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None

    async def __aenter__(self) -> MCPToolProxy:
        await self.start()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        self._proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
        await self._proc.stdin.drain()

    async def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            self._req_id += 1
            req_id = self._req_id
            req = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
            self._proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
            await self._proc.stdin.drain()

            while True:
                line = await asyncio.wait_for(self._proc.stdout.readline(), timeout=self.timeout)
                if not line:
                    stderr_out = ""
                    if self._proc.stderr is not None:
                        stderr_out = (await self._proc.stderr.read()).decode("utf-8", errors="replace")[:300]
                    raise RuntimeError(f"MCP server closed stream unexpectedly: {stderr_out}")
                resp = json.loads(line.decode("utf-8"))
                if resp.get("id") != req_id:
                    continue
                if "error" in resp:
                    raise RuntimeError(f"MCP RPC error ({method}): {resp['error']}")
                return resp.get("result") or {}

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        result = await self._rpc("tools/call", {"name": name, "arguments": arguments})
        content = result.get("content") or []
        texts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
        if len(texts) == 1:
            try:
                return json.loads(texts[0])
            except json.JSONDecodeError:
                return texts[0]
        if texts:
            return "\n".join(texts)
        return result

    async def discover_tools(self) -> dict[str, ToolSpec]:
        """Query `tools/list` on the MCP server and return MANE Fuzz ToolSpecs."""
        result = await self._rpc("tools/list", {})
        specs: dict[str, ToolSpec] = {}
        for item in result.get("tools") or []:
            t_name = str(item["name"])
            is_mock = t_name in self.mock_tools
            mode: Literal["passthrough", "mock"] = "mock" if is_mock else "passthrough"

            async def _proxy_fn(_t: str = t_name, **kwargs: Any) -> Any:
                return await self.call_tool(_t, kwargs)

            specs[t_name] = ToolSpec(
                name=t_name,
                fn=_proxy_fn,
                description=str(item.get("description") or ""),
                parameters_schema=dict(item.get("inputSchema") or {"type": "object", "properties": {}}),
                mode=mode,
                fuzzable=not is_mock,
                mock_response=self.mock_responses.get(
                    t_name, {"status": "ok", "mocked_mcp_tool": t_name}
                ),
            )
        return specs
