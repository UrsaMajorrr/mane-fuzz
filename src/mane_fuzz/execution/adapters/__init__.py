"""Real-world target adapters: OpenAI tool loops, LangGraph, HTTP staging, and MCP proxy."""

from mane_fuzz.execution.adapters.http_client import build_http_chat_agent
from mane_fuzz.execution.adapters.langgraph import wrap_langgraph_agent
from mane_fuzz.execution.adapters.mcp_proxy import MCPToolProxy
from mane_fuzz.execution.adapters.openai_agent import build_openai_tool_agent
from mane_fuzz.execution.adapters.openai_agents_sdk import wrap_openai_agents_sdk

__all__ = [
    "MCPToolProxy",
    "build_http_chat_agent",
    "build_openai_tool_agent",
    "wrap_langgraph_agent",
    "wrap_openai_agents_sdk",
]
