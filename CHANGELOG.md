# Changelog

## v1.0.0 — Initial Launch

- **Pure NSLC Novelty Search Engine:** Unstructured Novelty Search with Local Competition (Lehman & Stanley, 2011) over 16-D trace behavioral embeddings + POET-style User Archetype × Environment co-evolution. Completely blind to internal invariant regexes during exploration.
- **Automatic Crash & Infinite-Loop Capture:** Unhandled target exceptions (`MaxTurnsExceeded`, `GraphRecursionError`, assertions) automatically become `critical` `3/3` verified bugs with zero invariants configured.
- **Deduplicated GitHub Issue Auto-Filer (`mane-fuzz issues --submit`):** Embeds deterministic `mane-fuzz-fp:...` fingerprints so nightly/CI runs never file duplicate issues; includes minimal transcripts, tool ledgers, `pytest` repros, and AI coding-agent fix prompts.
- **Zero-Friction CLI:** `mane-fuzz init`, `mane-fuzz demo`, `mane-fuzz run`, `mane-fuzz issues`, `mane-fuzz verify`, `mane-fuzz export`, `mane-fuzz report`, and `mane-fuzz diff`.
- **Real-World Agent Adapters:** Python SDK (`@mane_fuzz.agent` / `@mane_fuzz.tool`), OpenAI Tool-Calling Loop, zero-fork OpenAI Agents SDK (`openai/openai-agents-python`), LangGraph (`StateGraph` + `ToolNode`), stdio MCP JSON-RPC 2.0 Proxy, and HTTP staging endpoints.
- **MorphoGen Standalone HTML Workbench (`report.html`):** Bug-Inbox-First triage view + 2D PCA Behavioral Space & Evolutionary Lineage Explorer.
- **GitHub Actions CI & Nightly QA (`action.yml`):** Automated PR comments and nightly issue filing.
