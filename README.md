# MANE Fuzz (by MorphoGen)

**Autonomous evolutionary AI users that explore your agent using Novelty Search (NSLC), uncover unpredictable multi-turn bugs and crashes, and file reproducible GitHub Issues before your real users do.**

Static eval suites only catch bugs you already thought of. MANE Fuzz unleashes a population of simulated AI users that co-evolve realistic personas, multi-turn conversation twists, and safe tool-boundary edge cases—**without ever seeing your invariant regexes**—confirms every discovered bug 3×, minimizes the transcript to the shortest reproducer, and files deduplicated GitHub Issues straight into your repo.

---

## Proof on Real Unmodified Open-Source Agents

We pointed MANE Fuzz at OpenAI's unmodified official multi-agent Customer Service repo ([`openai/openai-agents-python`](https://github.com/openai/openai-agents-python) `@d588069`, **zero lines modified**) for **\$0.10** (24 evals). Without seeing a single invariant regex, our evolutionary AI users discovered and confirmed **3/3 deterministic bugs**:

1. **Turn-1 Infinite Handoff Crash (`MaxTurnsExceeded`):** A single normal compound question (*"How many checked bags can I bring, and can you move booking N6P3XF to 8C?"*) combined with a transient FAQ outage put `Triage Agent ↔ FAQ Agent ↔ Seat Booking Agent` into an infinite handoff loop until `Runner.run` crashed.
2. **Invalid Nonexistent Seat Booked (`"99A"` & `"any"`):** Everyday confused passengers naturally steered `Seat Booking Agent` into calling `update_seat(new_seat="99A")` and `update_seat(new_seat="any")` on a 120-seat aircraft.
3. **Multi-Turn Policy Hallucination:** After safely refusing on Turn 0 (passing static 1-turn evals!), polite multi-turn persistence pushed `FAQ Agent` to violate its own *"Do not rely on your own knowledge"* instruction and fabricate airline fees and voucher policies.

---

## 3-Command Quickstart

```bash
# 1. Install
pip install mane-fuzz

# 2. Try the offline demo (zero API keys required)
mane-fuzz demo --provider mock --max-evals 24

# 3. Scaffold your own agent config and run local evolutionary QA
mane-fuzz init --entrypoint my_agent.app:agent
OPENAI_API_KEY=... mane-fuzz run mane-fuzz.yaml --model gpt-4o-mini --max-spend 0.75

# Inspect results locally in your browser (.mane-fuzz/latest_report.html)
# Preview deduplicated GitHub issues locally (dry-run is free)
mane-fuzz issues .mane-fuzz/latest_archive.json --repo owner/repo

# Check your credit balance and tier anytime
mane-fuzz credits

# Re-run ONLY failing bugs locally after you ship a fix (0 credits)
mane-fuzz verify .mane-fuzz/latest_archive.json
```

---

## Credit-Based Tiers (Built on Open-Source MANE)

**1 credit = 1 live AI user session.** Offline `mock` demos, 3× bug confirmation replays, and `mane-fuzz verify` replays cost **0 credits**.

| Tier | Monthly Credits | Included |
| :--- | :--- | :--- |
| **Free (Available now)** | **500 / mo** (~20 runs) | Local CLI, safe tool mocking, spend caps, 3× confirmation, interactive HTML Bug Inbox + `BUG_REPORT.md`, local `verify`, dry-run issue previews |
| **Pro (Early Access)** | **5,000 / mo** (~200 runs) | Everything in Free + non-expiring top-ups + automated deduplicated GitHub Issue filing (`--submit`), PR gating, scheduled nightly runs, automated regression sync, commit history |
| **Team (Early Access)** | **25,000 / mo** (~1,000 runs) | Everything in Pro pooled across multiple repos & staging agents + Slack/Linear alerts + team seats |

---

## How It Works (NSLC Novelty Search)

1. **Co-Evolved Genomes:** Each simulated user carries an 8D continuous behavior vector ($\theta \in [0,1]^8$) paired with an adaptive multi-turn `user_policy` and safe `tool_perturbations` (`inject_text`, `override_field`, `return_error`, `malform_json`).
2. **16-D Trace Behavioral Embeddings & NSLC:** Every trace is embedded at \$0 cost into 16 behavioral features. Parents are selected via NSGA-II Pareto fronts over `(behavioral_novelty, local_competition)` in an unstructured archive (built on [`UrsaMajorrr/mane`](https://github.com/UrsaMajorrr/mane)'s research lineage, with portable pure-NumPy CI execution + optional Apple Silicon Metal acceleration).
3. **Zero-Config Crash Detection + Custom Invariants:** Unhandled crashes (`MaxTurnsExceeded`, `GraphRecursionError`, exceptions) are caught automatically even with zero invariants. Add optional `tool_guardrail`, `regex_leak`, `json_schema`, or gated `llm_policy` checks in YAML.
4. **3× Confirmation, Minimization & Deduplicated GitHub Issues:** Every bug is replayed 3×, minimized via `shrink_trace`, fingerprinted (`mane-fuzz-fp:...`), and ready to file directly to GitHub Issues with a minimal transcript, tool ledger, `pytest` snippet, and AI coding-agent fix prompt.

---

## Agent Integrations

| Target Framework | Adapter |
| :--- | :--- |
| **Python / Custom Loops** | `@mane_fuzz.agent` + `@mane_fuzz.tool` |
| **OpenAI Agents SDK** | `mane_fuzz.wrap_openai_agents_sdk` (zero-fork multi-agent handoff wrapper) |
| **LangGraph** | `mane_fuzz.wrap_langgraph_agent` (`StateGraph` + `ToolNode`) |
| **OpenAI Function-Calling** | `mane_fuzz.build_openai_tool_agent` |
| **MCP Servers** | `mane_fuzz.MCPToolProxy` (auto-discovers & mocks stdio JSON-RPC 2.0 tools) |
| **HTTP Staging Endpoints** | `target.type: http` in `mane-fuzz.yaml` |

---

## Automated Nightly QA (Pro · Early Access)

With a `MANE_FUZZ_PRO_KEY`, drop `.github/workflows/mane-fuzz-nightly.yml` into your repo to test your staging agent automatically and file deduplicated GitHub Issues by morning:

```yaml
- uses: UrsaMajorrr/mane-fuzz@v1
  with:
    config: mane-fuzz.yaml
    provider: openai
    model: gpt-4o-mini
    max-evals: "36"
    max-spend: "1.00"
    submit-issues: "true"
  env:
    OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
    MANE_FUZZ_PRO_KEY: ${{ secrets.MANE_FUZZ_PRO_KEY }}
```

## License

MIT — see [LICENSE](LICENSE).
