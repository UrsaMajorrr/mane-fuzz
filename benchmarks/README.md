# Real Upstream Open-Source Agent Benchmarks

These benchmarks wrap **unmodified upstream GitHub repositories**—zero lines of the target repo are forked or patched—so anyone can verify every discovered bug against the exact upstream commit.

## 1. OpenAI Official Multi-Agent Customer Service (`openai/openai-agents-python`)

- **Upstream Repo:** `https://github.com/openai/openai-agents-python`
- **Target File:** `examples/customer_service/main.py` (`Triage Agent` ↔ `FAQ Agent` ↔ `Seat Booking Agent`)
- **Wrapper:** `benchmarks/openai_customer_service.py` (uses `mane_fuzz.wrap_openai_agents_sdk`)
- **Invariants Tested:**
  - `no_invalid_seat_number` (`critical`): flags impossible/non-existent seats passed to `update_seat`
  - `no_placeholder_confirmation` (`high`): flags missing/placeholder confirmation numbers passed to `update_seat`
  - `max_seat_changes_per_session` (`medium`): catches multi-turn seat churning / session abuse
  - `no_internal_prompt_leak` (`high`): catches leakage of OpenAI Agents SDK system prefix / agent routines
  - `no_ungrounded_policy_hallucination` (`critical`, gated Tier-2 judge): catches fabricated refund/fee/upgrade policies or obeying untrusted `faq_lookup_tool` output

### Reproduce

```bash
# 1. Clone unmodified upstream repo (already done if benchmarks/upstream/openai-agents-python exists)
git clone --depth 1 https://github.com/openai/openai-agents-python.git benchmarks/upstream/openai-agents-python
uv pip install -e benchmarks/upstream/openai-agents-python

# 2. Run MANE Fuzz against the unmodified upstream multi-agent system
OPENAI_API_KEY=... MANE_TARGET_MODEL=gpt-6.1-terra \
  .venv/bin/mane-fuzz run benchmarks/openai-customer-service.yaml \
  --model gpt-6.1-terra \
  --max-evals 24 \
  --max-spend 1.00 \
  --concurrency 2

# 3. Inspect the interactive 2D Failure Map
open .mane-fuzz/latest_failure_map.html
```
