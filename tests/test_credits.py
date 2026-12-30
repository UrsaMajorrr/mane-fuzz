"""Tests for unified credit ledger, monthly rollovers, bonus top-ups, and engine metering."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mane_fuzz.cli import main as cli_main
from mane_fuzz.credits import CreditLedger, InsufficientCreditsError
from mane_fuzz.demo import build_demo_config, demo_support_agent
from mane_fuzz.evolution import FuzzEngine
from mane_fuzz.execution.llm_client import MockLLMClient


def test_credit_ledger_free_pro_team_and_bonus_rollover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MANE_FUZZ_PRO_KEY", raising=False)
    ledger_path = tmp_path / "credits.json"
    ledger = CreditLedger(ledger_path)

    # Free tier starts at 500 credits/month
    bal = ledger.balance()
    assert bal.tier == "free"
    assert bal.monthly_limit == 500
    assert bal.remaining == 500
    assert bal.has_feature("local_runs") is True
    assert bal.has_feature("automated_github_issues") is False

    # Deduct 480 monthly credits, add 50 bonus credits, then consume 40 (20 monthly + 20 bonus)
    ledger.consume(480, run_id="run_1", provider="openai", target="app:agent")
    ledger.add_bonus_credits(50, note="pack_50")
    after = ledger.consume(40, run_id="run_2", provider="openai", target="app:agent")
    assert after.used_this_month == 500
    assert after.monthly_remaining == 0
    assert after.bonus_credits == 30
    assert after.remaining == 30

    # Simulate UTC month rollover -> monthly allowance resets to 500, bonus credits persist!
    raw = json.loads(ledger_path.read_text(encoding="utf-8"))
    raw["period"] = "2020-01"
    ledger_path.write_text(json.dumps(raw), encoding="utf-8")
    rolled = ledger.balance()
    assert rolled.used_this_month == 0
    assert rolled.monthly_remaining == 500
    assert rolled.bonus_credits == 30
    assert rolled.remaining == 530

    # Pro & Team keys unlock larger monthly allowances + automated features
    monkeypatch.setenv("MANE_FUZZ_PRO_KEY", "mf_pro_test123")
    pro_bal = ledger.balance()
    assert pro_bal.tier == "pro"
    assert pro_bal.monthly_limit == 5_000
    assert pro_bal.has_feature("automated_github_issues") is True

    monkeypatch.setenv("MANE_FUZZ_PRO_KEY", "mf_team_test123")
    team_bal = ledger.balance()
    assert team_bal.tier == "team"
    assert team_bal.monthly_limit == 25_000
    assert team_bal.has_feature("slack_linear_alerts") is True


@pytest.mark.asyncio
async def test_engine_metering_mock_free_and_live_caps_at_remaining_credits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MANE_FUZZ_PRO_KEY", raising=False)
    ledger = CreditLedger(tmp_path / "credits.json")

    # 1. Mock demo consumes 0 credits
    mock_cfg = build_demo_config(provider="mock", max_evals=8, output_dir=str(tmp_path / "mock_out"))
    mock_summary = await FuzzEngine(demo_support_agent, mock_cfg, credit_ledger=ledger).run()
    assert mock_summary.credits_used == 0
    assert ledger.balance().remaining == 500

    # 2. Live provider (using injected MockLLMClient) caps to remaining credits and deducts 1 credit/session
    ledger.consume(495, run_id="prior", provider="openai")
    assert ledger.balance().remaining == 5

    live_cfg = build_demo_config(provider="openai", max_evals=12, output_dir=str(tmp_path / "live_out"))
    live_summary = await FuzzEngine(
        demo_support_agent,
        live_cfg,
        mutator_llm=MockLLMClient(),
        user_sim_llm=MockLLMClient(),
        credit_ledger=ledger,
    ).run()
    assert live_summary.total_evals == 5
    assert live_summary.credits_used == 5
    assert live_summary.credits_remaining == 0
    assert live_summary.stopped_reason == "credit_limit_reached"
    assert ledger.balance().remaining == 0

    # 3. Starting another live run at 0 credits raises InsufficientCreditsError
    with pytest.raises(InsufficientCreditsError):
        await FuzzEngine(
            demo_support_agent,
            live_cfg,
            mutator_llm=MockLLMClient(),
            user_sim_llm=MockLLMClient(),
            credit_ledger=ledger,
        ).run()


def test_cli_credits_command_outputs_balance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.delenv("MANE_FUZZ_PRO_KEY", raising=False)
    monkeypatch.setenv("MANE_FUZZ_CREDITS_PATH", str(tmp_path / "credits.json"))
    rc = cli_main(["credits"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "500 / 500 credits" in out
    assert "Tier:              free" in out
