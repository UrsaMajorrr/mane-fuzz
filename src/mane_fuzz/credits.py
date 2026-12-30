"""Unified credit ledger and tier gating for MANE Fuzz.

Pricing & metering rules:
- 1 credit = 1 evaluated AI user session against a live agent.
- 0 credits for offline `--provider mock` demos, 3x bug confirmation replays,
  and `mane-fuzz verify` fix-verification replays.
- Free tier includes 500 credits/month (resets each UTC calendar month).
- Pro (5,000 credits/mo) and Team (25,000 credits/mo) include higher credit
  allowances plus automated repo/CI features (GitHub Issue filing, PR gating,
  nightly runs, regression sync, and alerts).
- Top-up bonus credits never expire.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

TierName = Literal["free", "pro", "team"]

TIER_CONFIG: dict[TierName, dict[str, Any]] = {
    "free": {
        "label": "Free",
        "monthly_credits": 500,
        "features": frozenset(
            {
                "local_runs",
                "html_report",
                "verify",
                "issues_preview",
            }
        ),
    },
    "pro": {
        "label": "Pro",
        "monthly_credits": 5_000,
        "features": frozenset(
            {
                "local_runs",
                "html_report",
                "verify",
                "issues_preview",
                "automated_github_issues",
                "pr_gating",
                "nightly_ci",
                "regression_sync",
            }
        ),
    },
    "team": {
        "label": "Team",
        "monthly_credits": 25_000,
        "features": frozenset(
            {
                "local_runs",
                "html_report",
                "verify",
                "issues_preview",
                "automated_github_issues",
                "pr_gating",
                "nightly_ci",
                "regression_sync",
                "multi_repo",
                "slack_linear_alerts",
                "team_history",
            }
        ),
    },
}


class InsufficientCreditsError(RuntimeError):
    """Raised when an account has 0 credits left before starting a live run."""


@dataclass(frozen=True)
class CreditBalance:
    tier: TierName
    period: str
    monthly_limit: int
    used_this_month: int
    bonus_credits: int

    @property
    def monthly_remaining(self) -> int:
        return max(0, self.monthly_limit - self.used_this_month)

    @property
    def remaining(self) -> int:
        return self.monthly_remaining + max(0, self.bonus_credits)

    @property
    def features(self) -> frozenset[str]:
        return TIER_CONFIG[self.tier]["features"]

    def has_feature(self, feature: str) -> bool:
        return feature in self.features


def _current_period() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def resolve_active_tier(stored_tier: str = "free") -> TierName:
    """Resolve active tier from license key / env override or stored local state."""
    pro_key = os.environ.get("MANE_FUZZ_PRO_KEY", "").strip()
    if pro_key:
        if pro_key.startswith("mf_team_"):
            return "team"
        return "pro"
    if stored_tier in ("free", "pro", "team"):
        return stored_tier  # type: ignore[return-value]
    return "free"


def default_ledger_path() -> Path:
    override = os.environ.get("MANE_FUZZ_CREDITS_PATH", "").strip()
    if override:
        return Path(override)
    return Path.home() / ".config" / "mane-fuzz" / "credits.json"


class CreditLedger:
    """Persistent local credit ledger with monthly resets and non-expiring bonus credits."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_ledger_path()

    def _load_raw(self) -> dict[str, Any]:
        period = _current_period()
        default_state: dict[str, Any] = {
            "tier": "free",
            "period": period,
            "used_this_month": 0,
            "bonus_credits": 0,
            "history": [],
        }
        try:
            if not self.path.exists():
                return default_state
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return default_state
        except (OSError, json.JSONDecodeError):
            return default_state

        # Roll over monthly allowance when UTC month advances (bonus credits never expire)
        if data.get("period") != period:
            data["period"] = period
            data["used_this_month"] = 0
        data.setdefault("tier", "free")
        data.setdefault("used_this_month", 0)
        data.setdefault("bonus_credits", 0)
        data.setdefault("history", [])
        return data

    def _save_raw(self, data: dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            # Best-effort if running in a read-only container filesystem
            pass

    def balance(self) -> CreditBalance:
        data = self._load_raw()
        tier = resolve_active_tier(str(data.get("tier", "free")))
        return CreditBalance(
            tier=tier,
            period=str(data["period"]),
            monthly_limit=int(TIER_CONFIG[tier]["monthly_credits"]),
            used_this_month=int(data.get("used_this_month", 0)),
            bonus_credits=int(data.get("bonus_credits", 0)),
        )

    def has_feature(self, feature: str) -> bool:
        return self.balance().has_feature(feature)

    def history(self, limit: int = 10) -> list[dict[str, Any]]:
        data = self._load_raw()
        entries = data.get("history", [])
        if not isinstance(entries, list):
            return []
        return list(entries[-limit:])

    def ensure_available(self, requested: int) -> tuple[int, CreditBalance]:
        """Return (allowed_sessions, balance) or raise InsufficientCreditsError if 0 left."""
        bal = self.balance()
        if bal.remaining <= 0:
            raise InsufficientCreditsError(
                f"No MANE Fuzz credits remaining for {bal.period} "
                f"(tier={bal.tier}, {bal.used_this_month}/{bal.monthly_limit} used, "
                f"bonus={bal.bonus_credits}). Upgrade to Pro (5,000 credits/mo) or add a credit top-up."
            )
        return min(max(1, requested), bal.remaining), bal

    def consume(
        self,
        amount: int,
        *,
        run_id: str,
        provider: str,
        target: str = "",
    ) -> CreditBalance:
        """Deduct credits (monthly allowance first, then non-expiring bonus credits)."""
        if amount <= 0:
            return self.balance()

        data = self._load_raw()
        tier = resolve_active_tier(str(data.get("tier", "free")))
        monthly_limit = int(TIER_CONFIG[tier]["monthly_credits"])
        used = int(data.get("used_this_month", 0))
        bonus = int(data.get("bonus_credits", 0))

        monthly_avail = max(0, monthly_limit - used)
        from_monthly = min(amount, monthly_avail)
        from_bonus = min(amount - from_monthly, max(0, bonus))

        data["used_this_month"] = used + from_monthly
        data["bonus_credits"] = max(0, bonus - from_bonus)
        hist = list(data.get("history", []))
        hist.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "run_id": run_id,
                "credits": int(amount),
                "provider": provider,
                "target": target,
                "tier": tier,
            }
        )
        data["history"] = hist[-50:]
        self._save_raw(data)

        return CreditBalance(
            tier=tier,
            period=str(data["period"]),
            monthly_limit=monthly_limit,
            used_this_month=int(data["used_this_month"]),
            bonus_credits=int(data["bonus_credits"]),
        )

    def add_bonus_credits(self, amount: int, *, note: str = "credit_pack") -> CreditBalance:
        """Add non-expiring top-up credits."""
        if amount <= 0:
            return self.balance()
        data = self._load_raw()
        data["bonus_credits"] = int(data.get("bonus_credits", 0)) + int(amount)
        hist = list(data.get("history", []))
        hist.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "run_id": note,
                "credits": -int(amount),
                "provider": "topup",
                "target": "",
                "tier": resolve_active_tier(str(data.get("tier", "free"))),
            }
        )
        data["history"] = hist[-50:]
        self._save_raw(data)
        return self.balance()
