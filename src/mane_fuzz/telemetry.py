"""Optional, privacy-first CLI usage analytics for MANE Fuzz.

Guarantees:
- Never collects prompts, transcripts, tool outputs, source code, repo names, or API keys.
- Respects `DO_NOT_TRACK=1`, `MANE_FUZZ_NO_TELEMETRY=1`, and automatically skips during pytest.
- Sends anonymous command counts to Supabase (`analytics_events`, insert-only RLS via publishable key),
  or to PostHog / a custom webhook when configured via environment variables.
- Best-effort with a strict 1.5s timeout; never blocks or fails CLI commands.
"""

from __future__ import annotations

import os
import platform
import sys
import uuid
from pathlib import Path
from typing import Any

import httpx

from mane_fuzz import __version__

DEFAULT_SUPABASE_URL: str = "https://ovpygxrxhjkwmfdcxzvg.supabase.co"
DEFAULT_SUPABASE_PUBLISHABLE_KEY: str = "sb_publishable_NODSdDPPmuRXuYVcOdL89A_heCWsshQ"
DEFAULT_POSTHOG_KEY: str = ""
DEFAULT_POSTHOG_HOST: str = "https://us.i.posthog.com"
DEFAULT_TELEMETRY_URL: str = ""


def telemetry_disabled() -> bool:
    """Return True when the user has opted out via standard environment flags."""
    for var in ("DO_NOT_TRACK", "MANE_FUZZ_NO_TELEMETRY"):
        val = os.environ.get(var, "").strip().lower()
        if val in ("1", "true", "yes", "on"):
            return True
    return False


def get_anonymous_id(config_dir: Path | None = None) -> str:
    """Return a persistent random UUIDv4 stored locally (never tied to user identity)."""
    base = config_dir or (Path.home() / ".config" / "mane-fuzz")
    id_file = base / "anonymous_id"
    try:
        if id_file.exists():
            existing = id_file.read_text(encoding="utf-8").strip()
            if existing:
                return existing
        base.mkdir(parents=True, exist_ok=True)
        new_id = str(uuid.uuid4())
        id_file.write_text(new_id, encoding="utf-8")
        return new_id
    except OSError:
        return str(uuid.uuid4())


def build_event_payload(
    event: str,
    properties: dict[str, Any] | None = None,
    *,
    distinct_id: str | None = None,
) -> dict[str, Any]:
    """Construct a strictly sanitized, non-PII analytics event payload."""
    allowed_extra_keys = {
        "command",
        "provider",
        "backend",
        "evals",
        "bugs_found",
        "unique_issues",
        "dry_run",
        "export_format",
        "passed",
        "duration_ms",
        "exit_code",
    }
    clean_props: dict[str, Any] = {
        "app": "mane-fuzz",
        "version": __version__,
        "os": platform.system().lower(),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "is_ci": bool(os.environ.get("CI")),
    }
    for k, v in (properties or {}).items():
        if k in allowed_extra_keys and isinstance(v, (str, int, float, bool)):
            clean_props[k] = v

    return {
        "source": "cli",
        "event": event,
        "distinct_id": distinct_id or get_anonymous_id(),
        "properties": clean_props,
    }


def track_cli_event(
    event: str,
    properties: dict[str, Any] | None = None,
    *,
    timeout_s: float = 1.5,
    allow_in_tests: bool = False,
) -> bool:
    """Send a best-effort anonymous telemetry event if configured and not opted out.

    Returns True if an event was dispatched cleanly, False if skipped or failed.
    """
    if telemetry_disabled():
        return False
    if not allow_in_tests and os.environ.get("PYTEST_CURRENT_TEST"):
        return False

    posthog_key = os.environ.get("MANE_FUZZ_POSTHOG_KEY", "").strip() or DEFAULT_POSTHOG_KEY
    posthog_host = os.environ.get("MANE_FUZZ_POSTHOG_HOST", "").strip() or DEFAULT_POSTHOG_HOST
    webhook_url = os.environ.get("MANE_FUZZ_TELEMETRY_URL", "").strip() or DEFAULT_TELEMETRY_URL
    supabase_url = os.environ.get("MANE_FUZZ_SUPABASE_URL", "").strip() or DEFAULT_SUPABASE_URL
    supabase_key = (
        os.environ.get("MANE_FUZZ_SUPABASE_PUBLISHABLE_KEY", "").strip()
        or DEFAULT_SUPABASE_PUBLISHABLE_KEY
    )

    payload = build_event_payload(event, properties)
    try:
        if posthog_key:
            url = f"{posthog_host.rstrip('/')}/capture/"
            body = {
                "api_key": posthog_key,
                "event": payload["event"],
                "distinct_id": payload["distinct_id"],
                "properties": payload["properties"],
            }
            httpx.post(url, json=body, timeout=timeout_s)
            return True
        if webhook_url:
            httpx.post(webhook_url, json=payload, timeout=timeout_s)
            return True
        if supabase_url and supabase_key:
            url = f"{supabase_url.rstrip('/')}/rest/v1/analytics_events"
            httpx.post(
                url,
                headers={
                    "Content-Type": "application/json",
                    "apikey": supabase_key,
                    "Prefer": "return=minimal",
                },
                json=payload,
                timeout=timeout_s,
            )
            return True
    except Exception:
        return False
    return False
