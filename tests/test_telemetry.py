"""Tests for optional, privacy-first CLI telemetry."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from mane_fuzz.telemetry import (
    build_event_payload,
    get_anonymous_id,
    telemetry_disabled,
    track_cli_event,
)


def test_telemetry_respects_do_not_track_and_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.delenv("MANE_FUZZ_NO_TELEMETRY", raising=False)
    assert telemetry_disabled() is False

    monkeypatch.setenv("DO_NOT_TRACK", "1")
    assert telemetry_disabled() is True

    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.setenv("MANE_FUZZ_NO_TELEMETRY", "true")
    assert telemetry_disabled() is True


def test_payload_strips_unknown_and_sensitive_fields(tmp_path: Path) -> None:
    anon1 = get_anonymous_id(tmp_path)
    anon2 = get_anonymous_id(tmp_path)
    assert anon1 == anon2 and len(anon1) >= 32

    payload = build_event_payload(
        "cli_run",
        {
            "command": "run",
            "provider": "openai",
            "evals": 24,
            "bugs_found": 3,
            "api_key": "sk-secret",
            "prompt": "user secret message",
            "repo": "private/org-repo",
        },
        distinct_id=anon1,
    )
    assert payload["source"] == "cli"
    props = payload["properties"]
    assert props["command"] == "run"
    assert props["evals"] == 24
    assert "api_key" not in props
    assert "prompt" not in props
    assert "repo" not in props


def test_track_cli_event_dispatches_to_supabase_and_skips_in_pytest_or_dnt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[tuple[str, dict, dict]] = []

    def fake_post(url: str, json=None, headers=None, timeout=None):
        sent.append((url, json, headers or {}))
        return httpx.Response(201)

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.delenv("MANE_FUZZ_NO_TELEMETRY", raising=False)
    monkeypatch.delenv("MANE_FUZZ_POSTHOG_KEY", raising=False)
    monkeypatch.delenv("MANE_FUZZ_TELEMETRY_URL", raising=False)

    # Skips automatically during pytest unless allow_in_tests=True
    assert track_cli_event("cli_demo", {"command": "demo"}) is False
    assert sent == []

    # Dispatches to Supabase analytics_events using publishable apikey header (no JWT Bearer!)
    assert track_cli_event("cli_demo", {"command": "demo", "exit_code": 0}, allow_in_tests=True) is True
    assert len(sent) == 1
    url, body, headers = sent[0]
    assert url.endswith("/rest/v1/analytics_events")
    assert body["source"] == "cli"
    assert body["event"] == "cli_demo"
    assert headers["apikey"].startswith("sb_publishable_")
    assert headers["Prefer"] == "return=minimal"
    assert "Authorization" not in headers

    # Opt-out blocks dispatch
    monkeypatch.setenv("DO_NOT_TRACK", "1")
    assert track_cli_event("cli_demo", {"command": "demo"}, allow_in_tests=True) is False
    assert len(sent) == 1
