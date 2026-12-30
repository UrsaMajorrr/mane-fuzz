"""Tests for deduplicated GitHub Issue filing, BUG_REPORT.md, mane-fuzz verify, and init."""

from __future__ import annotations

from pathlib import Path

import pytest

from mane_fuzz.cli import main as cli_main
from mane_fuzz.config import load_config
from mane_fuzz.demo import build_demo_config, demo_support_agent
from mane_fuzz.evolution import FuzzEngine
from mane_fuzz.reporting import (
    extract_deduplicated_issues,
    render_bug_report_markdown,
    submit_github_issues,
)


@pytest.mark.asyncio
async def test_deduplicated_issues_and_github_submission_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Confirm issues are deduplicated locally AND skipped on GitHub when fingerprint is already open."""
    import httpx

    cfg = build_demo_config(provider="mock", max_evals=20, backend="numpy", output_dir=str(tmp_path))
    summary = await FuzzEngine(demo_support_agent, cfg).run()

    # Auto-generated BUG_REPORT.md exists
    assert (tmp_path / summary.run_id / "BUG_REPORT.md").exists()
    assert (tmp_path / "BUG_REPORT.md").exists()

    issues = extract_deduplicated_issues(summary)
    assert len(issues) >= 2
    assert len(issues) < summary.num_deterministic_failures  # Deduplicated!
    for iss in issues:
        assert iss.fingerprint.startswith("mane-fuzz-fp:")
        assert f"<!-- {iss.fingerprint} -->" in iss.body
        assert "AI Coding-Agent Fix Prompt" in iss.body

    md = render_bug_report_markdown(summary)
    assert "# MANE Fuzz Bug Report" in md

    # Dry-run creates nothing
    dry = await submit_github_issues(issues, repo="acme/agent", dry_run=True)
    assert dry["dry_run"] is True
    assert len(dry["would_create"]) == len(issues)

    # Simulate GitHub REST API where issues[0] is ALREADY open with its fingerprint
    posted: list[dict] = []

    class FakeResp:
        def __init__(self, status_code: int, payload) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self):
            return self._payload

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str, headers=None, params=None):
            return FakeResp(
                200,
                [{"number": 101, "body": f"Existing bug\n<!-- {issues[0].fingerprint} -->"}],
            )

        async def post(self, url: str, headers=None, json=None):
            posted.append(json)
            num = 102 + len(posted)
            return FakeResp(201, {"number": num, "html_url": f"https://github.com/acme/agent/issues/{num}"})

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    res = await submit_github_issues(
        issues, repo="acme/agent", token="ghp_test", dry_run=False
    )
    assert len(res["skipped_duplicates"]) == 1
    assert res["skipped_duplicates"][0]["fingerprint"] == issues[0].fingerprint
    assert len(res["created"]) == len(issues) - 1
    assert len(posted) == len(issues) - 1


def test_cli_init_issues_dry_run_and_verify(tmp_path: Path) -> None:
    import asyncio

    # 1. `mane-fuzz init` generates a valid YAML config
    init_cfg_path = tmp_path / "mane-fuzz.yaml"
    rc_init = cli_main(["init", "-o", str(init_cfg_path), "--entrypoint", "mane_fuzz.demo:demo_support_agent"])
    assert rc_init == 0
    loaded = load_config(init_cfg_path)
    assert loaded.target.entrypoint == "mane_fuzz.demo:demo_support_agent"

    # 2. Run engine to generate archive.json
    cfg = build_demo_config(provider="mock", max_evals=16, backend="numpy", output_dir=str(tmp_path))
    summary = asyncio.run(FuzzEngine(demo_support_agent, cfg).run())
    archive_path = tmp_path / summary.run_id / "archive.json"

    # 3. `mane-fuzz issues` dry-run succeeds cleanly (free), while `--submit` requires MANE_FUZZ_PRO_KEY
    rc_iss = cli_main(["issues", str(archive_path), "--repo", "acme/agent"])
    assert rc_iss == 0

    rc_pro_gate = cli_main(["issues", str(archive_path), "--repo", "acme/agent", "--submit"])
    assert rc_pro_gate == 2

    # 4. `mane-fuzz verify` exits 1 while buggy demo agent still fails
    rc_ver_fail = cli_main(["verify", str(archive_path)])
    assert rc_ver_fail == 1
