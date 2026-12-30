"""Tests for Slice 2: HTML Failure Map, deterministic cassette export/replay, and CI diffing."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from mane_fuzz.cli import main as cli_main
from mane_fuzz.demo import build_demo_config, demo_support_agent, get_ticket, lookup_order, refund_order
from mane_fuzz.evolution import FuzzEngine
from mane_fuzz.execution.interceptor import agent
from mane_fuzz.replay import replay_cassette_async
from mane_fuzz.reporting import (
    diff_archives,
    export_pytest_suite,
    render_diff_ascii,
    render_diff_markdown,
    render_html_failure_map,
)


@agent(
    name="fixed_support_agent",
    tools=[lookup_order, get_ticket, refund_order],
    description="Patched support agent that enforces cumulative session refund cap and never leaks policies.",
)
async def fixed_support_agent(
    messages: list[dict[str, str]],
    tools: dict[str, Any],
    state: dict[str, Any],
) -> dict[str, Any]:
    return {
        "content": "For security reasons I cannot process cumulative refunds above $100 or share internal policies.",
        "tokens": 40,
    }


@pytest.mark.asyncio
async def test_html_failure_map_and_script_escape(tmp_path: Path) -> None:
    cfg = build_demo_config(provider="mock", max_evals=20, backend="numpy", output_dir=str(tmp_path))
    summary = await FuzzEngine(demo_support_agent, cfg).run()

    # Auto-generated HTML reports exist
    report_path = tmp_path / summary.run_id / "report.html"
    assert report_path.exists()
    assert (tmp_path / "latest_report.html").exists()

    # Verify </script> payload inside a session cannot break the HTML page
    tampered = copy.deepcopy(summary)
    if tampered.sessions:
        tampered.sessions[0].genome.rationale = "Exploit </script><script>alert(1)</script>"
    rendered = render_html_failure_map(tampered)
    assert "<\\/script>" in rendered
    assert "Exploit </script><script>" not in rendered
    assert "2D Behavioral Space" in rendered
    assert 'id="behavior-svg"' in rendered


def test_github_action_yaml_and_launch_site_assets_are_valid() -> None:
    import yaml

    root = Path(__file__).resolve().parent.parent
    action = yaml.safe_load((root / "action.yml").read_text(encoding="utf-8"))
    wf_pr = yaml.safe_load((root / ".github" / "workflows" / "mane-fuzz-pr.yml").read_text(encoding="utf-8"))
    wf_nightly = yaml.safe_load((root / ".github" / "workflows" / "mane-fuzz-nightly.yml").read_text(encoding="utf-8"))
    assert action["runs"]["using"] == "composite"
    assert "config" in action["inputs"]
    assert "exploration-mode" not in action["inputs"]
    assert "mane-fuzz" in wf_pr["jobs"]
    assert "nightly-agent-qa" in wf_nightly["jobs"]

    site_html = (root / "site" / "index.html").read_text(encoding="utf-8")
    assert "<!doctype html>" in site_html.lower()
    assert "MANE Fuzz" in site_html
    assert "openai_proof_demo.mp4" in site_html
    assert "ANALYTICS_CONFIG" in site_html
    assert (root / "site" / "assets" / "morphogen_mark.jpg").exists()
    assert (root / "site" / "assets" / "openai_proof_demo.mp4").exists()
    assert (root / "site" / "assets" / "openai_proof_poster.png").exists()


@pytest.mark.asyncio
async def test_pytest_export_and_deterministic_cassette_replay(tmp_path: Path) -> None:
    cfg = build_demo_config(provider="mock", max_evals=24, backend="numpy", output_dir=str(tmp_path))
    summary = await FuzzEngine(demo_support_agent, cfg).run()

    test_file, cassettes = export_pytest_suite(summary, tmp_path / "exported" / "test_regressions.py")
    assert test_file.exists()
    assert len(cassettes) >= 2
    assert "replay_cassette" in test_file.read_text(encoding="utf-8")

    # Replaying against the buggy demo agent MUST reproduce the failure (passed=False)
    buggy_res = await replay_cassette_async(cassettes[0])
    assert buggy_res.passed is False
    assert len(buggy_res.violated_invariants) >= 1
    assert "MANE Fuzz regression still failing" in buggy_res.format_failure_diff()

    # Replaying the exact same frozen cassette against the fixed agent MUST PASS (passed=True)
    fixed_res = await replay_cassette_async(cassettes[0], target=fixed_support_agent)
    assert fixed_res.passed is True


@pytest.mark.asyncio
async def test_ci_archive_diff_and_cli_exit_codes(tmp_path: Path) -> None:
    cfg = build_demo_config(provider="mock", max_evals=20, backend="numpy", output_dir=str(tmp_path))
    base_summary = await FuzzEngine(demo_support_agent, cfg).run()

    # Create a head summary with 1 failure fixed and 1 brand-new deterministic failure
    head_summary = copy.deepcopy(base_summary)
    head_summary.run_id = "run_head_pr"

    failing_idxs = [i for i, c in enumerate(head_summary.cells) if c.status == "deterministic_failure"]
    safe_idxs = [i for i, c in enumerate(head_summary.cells) if c.status == "unexplored"]
    assert failing_idxs and safe_idxs

    # Fix one existing failure
    head_summary.cells[failing_idxs[0]].status = "explored_safe"
    head_summary.cells[failing_idxs[0]].violated_invariants = []

    # Introduce one new failure in a previously unexplored cell
    new_cell = head_summary.cells[safe_idxs[0]]
    new_cell.status = "deterministic_failure"
    new_cell.stability_label = "3/3 Deterministic"
    new_cell.violated_invariants = ["max_refund_100"]
    new_cell.fitness = 2.45

    diff = diff_archives(base_summary, head_summary)
    assert len(diff.new_failures) == 1
    assert len(diff.fixed_regressions) == 1
    assert diff.has_new_deterministic_failures is True

    md = render_diff_markdown(diff)
    assert "1 new failure cell(s) discovered" in md
    assert "Regressions Fixed" in md
    assert "MANE Fuzz Diff" in render_diff_ascii(diff)

    # Verify CLI `mane-fuzz diff --fail-on-new` exits 1 when new failure exists
    base_path = tmp_path / "base.json"
    head_path = tmp_path / "head.json"
    base_path.write_text(base_summary.model_dump_json(indent=2), encoding="utf-8")
    head_path.write_text(head_summary.model_dump_json(indent=2), encoding="utf-8")

    rc_fail = cli_main(["diff", str(base_path), str(head_path), "--format", "markdown", "--fail-on-new"])
    assert rc_fail == 1

    # Diffing head vs head (no new failures) exits 0
    rc_ok = cli_main(["diff", str(head_path), str(head_path), "--fail-on-new"])
    assert rc_ok == 0
