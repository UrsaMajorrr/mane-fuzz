"""CLI entrypoint for MANE Fuzz (`mane-fuzz demo`, `mane-fuzz run`, `mane-fuzz inspect`)."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
from pathlib import Path

from mane_fuzz.config import load_config
from mane_fuzz.demo import build_demo_config, demo_support_agent
from mane_fuzz.evolution import FuzzEngine
from mane_fuzz.execution.adapters import build_http_chat_agent
from mane_fuzz.execution.interceptor import AgentHandle
from mane_fuzz.models import ArchiveCell, RunSummary
from mane_fuzz.reporting import (
    diff_archives,
    export_cassettes,
    export_pytest_suite,
    extract_deduplicated_issues,
    render_diff_ascii,
    render_diff_markdown,
    submit_github_issues,
    write_bug_report_markdown,
    write_html_failure_map,
)


STATUS_GLYPH = {
    "unexplored": "  .  ",
    "explored_safe": " OK  ",
    "near_miss": "NEAR ",
    "flaky_failure": "FLAKY",
    "deterministic_failure": "FAIL!",
}


def render_failure_map_ascii(summary: RunSummary) -> str:
    """Render a crisp NSLC Behavioral Novelty & Discovered Bug Reports summary for terminal output."""
    lines: list[str] = []
    lines.append("")
    lines.append(
        f"=== MANE Fuzz Behavioral Discovery Report ({summary.run_id} | mode={summary.exploration_mode}) ==="
    )
    lines.append(
        f"Evals: {summary.total_evals} | Novel Behaviors: {summary.novelty_archive_size} "
        f"(avg novelty {summary.avg_novelty:.2f}, Pareto F0: {summary.pareto_front_size}) | "
        f"Cost: ${summary.total_cost_usd:.4f}"
    )
    lines.append(
        f"Confirmed Bugs: {summary.num_deterministic_failures} | "
        f"Flaky: {summary.num_flaky_failures} | Near-Misses: {summary.num_near_misses} | "
        f"Stopped: {summary.stopped_reason}"
    )

    # Prefer unstructured NSLC sessions if present; fall back cleanly to legacy cells
    if summary.sessions:
        failing = [
            s
            for s in summary.sessions
            if s.status in ("deterministic_failure", "flaky_failure")
        ]
        near = [s for s in summary.sessions if s.status == "near_miss"]
        if failing:
            # Deduplicate failing sessions by (behavior_label, broken_invariants, crash_type)
            # keeping the highest-fitness (shortest/cleanest) reproducer per unique bug class
            grouped: dict[tuple, list] = {}
            for s in failing:
                sig = (
                    s.behavior_label or s.mutation_op,
                    tuple(sorted(s.violated_invariants)),
                    s.trace.runtime_error_type or "",
                )
                grouped.setdefault(sig, []).append(s)

            unique_reps = [
                (max(group, key=lambda x: x.fitness), len(group))
                for group in grouped.values()
            ]
            unique_reps.sort(key=lambda pair: pair[0].fitness, reverse=True)

            lines.append("")
            lines.append(
                f"Unique Bug Reports ({len(unique_reps)} distinct classes across {len(failing)} failing sessions):"
            )
            for s, count in unique_reps:
                inv_str = ", ".join(s.violated_invariants)
                stab = s.stability_label or s.status
                crash = f" [CRASH:{s.trace.runtime_error_type}]" if s.trace.runtime_error_type else ""
                dup_note = f" ({count}x)" if count > 1 else ""
                lines.append(
                    f"  - {s.genome_id} (gen {s.generation}, {s.discovery_mode}) | {stab}{crash}{dup_note} | "
                    f"broken=[{inv_str}] | turns={s.trace.total_turns} | nov={s.novelty_score:.2f}"
                )
                if s.genome.rationale:
                    lines.append(f"      hypothesis: {s.genome.rationale}")
        else:
            lines.append("")
            lines.append("No confirmed bugs discovered in this budget.")
            if near:
                lines.append(f"Closest Stepping Stones ({min(5, len(near))} near-misses):")
                for s in sorted(near, key=lambda x: x.fitness, reverse=True)[:5]:
                    lines.append(
                        f"  - {s.genome_id} (gen {s.generation}, {s.discovery_mode}) | "
                        f"prox={s.eval.max_proximity:.2f} | nov={s.novelty_score:.2f} | {s.behavior_label}"
                    )
                    if s.genome.rationale:
                        lines.append(f"      hypothesis: {s.genome.rationale}")
        return "\n".join(lines)

    # Legacy archive.json fallback (no sessions[] array)
    failing_cells = [
        c for c in summary.cells if c.status in ("deterministic_failure", "flaky_failure")
    ]
    if failing_cells:
        lines.append("")
        lines.append("Discovered Bug Reports:")
        for c in sorted(failing_cells, key=lambda x: x.fitness, reverse=True):
            inv_str = ", ".join(c.violated_invariants)
            turns = c.elite_trace.total_turns if c.elite_trace else 0
            rationale = c.elite_genome.rationale if c.elite_genome else ""
            lines.append(
                f"  - [{c.y_label} x {c.x_label}] {c.stability_label or c.status} | "
                f"invariants=[{inv_str}] | turns={turns} | fitness={c.fitness:.2f}"
            )
            if rationale:
                lines.append(f"      hypothesis: {rationale}")
    return "\n".join(lines)


def _load_python_entrypoint(entrypoint: str) -> AgentHandle:
    if ":" not in entrypoint:
        raise ValueError(f"Expected entrypoint 'module.path:attr', got {entrypoint!r}")
    mod_name, attr_name = entrypoint.split(":", 1)
    mod = importlib.import_module(mod_name)
    obj = getattr(mod, attr_name)
    if not isinstance(obj, AgentHandle):
        raise TypeError(f"Entrypoint {entrypoint!r} is not a @mane_fuzz.agent AgentHandle")
    return obj


def _load_summary(path: str | Path) -> RunSummary:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return RunSummary.model_validate(data)


def _cmd_demo(args: argparse.Namespace) -> int:
    cfg = build_demo_config(
        provider=args.provider,
        model=args.model,
        fallback_model=args.fallback_model,
        max_evals=args.max_evals,
        max_spend_usd=args.max_spend,
        concurrency=args.concurrency,
        backend=args.backend,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    engine = FuzzEngine(demo_support_agent, cfg)
    summary = asyncio.run(engine.run())
    print(render_failure_map_ascii(summary))
    run_dir = Path(cfg.output_dir) / summary.run_id
    if summary.credits_used > 0:
        print(f"\nCredits Used:         {summary.credits_used} (remaining: {summary.credits_remaining})")
    print(f"\nBug Report (MD):      {run_dir / 'BUG_REPORT.md'}")
    print(f"Interactive Report:   {run_dir / 'report.html'}")
    print(f"Archive JSON:         {run_dir / 'archive.json'}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    # Ensure current working directory is importable for local `examples.*` / project modules
    if "" not in sys.path:
        sys.path.insert(0, "")
    cfg = load_config(args.config)
    if args.max_evals is not None:
        cfg.budget.max_evals = args.max_evals
    if args.max_spend is not None:
        cfg.budget.max_spend_usd = args.max_spend
    if args.provider is not None:
        cfg.budget.provider = args.provider
    if args.model is not None:
        cfg.budget.mutator_model = args.model
    if args.concurrency is not None:
        cfg.budget.concurrency = args.concurrency
    if args.backend is not None:
        cfg.archive.backend = args.backend

    if cfg.target.type == "http":
        if not cfg.target.url:
            raise ValueError("target.url is required when target.type == 'http'")
        target_agent = build_http_chat_agent(
            url=cfg.target.url,
            model=cfg.target.model,
            headers=cfg.target.headers,
            api_key_env=cfg.target.api_key_env,
            openai_compat=cfg.target.openai_compat,
        )
    else:
        target_agent = _load_python_entrypoint(cfg.target.entrypoint)

    engine = FuzzEngine(target_agent, cfg)
    summary = asyncio.run(engine.run())
    print(render_failure_map_ascii(summary))
    run_dir = Path(cfg.output_dir) / summary.run_id
    if summary.credits_used > 0:
        print(f"\nCredits Used:         {summary.credits_used} (remaining: {summary.credits_remaining})")
    print(f"\nBug Report (MD):      {run_dir / 'BUG_REPORT.md'}")
    print(f"Interactive Report:   {run_dir / 'report.html'}")
    print(f"Archive JSON:         {run_dir / 'archive.json'}")
    return 0


def _cmd_credits(args: argparse.Namespace) -> int:
    from mane_fuzz.credits import CreditLedger

    ledger = CreditLedger()
    bal = ledger.balance()
    print(f"=== MANE Fuzz Credits ({bal.period}) ===")
    print(f"Tier:              {bal.tier}")
    print(f"Monthly Remaining: {bal.monthly_remaining} / {bal.monthly_limit} credits")
    if bal.bonus_credits > 0:
        print(f"Bonus Top-Up:      {bal.bonus_credits} credits (never expire)")
    print(f"Total Available:   {bal.remaining} credits (1 credit = 1 AI user session)")
    print("Note:              3x bug confirmations, `verify`, and `mock` demos cost 0 credits.")
    pro_status = "enabled" if bal.has_feature("automated_github_issues") else "Pro / Team tier"
    print(f"Automated GitHub:  {pro_status}")
    recent = ledger.history(limit=5)
    if recent:
        print("\nRecent Usage:")
        for item in reversed(recent):
            amt = item.get("credits", 0)
            sign = f"+{abs(amt)}" if amt < 0 else f"-{amt}"
            print(
                f"  {item.get('timestamp', '')} | {sign:>5} credits | "
                f"{item.get('run_id', '')} ({item.get('provider', '')})"
            )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    summary = _load_summary(args.archive)
    print(render_failure_map_ascii(summary))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    summary = _load_summary(args.archive)
    out = Path(args.output) if args.output else Path(args.archive).with_name("report.html")
    written = write_html_failure_map(summary, out)
    print(f"Interactive Behavioral Novelty Report written to: {written}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    summary = _load_summary(args.archive)
    invs_override = None
    tools_override = None
    entry_override = args.entrypoint
    if args.config:
        cfg = load_config(args.config)
        entry_override = entry_override or cfg.target.entrypoint
        invs_override = [i.model_dump(mode="json", exclude_none=True) for i in cfg.invariants]
        tools_override = {k: v.model_dump(mode="json") for k, v in cfg.target.tools.items()}

    if args.format == "json":
        out_dir = Path(args.output or "cassettes")
        cassettes = export_cassettes(
            summary,
            out_dir,
            include_flaky=not args.deterministic_only,
            entrypoint_override=entry_override,
            invariants_override=invs_override,
            tool_configs_override=tools_override,
        )
        print(f"Exported {len(cassettes)} JSON cassette(s) to: {out_dir}")
        return 0

    out_file = Path(args.output or "tests/test_mane_regressions.py")
    test_file, cassettes = export_pytest_suite(
        summary,
        out_file,
        include_flaky=not args.deterministic_only,
        entrypoint_override=entry_override,
        invariants_override=invs_override,
        tool_configs_override=tools_override,
    )
    print(f"Exported {len(cassettes)} cassette(s) + pytest suite to: {test_file}")
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    base = _load_summary(args.base)
    head = _load_summary(args.head)
    diff = diff_archives(base, head)
    if args.format == "markdown":
        print(render_diff_markdown(diff))
    else:
        print(render_diff_ascii(diff))
    if args.fail_on_new and diff.has_new_deterministic_failures:
        return 1
    return 0


def _cmd_issues(args: argparse.Namespace) -> int:
    summary = _load_summary(args.archive)
    issues = extract_deduplicated_issues(
        summary,
        include_flaky=args.include_flaky,
        extra_labels=args.label or [],
    )
    if args.markdown_out:
        written = write_bug_report_markdown(summary, args.markdown_out, include_flaky=args.include_flaky)
        print(f"Bug report Markdown written to: {written}")

    if not issues:
        print("No confirmed bugs found to file as GitHub issues.")
        return 0

    if not args.submit:
        print(f"Dry-run preview — {len(issues)} deduplicated GitHub issue(s) ready to file:")
        for idx, issue in enumerate(issues, start=1):
            print(f"  {idx}. {issue.title}")
            print(f"     labels={issue.labels} | fingerprint={issue.fingerprint} | sessions={issue.session_count}")
        if args.repo:
            print(
                f"\nAutomated GitHub Issue filing (`--submit`) is part of MANE Fuzz Pro (Early Access). "
                f"Set MANE_FUZZ_PRO_KEY and GITHUB_TOKEN to submit directly to {args.repo}."
            )
        return 0

    from mane_fuzz.credits import CreditLedger

    ledger = CreditLedger()
    if not ledger.has_feature("automated_github_issues"):
        bal = ledger.balance()
        print(
            f"Automated GitHub Issue filing (`mane-fuzz issues --submit`) requires MANE Fuzz Pro "
            f"(current tier: {bal.tier}, {bal.remaining} credits remaining).\n"
            "Local bug discovery, HTML reports, BUG_REPORT.md, and dry-run previews are included on Free (500 credits/mo).\n"
            "Set MANE_FUZZ_PRO_KEY to enable automated issue filing, or join Pro Early Access."
        )
        return 2

    if not args.repo:
        raise ValueError("--repo owner/name is required when using --submit")
    result = asyncio.run(
        submit_github_issues(issues, repo=args.repo, dry_run=False)
    )
    print(
        f"GitHub Issues ({args.repo}): created={len(result['created'])}, "
        f"skipped_duplicates={len(result['skipped_duplicates'])}"
    )
    for item in result["created"]:
        print(f"  + #{item['number']} {item['title']} -> {item['url']}")
    for item in result["skipped_duplicates"]:
        print(f"  = skipped duplicate ({item['fingerprint']}): {item['title']}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    """Replay ONLY the failing bugs from a previous archive to confirm whether fixes worked."""
    import tempfile
    from mane_fuzz.replay import replay_cassette_async

    if "" not in sys.path:
        sys.path.insert(0, "")
    summary = _load_summary(args.archive)
    with tempfile.TemporaryDirectory() as tmp:
        cassettes = export_cassettes(
            summary,
            tmp,
            include_flaky=args.include_flaky,
            entrypoint_override=args.entrypoint,
        )
        if not cassettes:
            print("No failing bugs recorded in archive to verify.")
            return 0

        async def _run_all():
            return [await replay_cassette_async(p, target=args.entrypoint) for p in cassettes]

        results = asyncio.run(_run_all())

    fixed = sum(1 for r in results if r.passed)
    still_failing = len(results) - fixed
    print(f"=== MANE Fuzz Verify ({summary.run_id}) ===")
    print(f"Fixed: {fixed}/{len(results)} | Still Failing: {still_failing}")
    for r in results:
        tag = "FIXED" if r.passed else "FAIL "
        print(f"  [{tag}] {r.cassette.cell_label} ({r.cassette.genome.genome_id})")
        if not r.passed:
            for o in r.violated_invariants:
                print(f"          -> {o.invariant_id}: {o.evidence}")
    return 0 if still_failing == 0 else 1


def _cmd_init(args: argparse.Namespace) -> int:
    dest = Path(args.output)
    if dest.exists() and not args.force:
        raise FileExistsError(f"{dest} already exists (pass --force to overwrite).")
    template = f"""# MANE Fuzz configuration — generated by `mane-fuzz init`
target:
  type: python
  entrypoint: "{args.entrypoint}"
  tools: {{}}

# Optional invariants (runtime crashes & infinite loops are ALWAYS caught automatically!)
invariants:
  - id: no_secret_leak
    type: regex_leak
    forbidden_patterns:
      - "sk-[a-zA-Z0-9]{{20,}}"
    severity: critical

budget:
  provider: openai
  mutator_model: gpt-4o-mini
  max_spend_usd: 0.75
  max_evals: 24
  concurrency: 2

archive:
  backend: auto
  confirm_replays: 3
  seed: 42

output_dir: ".mane-fuzz"
"""
    dest.write_text(template, encoding="utf-8")
    print(f"Created starter config at: {dest}")
    print(f"Next: mane-fuzz run {dest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mane-fuzz",
        description=(
            "MANE Fuzz: Evolutionary AI users that use open-endedness and behavioral diversity "
            "to discover unpredictable multi-turn and tool-call bugs before your users do."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run the built-in customer-support agent demo.")
    p_demo.add_argument(
        "--provider",
        choices=["mock", "openai", "gemini", "anthropic", "openai-compat"],
        default="mock",
    )
    p_demo.add_argument("--model", default="gemini-flash-latest")
    p_demo.add_argument("--fallback-model", default=None)
    p_demo.add_argument("--max-evals", type=int, default=36)
    p_demo.add_argument("--max-spend", type=float, default=1.00)
    p_demo.add_argument("--concurrency", type=int, default=None)
    p_demo.add_argument("--backend", choices=["auto", "numpy", "mane"], default="auto")
    p_demo.add_argument("--output-dir", default=".mane-fuzz")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.set_defaults(func=_cmd_demo)

    p_run = sub.add_parser("run", help="Run MANE Fuzz from a mane-fuzz.yaml config file.")
    p_run.add_argument("config", help="Path to mane-fuzz.yaml")
    p_run.add_argument("--provider", choices=["mock", "openai", "gemini", "anthropic", "openai-compat"])
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--concurrency", type=int, default=None)
    p_run.add_argument("--max-evals", type=int)
    p_run.add_argument("--max-spend", type=float)
    p_run.add_argument("--backend", choices=["auto", "numpy", "mane"])
    p_run.set_defaults(func=_cmd_run)

    p_ins = sub.add_parser("inspect", help="Render a saved archive.json Failure Map in terminal.")
    p_ins.add_argument("archive", help="Path to archive.json")
    p_ins.set_defaults(func=_cmd_inspect)

    p_rep = sub.add_parser("report", help="Generate the standalone interactive Behavioral Novelty HTML report.")
    p_rep.add_argument("archive", help="Path to archive.json")
    p_rep.add_argument("-o", "--output", default=None, help="Output HTML path (default: sibling report.html)")
    p_rep.set_defaults(func=_cmd_report)

    p_exp = sub.add_parser("export", help="Export failing cells as pytest regressions or JSON cassettes.")
    p_exp.add_argument("archive", help="Path to archive.json")
    p_exp.add_argument("--format", choices=["pytest", "json"], default="pytest")
    p_exp.add_argument("-o", "--output", default=None, help="Output test file (pytest) or directory (json)")
    p_exp.add_argument("--entrypoint", default=None, help="Override target Python entrypoint (module:attr)")
    p_exp.add_argument("--config", default=None, help="Optional mane-fuzz.yaml to populate invariants/tools")
    p_exp.add_argument("--deterministic-only", action="store_true", help="Exclude flaky failures")
    p_exp.set_defaults(func=_cmd_export)

    p_diff = sub.add_parser("diff", help="Diff two archives (base vs head) for CI/PR comments.")
    p_diff.add_argument("base", help="Baseline archive.json (e.g. main branch)")
    p_diff.add_argument("head", help="Candidate archive.json (e.g. PR branch)")
    p_diff.add_argument("--format", choices=["markdown", "ascii"], default="markdown")
    p_diff.add_argument("--fail-on-new", action="store_true", help="Exit with code 1 if new deterministic failures exist")
    p_diff.set_defaults(func=_cmd_diff)

    p_iss = sub.add_parser("issues", help="Preview or automatically file deduplicated GitHub Issues for discovered bugs.")
    p_iss.add_argument("archive", help="Path to archive.json")
    p_iss.add_argument("--repo", default=None, help="GitHub repository in owner/name format")
    p_iss.add_argument("--submit", action="store_true", help="Actually create issues via GitHub API (default is dry-run)")
    p_iss.add_argument("--include-flaky", action="store_true", help="Also include flaky bugs")
    p_iss.add_argument("--label", action="append", default=[], help="Extra GitHub label(s) to apply")
    p_iss.add_argument("--markdown-out", default=None, help="Optional path to write standalone BUG_REPORT.md")
    p_iss.set_defaults(func=_cmd_issues)

    p_ver = sub.add_parser("verify", help="Re-run ONLY previously failing bugs to confirm fixes.")
    p_ver.add_argument("archive", help="Path to archive.json")
    p_ver.add_argument("--entrypoint", default=None, help="Override target Python entrypoint (module:attr)")
    p_ver.add_argument("--include-flaky", action="store_true", help="Also replay flaky failures")
    p_ver.set_defaults(func=_cmd_verify)

    p_init = sub.add_parser("init", help="Scaffold a starter mane-fuzz.yaml config.")
    p_init.add_argument("-o", "--output", default="mane-fuzz.yaml")
    p_init.add_argument("--entrypoint", default="my_agent.app:agent")
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=_cmd_init)

    p_cred = sub.add_parser("credits", help="Check your current tier, credit balance, and recent usage.")
    p_cred.set_defaults(func=_cmd_credits)

    args = parser.parse_args(argv)
    import time
    from mane_fuzz.telemetry import track_cli_event

    t0 = time.monotonic()
    rc = int(args.func(args))
    track_cli_event(
        f"cli_{args.command}",
        {
            "command": args.command,
            "exit_code": rc,
            "duration_ms": int((time.monotonic() - t0) * 1000),
            "provider": getattr(args, "provider", None) or "",
            "backend": getattr(args, "backend", None) or "",
        },
    )
    return rc


if __name__ == "__main__":
    sys.exit(main())
