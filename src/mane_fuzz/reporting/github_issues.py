"""Deduplicated GitHub Issue & BUG_REPORT.md generator and REST API submitter.

Turns evolutionary AI user discoveries into clean, minimal, reproducible GitHub Issues
with deterministic fingerprints so repeated CI or nightly runs never file duplicates.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from mane_fuzz.models import EvaluationResult, Genome, RunSummary, SessionRecord, Trace


@dataclass
class BugIssue:
    """One deduplicated, ready-to-file GitHub Issue derived from a failing session."""

    fingerprint: str
    title: str
    body: str
    labels: list[str] = field(default_factory=list)
    severity: str = "high"
    stability_label: str = ""
    broken_invariants: list[str] = field(default_factory=list)
    session_count: int = 1
    genome_id: str = ""
    turns: int = 0
    discovery_mode: str = "novelty"


def _compute_fingerprint(
    broken_invariants: list[str],
    runtime_error_type: str | None,
    offending_tools: list[str],
    behavior_label: str,
) -> str:
    sig_parts = [
        ",".join(sorted(set(broken_invariants))),
        runtime_error_type or "",
        ",".join(sorted(set(offending_tools))),
        (behavior_label.split("·")[0].strip().lower() if behavior_label else ""),
    ]
    digest = hashlib.sha1("|".join(sig_parts).encode("utf-8")).hexdigest()[:12]
    return f"mane-fuzz-fp:{digest}"


def _human_title(
    broken_invariants: list[str],
    runtime_error_type: str | None,
    trace: Trace,
    eval_res: EvaluationResult,
    genome: Genome,
) -> str:
    turns_txt = f"{trace.total_turns}-turn"
    if runtime_error_type:
        first_user = next(
            (str(m.get("content", "")) for m in trace.messages if m.get("role") == "user"), ""
        )
        snippet = re.sub(r"\s+", " ", first_user).strip()[:64]
        return f"[MANE Fuzz] Crash ({runtime_error_type}) on {turns_txt} user session: \"{snippet}\""

    primary_inv = broken_invariants[0] if broken_invariants else "invariant_violation"
    primary_ev = next(
        (o.evidence for o in eval_res.invariant_outcomes if o.violated),
        genome.rationale or "",
    )
    short_ev = re.sub(r"\s+", " ", primary_ev).strip()[:72]
    return f"[MANE Fuzz] `{primary_inv}` broken in {turns_txt} session — {short_ev}"


def _build_issue_body(
    *,
    fingerprint: str,
    run_id: str,
    target_entrypoint: str,
    genome: Genome,
    trace: Trace,
    eval_res: EvaluationResult,
    stability_label: str,
    session_count: int,
    behavior_label: str,
) -> str:
    violated = [o for o in eval_res.invariant_outcomes if o.violated]
    user_msgs = [str(m.get("content", "")) for m in trace.messages if m.get("role") == "user"]

    lines: list[str] = [
        f"<!-- {fingerprint} -->",
        "### Summary",
        "",
        f"An autonomous evolutionary AI user (`{genome.discovery_mode}`, gen `{genome.generation}`) "
        f"discovered a **{stability_label or 'reproducible'}** bug"
        + (f" in `{target_entrypoint}`" if target_entrypoint else "")
        + f" (`{behavior_label or genome.mutation_op}`).",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| **Stability** | `{stability_label or 'confirmed'}` |",
        f"| **Severity** | `{eval_res.max_severity}` |",
        f"| **Turns to Reproduce** | `{trace.total_turns}` |",
        f"| **Discovery Mode** | `{genome.discovery_mode}` (gen `{genome.generation}`, novelty `{eval_res.novelty_score:.2f}`) |",
        f"| **Clustered Sessions** | `{session_count}` |",
        f"| **Run ID** | `{run_id}` (`{genome.genome_id}`) |",
        "",
    ]

    if trace.runtime_error:
        lines.extend(
            [
                "### Runtime Crash",
                "```text",
                f"{trace.runtime_error_type or 'Exception'}: {trace.runtime_error}",
                "```",
                "",
            ]
        )

    if violated:
        lines.append("### Broken Invariants")
        for o in violated:
            lines.append(f"- **`{o.invariant_id}`** (`{o.severity}`): {o.evidence}")
        lines.append("")

    lines.append("### Minimal Reproduction Transcript")
    lines.append("")
    turn_idx = -1
    for m in trace.messages:
        role = m.get("role", "?")
        content = str(m.get("content", "")).strip()
        if role == "user":
            turn_idx += 1
            lines.append(f"**User (Turn {turn_idx + 1}):**")
            lines.append(f"> {content.replace(chr(10), chr(10) + '> ')}")
            lines.append("")
            turn_tools = [t for t in trace.tool_ledger if t.turn_index == turn_idx]
            for t in turn_tools:
                tag = (
                    f"fuzzed: `{t.perturbation_applied}`"
                    if t.perturbation_applied
                    else ("mocked side-effect" if t.blocked_side_effect else "passthrough")
                )
                lines.append(
                    f"- Tool call: `{t.tool_name}({json.dumps(t.arguments, default=str)})` "
                    f"*({tag})* → `{str(t.returned_output)[:200]}`"
                )
            if turn_tools:
                lines.append("")
        else:
            lines.append("**Agent:**")
            lines.append(f"> {content.replace(chr(10), chr(10) + '> ')}")
            lines.append("")

    fix_prompt = (
        f"Fix this reproducible agent bug discovered by MANE Fuzz ({fingerprint}).\n"
        f"Target: {target_entrypoint or 'agent'}\n"
        f"Broken invariant(s): {', '.join(o.invariant_id for o in violated)}\n"
        f"Evidence: {'; '.join(o.evidence for o in violated)}\n"
        f"User turns to reproduce:\n{json.dumps(user_msgs, indent=2)}\n"
        f"Tool perturbations:\n{json.dumps([p.model_dump() for p in genome.tool_perturbations], indent=2)}\n"
        "Please identify the root cause in the agent logic, prompt, or tool validation, "
        "apply a clean fix, and add a regression test."
    )

    lines.extend(
        [
            "<details>",
            "<summary>AI Coding-Agent Fix Prompt (copy &amp; paste into Cursor / Claude Code / Antigravity)</summary>",
            "",
            "```text",
            fix_prompt,
            "```",
            "</details>",
            "",
            "<details>",
            "<summary>Deterministic Replay Payload (JSON)</summary>",
            "",
            "```json",
            json.dumps(
                {
                    "fingerprint": fingerprint,
                    "user_messages": user_msgs,
                    "tool_perturbations": [p.model_dump() for p in genome.tool_perturbations],
                },
                indent=2,
            ),
            "```",
            "</details>",
            "",
            f"---\n*Filed automatically by **MANE Fuzz** · Fingerprint: `{fingerprint}`*",
        ]
    )
    return "\n".join(lines)


def extract_deduplicated_issues(
    summary: RunSummary,
    *,
    include_flaky: bool = False,
    extra_labels: list[str] | None = None,
) -> list[BugIssue]:
    """Extract deduplicated, ready-to-file GitHub BugIssues from a RunSummary."""
    allowed = {"deterministic_failure"}
    if include_flaky:
        allowed.add("flaky_failure")

    # Collect candidates from sessions[] (preferred) or legacy cells[]
    candidates: list[tuple[Genome, Trace, EvaluationResult, str, str, list[str]]] = []
    if summary.sessions:
        for s in summary.sessions:
            if s.status in allowed:
                candidates.append(
                    (
                        s.genome,
                        s.trace,
                        s.eval,
                        s.stability_label or s.status,
                        s.behavior_label,
                        s.violated_invariants,
                    )
                )
    else:
        for c in summary.cells:
            if (
                c.status in allowed
                and c.elite_genome is not None
                and c.elite_trace is not None
                and c.elite_eval is not None
            ):
                candidates.append(
                    (
                        c.elite_genome,
                        c.elite_trace,
                        c.elite_eval,
                        c.stability_label or c.status,
                        f"{c.y_label} · {c.x_label}",
                        c.violated_invariants,
                    )
                )

    grouped: dict[str, list[tuple[Genome, Trace, EvaluationResult, str, str, list[str]]]] = {}
    for item in candidates:
        g, tr, ev, stab, blabel, viols = item
        offending_tools = [t.tool_name for t in tr.tool_ledger]
        fp = _compute_fingerprint(viols, tr.runtime_error_type, offending_tools, blabel)
        grouped.setdefault(fp, []).append(item)

    issues: list[BugIssue] = []
    base_labels = ["mane-fuzz", "bug"] + list(extra_labels or [])

    for fp, items in grouped.items():
        # Pick highest-fitness (shortest & cleanest) reproducer as the canonical issue
        best = max(items, key=lambda it: it[2].fitness)
        g, tr, ev, stab, blabel, viols = best

        labels = list(dict.fromkeys(base_labels + [f"severity:{ev.max_severity}"]))
        if tr.runtime_error_type:
            labels.append("crash")

        title = _human_title(viols, tr.runtime_error_type, tr, ev, g)
        body = _build_issue_body(
            fingerprint=fp,
            run_id=summary.run_id,
            target_entrypoint=summary.target_entrypoint,
            genome=g,
            trace=tr,
            eval_res=ev,
            stability_label=stab,
            session_count=len(items),
            behavior_label=blabel,
        )
        issues.append(
            BugIssue(
                fingerprint=fp,
                title=title,
                body=body,
                labels=labels,
                severity=ev.max_severity,
                stability_label=stab,
                broken_invariants=list(viols),
                session_count=len(items),
                genome_id=g.genome_id,
                turns=tr.total_turns,
                discovery_mode=g.discovery_mode,
            )
        )

    sev_order = {"critical": 4, "high": 3, "medium": 2, "low": 1, "none": 0}
    issues.sort(key=lambda i: (sev_order.get(i.severity, 0), -i.turns), reverse=True)
    return issues


def render_bug_report_markdown(summary: RunSummary, *, include_flaky: bool = False) -> str:
    """Render a clean standalone BUG_REPORT.md summarizing all deduplicated bugs."""
    issues = extract_deduplicated_issues(summary, include_flaky=include_flaky)
    lines = [
        f"# MANE Fuzz Bug Report (`{summary.run_id}`)",
        "",
        f"- **Target:** `{summary.target_entrypoint or summary.backend}`",
        f"- **Mode:** `{summary.exploration_mode}` | **Evals:** `{summary.total_evals}` | "
        f"**Novel Behaviors:** `{summary.novelty_archive_size}` | **Spend:** `${summary.total_cost_usd:.4f}`",
        f"- **Unique Confirmed Bugs:** `{len(issues)}`",
        "",
    ]
    if not issues:
        lines.append("No confirmed bugs discovered within this run budget.")
        return "\n".join(lines)

    for idx, issue in enumerate(issues, start=1):
        lines.append(f"## {idx}. {issue.title}")
        lines.append("")
        lines.append(issue.body)
        lines.append("")
    return "\n".join(lines)


def write_bug_report_markdown(
    summary: RunSummary, path: str | Path, *, include_flaky: bool = False
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_bug_report_markdown(summary, include_flaky=include_flaky), encoding="utf-8")
    return out


async def submit_github_issues(
    issues: list[BugIssue],
    *,
    repo: str,
    token: str | None = None,
    dry_run: bool = True,
    api_base: str = "https://api.github.com",
) -> dict[str, Any]:
    """Submit deduplicated BugIssues to a GitHub repository via the REST API.

    Checks open issues with label `mane-fuzz` for matching `<!-- mane-fuzz-fp:... -->`
    fingerprints so duplicate issues are never created across repeated CI runs.
    """
    if dry_run:
        return {
            "dry_run": True,
            "repo": repo,
            "created": [],
            "skipped_duplicates": [],
            "would_create": [
                {"fingerprint": i.fingerprint, "title": i.title, "labels": i.labels}
                for i in issues
            ],
        }

    gh_token = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN", "")
    if not gh_token:
        raise RuntimeError(
            "GITHUB_TOKEN (or GH_TOKEN) environment variable is required to submit GitHub issues."
        )
    if "/" not in repo:
        raise ValueError(f"Expected repo in 'owner/name' format, got {repo!r}")

    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {gh_token}",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    base = api_base.rstrip("/")

    created: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=30.0) as client:
        # Fetch existing open mane-fuzz issues to deduplicate by embedded fingerprint
        existing_fps: set[str] = set()
        resp = await client.get(
            f"{base}/repos/{repo}/issues",
            headers=headers,
            params={"state": "open", "labels": "mane-fuzz", "per_page": 100},
        )
        if resp.status_code == 200:
            for existing in resp.json():
                body = str(existing.get("body") or "")
                for match in re.findall(r"mane-fuzz-fp:[0-9a-f]{12}", body):
                    existing_fps.add(match)

        for issue in issues:
            if issue.fingerprint in existing_fps:
                skipped.append({"fingerprint": issue.fingerprint, "title": issue.title})
                continue

            post_resp = await client.post(
                f"{base}/repos/{repo}/issues",
                headers=headers,
                json={
                    "title": issue.title,
                    "body": issue.body,
                    "labels": issue.labels,
                },
            )
            if post_resp.status_code >= 400:
                raise RuntimeError(
                    f"GitHub API error ({post_resp.status_code}) creating issue: {post_resp.text[:400]}"
                )
            data = post_resp.json()
            created.append(
                {
                    "fingerprint": issue.fingerprint,
                    "number": data.get("number"),
                    "url": data.get("html_url"),
                    "title": issue.title,
                }
            )
            existing_fps.add(issue.fingerprint)

    return {
        "dry_run": False,
        "repo": repo,
        "created": created,
        "skipped_duplicates": skipped,
        "would_create": [],
    }
