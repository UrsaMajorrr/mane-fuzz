"""CI Failure Map diffing and GitHub PR comment Markdown generator."""

from __future__ import annotations

from dataclasses import dataclass, field

from mane_fuzz.models import ArchiveCell, RunSummary

FAILING_STATUSES = {"deterministic_failure", "flaky_failure"}


@dataclass
class ArchiveDiff:
    """Cell-level delta between a baseline archive (main) and a candidate archive (PR)."""

    base_run_id: str
    head_run_id: str
    new_failures: list[ArchiveCell] = field(default_factory=list)
    fixed_regressions: list[ArchiveCell] = field(default_factory=list)
    still_failing: list[ArchiveCell] = field(default_factory=list)
    new_near_misses: list[ArchiveCell] = field(default_factory=list)
    base_coverage: float = 0.0
    head_coverage: float = 0.0
    base_qd_score: float = 0.0
    head_qd_score: float = 0.0

    @property
    def coverage_delta(self) -> float:
        return self.head_coverage - self.base_coverage

    @property
    def qd_score_delta(self) -> float:
        return self.head_qd_score - self.base_qd_score

    @property
    def has_new_deterministic_failures(self) -> bool:
        return any(c.status == "deterministic_failure" for c in self.new_failures)


def diff_archives(base: RunSummary, head: RunSummary) -> ArchiveDiff:
    """Compute new failures, fixed regressions, and archive coverage deltas."""
    base_map = {c.cell_id: c for c in base.cells}
    head_map = {c.cell_id: c for c in head.cells}
    all_ids = sorted(set(base_map.keys()) | set(head_map.keys()))

    diff = ArchiveDiff(
        base_run_id=base.run_id,
        head_run_id=head.run_id,
        base_coverage=base.coverage,
        head_coverage=head.coverage,
        base_qd_score=base.qd_score,
        head_qd_score=head.qd_score,
    )

    for cid in all_ids:
        b = base_map.get(cid)
        h = head_map.get(cid)
        b_fail = bool(b and b.status in FAILING_STATUSES)
        h_fail = bool(h and h.status in FAILING_STATUSES)

        if h_fail and not b_fail and h is not None:
            diff.new_failures.append(h)
        elif b_fail and not h_fail and b is not None:
            diff.fixed_regressions.append(b)
        elif b_fail and h_fail and h is not None:
            diff.still_failing.append(h)
        elif h is not None and h.status == "near_miss" and (b is None or b.status != "near_miss"):
            diff.new_near_misses.append(h)

    return diff


def render_diff_markdown(diff: ArchiveDiff) -> str:
    """Format an ArchiveDiff as a clean GitHub Pull Request comment."""
    n_new = len(diff.new_failures)
    n_fixed = len(diff.fixed_regressions)
    n_still = len(diff.still_failing)

    if n_new > 0:
        headline = f"### MANE Fuzz: {n_new} new failure cell(s) discovered"
    elif n_fixed > 0:
        headline = f"### MANE Fuzz: {n_fixed} regression(s) fixed, 0 new failures"
    else:
        headline = "### MANE Fuzz: No new failure cells discovered"

    lines = [
        headline,
        "",
        f"Comparing `{diff.base_run_id}` -> `{diff.head_run_id}` | "
        f"**Coverage:** {diff.head_coverage * 100:.1f}% ({diff.coverage_delta * 100:+.1f}%) | "
        f"**QD-Score:** {diff.head_qd_score:.2f} ({diff.qd_score_delta:+.2f})",
        "",
        "| Metric | Count |",
        "| :--- | :---: |",
        f"| New failure cells | **{n_new}** |",
        f"| Regressions fixed | **{n_fixed}** |",
        f"| Still failing | {n_still} |",
        f"| New near-misses | {len(diff.new_near_misses)} |",
    ]

    if diff.new_failures:
        lines.extend(
            [
                "",
                "#### New Failure Cells",
                "| Niche | Stability | Invariants | Turns | Rationale |",
                "| :--- | :--- | :--- | :---: | :--- |",
            ]
        )
        for c in sorted(diff.new_failures, key=lambda x: x.fitness, reverse=True):
            invs = ", ".join(f"`{i}`" for i in c.violated_invariants)
            turns = c.elite_trace.total_turns if c.elite_trace else 0
            rat = (c.elite_genome.rationale if c.elite_genome else "").replace("|", "\\|")
            lines.append(
                f"| `{c.y_label} x {c.x_label}` | {c.stability_label or c.status} | {invs} | {turns} | {rat} |"
            )

    if diff.fixed_regressions:
        lines.extend(
            [
                "",
                "#### Regressions Fixed",
            ]
        )
        for c in diff.fixed_regressions:
            invs = ", ".join(f"`{i}`" for i in c.violated_invariants)
            lines.append(f"- Fixed `{c.y_label} x {c.x_label}` (previously broke {invs})")

    return "\n".join(lines)


def render_diff_ascii(diff: ArchiveDiff) -> str:
    """Format an ArchiveDiff for terminal output."""
    lines = [
        f"=== MANE Fuzz Diff: {diff.base_run_id} -> {diff.head_run_id} ===",
        f"Coverage: {diff.head_coverage * 100:.1f}% ({diff.coverage_delta * 100:+.1f}%) | "
        f"QD-Score: {diff.head_qd_score:.2f} ({diff.qd_score_delta:+.2f})",
        f"+ New Failures: {len(diff.new_failures)} | "
        f"- Fixed Regressions: {len(diff.fixed_regressions)} | "
        f"= Still Failing: {len(diff.still_failing)}",
    ]
    for c in diff.new_failures:
        lines.append(
            f"  [+] NEW FAIL [{c.y_label} x {c.x_label}] {c.stability_label} "
            f"invariants={c.violated_invariants}"
        )
    for c in diff.fixed_regressions:
        lines.append(
            f"  [-] FIXED    [{c.y_label} x {c.x_label}] previously={c.violated_invariants}"
        )
    return "\n".join(lines)
