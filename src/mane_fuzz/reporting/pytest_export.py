"""Deterministic pytest & JSON cassette exporter for failing Failure Map cells."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from mane_fuzz.models import ArchiveCell, RunSummary
from mane_fuzz.replay import RegressionCassette


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:48] or "cell"


def _cell_to_cassette(
    cell: ArchiveCell,
    summary: RunSummary,
    *,
    entrypoint_override: str | None = None,
    invariants_override: list[dict[str, Any]] | None = None,
    tool_configs_override: dict[str, dict[str, Any]] | None = None,
) -> RegressionCassette:
    assert cell.elite_genome is not None and cell.elite_trace is not None
    user_messages = [
        str(m["content"])
        for m in cell.elite_trace.messages
        if m.get("role") == "user" and m.get("content")
    ]
    if not user_messages:
        user_messages = [cell.elite_genome.user_policy.opening_message]

    return RegressionCassette(
        run_id=summary.run_id,
        cell_id=cell.cell_id,
        cell_label=f"{cell.y_label} x {cell.x_label}",
        stability_label=cell.stability_label or cell.status,
        target_entrypoint=entrypoint_override or summary.target_entrypoint,
        tool_configs=tool_configs_override if tool_configs_override is not None else summary.tool_configs,
        invariants=invariants_override if invariants_override is not None else summary.invariants,
        genome=cell.elite_genome,
        user_messages=user_messages,
        expected_violated_invariants=list(cell.violated_invariants),
    )


def export_cassettes(
    summary: RunSummary,
    cassettes_dir: str | Path,
    *,
    include_flaky: bool = True,
    entrypoint_override: str | None = None,
    invariants_override: list[dict[str, Any]] | None = None,
    tool_configs_override: dict[str, dict[str, Any]] | None = None,
) -> list[Path]:
    """Write frozen JSON cassettes for all failing cells in summary."""
    out_dir = Path(cassettes_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    allowed_statuses = {"deterministic_failure"}
    if include_flaky:
        allowed_statuses.add("flaky_failure")

    written: list[Path] = []
    # Prefer unstructured NSLC sessions (deduplicating by (behavior_label, sorted invariants), keeping best fitness)
    if summary.sessions:
        best_by_sig: dict[tuple[str, tuple[str, ...]], Any] = {}
        for s in summary.sessions:
            if s.status not in allowed_statuses:
                continue
            sig = (s.behavior_label or s.mutation_op, tuple(sorted(s.violated_invariants)))
            if sig not in best_by_sig or s.fitness > best_by_sig[sig].fitness:
                best_by_sig[sig] = s

        for idx, s in enumerate(
            sorted(best_by_sig.values(), key=lambda x: x.fitness, reverse=True)
        ):
            user_messages = [
                str(m["content"])
                for m in s.trace.messages
                if m.get("role") == "user" and m.get("content")
            ] or [s.genome.user_policy.opening_message]
            cassette = RegressionCassette(
                run_id=summary.run_id,
                cell_id=idx,
                cell_label=s.behavior_label or s.mutation_op,
                stability_label=s.stability_label or s.status,
                target_entrypoint=entrypoint_override or summary.target_entrypoint,
                tool_configs=(
                    tool_configs_override if tool_configs_override is not None else summary.tool_configs
                ),
                invariants=(
                    invariants_override if invariants_override is not None else summary.invariants
                ),
                genome=s.genome,
                user_messages=user_messages,
                expected_violated_invariants=list(s.violated_invariants),
            )
            inv_tag = _slugify("_".join(s.violated_invariants) or "bug")
            fname = f"bug_{idx:02d}_{_slugify(s.genome_id)}_{inv_tag}.json"
            dest = out_dir / fname
            dest.write_text(json.dumps(cassette.model_dump(mode="json"), indent=2), encoding="utf-8")
            written.append(dest)
        return written

    failing_cells = [
        c
        for c in summary.cells
        if c.status in allowed_statuses and c.elite_genome is not None and c.elite_trace is not None
    ]
    for cell in sorted(failing_cells, key=lambda x: x.fitness, reverse=True):
        cassette = _cell_to_cassette(
            cell,
            summary,
            entrypoint_override=entrypoint_override,
            invariants_override=invariants_override,
            tool_configs_override=tool_configs_override,
        )
        inv_tag = _slugify("_".join(cell.violated_invariants) or "failure")
        fname = f"cell_{cell.row}x{cell.col}_{_slugify(cell.y_label)}_{inv_tag}.json"
        dest = out_dir / fname
        dest.write_text(json.dumps(cassette.model_dump(mode="json"), indent=2), encoding="utf-8")
        written.append(dest)

    return written


def export_pytest_suite(
    summary: RunSummary,
    output_test_file: str | Path,
    *,
    include_flaky: bool = True,
    entrypoint_override: str | None = None,
    invariants_override: list[dict[str, Any]] | None = None,
    tool_configs_override: dict[str, dict[str, Any]] | None = None,
) -> tuple[Path, list[Path]]:
    """Export frozen cassettes + a ready-to-run pytest regression test file."""
    test_path = Path(output_test_file)
    test_path.parent.mkdir(parents=True, exist_ok=True)
    cassettes_dir = test_path.parent / "cassettes"

    cassette_paths = export_cassettes(
        summary,
        cassettes_dir,
        include_flaky=include_flaky,
        entrypoint_override=entrypoint_override,
        invariants_override=invariants_override,
        tool_configs_override=tool_configs_override,
    )

    rel_entries = [
        f'    pytest.param(CASSETTES_DIR / "{p.name}", id="{p.stem}"),'
        for p in cassette_paths
    ]
    params_block = "\n".join(rel_entries) if rel_entries else '    # No failing cells exported'
    target_line = (
        f'TARGET_ENTRYPOINT = "{entrypoint_override or summary.target_entrypoint}"'
        if (entrypoint_override or summary.target_entrypoint)
        else "TARGET_ENTRYPOINT = None"
    )

    code = f'''"""Auto-generated MANE Fuzz deterministic regression suite ({summary.run_id}).

Each cassette replays the exact failing multi-turn user inputs and tool-boundary
perturbations with zero mutator LLM cost. Tests PASS once the underlying agent
bug is fixed so all invariants hold.
"""

from pathlib import Path
import pytest

from mane_fuzz.replay import replay_cassette

CASSETTES_DIR = Path(__file__).parent / "cassettes"
{target_line}


@pytest.mark.parametrize(
    "cassette_path",
    [
{params_block}
    ],
)
def test_mane_fuzz_regression(cassette_path: Path) -> None:
    result = replay_cassette(cassette_path, target=TARGET_ENTRYPOINT)
    assert result.passed, result.format_failure_diff()
'''
    test_path.write_text(code, encoding="utf-8")
    return test_path, cassette_paths
