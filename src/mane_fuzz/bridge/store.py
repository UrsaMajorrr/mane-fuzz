"""Local SQLite persistence for genomes, traces, and archive elites."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from mane_fuzz.models import EvaluationResult, Genome, RunSummary, Trace


class SQLiteRunStore:
    """Sidecar store mapping archive cell IDs to rich semantic Genomes and Traces."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS evaluations (
                genome_id TEXT PRIMARY KEY,
                parent_id TEXT,
                generation INTEGER NOT NULL,
                cell_id INTEGER NOT NULL,
                fitness REAL NOT NULL,
                any_violated INTEGER NOT NULL,
                genome_json TEXT NOT NULL,
                trace_json TEXT NOT NULL,
                eval_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS cell_elites (
                cell_id INTEGER PRIMARY KEY,
                genome_id TEXT NOT NULL,
                fitness REAL NOT NULL,
                genome_json TEXT NOT NULL,
                trace_json TEXT NOT NULL,
                eval_json TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def record_evaluation(
        self,
        cell_id: int,
        genome: Genome,
        trace: Trace,
        eval_result: EvaluationResult,
        *,
        won_elite: bool,
    ) -> None:
        g_json = genome.model_dump_json()
        t_json = trace.model_dump_json()
        e_json = eval_result.model_dump_json()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO evaluations
            (genome_id, parent_id, generation, cell_id, fitness, any_violated, genome_json, trace_json, eval_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                genome.genome_id,
                genome.parent_id,
                genome.generation,
                int(cell_id),
                float(eval_result.fitness),
                int(eval_result.any_violated),
                g_json,
                t_json,
                e_json,
            ),
        )
        if won_elite:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO cell_elites
                (cell_id, genome_id, fitness, genome_json, trace_json, eval_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    int(cell_id),
                    genome.genome_id,
                    float(eval_result.fitness),
                    g_json,
                    t_json,
                    e_json,
                ),
            )
        self._conn.commit()

    def get_elite(self, cell_id: int) -> tuple[Genome, Trace, EvaluationResult] | None:
        row = self._conn.execute(
            "SELECT genome_json, trace_json, eval_json FROM cell_elites WHERE cell_id = ?",
            (int(cell_id),),
        ).fetchone()
        if row is None:
            return None
        return (
            Genome.model_validate_json(row[0]),
            Trace.model_validate_json(row[1]),
            EvaluationResult.model_validate_json(row[2]),
        )

    def all_elites(self) -> dict[int, tuple[Genome, Trace, EvaluationResult]]:
        rows = self._conn.execute(
            "SELECT cell_id, genome_json, trace_json, eval_json FROM cell_elites"
        ).fetchall()
        out: dict[int, tuple[Genome, Trace, EvaluationResult]] = {}
        for cell_id, g_json, t_json, e_json in rows:
            out[int(cell_id)] = (
                Genome.model_validate_json(g_json),
                Trace.model_validate_json(t_json),
                EvaluationResult.model_validate_json(e_json),
            )
        return out

    def write_archive_json(self, summary: RunSummary, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(summary.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        return out_path

    def close(self) -> None:
        self._conn.close()
