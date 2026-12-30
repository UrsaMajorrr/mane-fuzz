"""Native UrsaMajorrr/mane MLX/Metal archive backend (optional extra: mane-fuzz[mane])."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from mane_fuzz.bridge.protocol import ParentProposal, TellOutcome


def is_mane_available() -> bool:
    """Return True if UrsaMajorrr/mane + MLX can be imported in this environment."""
    try:
        import mane  # noqa: F401
        import mlx.core  # noqa: F401
        return True
    except Exception:
        return False


class ManeArchiveBackend:
    """Adapter delegating QD archive math directly to UrsaMajorrr/mane (MAPElites / CVT).

    Uses MANE's C++20/Metal MAPElites for cell assignment, MAP-Annealing thresholds,
    QD-score, and elite storage, while maintaining curiosity weights for external LLM mutators.
    """

    backend_name = "mane"

    def __init__(
        self,
        num_dims: int = 8,
        descriptor_dim: int = 2,
        *,
        mode: str = "grid",
        grid_shape: tuple[int, int] = (5, 5),
        num_centroids: int = 25,
        bd_min: Sequence[float] = (0.0, 0.0),
        bd_max: Sequence[float] = (1.0, 1.0),
        iso_sigma: float = 0.14,
        line_sigma: float = 0.25,
        min_bound: float = 0.0,
        max_bound: float = 1.0,
        use_curiosity: bool = True,
        qd_score_offset: float = 0.0,
        archive_lr: float = 0.25,
        threshold_min: float = 0.0,
        seed: int = 42,
    ) -> None:
        try:
            import mane
            import mlx.core as mx
        except ImportError as exc:
            raise RuntimeError(
                "ManeArchiveBackend requires UrsaMajorrr/mane and MLX. "
                "Install with `pip install mane-fuzz[mane]` or use backend='numpy'."
            ) from exc

        self._mx = mx
        self.num_dims = int(num_dims)
        self.descriptor_dim = int(descriptor_dim)
        self.mode = mode.strip().lower()
        self.grid_shape = tuple(int(x) for x in grid_shape)
        self.iso_sigma = float(iso_sigma)
        self.line_sigma = float(line_sigma)
        self.min_bound = float(min_bound)
        self.max_bound = float(max_bound)
        self.use_curiosity = bool(use_curiosity)
        self._rng = np.random.default_rng(int(seed))

        self._mane = mane.MAPElites(
            num_dims=self.num_dims,
            descriptor_dim=self.descriptor_dim,
            batch_size=8,
            mode=self.mode,
            grid_shape=list(self.grid_shape),
            num_centroids=int(num_centroids),
            bd_min=list(bd_min),
            bd_max=list(bd_max),
            iso_sigma=self.iso_sigma,
            line_sigma=self.line_sigma,
            min_bound=self.min_bound,
            max_bound=self.max_bound,
            use_curiosity=self.use_curiosity,
            qd_score_offset=float(qd_score_offset),
            archive_lr=float(archive_lr),
            threshold_min=float(threshold_min),
            seed=int(seed),
        )
        self.num_cells = self._mane.num_cells
        self._curiosity = np.zeros((self.num_cells,), dtype=np.float32)
        self._eval_counts = np.zeros((self.num_cells,), dtype=np.int32)

    @property
    def num_filled(self) -> int:
        return self._mane.num_filled

    @property
    def coverage(self) -> float:
        return self._mane.coverage

    @property
    def qd_score(self) -> float:
        return self._mane.qd_score

    @property
    def best_fitness(self) -> float:
        return self._mane.best_fitness

    @property
    def generation(self) -> int:
        return self._mane.generation

    def assign_cells(self, descriptors: np.ndarray) -> np.ndarray:
        desc = np.asarray(descriptors, dtype=np.float32)
        if desc.ndim == 1:
            desc = desc[None, :]
        cells_mx = self._mane.assign_cells(self._mx.array(desc))
        self._mx.eval(cells_mx)
        return np.asarray(cells_mx, dtype=np.int32)

    def _sample_parent_cell(self, filled_ids: np.ndarray) -> int:
        if not self.use_curiosity or len(filled_ids) <= 1:
            return int(self._rng.choice(filled_ids))
        cur = self._curiosity[filled_ids].astype(np.float64)
        min_c = float(np.min(cur))
        shift = (-min_c + 1.0) if min_c < 0.0 else 1.0
        weights = np.maximum(1e-6, cur + shift)
        probs = weights / np.sum(weights)
        return int(self._rng.choice(filled_ids, p=probs))

    def ask_proposals(self, batch_size: int) -> list[ParentProposal]:
        occ = np.asarray(self._mane.occupied, dtype=bool)
        filled_ids = np.flatnonzero(occ)
        proposals: list[ParentProposal] = []

        if len(filled_ids) == 0:
            samples = self._rng.uniform(
                self.min_bound, self.max_bound, size=(batch_size, self.num_dims)
            ).astype(np.float32)
            for b in range(batch_size):
                proposals.append(ParentProposal(None, None, None, samples[b]))
            return proposals

        elite_params = np.asarray(self._mane.archive_params, dtype=np.float32)
        for _ in range(batch_size):
            c1 = self._sample_parent_cell(filled_ids)
            c2 = self._sample_parent_cell(filled_ids) if len(filled_ids) > 1 else c1
            p1 = elite_params[c1]
            p2 = elite_params[c2]
            z_iso = self._rng.normal(0.0, self.iso_sigma, size=(self.num_dims,)).astype(np.float32)
            z_line = float(self._rng.normal(0.0, self.line_sigma))
            theta = np.clip(p1 + z_iso + z_line * (p2 - p1), self.min_bound, self.max_bound).astype(
                np.float32
            )
            proposals.append(ParentProposal(c1, c2, p1.copy(), theta))
        return proposals

    def tell(
        self,
        solutions: np.ndarray,
        descriptors: np.ndarray,
        fitness: np.ndarray,
        parent_cells: Sequence[int | None] | None = None,
    ) -> list[TellOutcome]:
        sols = np.asarray(solutions, dtype=np.float32)
        descs = np.asarray(descriptors, dtype=np.float32)
        fits = np.asarray(fitness, dtype=np.float32).reshape(-1)

        prev_occ = np.asarray(self._mane.occupied, dtype=bool).copy()
        prev_fit = np.asarray(self._mane.archive_fitness, dtype=np.float32).copy()

        cells_mx, ins_mx = self._mane.tell(
            self._mx.array(sols),
            self._mx.array(descs),
            self._mx.array(fits),
        )
        self._mx.eval(cells_mx, ins_mx)
        cells = np.asarray(cells_mx, dtype=np.int32)
        inserted = np.asarray(ins_mx, dtype=bool)

        outcomes: list[TellOutcome] = []
        for b in range(len(fits)):
            c = int(cells[b])
            won = bool(inserted[b])
            if 0 <= c < self.num_cells:
                self._eval_counts[c] += 1
            was_occ = bool(prev_occ[c]) if 0 <= c < self.num_cells else False
            delta = (
                (float(fits[b]) - float(prev_fit[c]))
                if (won and was_occ and math.isfinite(float(prev_fit[c])))
                else (float(fits[b]) if won else 0.0)
            )
            status = (1 if was_occ else 2) if won else 0
            outcomes.append(TellOutcome(cell_id=c, status=status, delta=delta, won_elite=won))

            if self.use_curiosity and parent_cells is not None and b < len(parent_cells):
                pc = parent_cells[b]
                if pc is not None and 0 <= pc < self.num_cells:
                    self._curiosity[pc] += 1.0 if won else -0.5

        return outcomes

    def cell_stats(self, cell_id: int) -> dict[str, Any]:
        occ = np.asarray(self._mane.occupied, dtype=bool)
        fit = np.asarray(self._mane.archive_fitness, dtype=np.float32)
        thr = np.asarray(self._mane.thresholds, dtype=np.float32)
        return {
            "cell_id": int(cell_id),
            "occupied": bool(occ[cell_id]),
            "fitness": float(fit[cell_id]),
            "curiosity": float(self._curiosity[cell_id]),
            "threshold": float(thr[cell_id]),
            "eval_count": int(self._eval_counts[cell_id]),
        }

    def occupied_cells(self) -> list[int]:
        occ = np.asarray(self._mane.occupied, dtype=bool)
        return [int(i) for i in np.flatnonzero(occ)]

    def export_state(self) -> dict[str, Any]:
        occ = np.asarray(self._mane.occupied, dtype=bool)
        fit = np.asarray(self._mane.archive_fitness, dtype=np.float32)
        thr = np.asarray(self._mane.thresholds, dtype=np.float32)
        return {
            "backend": self.backend_name,
            "mode": self.mode,
            "grid_shape": list(self.grid_shape),
            "num_cells": self.num_cells,
            "num_filled": self.num_filled,
            "coverage": self.coverage,
            "qd_score": self.qd_score,
            "best_fitness": self.best_fitness if math.isfinite(self.best_fitness) else None,
            "generation": self.generation,
            "occupied": occ.tolist(),
            "elite_fitness": [float(x) if math.isfinite(float(x)) else None for x in fit],
            "curiosity": self._curiosity.tolist(),
            "thresholds": [float(x) if math.isfinite(float(x)) else None for x in thr],
            "eval_counts": self._eval_counts.tolist(),
        }
