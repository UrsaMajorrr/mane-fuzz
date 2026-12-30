"""Portable CPU MAP-Elites / CVT-MAP-Elites backend with exact parity to UrsaMajorrr/mane."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from mane_fuzz.bridge.protocol import ParentProposal, TellOutcome


class NumpyArchiveBackend:
    """Pure NumPy Grid/CVT MAP-Elites archive matching mane/csrc/mane/map_elites.cpp.

    Supports:
      - O(1) Grid indexing and Lloyd k-means CVT Voronoi niches
      - Cully & Demiris (2018) curiosity-proportionate parent selection (+1.0 / -0.5)
      - Vassiliades & Mouret (2018) Iso+LineDD variation on continuous strategy vectors
      - Fontaine & Nikolaidis (2023) MAP-Annealing soft thresholds (archive_lr < 1.0)
    """

    backend_name = "numpy"

    def __init__(
        self,
        num_dims: int = 8,
        descriptor_dim: int = 2,
        *,
        mode: str = "grid",
        grid_shape: tuple[int, int] = (5, 5),
        num_centroids: int = 25,
        cvt_samples: int = 4096,
        cvt_iters: int = 20,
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
        self.num_dims = int(num_dims)
        self.descriptor_dim = int(descriptor_dim)
        self.mode = mode.strip().lower()
        if self.mode not in ("grid", "cvt"):
            raise ValueError(f"mode must be 'grid' or 'cvt', got {mode!r}")

        self.grid_shape = tuple(int(x) for x in grid_shape)
        self.bd_min = np.asarray(bd_min, dtype=np.float32)
        self.bd_max = np.asarray(bd_max, dtype=np.float32)
        self.iso_sigma = float(iso_sigma)
        self.line_sigma = float(line_sigma)
        self.min_bound = float(min_bound)
        self.max_bound = float(max_bound)
        self.use_curiosity = bool(use_curiosity)
        self.qd_score_offset = float(qd_score_offset)
        self.archive_lr = float(archive_lr)
        self.threshold_min = float(threshold_min)
        self._rng = np.random.default_rng(int(seed))

        if self.mode == "grid":
            self.num_cells = int(math.prod(self.grid_shape))
            self.centroids = np.zeros((0, self.descriptor_dim), dtype=np.float32)
            self._strides = np.ones(self.descriptor_dim, dtype=np.int32)
            for d in range(self.descriptor_dim - 2, -1, -1):
                self._strides[d] = self._strides[d + 1] * self.grid_shape[d + 1]
        else:
            self.num_cells = int(num_centroids)
            self.centroids = self._generate_cvt_centroids(cvt_samples, cvt_iters)
            self._strides = np.ones(self.descriptor_dim, dtype=np.int32)

        self.elite_params = np.zeros((self.num_cells, self.num_dims), dtype=np.float32)
        self.elite_descriptors = np.zeros((self.num_cells, self.descriptor_dim), dtype=np.float32)
        self.elite_fitness = np.full((self.num_cells,), -np.inf, dtype=np.float32)
        self.occupied = np.zeros((self.num_cells,), dtype=bool)
        self.curiosity = np.zeros((self.num_cells,), dtype=np.float32)
        self.eval_counts = np.zeros((self.num_cells,), dtype=np.int32)

        t_init = (
            self.threshold_min
            if (self.archive_lr < 1.0 and math.isfinite(self.threshold_min))
            else -np.inf
        )
        self.thresholds = np.full((self.num_cells,), t_init, dtype=np.float32)

        self._best_fitness = -math.inf
        self._generation = 0
        self.total_added = 0
        self.total_improved = 0

    def _generate_cvt_centroids(self, num_samples: int, iters: int) -> np.ndarray:
        samples = self._rng.uniform(
            self.bd_min, self.bd_max, size=(max(num_samples, self.num_cells), self.descriptor_dim)
        ).astype(np.float32)
        centroids = samples[: self.num_cells].copy()
        for _ in range(iters):
            # Nearest centroid via vectorized ||c||^2 - 2 q.c
            c_sq = np.sum(centroids * centroids, axis=1)
            scores = c_sq[None, :] - 2.0 * (samples @ centroids.T)
            assign = np.argmin(scores, axis=1)
            for c in range(self.num_cells):
                mask = assign == c
                if np.any(mask):
                    centroids[c] = samples[mask].mean(axis=0)
        return centroids

    @property
    def num_filled(self) -> int:
        return int(np.sum(self.occupied))

    @property
    def coverage(self) -> float:
        return float(self.num_filled) / float(self.num_cells)

    @property
    def qd_score(self) -> float:
        if not np.any(self.occupied):
            return 0.0
        vals = self.elite_fitness[self.occupied].astype(np.float64) - self.qd_score_offset
        return float(np.sum(vals))

    @property
    def best_fitness(self) -> float:
        return float(self._best_fitness)

    @property
    def generation(self) -> int:
        return int(self._generation)

    def assign_cells(self, descriptors: np.ndarray) -> np.ndarray:
        desc = np.asarray(descriptors, dtype=np.float32)
        if desc.ndim == 1:
            desc = desc[None, :]
        if self.mode == "cvt":
            c_sq = np.sum(self.centroids * self.centroids, axis=1)
            scores = c_sq[None, :] - 2.0 * (desc @ self.centroids.T)
            return np.argmin(scores, axis=1).astype(np.int32)

        B = desc.shape[0]
        cells = np.zeros((B,), dtype=np.int32)
        for b in range(B):
            if not np.all(np.isfinite(desc[b])):
                cells[b] = -1
                continue
            flat = 0
            for d in range(self.descriptor_dim):
                norm = (float(desc[b, d]) - float(self.bd_min[d])) / (
                    float(self.bd_max[d]) - float(self.bd_min[d])
                )
                n = self.grid_shape[d]
                idx = max(0, min(n - 1, int(math.floor(norm * n))))
                flat += idx * int(self._strides[d])
            cells[b] = flat
        return cells

    def _sample_parent_cell(self, filled_ids: np.ndarray) -> int:
        if not self.use_curiosity or len(filled_ids) <= 1:
            return int(self._rng.choice(filled_ids))
        cur = self.curiosity[filled_ids].astype(np.float64)
        min_c = float(np.min(cur))
        shift = (-min_c + 1.0) if min_c < 0.0 else 1.0
        weights = np.maximum(1e-6, cur + shift)
        probs = weights / np.sum(weights)
        return int(self._rng.choice(filled_ids, p=probs))

    def ask_proposals(self, batch_size: int) -> list[ParentProposal]:
        filled_ids = np.flatnonzero(self.occupied)
        proposals: list[ParentProposal] = []

        if len(filled_ids) == 0:
            samples = self._rng.uniform(
                self.min_bound, self.max_bound, size=(batch_size, self.num_dims)
            ).astype(np.float32)
            for b in range(batch_size):
                proposals.append(
                    ParentProposal(
                        parent_cell=None,
                        partner_cell=None,
                        parent_theta=None,
                        proposed_theta=samples[b],
                    )
                )
            return proposals

        for _ in range(batch_size):
            c1 = self._sample_parent_cell(filled_ids)
            c2 = self._sample_parent_cell(filled_ids) if len(filled_ids) > 1 else c1
            p1 = self.elite_params[c1]
            p2 = self.elite_params[c2]
            z_iso = self._rng.normal(0.0, self.iso_sigma, size=(self.num_dims,)).astype(np.float32)
            z_line = float(self._rng.normal(0.0, self.line_sigma))
            theta = np.clip(p1 + z_iso + z_line * (p2 - p1), self.min_bound, self.max_bound).astype(
                np.float32
            )
            proposals.append(
                ParentProposal(
                    parent_cell=c1,
                    partner_cell=c2,
                    parent_theta=p1.copy(),
                    proposed_theta=theta,
                )
            )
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
        B = sols.shape[0]
        cells = self.assign_cells(descs)

        pre_thr = self.thresholds.copy()
        pre_occ = self.occupied.copy()
        annealing = self.archive_lr < 1.0
        anneal_cnt = np.zeros((self.num_cells,), dtype=np.int32)
        anneal_sum = np.zeros((self.num_cells,), dtype=np.float64)

        outcomes: list[TellOutcome] = [
            TellOutcome(cell_id=int(cells[b]), status=0, delta=0.0, won_elite=False)
            for b in range(B)
        ]

        # Descending fitness order so best individual wins cell ties (matches map_elites.cpp)
        order = sorted(
            range(B),
            key=lambda i: float(fits[i]) if math.isfinite(float(fits[i])) else -math.inf,
            reverse=True,
        )

        for b in order:
            c = int(cells[b])
            fv = float(fits[b])
            won_elite = False
            if 0 <= c < self.num_cells and math.isfinite(fv):
                self.eval_counts[c] += 1
                was_occ_before = bool(pre_occ[c])
                was_occ_now = bool(self.occupied[c])

                status = 0
                delta = 0.0
                if annealing:
                    tc = float(pre_thr[c])
                    tc_eff = tc if math.isfinite(tc) else -1e30
                    if fv > tc_eff:
                        status = 1 if was_occ_before else 2
                        delta = (fv - tc) if math.isfinite(tc) else fv
                        anneal_cnt[c] += 1
                        anneal_sum[c] += fv

                if (not was_occ_now) or (fv > float(self.elite_fitness[c])):
                    prev_f = float(self.elite_fitness[c])
                    self.elite_params[c] = sols[b]
                    self.elite_descriptors[c] = descs[b]
                    self.elite_fitness[c] = fv
                    self.occupied[c] = True
                    won_elite = True
                    if not annealing:
                        status = 1 if was_occ_now else 2
                        delta = (fv - prev_f) if was_occ_now else fv
                        self.thresholds[c] = fv
                    if was_occ_now:
                        self.total_improved += 1
                    else:
                        self.total_added += 1
                    if fv > self._best_fitness:
                        self._best_fitness = fv

                outcomes[b] = TellOutcome(
                    cell_id=c, status=status, delta=delta, won_elite=won_elite
                )

            if self.use_curiosity and parent_cells is not None and b < len(parent_cells):
                pc = parent_cells[b]
                if pc is not None and 0 <= pc < self.num_cells:
                    self.curiosity[pc] += 1.0 if won_elite else -0.5

        if annealing:
            alpha = float(self.archive_lr)
            for c in range(self.num_cells):
                v = int(anneal_cnt[c])
                if v > 0:
                    mean_f = float(anneal_sum[c]) / float(v)
                    if not math.isfinite(float(self.thresholds[c])):
                        self.thresholds[c] = mean_f
                    else:
                        decay = (1.0 - alpha) ** v
                        self.thresholds[c] = decay * float(self.thresholds[c]) + (1.0 - decay) * mean_f

        self._generation += 1
        return outcomes

    def cell_stats(self, cell_id: int) -> dict[str, Any]:
        return {
            "cell_id": int(cell_id),
            "occupied": bool(self.occupied[cell_id]),
            "fitness": float(self.elite_fitness[cell_id]),
            "curiosity": float(self.curiosity[cell_id]),
            "threshold": float(self.thresholds[cell_id]),
            "eval_count": int(self.eval_counts[cell_id]),
        }

    def occupied_cells(self) -> list[int]:
        return [int(i) for i in np.flatnonzero(self.occupied)]

    def export_state(self) -> dict[str, Any]:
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
            "occupied": self.occupied.tolist(),
            "elite_fitness": [
                float(x) if math.isfinite(float(x)) else None for x in self.elite_fitness
            ],
            "curiosity": self.curiosity.tolist(),
            "thresholds": [
                float(x) if math.isfinite(float(x)) else None for x in self.thresholds
            ],
            "eval_counts": self.eval_counts.tolist(),
        }
