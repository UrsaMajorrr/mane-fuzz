"""Archive backend protocol and factory for MANE Fuzz."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import numpy as np


@dataclass
class ParentProposal:
    """One parent selection + continuous strategy vector perturbation from the QD archive."""

    parent_cell: int | None
    partner_cell: int | None
    parent_theta: np.ndarray | None
    proposed_theta: np.ndarray


@dataclass
class TellOutcome:
    """Per-candidate insertion diagnostics returned by ArchiveBackend.tell."""

    cell_id: int
    status: int           # 2 = new cell, 1 = improved/accepted, 0 = rejected
    delta: float          # improvement over threshold or previous elite
    won_elite: bool       # whether this candidate replaced the stored cell elite


class ArchiveBackend(Protocol):
    """Unified interface shared by NumpyArchiveBackend and ManeArchiveBackend."""

    backend_name: str
    num_dims: int
    descriptor_dim: int
    grid_shape: tuple[int, int]
    num_cells: int

    @property
    def num_filled(self) -> int: ...

    @property
    def coverage(self) -> float: ...

    @property
    def qd_score(self) -> float: ...

    @property
    def best_fitness(self) -> float: ...

    @property
    def generation(self) -> int: ...

    def assign_cells(self, descriptors: np.ndarray) -> np.ndarray: ...

    def ask_proposals(self, batch_size: int) -> list[ParentProposal]: ...

    def tell(
        self,
        solutions: np.ndarray,
        descriptors: np.ndarray,
        fitness: np.ndarray,
        parent_cells: Sequence[int | None] | None = None,
    ) -> list[TellOutcome]: ...

    def cell_stats(self, cell_id: int) -> dict[str, Any]: ...

    def occupied_cells(self) -> list[int]: ...

    def export_state(self) -> dict[str, Any]: ...
