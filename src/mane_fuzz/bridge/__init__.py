"""QD archive backend factory and local store exports."""

from __future__ import annotations

from mane_fuzz.bridge.mane_backend import ManeArchiveBackend, is_mane_available
from mane_fuzz.bridge.numpy_backend import NumpyArchiveBackend
from mane_fuzz.bridge.protocol import ArchiveBackend, ParentProposal, TellOutcome
from mane_fuzz.bridge.store import SQLiteRunStore
from mane_fuzz.config import ArchiveConfig
from mane_fuzz.models import STRATEGY_DIMS


def create_archive_backend(cfg: ArchiveConfig) -> ArchiveBackend:
    """Instantiate either ManeArchiveBackend or NumpyArchiveBackend based on config."""
    choice = cfg.backend
    if choice == "auto":
        choice = "mane" if is_mane_available() else "numpy"

    kwargs = dict(
        num_dims=len(STRATEGY_DIMS),
        descriptor_dim=2,
        mode=cfg.mode,
        grid_shape=cfg.grid_shape,
        num_centroids=cfg.num_centroids,
        bd_min=(0.0, 0.0),
        bd_max=(1.0, 1.0),
        iso_sigma=cfg.iso_sigma,
        line_sigma=cfg.line_sigma,
        min_bound=0.0,
        max_bound=1.0,
        use_curiosity=cfg.use_curiosity,
        archive_lr=cfg.archive_lr,
        threshold_min=cfg.threshold_min,
        seed=cfg.seed,
    )
    if choice == "mane":
        return ManeArchiveBackend(**kwargs)
    return NumpyArchiveBackend(**kwargs)


__all__ = [
    "ArchiveBackend",
    "ManeArchiveBackend",
    "NumpyArchiveBackend",
    "ParentProposal",
    "SQLiteRunStore",
    "TellOutcome",
    "create_archive_backend",
    "is_mane_available",
]
