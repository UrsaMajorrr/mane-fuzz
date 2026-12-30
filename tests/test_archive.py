"""Tests for NumpyArchiveBackend and optional ManeArchiveBackend parity."""

from __future__ import annotations

import numpy as np
import pytest

from mane_fuzz.bridge import ManeArchiveBackend, NumpyArchiveBackend, is_mane_available


def test_numpy_grid_elitism_and_curiosity() -> None:
    arch = NumpyArchiveBackend(
        num_dims=8,
        descriptor_dim=2,
        mode="grid",
        grid_shape=(5, 5),
        use_curiosity=True,
        archive_lr=1.0,
        seed=7,
    )
    sols = np.full((2, 8), 0.2, dtype=np.float32)
    descs = np.array([[0.1, 0.1], [0.5, 0.5]], dtype=np.float32)
    fits = np.array([0.4, 0.8], dtype=np.float32)

    out = arch.tell(sols, descs, fits)
    assert arch.num_filled == 2
    assert all(o.won_elite for o in out)
    c0 = out[0].cell_id

    # Offspring from c0 that wins a new cell boosts c0 curiosity (+1.0)
    sols2 = np.full((2, 8), 0.6, dtype=np.float32)
    descs2 = np.array([[0.9, 0.9], [0.1, 0.1]], dtype=np.float32)
    fits2 = np.array([1.2, 0.1], dtype=np.float32)  # first wins new cell, second loses to 0.4
    out2 = arch.tell(sols2, descs2, fits2, parent_cells=[c0, c0])

    assert out2[0].won_elite is True
    assert out2[1].won_elite is False
    assert arch.num_filled == 3
    assert arch.cell_stats(c0)["curiosity"] == pytest.approx(0.5)


def test_numpy_map_annealing_soft_thresholds() -> None:
    arch = NumpyArchiveBackend(
        num_dims=8,
        descriptor_dim=2,
        mode="grid",
        grid_shape=(5, 5),
        archive_lr=0.5,
        threshold_min=0.0,
        seed=1,
    )
    sol = np.full((1, 8), 0.3, dtype=np.float32)
    desc = np.array([[0.1, 0.1]], dtype=np.float32)
    out = arch.tell(sol, desc, np.array([1.0], dtype=np.float32))
    cid = out[0].cell_id

    # Soft threshold annealed halfway from 0.0 toward 1.0 -> 0.5, while true elite stays 1.0
    assert arch.cell_stats(cid)["fitness"] == pytest.approx(1.0)
    assert arch.cell_stats(cid)["threshold"] == pytest.approx(0.5)

    # Candidate with fitness 0.7 exceeds soft threshold (0.5) -> accepted (status=1), doesn't replace elite (1.0)
    out2 = arch.tell(sol, desc, np.array([0.7], dtype=np.float32))
    assert out2[0].status == 1
    assert out2[0].won_elite is False
    assert arch.cell_stats(cid)["fitness"] == pytest.approx(1.0)


def test_numpy_cvt_mode_assigns_valid_cells() -> None:
    arch = NumpyArchiveBackend(
        num_dims=8,
        descriptor_dim=2,
        mode="cvt",
        num_centroids=16,
        cvt_samples=512,
        cvt_iters=10,
        seed=3,
    )
    descs = np.array([[0.1, 0.2], [0.8, 0.9]], dtype=np.float32)
    cells = arch.assign_cells(descs)
    assert cells.shape == (2,)
    assert all(0 <= int(c) < 16 for c in cells)


@pytest.mark.skipif(not is_mane_available(), reason="UrsaMajorrr/mane not installed in this venv")
def test_mane_backend_parity_with_numpy() -> None:
    np_arch = NumpyArchiveBackend(num_dims=8, descriptor_dim=2, grid_shape=(5, 5), archive_lr=0.5, seed=0)
    mane_arch = ManeArchiveBackend(num_dims=8, descriptor_dim=2, grid_shape=(5, 5), archive_lr=0.5, seed=0)

    sols = np.random.default_rng(0).uniform(0, 1, size=(6, 8)).astype(np.float32)
    descs = np.array(
        [[0.1, 0.1], [0.1, 0.1], [0.5, 0.5], [0.9, 0.1], [0.5, 0.9], [0.9, 0.9]],
        dtype=np.float32,
    )
    fits = np.array([0.2, 0.9, 0.5, 1.4, 0.3, 2.1], dtype=np.float32)

    o_np = np_arch.tell(sols, descs, fits)
    o_mn = mane_arch.tell(sols, descs, fits)

    assert [o.cell_id for o in o_np] == [o.cell_id for o in o_mn]
    assert [o.won_elite for o in o_np] == [o.won_elite for o in o_mn]
    assert np_arch.num_filled == mane_arch.num_filled
    assert np_arch.qd_score == pytest.approx(mane_arch.qd_score, abs=1e-4)
