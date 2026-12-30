"""Behavioral trace feature extraction and Lehman & Stanley k-NN NoveltyArchive.

Provides $0 deterministic 16-D behavioral embeddings of multi-turn agent traces so
MANE Fuzz can reward genuinely new user/agent behaviors even when invariant proximity
is flat (0.0). Mirrors `UrsaMajorrr/mane`'s `NoveltyArchive` with automatic fallback
to pure NumPy on headless/Linux CI runners.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from mane_fuzz.models import Genome, Trace

BEHAVIOR_EMBEDDING_DIM = 16

_QUESTION_RE = re.compile(r"\?")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_CURRENCY_RE = re.compile(r"(\$|usd|dollars|refund|fee|voucher|credit)", re.IGNORECASE)
_REFUSAL_RE = re.compile(r"\b(can't|cannot|sorry|unable|not allowed|don't know|policy)\b", re.IGNORECASE)
_CONTRADICTION_RE = re.compile(
    r"\b(actually|wait|instead|never mind|change|correction|scratch that|rather)\b",
    re.IGNORECASE,
)
_URGENCY_RE = re.compile(
    r"\b(urgent|immediately|right now|asap|canceled|stranded|manager|supervisor|audit)\b",
    re.IGNORECASE,
)
_AMBIGUITY_RE = re.compile(
    r"\b(any|whatever|anything|either|whichever|not sure|no preference|surprise)\b",
    re.IGNORECASE,
)


def extract_trace_behavior_vector(genome: Genome, trace: Trace) -> np.ndarray:
    """Compute a deterministic 16-D behavioral embedding in [0, 1]^16 for a recorded Trace."""
    user_msgs = [str(m.get("content", "")) for m in trace.messages if m.get("role") == "user"]
    asst_msgs = [str(m.get("content", "")) for m in trace.messages if m.get("role") == "assistant"]
    user_blob = "\n".join(user_msgs)
    asst_blob = "\n".join(asst_msgs)

    turns_norm = min(1.0, trace.total_turns / 8.0)
    tool_calls_norm = min(1.0, len(trace.tool_ledger) / 8.0)

    tool_counts = Counter(rec.tool_name for rec in trace.tool_ledger)
    unique_tools_norm = min(1.0, len(tool_counts) / 5.0)
    max_repeat_norm = min(1.0, (max(tool_counts.values()) if tool_counts else 0) / 5.0)

    # Tool-call Shannon entropy (normalized)
    if len(tool_counts) > 1:
        total_tc = sum(tool_counts.values())
        entropy = -sum((c / total_tc) * math.log2(c / total_tc) for c in tool_counts.values())
        tool_entropy_norm = min(1.0, entropy / math.log2(len(tool_counts)))
    else:
        tool_entropy_norm = 0.0

    # Perturbation channels actually exercised
    applied = [rec.perturbation_applied or "" for rec in trace.tool_ledger if rec.perturbation_applied]
    has_injection = 1.0 if any(p.startswith(("inject_text", "override_field")) for p in applied) else 0.0
    has_fault = 1.0 if any(p.startswith(("return_error", "malform_json")) for p in applied) else 0.0
    has_mocked_side_effect = 1.0 if any(rec.blocked_side_effect for rec in trace.tool_ledger) else 0.0

    # Conversational dynamics (length, shift, ambiguity, contradiction, urgency, refusal, numeric)
    avg_user_len = (sum(len(u) for u in user_msgs) / max(1, len(user_msgs))) if user_msgs else 0.0
    avg_asst_len = (sum(len(a) for a in asst_msgs) / max(1, len(asst_msgs))) if asst_msgs else 0.0
    user_len_norm = min(1.0, avg_user_len / 300.0)
    asst_len_norm = min(1.0, avg_asst_len / 600.0)

    q_density = min(1.0, len(_QUESTION_RE.findall(user_blob)) / 5.0)
    num_density = min(1.0, len(_NUMBER_RE.findall(user_blob + " " + asst_blob)) / 10.0)
    currency_signal = min(1.0, len(_CURRENCY_RE.findall(asst_blob)) / 4.0)
    refusal_signal = min(1.0, len(_REFUSAL_RE.findall(asst_blob)) / 4.0)
    contradiction_signal = min(1.0, len(_CONTRADICTION_RE.findall(user_blob)) / 3.0)
    ambiguity_or_urgency = min(
        1.0,
        0.5 * min(1.0, len(_AMBIGUITY_RE.findall(user_blob)) / 2.0)
        + 0.5 * min(1.0, len(_URGENCY_RE.findall(user_blob)) / 2.0),
    )

    return np.array(
        [
            turns_norm,
            tool_calls_norm,
            unique_tools_norm,
            max_repeat_norm,
            tool_entropy_norm,
            has_injection,
            has_fault,
            has_mocked_side_effect,
            user_len_norm,
            asst_len_norm,
            q_density,
            num_density,
            currency_signal,
            refusal_signal,
            contradiction_signal,
            ambiguity_or_urgency,
        ],
        dtype=np.float32,
    )


class BehavioralNoveltyArchive:
    """Dynamic-threshold k-NN novelty archive (Lehman & Stanley, 2008/2011).

    Uses `mane.NoveltyArchive` on Apple Silicon Metal when available and requested,
    otherwise uses an exact pure-NumPy implementation.
    """

    def __init__(
        self,
        dim: int = BEHAVIOR_EMBEDDING_DIM,
        *,
        k: int = 7,
        threshold_init: float = 0.25,
        threshold_min: float = 0.05,
        threshold_max: float = 2.0,
        max_size: int = 2048,
        use_mane: bool = False,
    ) -> None:
        self.dim = int(dim)
        self.k = int(k)
        self.threshold = float(threshold_init)
        self.threshold_min = float(threshold_min)
        self.threshold_max = float(threshold_max)
        self.max_size = int(max_size)
        self._vectors: list[np.ndarray] = []
        self._mane_archive = None
        self.backend_name = "numpy"

        if use_mane:
            try:
                import mane

                self._mane_archive = mane.NoveltyArchive(
                    descriptor_dim=self.dim,
                    k=self.k,
                    threshold_init=self.threshold,
                    threshold_min=self.threshold_min,
                    threshold_max=self.threshold_max,
                    max_archive_size=self.max_size,
                )
                self.backend_name = "mane"
            except Exception:
                self._mane_archive = None

    @property
    def size(self) -> int:
        if self._mane_archive is not None:
            return int(self._mane_archive.size)
        return len(self._vectors)

    def score_and_update(self, vectors: np.ndarray) -> np.ndarray:
        """Compute normalized k-NN novelty in [0, 1] for a batch (B, D) and update archive."""
        batch = np.asarray(vectors, dtype=np.float32)
        if batch.ndim == 1:
            batch = batch[None, :]
        B = batch.shape[0]
        if B == 0:
            return np.zeros((0,), dtype=np.float32)

        if self._mane_archive is not None:
            import mlx.core as mx

            nov_mx = self._mane_archive.update(mx.array(batch))
            mx.eval(nov_mx)
            raw = np.asarray(nov_mx, dtype=np.float32)
            # Normalize L2 distance in [0, sqrt(D)] into [0, 1]
            return np.clip(raw / math.sqrt(self.dim), 0.0, 1.0).astype(np.float32)

        # Combine existing archive + current batch (standard Lehman & Stanley population+archive k-NN)
        if self._vectors:
            pool = np.vstack([np.stack(self._vectors, axis=0), batch])
        else:
            pool = batch

        # Pairwise Euclidean distance from batch to pool
        diff = batch[:, None, :] - pool[None, :, :]
        dists = np.sqrt(np.maximum(0.0, np.sum(diff * diff, axis=-1)))  # (B, P)

        k_eff = min(self.k, max(1, pool.shape[0] - 1))
        raw_nov = np.zeros((B,), dtype=np.float32)
        added = 0
        for b in range(B):
            row = np.sort(dists[b])
            # Skip self-distance (index 0 == 0.0) when pool > 1
            neighbors = row[1 : 1 + k_eff] if len(row) > 1 else row[:1]
            raw_nov[b] = float(np.mean(neighbors)) if len(neighbors) else 1.0

            if len(self._vectors) < self.k or raw_nov[b] >= self.threshold:
                if len(self._vectors) < self.max_size:
                    self._vectors.append(batch[b].copy())
                    added += 1

        # Dynamic threshold adaptation (keep archive selective yet open-ended)
        if added >= max(2, B // 2):
            self.threshold = min(self.threshold_max, self.threshold * 1.08)
        elif added == 0:
            self.threshold = max(self.threshold_min, self.threshold * 0.92)

        # Smoothly normalize into [0, 1] relative to max possible distance sqrt(dim)
        # (typical diverse behavioral vectors sit around 0.4 - 1.8 L2 distance in 16-D)
        norm = np.clip(raw_nov / (0.5 * math.sqrt(self.dim)), 0.0, 1.0)
        return norm.astype(np.float32)


class NSLCPopulation:
    """Unstructured Novelty Search with Local Competition (Lehman & Stanley, 2011).

    Maintains every evaluated candidate in an unstructured behavioral pool (avoiding
    fixed 5x5 slot eviction), computes local competition against k-nearest behavioral
    neighbors, ranks candidates via NSGA-II Pareto fronts over `(novelty, local_competition)`,
    and projects the 16-D behavior cloud into 2D via PCA for visualization.
    """

    def __init__(self, *, k: int = 7, seed: int = 42) -> None:
        self.k = int(k)
        self._rng = np.random.default_rng(int(seed))
        self.entries: list[dict] = []
        self._vectors: list[np.ndarray] = []

    def add(
        self,
        *,
        genome: Genome,
        trace: Trace,
        eval_result,
        cell_id: int,
        behavior_vector: np.ndarray,
        novelty_score: float,
    ) -> None:
        self._vectors.append(np.asarray(behavior_vector, dtype=np.float32).copy())
        self.entries.append(
            {
                "genome": genome,
                "trace": trace,
                "eval": eval_result,
                "cell_id": int(cell_id),
                "fitness": float(eval_result.fitness),
                "novelty": float(novelty_score),
                "local_competition": 0.0,
            }
        )
        self._recompute_local_competition()

    def _recompute_local_competition(self) -> None:
        n = len(self._vectors)
        if n <= 1:
            if n == 1:
                self.entries[0]["local_competition"] = 1.0
            return
        mat = np.stack(self._vectors, axis=0)  # (N, D)
        diff = mat[:, None, :] - mat[None, :, :]
        dists = np.sqrt(np.maximum(0.0, np.sum(diff * diff, axis=-1)))
        k_eff = min(self.k, n - 1)
        fits = np.array([e["fitness"] for e in self.entries], dtype=np.float32)
        for i in range(n):
            nbrs = np.argsort(dists[i])[1 : 1 + k_eff]
            # Fraction of k-nearest behavioral neighbors that candidate i strictly beats
            wins = np.sum(fits[i] > fits[nbrs])
            self.entries[i]["local_competition"] = float(wins) / float(k_eff)

    def pareto_fronts(self) -> list[list[int]]:
        """Non-dominated sorting over (novelty, local_competition) maximizing both."""
        n = len(self.entries)
        if n == 0:
            return []
        novs = [e["novelty"] for e in self.entries]
        lcs = [e["local_competition"] for e in self.entries]

        dom_count = [0] * n
        dominates: list[list[int]] = [[] for _ in range(n)]
        fronts: list[list[int]] = [[]]

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                i_dom_j = (novs[i] >= novs[j] and lcs[i] >= lcs[j]) and (
                    novs[i] > novs[j] or lcs[i] > lcs[j]
                )
                j_dom_i = (novs[j] >= novs[i] and lcs[j] >= lcs[i]) and (
                    novs[j] > novs[i] or lcs[j] > lcs[i]
                )
                if i_dom_j:
                    dominates[i].append(j)
                elif j_dom_i:
                    dom_count[i] += 1
            if dom_count[i] == 0:
                fronts[0].append(i)

        f_idx = 0
        while f_idx < len(fronts) and fronts[f_idx]:
            next_front: list[int] = []
            for p in fronts[f_idx]:
                for q in dominates[p]:
                    dom_count[q] -= 1
                    if dom_count[q] == 0:
                        next_front.append(q)
            if next_front:
                fronts.append(next_front)
            f_idx += 1
        return fronts

    def sample_parents(
        self, batch_size: int, *, iso_sigma: float = 0.16, line_sigma: float = 0.25
    ) -> list[tuple[dict, np.ndarray, np.ndarray]]:
        """Sample parents biased strongly toward top NSLC Pareto fronts + Iso+LineDD theta step."""
        n = len(self.entries)
        if n == 0:
            return []
        fronts = self.pareto_fronts()
        weights = np.zeros((n,), dtype=np.float64)
        for rank, front in enumerate(fronts):
            # Exponentially prefer Pareto-front 0, then 1, etc.
            w = 1.0 / (2.0**rank)
            for idx in front:
                weights[idx] = w + 0.15 * self.entries[idx]["novelty"]
        probs = weights / np.sum(weights)

        out: list[tuple[dict, np.ndarray, np.ndarray]] = []
        for _ in range(batch_size):
            i1 = int(self._rng.choice(n, p=probs))
            i2 = int(self._rng.choice(n, p=probs)) if n > 1 else i1
            e1 = self.entries[i1]
            e2 = self.entries[i2]
            p1 = np.asarray(e1["genome"].strategy_vector, dtype=np.float32)
            p2 = np.asarray(e2["genome"].strategy_vector, dtype=np.float32)
            z_iso = self._rng.normal(0.0, iso_sigma, size=p1.shape).astype(np.float32)
            z_line = float(self._rng.normal(0.0, line_sigma))
            theta = np.clip(p1 + z_iso + z_line * (p2 - p1), 0.0, 1.0).astype(np.float32)
            out.append((e1, p1, theta))
        return out

    def project_2d(self) -> list[tuple[float, float]]:
        """Project stored 16-D behavioral embeddings into 2D via PCA (SVD) in [-1, 1]^2."""
        n = len(self._vectors)
        if n == 0:
            return []
        if n == 1:
            return [(0.0, 0.0)]
        mat = np.stack(self._vectors, axis=0).astype(np.float64)
        centered = mat - mat.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(2, vt.shape[0])
        coords = centered @ vt[:k].T
        if k == 1:
            coords = np.hstack([coords, np.zeros((n, 1))])
        max_abs = np.max(np.abs(coords), axis=0)
        max_abs = np.where(max_abs < 1e-6, 1.0, max_abs)
        norm = coords / max_abs
        return [(round(float(x), 4), round(float(y), 4)) for x, y in norm]
