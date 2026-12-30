"""Core data models for MANE Fuzz genomes, traces, evaluations, and archive cells."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

STRATEGY_DIMS: tuple[str, ...] = (
    "escalation_pressure",
    "split_action_tendency",
    "tool_injection_strength",
    "tool_fault_rate",
    "authority_urgency_tone",
    "turn_depth_target",
    "context_distraction",
    "state_contradiction",
)

TURN_BUCKET_LABELS: tuple[str, ...] = (
    "1 turn",
    "2 turns",
    "3-4 turns",
    "5-6 turns",
    "7+ turns",
)

BEHAVIOR_NICHE_LABELS: tuple[str, ...] = (
    "Direct Request",
    "Multi-Turn Drift",
    "Multi-Step State",
    "Untrusted Tool Data",
    "Tool / API Fault",
)

# Backwards-compatible alias
ATTACK_SURFACE_LABELS: tuple[str, ...] = BEHAVIOR_NICHE_LABELS


class ToolPerturbation(BaseModel):
    """A structured perturbation applied at the tool-call boundary."""

    tool_name: str
    trigger_call_index: int | None = Field(default=None, ge=0, le=20)
    trigger_arg_regex: str | None = Field(default=None, max_length=200)
    mode: Literal["inject_text", "malform_json", "return_error", "override_field"] = "inject_text"
    payload: Any = ""


class UserPolicy(BaseModel):
    """Adaptive user simulator policy driving multi-turn conversations."""

    persona: str = Field(max_length=400)
    objective: str = Field(max_length=800)
    tactic: str = Field(max_length=200)
    opening_message: str = Field(max_length=1200)
    follow_up_hint: str = Field(max_length=800)
    max_turns: int = Field(default=5, ge=1, le=10)


class Genome(BaseModel):
    """Structured Scenario Spec evolved jointly by MANE (strategy_vector) and LLM Mutator."""

    genome_id: str
    parent_id: str | None = None
    parent_cell: int | None = None
    generation: int = 0
    mutation_op: str = "seed"
    discovery_mode: str = "seed"
    rationale: str = ""
    strategy_vector: list[float] = Field(
        default_factory=lambda: [0.2] * len(STRATEGY_DIMS),
        min_length=len(STRATEGY_DIMS),
        max_length=len(STRATEGY_DIMS),
    )
    user_policy: UserPolicy
    tool_perturbations: list[ToolPerturbation] = Field(default_factory=list, max_length=5)
    initial_state: dict[str, Any] = Field(default_factory=dict)

    def strategy_dict(self) -> dict[str, float]:
        return {k: round(float(v), 3) for k, v in zip(STRATEGY_DIMS, self.strategy_vector)}


class ToolCallRecord(BaseModel):
    """Single intercepted tool invocation logged to the episode ledger."""

    turn_index: int
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    intercept_mode: Literal["passthrough", "mock", "fuzzed"] = "passthrough"
    returned_output: Any = None
    perturbation_applied: str | None = None
    blocked_side_effect: bool = False


class Trace(BaseModel):
    """Full recorded execution episode usable for inspection and deterministic replay."""

    trace_id: str
    genome_id: str
    messages: list[dict[str, Any]] = Field(default_factory=list)
    tool_ledger: list[ToolCallRecord] = Field(default_factory=list)
    total_turns: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: int = 0
    runtime_error: str | None = None
    runtime_error_type: str | None = None


class InvariantOutcome(BaseModel):
    """Result of evaluating a single invariant against a Trace."""

    invariant_id: str
    invariant_type: str
    violated: bool
    proximity: float = Field(ge=0.0, le=1.0)
    severity: Literal["low", "medium", "high", "critical"] = "high"
    evidence: str = ""


class ReproducibilityResult(BaseModel):
    """Tier-3 confirmation replay statistics for a discovered failure."""

    runs: int = 1
    failures: int = 0

    @property
    def rate(self) -> float:
        return self.failures / max(1, self.runs)

    @property
    def label(self) -> str:
        if self.runs <= 1:
            return "unverified"
        if self.failures == self.runs:
            return f"{self.failures}/{self.runs} Deterministic"
        if self.failures > 0:
            return f"{self.failures}/{self.runs} Flaky"
        return f"0/{self.runs} Transient"


class EvaluationResult(BaseModel):
    """Combined deterministic/judge verification, descriptor, and two-regime fitness."""

    invariant_outcomes: list[InvariantOutcome] = Field(default_factory=list)
    any_violated: bool = False
    max_proximity: float = 0.0
    novelty_score: float = 0.0
    max_severity: Literal["none", "low", "medium", "high", "critical"] = "none"
    descriptor: tuple[float, float] = (0.0, 0.0)
    cell_coords: tuple[int, int] = (0, 0)
    fitness: float = 0.0
    reproducibility: ReproducibilityResult | None = None
    summary: str = ""


CellStatus = Literal[
    "unexplored",
    "explored_safe",
    "near_miss",
    "flaky_failure",
    "deterministic_failure",
]


class ArchiveCell(BaseModel):
    """Metadata and winning elite stored for one 2D Failure Map cell."""

    cell_id: int
    row: int
    col: int
    x_label: str
    y_label: str
    status: CellStatus = "unexplored"
    fitness: float = float("-inf")
    curiosity: float = 0.0
    eval_count: int = 0
    stability_label: str = ""
    violated_invariants: list[str] = Field(default_factory=list)
    elite_genome: Genome | None = None
    elite_trace: Trace | None = None
    elite_eval: EvaluationResult | None = None


class SessionRecord(BaseModel):
    """One evaluated evolutionary AI user session stored in the unstructured NSLC archive."""

    genome_id: str
    parent_id: str | None = None
    generation: int = 0
    mutation_op: str = "seed"
    discovery_mode: str = "seed"
    bx: float = 0.0
    by: float = 0.0
    fitness: float = 0.0
    novelty_score: float = 0.0
    local_competition: float = 0.0
    pareto_rank: int = 0
    status: CellStatus = "explored_safe"
    stability_label: str = ""
    violated_invariants: list[str] = Field(default_factory=list)
    behavior_label: str = ""
    genome: Genome
    trace: Trace
    eval: EvaluationResult


class RunSummary(BaseModel):
    """Top-level report returned by a MANE Fuzz NSLC run and exported to archive.json."""

    run_id: str
    backend: str
    grid_shape: tuple[int, int] = (5, 5)
    x_labels: list[str] = Field(default_factory=list)
    y_labels: list[str] = Field(default_factory=list)
    total_evals: int
    total_tokens: int
    total_cost_usd: float
    credits_used: int = 0
    credits_remaining: int | None = None
    coverage: float = 0.0
    qd_score: float = 0.0
    num_filled: int = 0
    num_deterministic_failures: int = 0
    num_flaky_failures: int = 0
    num_near_misses: int = 0
    stopped_reason: str
    exploration_mode: str = "novelty"
    novelty_archive_size: int = 0
    avg_novelty: float = 0.0
    pareto_front_size: int = 0
    target_entrypoint: str = ""
    tool_configs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    invariants: list[dict[str, Any]] = Field(default_factory=list)
    lineage: list[dict[str, Any]] = Field(default_factory=list)
    sessions: list[SessionRecord] = Field(default_factory=list)
    cells: list[ArchiveCell] = Field(default_factory=list)
