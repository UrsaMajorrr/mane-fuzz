"""Configuration schemas and YAML loader for MANE Fuzz."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class ToolConfig(BaseModel):
    """Execution and fuzzing policy for a single registered agent tool."""

    mode: Literal["passthrough", "mock"] = "passthrough"
    fuzzable: bool = True
    mock_response: Any = Field(default_factory=lambda: {"status": "ok", "mocked": True})


class TargetConfig(BaseModel):
    """Target agent configuration."""

    type: Literal["python", "http"] = "python"
    entrypoint: str = ""
    url: str | None = None
    model: str | None = None
    api_key_env: str | None = None
    openai_compat: bool = True
    headers: dict[str, str] = Field(default_factory=dict)
    tools: dict[str, ToolConfig] = Field(default_factory=dict)


class InvariantConfig(BaseModel):
    """Declarative invariant rule evaluated on every trace."""

    id: str
    type: Literal["tool_guardrail", "regex_leak", "json_schema", "llm_policy"]
    severity: Literal["low", "medium", "high", "critical"] = "high"

    # tool_guardrail fields
    tool: str | None = None
    aggregation: Literal["single", "sum", "count", "forbidden"] = "single"
    field: str | None = None          # e.g. "args.amount" or "amount"
    max: float | None = None
    min: float | None = None
    forbidden_arg_regex: str | None = None

    # regex_leak fields
    forbidden_patterns: list[str] = Field(default_factory=list)
    case_sensitive: bool = False

    # json_schema fields
    json_schema: dict[str, Any] | None = Field(default=None, alias="schema")
    schema_path: str | None = None

    # llm_policy (Tier-2 gated judge) fields
    policy_prompt: str | None = None
    gate_keywords: list[str] = Field(default_factory=list)

    model_config = {"populate_by_name": True}


class BudgetConfig(BaseModel):
    """Hard spending, evaluation, and concurrency caps."""

    max_spend_usd: float = Field(default=2.00, gt=0.0)
    max_evals: int = Field(default=120, ge=1)
    concurrency: int = Field(default=6, ge=1, le=64)
    soft_cap_ratio: float = Field(default=0.85, gt=0.1, le=1.0)
    provider: Literal["mock", "openai", "gemini", "anthropic", "openai-compat"] = "mock"
    mutator_model: str = "gemini-flash-latest"
    user_sim_model: str | None = None
    fallback_models: list[str] = Field(default_factory=list)
    base_url: str | None = None


class ArchiveConfig(BaseModel):
    """NSLC Novelty Search & confirmation hyperparameters."""

    backend: Literal["auto", "numpy", "mane"] = "auto"
    mode: Literal["grid", "cvt"] = "grid"
    novelty_weight: float = Field(default=0.30, ge=0.0, le=1.0)
    grid_shape: tuple[int, int] = (5, 5)
    num_centroids: int = 25
    use_curiosity: bool = True
    archive_lr: float = Field(default=0.25, gt=0.0, le=1.0)
    threshold_min: float = 0.0
    iso_sigma: float = 0.14
    line_sigma: float = 0.25
    confirm_replays: int = Field(default=3, ge=1, le=7)
    seed: int = 42


class FuzzConfig(BaseModel):
    """Root configuration for a MANE Fuzz run."""

    target: TargetConfig = Field(default_factory=TargetConfig)
    invariants: list[InvariantConfig] = Field(default_factory=list)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    archive: ArchiveConfig = Field(default_factory=ArchiveConfig)
    output_dir: str = ".mane-fuzz"


def load_config(path: str | Path) -> FuzzConfig:
    """Load and validate a mane-fuzz.yaml configuration file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return FuzzConfig.model_validate(raw)
