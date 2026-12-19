"""
src/domain/schemas/pipeline_run_metadata.py
Enterprise domain schemas for unique pipeline run identity, live lifecycle state,
and immutable provenance/lineage manifests.
"""

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PipelineRunState(str, Enum):
    """Top-level lifecycle states for an individual pipeline execution."""

    CREATED = "CREATED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class PipelineStage(str, Enum):
    """Ordered orchestration stages within the fine-tuning pipeline."""

    CONFIG_LOAD = "CONFIG_LOAD"
    DATA_PREPROCESSING = "DATA_PREPROCESSING"
    MODEL_LOAD = "MODEL_LOAD"
    TRAINING = "TRAINING"
    MODEL_EVALUATION = "MODEL_EVALUATION"
    MODEL_MERGING = "MODEL_MERGING"
    MODEL_REGISTRY = "MODEL_REGISTRY"


class StageStatus(str, Enum):
    """Execution status of an individual pipeline stage."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


class StageStateRecord(BaseModel):
    """Immutable snapshot of a single pipeline stage execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: StageStatus = Field(default=StageStatus.PENDING)
    started_at: datetime | None = Field(default=None)
    completed_at: datetime | None = Field(default=None)
    duration_seconds: float | None = Field(default=None, ge=0.0)
    details: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = Field(default=None)


class PipelineRunStateRecord(BaseModel):
    """Live persisted state machine for a pipeline run (stored in run_state.json)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(
        ..., description="Globally unique identifier for this execution"
    )
    experiment_name: str = Field(..., description="Logical experiment group name")
    state: PipelineRunState = Field(default=PipelineRunState.CREATED)
    current_stage: PipelineStage | None = Field(default=None)
    stages: dict[PipelineStage, StageStateRecord] = Field(default_factory=dict)
    created_at: datetime
    started_at: datetime | None = Field(default=None)
    updated_at: datetime
    completed_at: datetime | None = Field(default=None)
    duration_seconds: float | None = Field(default=None, ge=0.0)
    latest_checkpoint: str | None = Field(default=None)
    error_type: str | None = Field(default=None)
    error_message: str | None = Field(default=None)


class EnvironmentMetadata(BaseModel):
    """Runtime software, git VCS, and GPU hardware provenance captured per run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    git_commit: str | None = Field(default=None)
    git_branch: str | None = Field(default=None)
    git_dirty: bool = Field(default=False)
    python_version: str
    torch_version: str | None = Field(default=None)
    cuda_version: str | None = Field(default=None)
    transformers_version: str | None = Field(default=None)
    peft_version: str | None = Field(default=None)
    trl_version: str | None = Field(default=None)
    gpu_name: str | None = Field(default=None)
    gpu_count: int = Field(default=0, ge=0)
    gpu_vram_gb: float | None = Field(default=None, ge=0.0)
    hostname: str


class PipelineRunManifest(BaseModel):
    """Complete audit, lineage, and artifact manifest for a pipeline run (manifest.json)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(
        ..., description="Unique execution identifier (UUID/timestamp-based)"
    )
    experiment_name: str = Field(..., description="Logical experiment name")
    trigger_mode: str = Field(
        default="train_pipeline",
        description="Execution mode (e.g. train_pipeline, eval_only)",
    )
    parent_run_id: str | None = Field(
        default=None,
        description="Upstream training run_id when running eval_only/merge_only",
    )
    input_fingerprint: str = Field(
        ...,
        description="Deterministic SHA-256 hash of resolved config, code commit, and revisions",
    )
    created_at: datetime
    final_state: PipelineRunState = Field(default=PipelineRunState.CREATED)
    environment: EnvironmentMetadata
    model_id: str
    model_revision: str | None = Field(default=None)
    dataset_id: str
    dataset_revision: str | None = Field(default=None)
    dataset_split_sizes: dict[str, int] = Field(default_factory=dict)
    total_params: int | None = Field(default=None, ge=0)
    trainable_params: int | None = Field(default=None, ge=0)
    resolved_config: dict[str, Any]
    run_dir: str
    adapter_dir: str | None = Field(default=None)
    merged_model_dir: str | None = Field(default=None)
    evaluation_report_path: str | None = Field(default=None)
    registered_model_uri: str | None = Field(default=None)
    artifact_checksums: dict[str, str] = Field(default_factory=dict)
    train_loss: float | None = Field(default=None)
    metrics: dict[str, Any] | None = Field(default=None)
    passed_quality_gate: bool | None = Field(default=None)
