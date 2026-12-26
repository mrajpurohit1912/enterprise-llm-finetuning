"""
src/domain/schemas/pipeline_schema.py
Domain schema entities representing execution results and status contracts for pipelines.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TrainPipelineResult:
    """
    Strongly-typed enterprise execution DTO returned by TrainPipelineUsecase.
    Contains operational status, performance metrics, output paths, and execution telemetry.
    """

    experiment_name: str
    status: str
    output_dir: str
    duration_seconds: float = 0.0
    train_loss: float | None = None
    metrics: dict[str, Any] | None = None
    dataset_size: dict[str, int] | None = None
    model: Any | None = field(default=None, repr=False)
    tokenizer: Any | None = field(default=None, repr=False)
    evaluation: Any | None = None
    registered_model_uri: str | None = None
    run_id: str | None = None
    manifest_path: str | None = None
