"""
src/domain/schemas/evaluation_schema.py
Domain models and DTOs for model evaluation, metrics scoring, and quality gates.
"""

import re
from datetime import UTC, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TaskType(str, Enum):
    TEXT_GENERATION = "text_generation"
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    JSON_SCHEMA = "json_schema"


class MetricScores(BaseModel):
    """Container for computed evaluation metric scores."""

    model_config = ConfigDict(frozen=True)

    # Text Generation Metrics
    exact_match: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Exact string match accuracy (0.0 to 1.0)",
    )
    f1_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Token-level harmonic mean of precision and recall (0.0 to 1.0)",
    )
    rouge_1: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="ROUGE-1 unigram overlap score",
    )
    rouge_2: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="ROUGE-2 bigram overlap score",
    )
    rouge_l: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="ROUGE-L longest common subsequence score",
    )

    # Classification Metrics
    accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    precision: float | None = Field(default=None, ge=0.0, le=1.0)
    recall: float | None = Field(default=None, ge=0.0, le=1.0)

    # Structured Output / JSON Schema Metrics
    schema_validity_rate: float | None = Field(default=None, ge=0.0, le=1.0)

    # Domain-Specific Quantitative / Financial & Math Metrics
    numeric_exact_match: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Exact numerical equivalence accuracy on final extracted answers (0.0 to 1.0)",
    )
    tolerance_accuracy_5pct: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Percentage of predictions within 5% relative error of ground truth",
    )
    tolerance_accuracy_1pct: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Percentage of predictions within strict 1% relative error",
    )
    sign_accuracy: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Directional financial correctness rate (matching positive/negative sign)",
    )
    parseable_number_rate: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Percentage of generated completions successfully parsed as numbers",
    )
    median_relative_error: float | None = Field(
        default=None,
        ge=0.0,
        description="Median relative error across valid numerical predictions",
    )
    mean_absolute_percentage_error: float | None = Field(
        default=None,
        ge=0.0,
        description="Mean absolute percentage error (MAPE)",
    )

    custom_metrics: dict[str, float] = Field(
        default_factory=dict,
        description="Additional framework or domain-specific metric scores",
    )


class EvaluationSample(BaseModel):
    """Detailed record of a single evaluated question/answer pair."""

    prompt: str = Field(..., description="Input prompt presented to the model")
    ground_truth: str = Field(..., description="Expected reference answer")
    prediction: str = Field(..., description="Model generated response")
    extracted_ground_truth: str | None = Field(
        default=None, description="Extracted final reference answer used for scoring"
    )
    extracted_prediction: str | None = Field(default=None, description="Extracted final model answer used for scoring")
    exact_match: bool = Field(..., description="Whether prediction matches reference exactly")
    f1_score: float = Field(..., description="Token-level F1 score for this sample")
    parsed_ground_truth: float | None = Field(default=None, description="Normalized numeric ground truth")
    parsed_prediction: float | None = Field(default=None, description="Normalized numeric prediction")
    relative_error: float | None = Field(default=None, description="Relative error (|pred - gt| / |gt|)")
    within_tolerance: bool | None = Field(
        default=None, description="Whether prediction fell within tolerance threshold"
    )


class EvaluationConfig(BaseModel):
    task_type: TaskType = Field(default=TaskType.TEXT_GENERATION)
    evaluator_type: str = Field(default="deterministic")
    eval_split: str = Field(default="test")
    max_eval_samples: int | None = Field(default=50, gt=0)
    batch_size: int = Field(default=4, gt=0)
    max_new_tokens: int = Field(default=128, gt=0)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    # Dynamic Column Mapping (Allows null for auto-detection)
    prompt_column: str | None = Field(default=None)
    target_column: str | None = Field(default=None)

    # Dynamic Final-Answer Extraction (works across GSM8K, MATH, CoT, FinQA, plain QA)
    answer_format: Literal["auto", "raw", "gsm8k", "boxed", "answer_marker", "last_line"] = Field(
        default="auto",
        description="Strategy for extracting final answer from CoT/raw output before scoring",
    )
    answer_regex: str | None = Field(
        default=None,
        description="Optional custom regex (capture group 1 preferred) overriding auto extraction",
    )
    allow_percentage_scale_alignment: bool | None = Field(
        default=None,
        description="Allow 100x ratio/percentage scaling (defaults True for financial, False for math)",
    )

    @field_validator("answer_regex")
    @classmethod
    def validate_answer_regex(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                re.compile(value)
            except re.error as exc:
                raise ValueError(f"Invalid answer_regex '{value}': {exc}") from exc
        return value

    # Comparative Baseline Benchmarking
    compare_with_base_model: bool = Field(default=False)
    benchmark_base_model: bool = Field(
        default=False,
        description=(
            "If True, skips training, LoRA attachment, merging, and registry to benchmark "
            "the unadapted base model directly (ideal for eval-only datasets like MMLU-Pro)."
        ),
    )

    # Quality Gate Thresholds
    min_f1_threshold: float | None = Field(default=0.50)
    min_exact_match_threshold: float | None = Field(default=None)
    numerical_tolerance: float = Field(
        default=0.05, ge=0.0, le=1.0, description="Relative error tolerance (default 5%)"
    )
    min_tolerance_accuracy_threshold: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Quality gate threshold for tolerance accuracy"
    )
    fail_on_quality_gate_breach: bool = Field(default=False)


class EvaluationResult(BaseModel):
    """Strongly-typed final report output from an evaluation run."""

    experiment_name: str = Field(..., description="Name of the active experiment")
    model_id: str = Field(..., description="Foundation model identifier or adapter path")
    task_type: TaskType = Field(default=TaskType.TEXT_GENERATION, description="The domain task type being evaluated")
    eval_split: str = Field(..., description="Split evaluated (e.g. 'test')")
    total_samples: int = Field(..., ge=0, description="Total questions evaluated")
    metrics: MetricScores = Field(..., description="Aggregated metric scores")
    latency_per_sample_ms: float = Field(..., ge=0.0, description="Average generation latency per sample in ms")
    throughput_tokens_per_sec: float = Field(..., ge=0.0, description="Inference token generation speed")
    passed_quality_gate: bool = Field(default=True, description="Whether metrics met quality gate thresholds")
    timestamp: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(),
        description="ISO 8601 evaluation timestamp",
    )
    sample_details: list[EvaluationSample] = Field(
        default_factory=list,
        description="Sample-level prompt, prediction, and ground truth details",
    )
    base_model_metrics: MetricScores | None = Field(
        default=None,
        description="Optional baseline model metrics for comparative evaluation",
    )
    delta_metrics: dict[str, float] | None = Field(
        default=None,
        description="Capability delta (Fine-Tuned - Base)",
    )
    # 2. Serving Telemetry Fields
    ttft_ms_p50: float | None = Field(default=None, description="Time to first token median (ms)")
    ttft_ms_p95: float | None = Field(default=None, description="Time to first token 95th percentile (ms)")
    tpot_ms_p50: float | None = Field(default=None, description="Time per output token median (ms)")
    tpot_ms_p95: float | None = Field(default=None, description="Time per output token 95th percentile (ms)")
    peak_memory_mb: float | None = Field(default=None, description="Peak GPU VRAM allocated in MB")
