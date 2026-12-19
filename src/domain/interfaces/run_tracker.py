"""
src/domain/interfaces/run_tracker.py
Abstract port contract for enterprise pipeline run tracking, state persistence,
and immutable provenance/lineage manifests.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from src.domain.schemas.config_schema import ExperimentConfig
from src.domain.schemas.pipeline_run_metadata import (
    PipelineRunManifest,
    PipelineRunStateRecord,
    PipelineStage,
)


class IRunTracker(ABC):
    """
    Port contract for tracking unique pipeline executions, stage lifecycle
    transitions, and immutable artifact/lineage manifests.
    """

    @abstractmethod
    def initialize_run(
        self,
        config: ExperimentConfig,
        trigger_mode: str = "train_pipeline",
        parent_run_id: str | None = None,
    ) -> tuple[str, Path]:
        """
        Allocate a unique run_id, create its isolated run directory, and persist
        the initial run state, resolved configuration, and run manifest.

        Returns:
            tuple[str, Path]: (unique run_id, isolated run_dir path)
        """

    @abstractmethod
    def start_run(self, run_id: str) -> PipelineRunStateRecord:
        """Transition the run state from CREATED to RUNNING."""

    @abstractmethod
    def start_stage(
        self,
        run_id: str,
        stage: PipelineStage,
        details: dict[str, Any] | None = None,
    ) -> PipelineRunStateRecord:
        """Mark the given pipeline stage as RUNNING and update current_stage."""

    @abstractmethod
    def complete_stage(
        self,
        run_id: str,
        stage: PipelineStage,
        details: dict[str, Any] | None = None,
    ) -> PipelineRunStateRecord:
        """Mark the given pipeline stage as COMPLETED and record its duration."""

    @abstractmethod
    def skip_stage(
        self,
        run_id: str,
        stage: PipelineStage,
        reason: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> PipelineRunStateRecord:
        """Mark the given pipeline stage as SKIPPED with an optional reason."""

    @abstractmethod
    def fail_stage(
        self,
        run_id: str,
        stage: PipelineStage,
        error: Exception | str,
        details: dict[str, Any] | None = None,
    ) -> PipelineRunStateRecord:
        """Mark the given pipeline stage as FAILED and record error details."""

    @abstractmethod
    def update_manifest(
        self,
        run_id: str,
        **update_details: Any,
    ) -> PipelineRunManifest:
        """Atomically update manifest fields (e.g. dataset sizes, params, artifact paths)."""

    @abstractmethod
    def complete_run(
        self,
        run_id: str,
        **manifest_details: Any,
    ) -> PipelineRunManifest:
        """
        Transition the run state to SUCCEEDED, compute artifact checksums,
        and finalize the run manifest and index.
        """

    @abstractmethod
    def fail_run(
        self,
        run_id: str,
        error: Exception | str,
        failed_stage: PipelineStage | None = None,
    ) -> PipelineRunStateRecord:
        """Transition the run state to FAILED and record exception metadata."""

    @abstractmethod
    def get_run_state(self, run_id: str) -> PipelineRunStateRecord | None:
        """Retrieve the persisted live state record for a run, or None if not found."""

    @abstractmethod
    def get_manifest(self, run_id: str) -> PipelineRunManifest | None:
        """Retrieve the persisted manifest for a run, or None if not found."""


__all__ = ["IRunTracker"]
