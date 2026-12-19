"""
src/infrastructure/tracking/filesystem_run_tracker.py
Crash-safe local filesystem implementation of IRunTracker.
Stores isolated run workspaces under <output_dir>/runs/<run_id>/.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from src.domain.exceptions import RunTrackingError
from src.domain.interfaces.run_tracker import IRunTracker
from src.domain.schemas.config_schema import ExperimentConfig
from src.domain.schemas.pipeline_run_metadata import (
    PipelineRunManifest,
    PipelineRunState,
    PipelineRunStateRecord,
    PipelineStage,
    StageStateRecord,
    StageStatus,
)
from src.infrastructure.tracking.metadata_collector import (
    collect_environment_metadata,
    compute_artifact_checksums,
    compute_input_fingerprint,
    resolve_hf_dataset_revision,
    resolve_hf_model_revision,
)

logger = logging.getLogger(__name__)

_STATE_FILENAME = "run_state.json"
_MANIFEST_FILENAME = "manifest.json"
_CONFIG_FILENAME = "config_resolved.yaml"
_INDEX_FILENAME = "runs_index.jsonl"
_LATEST_LINK_NAME = "latest"
_LATEST_FALLBACK_FILENAME = "latest_run.json"


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _generate_run_id() -> str:
    timestamp = _utc_now().strftime("%Y%m%dT%H%M%SZ")
    short_uuid = uuid.uuid4().hex[:8]
    return f"run_{timestamp}_{short_uuid}"


def _is_safe_run_id(run_id: str) -> bool:
    if not run_id or run_id in (".", ".."):
        return False
    return "/" not in run_id and "\\" not in run_id and ".." not in run_id


def _atomic_write_text(target: Path, content: str) -> None:
    """Write atomically via sibling temp file + fsync + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class FileSystemRunTracker(IRunTracker):
    """
    Enterprise local filesystem run tracker implementing IRunTracker.

    Directory layout per experiment output_dir:
        <output_dir>/
            latest -> runs/<run_id>
            runs_index.jsonl
            runs/<run_id>/
                config_resolved.yaml
                run_state.json
                manifest.json
    """

    def __init__(
        self,
        base_outputs_dir: Path | None = None,
        resolve_hf_revisions: bool = True,
        compute_checksums_on_complete: bool = True,
    ) -> None:
        self._base_outputs_dir = (
            Path(base_outputs_dir) if base_outputs_dir is not None else Path("outputs")
        )
        self._resolve_hf_revisions = resolve_hf_revisions
        self._compute_checksums_on_complete = compute_checksums_on_complete
        self._run_dirs: dict[str, Path] = {}

    def initialize_run(
        self,
        config: ExperimentConfig,
        trigger_mode: str = "train_pipeline",
        parent_run_id: str | None = None,
    ) -> tuple[str, Path]:
        try:
            now = _utc_now()
            run_id = _generate_run_id()
            experiment_root = Path(config.artifact.output_dir)
            run_dir = experiment_root / "runs" / run_id
            run_dir.mkdir(parents=True, exist_ok=False)

            resolved_config = config.model_dump(mode="json")

            # 1. Freeze resolved configuration as YAML
            config_yaml = yaml.safe_dump(resolved_config, sort_keys=False)
            _atomic_write_text(run_dir / _CONFIG_FILENAME, config_yaml)

            # 2. Collect provenance metadata and deterministic input fingerprint
            environment = collect_environment_metadata()
            model_revision = (
                resolve_hf_model_revision(config.llm_model.llm_model_id)
                if self._resolve_hf_revisions
                else None
            )
            dataset_revision = (
                resolve_hf_dataset_revision(
                    config.dataset.dataset_name,
                    config.dataset.source.value,
                )
                if self._resolve_hf_revisions
                else None
            )
            input_fingerprint = compute_input_fingerprint(
                resolved_config=resolved_config,
                git_commit=environment.git_commit,
                model_revision=model_revision,
                dataset_revision=dataset_revision,
            )

            # 3. Initialize live state record with every stage PENDING
            initial_stages = {stage: StageStateRecord() for stage in PipelineStage}
            state_record = PipelineRunStateRecord(
                run_id=run_id,
                experiment_name=config.experiment.name,
                state=PipelineRunState.CREATED,
                current_stage=None,
                stages=initial_stages,
                created_at=now,
                updated_at=now,
            )
            _atomic_write_text(
                run_dir / _STATE_FILENAME,
                state_record.model_dump_json(indent=2),
            )

            # 4. Initialize manifest
            manifest = PipelineRunManifest(
                run_id=run_id,
                experiment_name=config.experiment.name,
                trigger_mode=trigger_mode,
                parent_run_id=parent_run_id,
                input_fingerprint=input_fingerprint,
                created_at=now,
                final_state=PipelineRunState.CREATED,
                environment=environment,
                model_id=config.llm_model.llm_model_id,
                model_revision=model_revision,
                dataset_id=config.dataset.dataset_name,
                dataset_revision=dataset_revision,
                resolved_config=resolved_config,
                run_dir=str(run_dir),
            )
            _atomic_write_text(
                run_dir / _MANIFEST_FILENAME,
                manifest.model_dump_json(indent=2),
            )

            self._run_dirs[run_id] = run_dir
            self._update_latest_pointer(experiment_root, run_id, run_dir)
            self._append_index_entry(experiment_root, manifest, state_record)

            logger.info(
                "Initialized pipeline run '%s' (fingerprint=%s) at '%s'",
                run_id,
                input_fingerprint[:12],
                run_dir,
            )
            return run_id, run_dir
        except Exception as exc:
            raise RunTrackingError(f"Failed to initialize pipeline run: {exc}") from exc

    def start_run(self, run_id: str) -> PipelineRunStateRecord:
        now = _utc_now()
        state = self._require_state(run_id)
        updated = PipelineRunStateRecord.model_validate(
            {
                **state.model_dump(),
                "state": PipelineRunState.RUNNING,
                "started_at": state.started_at or now,
                "updated_at": now,
            }
        )
        self._save_state(run_id, updated)
        return updated

    def start_stage(
        self,
        run_id: str,
        stage: PipelineStage,
        details: dict[str, Any] | None = None,
    ) -> PipelineRunStateRecord:
        now = _utc_now()
        state = self._require_state(run_id)
        prev_stage = state.stages.get(stage, StageStateRecord())
        merged_details = {**prev_stage.details, **(details or {})}

        stages = dict(state.stages)
        stages[stage] = StageStateRecord(
            status=StageStatus.RUNNING,
            started_at=now,
            details=merged_details,
        )
        updated = PipelineRunStateRecord.model_validate(
            {
                **state.model_dump(),
                "state": PipelineRunState.RUNNING,
                "current_stage": stage,
                "stages": stages,
                "started_at": state.started_at or now,
                "updated_at": now,
            }
        )
        self._save_state(run_id, updated)
        return updated

    def complete_stage(
        self,
        run_id: str,
        stage: PipelineStage,
        details: dict[str, Any] | None = None,
    ) -> PipelineRunStateRecord:
        now = _utc_now()
        state = self._require_state(run_id)
        prev_stage = state.stages.get(stage, StageStateRecord())
        duration = (
            round((now - prev_stage.started_at).total_seconds(), 4)
            if prev_stage.started_at is not None
            else None
        )
        merged_details = {**prev_stage.details, **(details or {})}

        stages = dict(state.stages)
        stages[stage] = StageStateRecord(
            status=StageStatus.COMPLETED,
            started_at=prev_stage.started_at or now,
            completed_at=now,
            duration_seconds=duration,
            details=merged_details,
        )
        updated = PipelineRunStateRecord.model_validate(
            {
                **state.model_dump(),
                "stages": stages,
                "updated_at": now,
            }
        )
        self._save_state(run_id, updated)
        return updated

    def skip_stage(
        self,
        run_id: str,
        stage: PipelineStage,
        reason: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> PipelineRunStateRecord:
        now = _utc_now()
        state = self._require_state(run_id)
        merged_details = dict(details or {})
        if reason is not None:
            merged_details["skip_reason"] = reason

        stages = dict(state.stages)
        stages[stage] = StageStateRecord(
            status=StageStatus.SKIPPED,
            completed_at=now,
            details=merged_details,
        )
        updated = PipelineRunStateRecord.model_validate(
            {
                **state.model_dump(),
                "stages": stages,
                "updated_at": now,
            }
        )
        self._save_state(run_id, updated)
        return updated

    def fail_stage(
        self,
        run_id: str,
        stage: PipelineStage,
        error: Exception | str,
        details: dict[str, Any] | None = None,
    ) -> PipelineRunStateRecord:
        now = _utc_now()
        state = self._require_state(run_id)
        prev_stage = state.stages.get(stage, StageStateRecord())
        duration = (
            round((now - prev_stage.started_at).total_seconds(), 4)
            if prev_stage.started_at is not None
            else None
        )
        merged_details = {**prev_stage.details, **(details or {})}

        stages = dict(state.stages)
        stages[stage] = StageStateRecord(
            status=StageStatus.FAILED,
            started_at=prev_stage.started_at,
            completed_at=now,
            duration_seconds=duration,
            details=merged_details,
            error_message=str(error),
        )
        updated = PipelineRunStateRecord.model_validate(
            {
                **state.model_dump(),
                "current_stage": stage,
                "stages": stages,
                "updated_at": now,
            }
        )
        self._save_state(run_id, updated)
        return updated

    def update_manifest(
        self,
        run_id: str,
        **update_details: Any,
    ) -> PipelineRunManifest:
        try:
            manifest = self._require_manifest(run_id)
            updated = PipelineRunManifest.model_validate(
                {**manifest.model_dump(), **update_details}
            )
            self._save_manifest(run_id, updated)
            return updated
        except RunTrackingError:
            raise
        except Exception as exc:
            raise RunTrackingError(
                f"Failed to update manifest for run '{run_id}': {exc}"
            ) from exc

    def complete_run(
        self,
        run_id: str,
        **manifest_details: Any,
    ) -> PipelineRunManifest:
        now = _utc_now()
        run_dir = self._require_run_dir(run_id)
        state = self._require_state(run_id)

        duration = (
            round((now - state.started_at).total_seconds(), 4)
            if state.started_at is not None
            else round((now - state.created_at).total_seconds(), 4)
        )
        updated_state = PipelineRunStateRecord.model_validate(
            {
                **state.model_dump(),
                "state": PipelineRunState.SUCCEEDED,
                "current_stage": None,
                "updated_at": now,
                "completed_at": now,
                "duration_seconds": duration,
            }
        )
        self._save_state(run_id, updated_state)

        checksums = (
            compute_artifact_checksums(run_dir)
            if self._compute_checksums_on_complete
            else {}
        )
        manifest = self.update_manifest(
            run_id,
            final_state=PipelineRunState.SUCCEEDED,
            artifact_checksums=checksums,
            **manifest_details,
        )
        self._append_index_entry(run_dir.parent.parent, manifest, updated_state)
        return manifest

    def fail_run(
        self,
        run_id: str,
        error: Exception | str,
        failed_stage: PipelineStage | None = None,
    ) -> PipelineRunStateRecord:
        now = _utc_now()
        run_dir = self._require_run_dir(run_id)
        state = self._require_state(run_id)
        stage_to_fail = failed_stage or state.current_stage

        stages = dict(state.stages)
        if stage_to_fail is not None:
            prev_stage = stages.get(stage_to_fail, StageStateRecord())
            if prev_stage.status in (StageStatus.RUNNING, StageStatus.PENDING):
                stage_duration = (
                    round((now - prev_stage.started_at).total_seconds(), 4)
                    if prev_stage.started_at is not None
                    else None
                )
                stages[stage_to_fail] = StageStateRecord(
                    status=StageStatus.FAILED,
                    started_at=prev_stage.started_at,
                    completed_at=now,
                    duration_seconds=stage_duration,
                    details=prev_stage.details,
                    error_message=str(error),
                )

        duration = (
            round((now - state.started_at).total_seconds(), 4)
            if state.started_at is not None
            else round((now - state.created_at).total_seconds(), 4)
        )
        error_type = type(error).__name__ if isinstance(error, Exception) else "Error"
        updated_state = PipelineRunStateRecord.model_validate(
            {
                **state.model_dump(),
                "state": PipelineRunState.FAILED,
                "current_stage": stage_to_fail,
                "stages": stages,
                "updated_at": now,
                "completed_at": now,
                "duration_seconds": duration,
                "error_type": error_type,
                "error_message": str(error),
            }
        )
        self._save_state(run_id, updated_state)

        manifest = self.update_manifest(run_id, final_state=PipelineRunState.FAILED)
        self._append_index_entry(run_dir.parent.parent, manifest, updated_state)
        return updated_state

    def get_run_state(self, run_id: str) -> PipelineRunStateRecord | None:
        run_dir = self._resolve_run_dir(run_id)
        if run_dir is None:
            return None
        state_file = run_dir / _STATE_FILENAME
        if not state_file.is_file():
            return None
        try:
            return PipelineRunStateRecord.model_validate_json(
                state_file.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise RunTrackingError(
                f"Failed to read run state for run '{run_id}': {exc}"
            ) from exc

    def get_manifest(self, run_id: str) -> PipelineRunManifest | None:
        run_dir = self._resolve_run_dir(run_id)
        if run_dir is None:
            return None
        manifest_file = run_dir / _MANIFEST_FILENAME
        if not manifest_file.is_file():
            return None
        try:
            return PipelineRunManifest.model_validate_json(
                manifest_file.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise RunTrackingError(
                f"Failed to read manifest for run '{run_id}': {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _resolve_run_dir(self, run_id: str) -> Path | None:
        if not _is_safe_run_id(run_id):
            return None
        cached = self._run_dirs.get(run_id)
        if cached is not None and cached.is_dir():
            return cached
        if self._base_outputs_dir.exists():
            for match in self._base_outputs_dir.glob(f"**/runs/{run_id}"):
                if match.is_dir():
                    self._run_dirs[run_id] = match
                    return match
        return None

    def _require_run_dir(self, run_id: str) -> Path:
        run_dir = self._resolve_run_dir(run_id)
        if run_dir is None:
            raise RunTrackingError(f"Run directory not found for run_id '{run_id}'.")
        return run_dir

    def _require_state(self, run_id: str) -> PipelineRunStateRecord:
        state = self.get_run_state(run_id)
        if state is None:
            raise RunTrackingError(f"Run state not found for run_id '{run_id}'.")
        return state

    def _require_manifest(self, run_id: str) -> PipelineRunManifest:
        manifest = self.get_manifest(run_id)
        if manifest is None:
            raise RunTrackingError(f"Manifest not found for run_id '{run_id}'.")
        return manifest

    def _save_state(self, run_id: str, state: PipelineRunStateRecord) -> None:
        try:
            run_dir = self._require_run_dir(run_id)
            _atomic_write_text(
                run_dir / _STATE_FILENAME,
                state.model_dump_json(indent=2),
            )
        except RunTrackingError:
            raise
        except Exception as exc:
            raise RunTrackingError(
                f"Failed to persist state for run '{run_id}': {exc}"
            ) from exc

    def _save_manifest(self, run_id: str, manifest: PipelineRunManifest) -> None:
        try:
            run_dir = self._require_run_dir(run_id)
            _atomic_write_text(
                run_dir / _MANIFEST_FILENAME,
                manifest.model_dump_json(indent=2),
            )
        except RunTrackingError:
            raise
        except Exception as exc:
            raise RunTrackingError(
                f"Failed to persist manifest for run '{run_id}': {exc}"
            ) from exc

    @staticmethod
    def _update_latest_pointer(experiment_root: Path, run_id: str, run_dir: Path) -> None:
        latest_link = experiment_root / _LATEST_LINK_NAME
        try:
            if latest_link.is_symlink() or latest_link.is_file():
                latest_link.unlink()
            if not latest_link.exists():
                latest_link.symlink_to(Path("runs") / run_id, target_is_directory=True)
        except OSError:
            payload = json.dumps({"run_id": run_id, "run_dir": str(run_dir)}, indent=2)
            _atomic_write_text(experiment_root / _LATEST_FALLBACK_FILENAME, payload)

    @staticmethod
    def _append_index_entry(
        experiment_root: Path,
        manifest: PipelineRunManifest,
        state: PipelineRunStateRecord,
    ) -> None:
        index_path = experiment_root / _INDEX_FILENAME
        entry = {
            "run_id": manifest.run_id,
            "experiment_name": manifest.experiment_name,
            "state": state.state.value,
            "trigger_mode": manifest.trigger_mode,
            "parent_run_id": manifest.parent_run_id,
            "input_fingerprint": manifest.input_fingerprint,
            "model_id": manifest.model_id,
            "dataset_id": manifest.dataset_id,
            "train_loss": manifest.train_loss,
            "passed_quality_gate": manifest.passed_quality_gate,
            "duration_seconds": state.duration_seconds,
            "updated_at": state.updated_at.isoformat(),
            "run_dir": manifest.run_dir,
        }
        try:
            with index_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
                fh.flush()
        except OSError as exc:
            logger.warning("Failed to append to run index '%s': %s", index_path, exc)


__all__ = ["FileSystemRunTracker"]
