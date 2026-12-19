"""
tests/unit/test_run_tracker.py
Unit tests for FileSystemRunTracker, metadata_collector, and RunTrackerFactory.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.domain.exceptions import ConfigurationError, RunTrackingError
from src.domain.interfaces.run_tracker import IRunTracker
from src.domain.schemas.config_schema import (
    ArtifactConfig,
    DatasetConfig,
    DatasetSourceType,
    ExperimentConfig,
    ExperimentInfo,
    LLMModelConfig,
)
from src.domain.schemas.pipeline_run_metadata import (
    EnvironmentMetadata,
    PipelineRunManifest,
    PipelineRunState,
    PipelineRunStateRecord,
    PipelineStage,
    StageStatus,
)
from src.infrastructure.factories.run_tracker_factory import RunTrackerFactory
from src.infrastructure.tracking.filesystem_run_tracker import FileSystemRunTracker
from src.infrastructure.tracking.metadata_collector import (
    collect_environment_metadata,
    compute_artifact_checksums,
    compute_file_sha256,
    compute_input_fingerprint,
    resolve_hf_dataset_revision,
    resolve_hf_model_revision,
)


def _make_config(output_dir: Path) -> ExperimentConfig:
    return ExperimentConfig(
        experiment=ExperimentInfo(name="unit-test-exp"),
        dataset=DatasetConfig(
            source=DatasetSourceType.HUGGINGFACE,
            dataset_name="test/dataset",
        ),
        llm_model=LLMModelConfig(
            llm_model_id="test/model",
            trust_remote_code=False,
        ),
        artifact=ArtifactConfig(output_dir=output_dir),
    )


def _mock_env() -> EnvironmentMetadata:
    return EnvironmentMetadata(
        git_commit="abc123def456",
        git_branch="main",
        git_dirty=False,
        python_version="3.13.7",
        torch_version="2.13.0",
        cuda_version="13.0",
        gpu_name="Mock GPU",
        gpu_count=1,
        gpu_vram_gb=6.0,
        hostname="test-host",
    )


class TestMetadataCollector(unittest.TestCase):
    """Unit tests for provenance metadata collection and hashing helpers."""

    def test_input_fingerprint_is_deterministic_and_sensitive_to_changes(self) -> None:
        cfg = {"b": 2, "a": 1}
        cfg_reordered = {"a": 1, "b": 2}
        fp1 = compute_input_fingerprint(cfg, "commit1", "mrev1", "drev1")
        fp2 = compute_input_fingerprint(cfg_reordered, "commit1", "mrev1", "drev1")
        fp3 = compute_input_fingerprint(cfg, "commit2", "mrev1", "drev1")

        self.assertEqual(fp1, fp2)
        self.assertNotEqual(fp1, fp3)
        self.assertEqual(len(fp1), 64)

    def test_artifact_checksums_excludes_mutable_tmp_and_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_1"
            run_dir.mkdir()
            adapter_file = run_dir / "adapter_model.safetensors"
            adapter_file.write_bytes(b"weights-data")
            (run_dir / "config_resolved.yaml").write_text("k: v\n", encoding="utf-8")
            (run_dir / "run_state.json").write_text("{}", encoding="utf-8")
            (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
            (run_dir / "partial.tmp").write_text("tmp", encoding="utf-8")
            ckpt_dir = run_dir / "checkpoint-50"
            ckpt_dir.mkdir()
            (ckpt_dir / "optimizer.pt").write_bytes(b"opt")

            checksums = compute_artifact_checksums(run_dir)

            self.assertIn("adapter_model.safetensors", checksums)
            self.assertIn("config_resolved.yaml", checksums)
            self.assertEqual(
                checksums["adapter_model.safetensors"],
                compute_file_sha256(adapter_file),
            )
            self.assertNotIn("run_state.json", checksums)
            self.assertNotIn("manifest.json", checksums)
            self.assertNotIn("partial.tmp", checksums)
            self.assertFalse(any("checkpoint-" in key for key in checksums))

    def test_collect_environment_metadata_graceful_without_git_or_cuda(self) -> None:
        with (
            patch(
                "src.infrastructure.tracking.metadata_collector._run_git_command",
                return_value=None,
            ),
            patch("torch.cuda.is_available", return_value=False),
        ):
            env = collect_environment_metadata()

        self.assertIsNone(env.git_commit)
        self.assertIsNone(env.git_branch)
        self.assertFalse(env.git_dirty)
        self.assertEqual(env.gpu_count, 0)
        self.assertIsNone(env.gpu_name)
        self.assertTrue(env.python_version)
        self.assertTrue(env.hostname)

    def test_hf_revision_lookups_degrade_gracefully_offline(self) -> None:
        with patch("huggingface_hub.HfApi", side_effect=RuntimeError("offline")):
            self.assertIsNone(resolve_hf_model_revision("org/model"))
            self.assertIsNone(resolve_hf_dataset_revision("org/ds", "huggingface"))

        self.assertIsNone(resolve_hf_dataset_revision("local/ds", "local"))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(resolve_hf_model_revision(tmp))


class TestFileSystemRunTracker(unittest.TestCase):
    """Unit tests for FileSystemRunTracker lifecycle, atomicity, and isolation."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.outputs_root = Path(self._tmp.name) / "outputs"
        self.exp_dir = self.outputs_root / "unit-test-exp"
        self.config = _make_config(self.exp_dir)
        self.tracker = FileSystemRunTracker(
            base_outputs_dir=self.outputs_root,
            resolve_hf_revisions=False,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @patch(
        "src.infrastructure.tracking.filesystem_run_tracker.collect_environment_metadata",
        side_effect=lambda: _mock_env(),
    )
    def test_identical_configs_create_unique_runs_with_same_fingerprint(
        self, _mock_collect: MagicMock
    ) -> None:
        run_id_1, run_dir_1 = self.tracker.initialize_run(self.config)
        run_id_2, run_dir_2 = self.tracker.initialize_run(self.config)

        self.assertNotEqual(run_id_1, run_id_2)
        self.assertNotEqual(run_dir_1, run_dir_2)
        self.assertTrue(run_dir_1.is_dir())
        self.assertTrue(run_dir_2.is_dir())

        m1 = self.tracker.get_manifest(run_id_1)
        m2 = self.tracker.get_manifest(run_id_2)
        assert m1 is not None and m2 is not None
        self.assertEqual(m1.input_fingerprint, m2.input_fingerprint)

    @patch(
        "src.infrastructure.tracking.filesystem_run_tracker.collect_environment_metadata",
        side_effect=lambda: _mock_env(),
    )
    def test_initialize_run_creates_artifacts_latest_and_index(
        self, _mock_collect: MagicMock
    ) -> None:
        run_id, run_dir = self.tracker.initialize_run(
            self.config,
            trigger_mode="eval_only",
            parent_run_id="run_parent_1234",
        )

        self.assertTrue((run_dir / "config_resolved.yaml").is_file())
        self.assertTrue((run_dir / "run_state.json").is_file())
        self.assertTrue((run_dir / "manifest.json").is_file())

        state = self.tracker.get_run_state(run_id)
        assert state is not None
        self.assertEqual(state.state, PipelineRunState.CREATED)
        self.assertIsNone(state.current_stage)
        self.assertEqual(len(state.stages), len(PipelineStage))
        self.assertTrue(
            all(rec.status == StageStatus.PENDING for rec in state.stages.values())
        )

        manifest = self.tracker.get_manifest(run_id)
        assert manifest is not None
        self.assertEqual(manifest.trigger_mode, "eval_only")
        self.assertEqual(manifest.parent_run_id, "run_parent_1234")
        self.assertEqual(manifest.final_state, PipelineRunState.CREATED)

        latest_link = self.exp_dir / "latest"
        self.assertTrue(latest_link.is_symlink())
        self.assertEqual(latest_link.resolve(), run_dir.resolve())

        index_lines = (
            (self.exp_dir / "runs_index.jsonl").read_text(encoding="utf-8").splitlines()
        )
        self.assertEqual(len(index_lines), 1)
        entry = json.loads(index_lines[0])
        self.assertEqual(entry["run_id"], run_id)
        self.assertEqual(entry["state"], "CREATED")

    @patch(
        "src.infrastructure.tracking.filesystem_run_tracker.collect_environment_metadata",
        side_effect=lambda: _mock_env(),
    )
    def test_full_stage_lifecycle_and_complete_run(
        self, _mock_collect: MagicMock
    ) -> None:
        run_id, run_dir = self.tracker.initialize_run(self.config)
        self.tracker.start_run(run_id)

        s1 = self.tracker.start_stage(
            run_id, PipelineStage.TRAINING, details={"max_steps": 100}
        )
        self.assertEqual(s1.state, PipelineRunState.RUNNING)
        self.assertEqual(s1.current_stage, PipelineStage.TRAINING)
        self.assertEqual(s1.stages[PipelineStage.TRAINING].status, StageStatus.RUNNING)

        s2 = self.tracker.complete_stage(
            run_id, PipelineStage.TRAINING, details={"train_loss": 0.42}
        )
        training_rec = s2.stages[PipelineStage.TRAINING]
        self.assertEqual(training_rec.status, StageStatus.COMPLETED)
        self.assertIsNotNone(training_rec.duration_seconds)
        self.assertEqual(training_rec.details["max_steps"], 100)
        self.assertEqual(training_rec.details["train_loss"], 0.42)

        s3 = self.tracker.skip_stage(
            run_id, PipelineStage.MODEL_REGISTRY, reason="auto_register=False"
        )
        self.assertEqual(
            s3.stages[PipelineStage.MODEL_REGISTRY].status, StageStatus.SKIPPED
        )
        self.assertEqual(
            s3.stages[PipelineStage.MODEL_REGISTRY].details["skip_reason"],
            "auto_register=False",
        )

        # Write a sample artifact and intermediate checkpoint
        (run_dir / "adapter_model.safetensors").write_bytes(b"adapter-weights")
        ckpt = run_dir / "checkpoint-10"
        ckpt.mkdir()
        (ckpt / "trainer_state.json").write_text("{}", encoding="utf-8")

        manifest = self.tracker.complete_run(
            run_id,
            train_loss=0.42,
            passed_quality_gate=True,
            adapter_dir=str(run_dir),
        )
        final_state = self.tracker.get_run_state(run_id)
        assert final_state is not None
        self.assertEqual(final_state.state, PipelineRunState.SUCCEEDED)
        self.assertIsNone(final_state.current_stage)
        self.assertIsNotNone(final_state.duration_seconds)
        self.assertEqual(manifest.final_state, PipelineRunState.SUCCEEDED)
        self.assertEqual(manifest.train_loss, 0.42)
        self.assertTrue(manifest.passed_quality_gate)
        self.assertIn("adapter_model.safetensors", manifest.artifact_checksums)
        self.assertFalse(
            any("checkpoint-" in k for k in manifest.artifact_checksums)
        )

        index_lines = (
            (self.exp_dir / "runs_index.jsonl").read_text(encoding="utf-8").splitlines()
        )
        self.assertEqual(len(index_lines), 2)
        self.assertEqual(json.loads(index_lines[-1])["state"], "SUCCEEDED")

    @patch(
        "src.infrastructure.tracking.filesystem_run_tracker.collect_environment_metadata",
        side_effect=lambda: _mock_env(),
    )
    def test_fail_stage_and_fail_run_capture_error_details(
        self, _mock_collect: MagicMock
    ) -> None:
        run_id, _ = self.tracker.initialize_run(self.config)
        self.tracker.start_stage(run_id, PipelineStage.MODEL_LOAD)

        stage_state = self.tracker.fail_stage(
            run_id, PipelineStage.MODEL_LOAD, RuntimeError("CUDA OOM")
        )
        self.assertEqual(
            stage_state.stages[PipelineStage.MODEL_LOAD].status, StageStatus.FAILED
        )
        self.assertEqual(
            stage_state.stages[PipelineStage.MODEL_LOAD].error_message, "CUDA OOM"
        )

        failed = self.tracker.fail_run(
            run_id, RuntimeError("CUDA OOM"), failed_stage=PipelineStage.MODEL_LOAD
        )
        self.assertEqual(failed.state, PipelineRunState.FAILED)
        self.assertEqual(failed.error_type, "RuntimeError")
        self.assertEqual(failed.error_message, "CUDA OOM")

        manifest = self.tracker.get_manifest(run_id)
        assert manifest is not None
        self.assertEqual(manifest.final_state, PipelineRunState.FAILED)

    @patch(
        "src.infrastructure.tracking.filesystem_run_tracker.collect_environment_metadata",
        side_effect=lambda: _mock_env(),
    )
    def test_cross_process_lookup_and_path_traversal_guard(
        self, _mock_collect: MagicMock
    ) -> None:
        run_id, _ = self.tracker.initialize_run(self.config)

        fresh_tracker = FileSystemRunTracker(
            base_outputs_dir=self.outputs_root,
            resolve_hf_revisions=False,
        )
        self.assertIsNotNone(fresh_tracker.get_run_state(run_id))
        self.assertIsNotNone(fresh_tracker.get_manifest(run_id))

        self.assertIsNone(fresh_tracker.get_run_state("../secret"))
        self.assertIsNone(fresh_tracker.get_manifest("a/b"))
        with self.assertRaises(RunTrackingError):
            fresh_tracker.start_run("../secret")

    @patch(
        "src.infrastructure.tracking.filesystem_run_tracker.collect_environment_metadata",
        side_effect=lambda: _mock_env(),
    )
    def test_update_manifest_rejects_unknown_fields(
        self, _mock_collect: MagicMock
    ) -> None:
        run_id, _ = self.tracker.initialize_run(self.config)
        with self.assertRaises(RunTrackingError):
            self.tracker.update_manifest(run_id, nonexistent_field="bad")


class TestRunTrackerFactory(unittest.TestCase):
    """Unit tests for RunTrackerFactory registration and resolution."""

    def test_get_tracker_defaults_and_aliases(self) -> None:
        self.assertIsInstance(
            RunTrackerFactory.get_tracker("filesystem"), FileSystemRunTracker
        )
        self.assertIsInstance(
            RunTrackerFactory.get_tracker("local"), FileSystemRunTracker
        )

    def test_get_tracker_unknown_type_raises_configuration_error(self) -> None:
        with self.assertRaises(ConfigurationError):
            RunTrackerFactory.get_tracker("unknown_backend")

    def test_register_custom_tracker(self) -> None:
        class DummyTracker(IRunTracker):
            def initialize_run(self, config, trigger_mode="train_pipeline", parent_run_id=None):
                return "dummy", Path(".")

            def start_run(self, run_id: str) -> PipelineRunStateRecord:
                raise NotImplementedError

            def start_stage(self, run_id, stage, details=None) -> PipelineRunStateRecord:
                raise NotImplementedError

            def complete_stage(self, run_id, stage, details=None) -> PipelineRunStateRecord:
                raise NotImplementedError

            def skip_stage(self, run_id, stage, reason=None, details=None) -> PipelineRunStateRecord:
                raise NotImplementedError

            def fail_stage(self, run_id, stage, error, details=None) -> PipelineRunStateRecord:
                raise NotImplementedError

            def update_manifest(self, run_id, **update_details) -> PipelineRunManifest:
                raise NotImplementedError

            def complete_run(self, run_id, **manifest_details) -> PipelineRunManifest:
                raise NotImplementedError

            def fail_run(self, run_id, error, failed_stage=None) -> PipelineRunStateRecord:
                raise NotImplementedError

            def get_run_state(self, run_id: str) -> PipelineRunStateRecord | None:
                return None

            def get_manifest(self, run_id: str) -> PipelineRunManifest | None:
                return None

        RunTrackerFactory.register_tracker("dummy_test", DummyTracker)
        try:
            self.assertIsInstance(
                RunTrackerFactory.get_tracker("dummy_test"), DummyTracker
            )
        finally:
            RunTrackerFactory._registry.pop("dummy_test", None)


if __name__ == "__main__":
    unittest.main()
