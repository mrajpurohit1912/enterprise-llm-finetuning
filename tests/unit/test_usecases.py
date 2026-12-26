"""
tests/unit/test_usecases.py
Unit tests for application use cases (LoadDatasetUseCase, PreprocessDatasetUseCase, TrainPipelineUsecase).
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from datasets import Dataset, DatasetDict

from src.application.usecases.load_dataset_usecase import LoadDatasetUseCase
from src.application.usecases.preprocess_dataset_usecase import PreprocessDatasetUseCase
from src.application.usecases.train_pipeline import TrainPipelineUsecase
from src.domain.exceptions import (
    DatasetIngestionError,
    PipelineExecutionError,
)
from src.domain.schemas.config_schema import (
    ArtifactConfig,
    DatasetConfig,
    DatasetSourceType,
    ExperimentConfig,
    ExperimentInfo,
    LLMModelConfig,
)
from src.domain.schemas.pipeline_run_metadata import PipelineRunState, PipelineStage
from src.domain.schemas.pipeline_schema import TrainPipelineResult
from src.infrastructure.tracking.filesystem_run_tracker import FileSystemRunTracker


class TestUseCases(unittest.TestCase):
    """Tests application orchestration use cases in isolation using mocks."""

    def setUp(self) -> None:
        self.mock_dataset = DatasetDict(
            {
                "train": Dataset.from_dict(
                    {
                        "question": ["What is PEFT?"],
                        "answer": ["Parameter-Efficient Fine-Tuning."],
                    }
                ),
            }
        )

    def test_load_dataset_usecase_success(self) -> None:
        """LoadDatasetUseCase should delegate to loader and return dataset."""
        mock_loader = MagicMock()
        mock_loader.load_data.return_value = self.mock_dataset

        usecase = LoadDatasetUseCase(loader=mock_loader)
        config = DatasetConfig(source=DatasetSourceType.HUGGINGFACE, dataset_name="databricks/officeqa")
        result = usecase.execute(config)

        mock_loader.load_data.assert_called_once_with(dataset_name="databricks/officeqa", subset_name=None)
        self.assertEqual(result, self.mock_dataset)

    def test_load_dataset_usecase_null_loader_raises(self) -> None:
        """Initializing with None loader must raise error."""
        with self.assertRaises(DatasetIngestionError):
            LoadDatasetUseCase(loader=None)  # type: ignore

    def test_preprocess_dataset_usecase_success(self) -> None:
        """PreprocessDatasetUseCase should delegate to processor."""
        mock_processor = MagicMock()
        mock_processor.process.return_value = "processed_dataset"

        usecase = PreprocessDatasetUseCase(processor=mock_processor)
        result = usecase.execute(self.mock_dataset)

        mock_processor.process.assert_called_once_with(
            dataset=self.mock_dataset,
            remove_columns=False,
            num_proc=None,
        )
        self.assertEqual(result, "processed_dataset")

    def test_train_pipeline_orchestration(self) -> None:
        """TrainPipelineUsecase should orchestrate config, data loading, tokenizing, and preprocessing."""
        real_config = ExperimentConfig(
            experiment=ExperimentInfo(name="test-pipeline"),
            dataset=DatasetConfig(source=DatasetSourceType.HUGGINGFACE, dataset_name="test/dataset"),
            llm_model=LLMModelConfig(llm_model_id="test/model", trust_remote_code=False),
        )

        mock_config_loader = MagicMock()
        mock_config_loader.load_config.return_value = real_config

        mock_data_loader = MagicMock()
        mock_data_loader.load_data.return_value = self.mock_dataset

        mock_factory = MagicMock()
        mock_factory.get_loader.return_value = mock_data_loader

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<user>What is PEFT?</user>"
        mock_tokenizer.chat_template = "mock_template"

        mock_tokenizer_loader = MagicMock()
        mock_tokenizer_loader.get_tokenizer.return_value = mock_tokenizer

        mock_llm_loader = MagicMock()
        mock_base_model = MagicMock()
        mock_peft_model = MagicMock()
        mock_llm_loader.load_model.return_value = mock_base_model
        mock_llm_loader.apply_peft.return_value = mock_peft_model

        mock_train_usecase = MagicMock()
        mock_train_output = MagicMock()
        mock_train_output.training_loss = 0.35
        mock_train_output.metrics = {"train_loss": 0.35, "train_runtime": 5.2}
        mock_train_usecase.execute.return_value = mock_train_output

        pipeline = TrainPipelineUsecase(
            config_loader=mock_config_loader,
            dataset_loader_factory=mock_factory,
            tokenizer_loader=mock_tokenizer_loader,
            llm_model_loader=mock_llm_loader,
            train_model_usecase=mock_train_usecase,
        )

        result = pipeline.run()

        mock_config_loader.load_config.assert_called_once()
        mock_factory.get_loader.assert_called_once_with(DatasetSourceType.HUGGINGFACE)
        mock_data_loader.load_data.assert_called_once_with(dataset_name="test/dataset", subset_name=None)
        mock_tokenizer_loader.get_tokenizer.assert_called_once_with(model_name="test/model", trust_remote_code=False)
        mock_llm_loader.load_model.assert_called_once_with(
            model_id="test/model",
            quantization_config=real_config.quantization,
            trust_remote_code=False,
        )
        mock_llm_loader.apply_peft.assert_called_once_with(
            model=mock_base_model,
            peft_config=real_config.peft,
        )
        mock_train_usecase.execute.assert_called_once()
        self.assertIsInstance(result, TrainPipelineResult)
        self.assertEqual(result.status, "SUCCESS")
        self.assertEqual(result.experiment_name, "test-pipeline")
        self.assertEqual(result.model, mock_peft_model)
        self.assertEqual(result.train_loss, 0.35)
        self.assertGreaterEqual(result.duration_seconds, 0.0)

    def test_train_pipeline_usecase_failure_raises_pipeline_execution_error(
        self,
    ) -> None:
        mock_config_loader = MagicMock()
        mock_config_loader.load_config.side_effect = RuntimeError("Unexpected disk error")

        pipeline = TrainPipelineUsecase(config_loader=mock_config_loader)
        with self.assertRaises(PipelineExecutionError):
            pipeline.run()

    def test_train_pipeline_with_auto_registration(self) -> None:
        """When auto_register=True, TrainPipelineUsecase delegates to injected register_model_usecase."""
        real_config = ExperimentConfig(
            experiment=ExperimentInfo(name="test-pipeline"),
            dataset=DatasetConfig(source=DatasetSourceType.HUGGINGFACE, dataset_name="test/dataset"),
            llm_model=LLMModelConfig(llm_model_id="test/model", trust_remote_code=False),
        )

        mock_config_loader = MagicMock()
        mock_config_loader.load_config.return_value = real_config

        mock_data_loader = MagicMock()
        mock_data_loader.load_data.return_value = self.mock_dataset

        mock_factory = MagicMock()
        mock_factory.get_loader.return_value = mock_data_loader

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<user>Q</user>"
        mock_tokenizer.chat_template = "mock_template"

        mock_tokenizer_loader = MagicMock()
        mock_tokenizer_loader.get_tokenizer.return_value = mock_tokenizer

        mock_llm_loader = MagicMock()
        mock_llm_loader.load_base_model.return_value = MagicMock()
        mock_llm_loader.apply_peft.return_value = MagicMock()

        mock_train_usecase = MagicMock()
        mock_train_usecase.execute.return_value = MagicMock(training_loss=0.25)

        mock_register_usecase = MagicMock()
        mock_register_usecase.execute.return_value = "https://huggingface.co/org/model"

        pipeline = TrainPipelineUsecase(
            config_loader=mock_config_loader,
            dataset_loader_factory=mock_factory,
            tokenizer_loader=mock_tokenizer_loader,
            llm_model_loader=mock_llm_loader,
            train_model_usecase=mock_train_usecase,
            register_model_usecase=mock_register_usecase,
        )

        result = pipeline.run()
        self.assertEqual(result.registered_model_uri, "https://huggingface.co/org/model")
        mock_register_usecase.execute.assert_called_once()

    def test_train_pipeline_wires_run_tracker_lifecycle_and_registry_lineage(
        self,
    ) -> None:
        """TrainPipelineUsecase should track all stages, correlate W&B, and pass source_run_id to registry."""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "outputs" / "test-pipeline" / "runs" / "run_001"
            run_dir.mkdir(parents=True)

            real_config = ExperimentConfig(
                experiment=ExperimentInfo(name="test-pipeline"),
                dataset=DatasetConfig(source=DatasetSourceType.HUGGINGFACE, dataset_name="test/dataset"),
                llm_model=LLMModelConfig(llm_model_id="test/model", trust_remote_code=False),
                artifact=ArtifactConfig(
                    output_dir=Path(tmp) / "outputs" / "test-pipeline",
                    save_merged_model=False,
                ),
            )

            mock_config_loader = MagicMock()
            mock_config_loader.load_config.return_value = real_config
            mock_data_loader = MagicMock()
            mock_data_loader.load_data.return_value = self.mock_dataset
            mock_factory = MagicMock()
            mock_factory.get_loader.return_value = mock_data_loader
            mock_tokenizer = MagicMock()
            mock_tokenizer.apply_chat_template.return_value = "<user>Q</user>"
            mock_tokenizer.chat_template = "mock_template"
            mock_tokenizer_loader = MagicMock()
            mock_tokenizer_loader.get_tokenizer.return_value = mock_tokenizer
            mock_llm_loader = MagicMock()
            mock_llm_loader.load_model.return_value = MagicMock()
            mock_llm_loader.apply_peft.return_value = MagicMock()
            mock_train_usecase = MagicMock()
            mock_train_usecase.execute.return_value = MagicMock(training_loss=0.19, metrics={"train_loss": 0.19})
            mock_register_usecase = MagicMock()
            mock_register_usecase.execute.return_value = "hf://org/model"

            mock_tracker = MagicMock()
            mock_tracker.initialize_run.return_value = ("run_001", run_dir)
            mock_tracker.get_manifest.return_value = MagicMock(input_fingerprint="fp_abc123")

            pipeline = TrainPipelineUsecase(
                config_loader=mock_config_loader,
                dataset_loader_factory=mock_factory,
                tokenizer_loader=mock_tokenizer_loader,
                llm_model_loader=mock_llm_loader,
                train_model_usecase=mock_train_usecase,
                register_model_usecase=mock_register_usecase,
                run_tracker=mock_tracker,
            )

            with patch("src.application.usecases.train_pipeline.WandbTracker.update_run_metadata") as mock_wandb_meta:
                result = pipeline.run()

            mock_tracker.initialize_run.assert_called_once()
            mock_tracker.start_run.assert_called_once_with("run_001")
            mock_tracker.complete_run.assert_called_once()
            mock_wandb_meta.assert_called_once_with({"pipeline_run_id": "run_001", "input_fingerprint": "fp_abc123"})
            self.assertEqual(result.run_id, "run_001")
            self.assertEqual(result.manifest_path, str(run_dir / "manifest.json"))
            self.assertEqual(result.output_dir, str(run_dir))
            self.assertEqual(mock_train_usecase.execute.call_args.kwargs["output_dir"], str(run_dir))
            self.assertEqual(
                mock_register_usecase.execute.call_args.kwargs["custom_metadata"],
                {"source_run_id": "run_001", "input_fingerprint": "fp_abc123"},
            )
            skipped_stages = [call.args[1] for call in mock_tracker.skip_stage.call_args_list]
            self.assertIn(PipelineStage.MODEL_MERGING, skipped_stages)

    def test_train_pipeline_records_failure_in_run_tracker(self) -> None:
        """Mid-pipeline errors should invoke fail_run with the active stage and re-raise."""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "outputs" / "test-pipeline" / "runs" / "run_err"
            run_dir.mkdir(parents=True)
            real_config = ExperimentConfig(
                experiment=ExperimentInfo(name="test-pipeline"),
                dataset=DatasetConfig(source=DatasetSourceType.HUGGINGFACE, dataset_name="test/dataset"),
                llm_model=LLMModelConfig(llm_model_id="test/model"),
                artifact=ArtifactConfig(output_dir=Path(tmp) / "outputs" / "test-pipeline"),
            )
            mock_config_loader = MagicMock()
            mock_config_loader.load_config.return_value = real_config
            mock_factory = MagicMock()
            mock_factory.get_loader.side_effect = RuntimeError("Network down")

            mock_tracker = MagicMock()
            mock_tracker.initialize_run.return_value = ("run_err", run_dir)
            mock_tracker.get_manifest.return_value = MagicMock(input_fingerprint="fp")

            pipeline = TrainPipelineUsecase(
                config_loader=mock_config_loader,
                dataset_loader_factory=mock_factory,
                run_tracker=mock_tracker,
            )

            with self.assertRaises(PipelineExecutionError):
                pipeline.run()

            mock_tracker.fail_run.assert_called_once()
            fail_args = mock_tracker.fail_run.call_args
            self.assertEqual(fail_args.args[0], "run_err")
            self.assertEqual(fail_args.kwargs["failed_stage"], PipelineStage.DATA_PREPROCESSING)

    def test_train_pipeline_eval_only_resolves_parent_before_initialize(self) -> None:
        """eval_only should resolve `latest` before initialize_run updates the symlink."""
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "outputs" / "test-pipeline"
            parent_dir = exp_dir / "runs" / "run_parent_999"
            parent_dir.mkdir(parents=True)
            (parent_dir / "adapter_model.safetensors").write_bytes(b"weights")
            (exp_dir / "latest").symlink_to(Path("runs") / "run_parent_999")

            real_config = ExperimentConfig(
                experiment=ExperimentInfo(name="test-pipeline"),
                dataset=DatasetConfig(source=DatasetSourceType.HUGGINGFACE, dataset_name="test/dataset"),
                llm_model=LLMModelConfig(llm_model_id="test/model"),
                artifact=ArtifactConfig(
                    output_dir=exp_dir,
                    save_merged_model=False,
                ),
            )
            mock_config_loader = MagicMock()
            mock_config_loader.load_config.return_value = real_config
            mock_data_loader = MagicMock()
            mock_data_loader.load_data.return_value = self.mock_dataset
            mock_factory = MagicMock()
            mock_factory.get_loader.return_value = mock_data_loader
            mock_tokenizer = MagicMock()
            mock_tokenizer.apply_chat_template.return_value = "<user>Q</user>"
            mock_tokenizer.chat_template = "mock_template"
            mock_tokenizer_loader = MagicMock()
            mock_tokenizer_loader.get_tokenizer.return_value = mock_tokenizer
            mock_llm_loader = MagicMock()
            mock_llm_loader.load_model.return_value = MagicMock()

            tracker = FileSystemRunTracker(
                base_outputs_dir=Path(tmp) / "outputs",
                resolve_hf_revisions=False,
            )

            pipeline = TrainPipelineUsecase(
                config_loader=mock_config_loader,
                dataset_loader_factory=mock_factory,
                tokenizer_loader=mock_tokenizer_loader,
                llm_model_loader=mock_llm_loader,
                run_tracker=tracker,
            )

            with patch("peft.PeftModel.from_pretrained", return_value=MagicMock()) as mock_peft:
                result = pipeline.run(eval_only=True)

            assert result.run_id is not None
            self.assertNotEqual(result.run_id, "run_parent_999")
            mock_peft.assert_called_once()
            self.assertEqual(mock_peft.call_args.args[1], str(parent_dir.resolve()))
            manifest = tracker.get_manifest(result.run_id)
            assert manifest is not None
            self.assertEqual(manifest.parent_run_id, "run_parent_999")
            self.assertEqual(manifest.trigger_mode, "eval_only")

    def test_train_pipeline_double_run_with_real_filesystem_tracker(self) -> None:
        """Running the pipeline twice with identical configs creates two isolated runs."""
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            exp_dir = outputs_root / "test-pipeline"
            real_config = ExperimentConfig(
                experiment=ExperimentInfo(name="test-pipeline"),
                dataset=DatasetConfig(source=DatasetSourceType.HUGGINGFACE, dataset_name="test/dataset"),
                llm_model=LLMModelConfig(llm_model_id="test/model"),
                artifact=ArtifactConfig(
                    output_dir=exp_dir,
                    save_merged_model=False,
                ),
            )
            mock_config_loader = MagicMock()
            mock_config_loader.load_config.return_value = real_config
            mock_data_loader = MagicMock()
            mock_data_loader.load_data.return_value = self.mock_dataset
            mock_factory = MagicMock()
            mock_factory.get_loader.return_value = mock_data_loader
            mock_tokenizer = MagicMock()
            mock_tokenizer.apply_chat_template.return_value = "<user>Q</user>"
            mock_tokenizer.chat_template = "mock_template"
            mock_tokenizer_loader = MagicMock()
            mock_tokenizer_loader.get_tokenizer.return_value = mock_tokenizer
            mock_llm_loader = MagicMock()
            mock_llm_loader.load_model.return_value = MagicMock()
            mock_llm_loader.apply_peft.return_value = MagicMock()
            mock_train_usecase = MagicMock()
            mock_train_usecase.execute.return_value = MagicMock(training_loss=0.33, metrics={"train_loss": 0.33})

            tracker = FileSystemRunTracker(
                base_outputs_dir=outputs_root,
                resolve_hf_revisions=False,
            )
            pipeline = TrainPipelineUsecase(
                config_loader=mock_config_loader,
                dataset_loader_factory=mock_factory,
                tokenizer_loader=mock_tokenizer_loader,
                llm_model_loader=mock_llm_loader,
                train_model_usecase=mock_train_usecase,
                run_tracker=tracker,
            )

            r1 = pipeline.run()
            r2 = pipeline.run()

            assert r1.run_id is not None and r2.run_id is not None
            self.assertNotEqual(r1.run_id, r2.run_id)
            self.assertNotEqual(r1.output_dir, r2.output_dir)

            m1 = tracker.get_manifest(r1.run_id)
            m2 = tracker.get_manifest(r2.run_id)
            assert m1 is not None and m2 is not None
            self.assertEqual(m1.input_fingerprint, m2.input_fingerprint)
            self.assertEqual(m1.final_state, PipelineRunState.SUCCEEDED)
            self.assertEqual(m2.final_state, PipelineRunState.SUCCEEDED)

            index_lines = (exp_dir / "runs_index.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(index_lines), 4)  # 2 CREATED + 2 SUCCEEDED
            states = [json.loads(line)["state"] for line in index_lines]
            self.assertEqual(states.count("CREATED"), 2)
            self.assertEqual(states.count("SUCCEEDED"), 2)

    def test_train_pipeline_benchmark_base_model_skips_train_peft_merge_registry(self) -> None:
        """benchmark_base_model=True should evaluate raw base model without LoRA, train, merge, or registry."""
        from src.domain.schemas.evaluation_schema import EvaluationConfig

        real_config = ExperimentConfig(
            experiment=ExperimentInfo(name="mmlu-pro-base"),
            dataset=DatasetConfig(source=DatasetSourceType.HUGGINGFACE, dataset_name="TIGER-Lab/MMLU-Pro"),
            llm_model=LLMModelConfig(llm_model_id="Qwen/Qwen2.5-3B-Instruct"),
            evaluation=EvaluationConfig(
                evaluator_type="deterministic",
                eval_split="test",
                benchmark_base_model=True,
                compare_with_base_model=False,
            ),
        )
        mcq_dataset = DatasetDict(
            {
                "test": Dataset.from_dict(
                    {
                        "question": ["What is 2+2?"],
                        "options": [["1", "2", "3", "4"]],
                        "answer": ["D"],
                    }
                )
            }
        )
        mock_config_loader = MagicMock()
        mock_config_loader.load_config.return_value = real_config
        mock_data_loader = MagicMock()
        mock_data_loader.load_data.return_value = mcq_dataset
        mock_factory = MagicMock()
        mock_factory.get_loader.return_value = mock_data_loader
        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<user>Q</user>"
        mock_tokenizer.chat_template = "mock_template"
        mock_tokenizer_loader = MagicMock()
        mock_tokenizer_loader.get_tokenizer.return_value = mock_tokenizer
        mock_llm_loader = MagicMock()
        mock_base_model = MagicMock()
        mock_llm_loader.load_model.return_value = mock_base_model
        mock_train = MagicMock()
        mock_eval = MagicMock()
        mock_eval.execute.return_value = MagicMock(passed_quality_gate=True)
        mock_merge = MagicMock()
        mock_register = MagicMock()
        mock_tracker = MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_bench"
            run_dir.mkdir()
            mock_tracker.initialize_run.return_value = ("run_bench", run_dir)
            mock_tracker.get_manifest.return_value = MagicMock(input_fingerprint="fp_bench")

            pipeline = TrainPipelineUsecase(
                config_loader=mock_config_loader,
                dataset_loader_factory=mock_factory,
                tokenizer_loader=mock_tokenizer_loader,
                llm_model_loader=mock_llm_loader,
                train_model_usecase=mock_train,
                evaluate_model_usecase=mock_eval,
                merging_model_usecase=mock_merge,
                register_model_usecase=mock_register,
                run_tracker=mock_tracker,
            )
            result = pipeline.run()

        mock_llm_loader.apply_peft.assert_not_called()
        mock_train.execute.assert_not_called()
        mock_merge.execute.assert_not_called()
        mock_register.execute.assert_not_called()
        mock_eval.execute.assert_called_once()
        self.assertEqual(result.model, mock_base_model)
        skipped_stages = [call.args[1] for call in mock_tracker.skip_stage.call_args_list]
        self.assertIn(PipelineStage.TRAINING, skipped_stages)
        self.assertIn(PipelineStage.MODEL_MERGING, skipped_stages)
        self.assertIn(PipelineStage.MODEL_REGISTRY, skipped_stages)


if __name__ == "__main__":
    unittest.main()
