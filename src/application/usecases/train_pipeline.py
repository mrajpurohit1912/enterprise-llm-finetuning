"""
src/application/usecases/train_pipeline.py
Orchestration pipeline use case connecting domain configurations, data ingestion,
preprocessing, model preparation, training, evaluation, merging, registration,
and enterprise run tracking.
"""

import logging
import time
from pathlib import Path
from typing import Any

from src.application.services.dataset_processor import DatasetProcessor
from src.application.usecases.evaluate_model_usecase import EvaluateModelUseCase
from src.application.usecases.load_dataset_usecase import LoadDatasetUseCase
from src.application.usecases.merge_model_usecase import MergeModelUseCase
from src.application.usecases.preprocess_dataset_usecase import PreprocessDatasetUseCase
from src.application.usecases.register_model_usecase import RegisterModelUseCase
from src.application.usecases.train_model_usecase import TrainModelUseCase
from src.domain.exceptions import DomainError, ModelLoadError, PipelineExecutionError
from src.domain.interfaces.config_loader import ConfigLoaderBase
from src.domain.interfaces.model_loader import ModelLoaderBase
from src.domain.interfaces.run_tracker import IRunTracker
from src.domain.interfaces.tokenizer import TokenizerBase
from src.domain.schemas.config_schema import ExperimentConfig
from src.domain.schemas.pipeline_run_metadata import PipelineStage
from src.domain.schemas.pipeline_schema import TrainPipelineResult
from src.infrastructure.factories.dataset_factory import DatasetLoaderFactory
from src.infrastructure.huggingface.chat_template_formatter import ChatTemplateFormatter
from src.infrastructure.huggingface.huggingface_tokenizer import HuggingFaceTokenizer
from src.infrastructure.llm_model_loader.transformers_llm_model_loader import (
    TransformerLlmModelLoader,
)
from src.infrastructure.logging import clear_logging_context, set_logging_context
from src.infrastructure.monitoring.wandb_tracker import WandbTracker

logger = logging.getLogger(__name__)


def _extract_param_counts(model: Any) -> tuple[int | None, int | None]:
    """Safely extract (total_params, trainable_params) from a PyTorch-like model."""
    try:
        params = list(model.parameters())
        if not params:
            return None, None
        total = 0
        trainable = 0
        for param in params:
            count = param.numel()
            if not isinstance(count, int):
                return None, None
            total += count
            if bool(getattr(param, "requires_grad", False)):
                trainable += count
        return total, trainable
    except Exception:  # noqa: BLE001
        return None, None


class TrainPipelineUsecase:
    """
    Enterprise orchestration use case executing fine-tuning pipeline stages.
    Coordinates configuration loading, dataset loading, chat-template formatting,
    quantized model loading, LoRA adapter wrapping, training, evaluation, merging,
    registration, and crash-safe run tracking.
    """

    def __init__(
        self,
        config_loader: ConfigLoaderBase,
        dataset_loader_factory: DatasetLoaderFactory | None = None,
        tokenizer_loader: TokenizerBase | None = None,
        llm_model_loader: ModelLoaderBase | None = None,
        train_model_usecase: TrainModelUseCase | None = None,
        evaluate_model_usecase: EvaluateModelUseCase | None = None,
        merging_model_usecase: MergeModelUseCase | None = None,
        register_model_usecase: RegisterModelUseCase | None = None,
        callbacks: list[Any] | None = None,
        run_tracker: IRunTracker | None = None,
    ) -> None:
        self.config_loader = config_loader
        self.dataset_loader_factory = dataset_loader_factory or DatasetLoaderFactory()
        self.tokenizer_loader = tokenizer_loader or HuggingFaceTokenizer()
        self.llm_model_loader = llm_model_loader or TransformerLlmModelLoader()
        self.train_model_usecase = train_model_usecase
        self.evaluate_model_usecase = evaluate_model_usecase
        self.merging_model_usecase = merging_model_usecase
        self.register_model_usecase = register_model_usecase
        self.callbacks = callbacks or []
        self.run_tracker = run_tracker
        self.config: ExperimentConfig | None = None
        self.llm_base_model: Any = None
        self.peft_model: Any = None

    def run(
        self,
        eval_only: bool = False,
        parent_run_id: str | None = None,
    ) -> TrainPipelineResult:
        """
        Execute end-to-end pipeline stages with lifecycle telemetry, run tracking,
        and error boundaries.

        Args:
            eval_only: If True, skips training and evaluates the existing model/adapter.
            parent_run_id: Optional upstream training run_id for eval-only lineage.

        Returns:
            TrainPipelineResult: Strongly-typed operational result DTO.

        Raises:
            PipelineExecutionError: If any pipeline stage encounters an unrecoverable failure.
        """
        pipeline_start_time = time.perf_counter()
        run_id: str | None = None
        manifest_path: str | None = None
        input_fingerprint: str | None = None
        current_stage: PipelineStage | None = PipelineStage.CONFIG_LOAD

        logger.info(
            "Initializing enterprise LLM fine-tuning pipeline (eval_only: %s)...",
            eval_only,
        )

        try:
            # 1. Load and Validate Configuration
            config = self.config_loader.load_config()
            self.config = config
            base_output_dir = Path(config.artifact.output_dir)

            # Resolve upstream adapter/parent BEFORE initialize_run() updates `latest`
            resolved_parent_run_id: str | None = parent_run_id
            eval_adapter_dir: str | None = None
            if eval_only:
                resolved_parent_run_id, eval_adapter_dir = self._resolve_eval_parent(
                    config, parent_run_id
                )

            if self.run_tracker is not None:
                trigger_mode = "eval_only" if eval_only else "train_pipeline"
                run_id, run_dir = self.run_tracker.initialize_run(
                    config=config,
                    trigger_mode=trigger_mode,
                    parent_run_id=resolved_parent_run_id,
                )
                active_output_dir = run_dir
                manifest_path = str(run_dir / "manifest.json")
                self.run_tracker.start_run(run_id)
                manifest = self.run_tracker.get_manifest(run_id)
                input_fingerprint = manifest.input_fingerprint if manifest else None
                self._track_stage_complete(
                    run_id,
                    PipelineStage.CONFIG_LOAD,
                    details={
                        "trigger_mode": trigger_mode,
                        "parent_run_id": resolved_parent_run_id,
                    },
                )
            else:
                active_output_dir = base_output_dir

            log_ctx: dict[str, Any] = {
                "experiment_name": config.experiment.name,
                "model_id": config.llm_model.llm_model_id,
                "dataset_name": config.dataset.dataset_name,
            }
            if run_id is not None:
                log_ctx["run_id"] = run_id
            set_logging_context(**log_ctx)

            if run_id is not None:
                wandb_meta: dict[str, Any] = {"pipeline_run_id": run_id}
                if input_fingerprint is not None:
                    wandb_meta["input_fingerprint"] = input_fingerprint
                if resolved_parent_run_id is not None:
                    wandb_meta["parent_run_id"] = resolved_parent_run_id
                WandbTracker.update_run_metadata(wandb_meta)

            logger.info(
                "Loaded validated experiment configuration: '%s' (run_id=%s)",
                config.experiment.name,
                run_id or "untracked",
            )

            # 2. Ingest and Preprocess Data
            current_stage = PipelineStage.DATA_PREPROCESSING
            self._track_stage_start(run_id, current_stage)
            processed_dataset, tokenizer = self._prepare_data(config)
            dataset_sizes = self._compute_dataset_sizes(processed_dataset)
            self._track_stage_complete(
                run_id,
                current_stage,
                details={"dataset_split_sizes": dataset_sizes},
            )
            self._safe_update_manifest(run_id, dataset_split_sizes=dataset_sizes)

            # 3. Load Quantized Foundation Model and Attach LoRA Adapters
            current_stage = PipelineStage.MODEL_LOAD
            self._track_stage_start(run_id, current_stage)
            adapter_dir_for_load = eval_adapter_dir if eval_only else None
            model = self._prepare_model(config, adapter_path=adapter_dir_for_load)
            total_params, trainable_params = _extract_param_counts(model)
            self._track_stage_complete(
                run_id,
                current_stage,
                details={
                    "total_params": total_params,
                    "trainable_params": trainable_params,
                },
            )
            if total_params is not None or trainable_params is not None:
                self._safe_update_manifest(
                    run_id,
                    total_params=total_params,
                    trainable_params=trainable_params,
                )

            # 4. Execute Model Training Stage
            train_output = None
            adapter_output_dir: str | None = adapter_dir_for_load if eval_only else None
            current_stage = PipelineStage.TRAINING
            if not eval_only and self.train_model_usecase is not None:
                self._track_stage_start(
                    run_id,
                    current_stage,
                    details={"output_dir": str(active_output_dir)},
                )
                train_output = self._execute_training(
                    config=config,
                    model=model,
                    train_dataset=processed_dataset,
                    tokenizer=tokenizer,
                    output_dir=str(active_output_dir),
                )
                adapter_output_dir = str(active_output_dir)
                self._track_stage_complete(
                    run_id,
                    current_stage,
                    details={"adapter_dir": adapter_output_dir},
                )
            elif eval_only:
                logger.info("Executing in eval-only mode. Skipping training loop.")
                self._track_stage_skip(run_id, current_stage, reason="eval_only=True")
            else:
                self._track_stage_skip(
                    run_id, current_stage, reason="train_model_usecase not configured"
                )

            # Extract metrics from training output if available
            train_loss, metrics = self._extract_train_metrics(train_output)

            # 5. Execute Post-Training Model Evaluation Stage
            eval_result = None
            evaluation_report_path: str | None = None
            current_stage = PipelineStage.MODEL_EVALUATION
            if (
                self.evaluate_model_usecase is not None
                and config.evaluation is not None
            ):
                eval_split_name = config.evaluation.eval_split
                eval_dataset = self._extract_eval_dataset(
                    processed_dataset, eval_split_name
                )

                if eval_dataset is not None and len(eval_dataset) > 0:
                    self._track_stage_start(
                        run_id,
                        current_stage,
                        details={
                            "eval_split": eval_split_name,
                            "num_samples": len(eval_dataset),
                        },
                    )
                    logger.info(
                        "Executing evaluation stage on split '%s' (%d samples)...",
                        eval_split_name,
                        len(eval_dataset),
                    )
                    eval_result = self.evaluate_model_usecase.execute(
                        model=model,
                        tokenizer=tokenizer,
                        eval_dataset=eval_dataset,
                        eval_config=config.evaluation,
                        experiment_name=config.experiment.name,
                        model_id=config.llm_model.llm_model_id,
                        output_dir=str(active_output_dir),
                    )
                    evaluation_report_path = str(
                        active_output_dir / "evaluation_report.json"
                    )
                    WandbTracker.log_evaluation_summary(eval_result)
                    self._track_stage_complete(
                        run_id,
                        current_stage,
                        details={
                            "passed_quality_gate": eval_result.passed_quality_gate,
                            "evaluation_report_path": evaluation_report_path,
                        },
                    )
                else:
                    logger.warning(
                        "Evaluation split '%s' not found in processed dataset. Skipping evaluation.",
                        eval_split_name,
                    )
                    self._track_stage_skip(
                        run_id,
                        current_stage,
                        reason=f"evaluation split '{eval_split_name}' not found or empty",
                    )
            else:
                self._track_stage_skip(
                    run_id, current_stage, reason="evaluation not configured"
                )

            # 6. Merge Adapter Weights (if enabled)
            merged_model_dir: str | None = None
            current_stage = PipelineStage.MODEL_MERGING
            if (
                config.artifact.save_merged_model
                and self.merging_model_usecase is not None
            ):
                self._track_stage_start(run_id, current_stage)
                merge_adapter_path = (
                    Path(adapter_output_dir)
                    if adapter_output_dir is not None
                    else active_output_dir
                )
                export_path = self.merging_model_usecase.execute(
                    output_dir=active_output_dir,
                    adapter_dir=merge_adapter_path,
                )
                merged_model_dir = str(export_path) if export_path is not None else None
                self._track_stage_complete(
                    run_id,
                    current_stage,
                    details={"merged_model_dir": merged_model_dir},
                )
            else:
                reason = (
                    "save_merged_model=False"
                    if not config.artifact.save_merged_model
                    else "merging_model_usecase not configured"
                )
                self._track_stage_skip(run_id, current_stage, reason=reason)

            # 7. Auto-Register Model (if enabled)
            registered_model_uri: str | None = None
            current_stage = PipelineStage.MODEL_REGISTRY
            if (
                config.registry.auto_register
                and self.register_model_usecase is not None
            ):
                self._track_stage_start(
                    run_id,
                    current_stage,
                    details={"registry_type": config.registry.registry_type},
                )
                logger.info(
                    "Auto-registering model with registry backend '%s'...",
                    config.registry.registry_type,
                )
                custom_metadata: dict[str, Any] | None = None
                if run_id is not None:
                    custom_metadata = {"source_run_id": run_id}
                    if input_fingerprint is not None:
                        custom_metadata["input_fingerprint"] = input_fingerprint

                register_kwargs: dict[str, Any] = {
                    "artifact_path": active_output_dir,
                    "config": config,
                    "evaluation_result": eval_result,
                }
                if custom_metadata is not None:
                    register_kwargs["custom_metadata"] = custom_metadata

                registered_model_uri = self.register_model_usecase.execute(
                    **register_kwargs
                )
                self._track_stage_complete(
                    run_id,
                    current_stage,
                    details={"registered_model_uri": registered_model_uri},
                )
            else:
                reason = (
                    "auto_register=False"
                    if not config.registry.auto_register
                    else "register_model_usecase not configured"
                )
                self._track_stage_skip(run_id, current_stage, reason=reason)

            current_stage = None
            elapsed_seconds = time.perf_counter() - pipeline_start_time
            logger.info(
                "Fine-tuning pipeline completed successfully in %.2f seconds.",
                elapsed_seconds,
            )

            if self.run_tracker is not None and run_id is not None:
                self.run_tracker.complete_run(
                    run_id,
                    adapter_dir=adapter_output_dir,
                    merged_model_dir=merged_model_dir,
                    evaluation_report_path=evaluation_report_path,
                    registered_model_uri=registered_model_uri,
                    train_loss=train_loss,
                    metrics=metrics,
                    passed_quality_gate=(
                        eval_result.passed_quality_gate
                        if eval_result is not None
                        else None
                    ),
                )

            return TrainPipelineResult(
                experiment_name=config.experiment.name,
                status="SUCCESS",
                output_dir=str(active_output_dir),
                duration_seconds=round(elapsed_seconds, 2),
                train_loss=train_loss,
                metrics=metrics,
                dataset_size=dataset_sizes,
                model=model,
                tokenizer=tokenizer,
                evaluation=eval_result,
                registered_model_uri=registered_model_uri,
                run_id=run_id,
                manifest_path=manifest_path,
            )

        except DomainError as exc:
            self._safe_fail_run(run_id, exc, current_stage)
            raise
        except Exception as exc:
            elapsed_seconds = time.perf_counter() - pipeline_start_time
            logger.exception(
                "Pipeline execution failed after %.2f seconds.", elapsed_seconds
            )
            self._safe_fail_run(run_id, exc, current_stage)
            raise PipelineExecutionError(f"Pipeline execution failed: {exc}") from exc
        finally:
            clear_logging_context()
            WandbTracker.finish()

    # ------------------------------------------------------------------
    # Tracking Helpers
    # ------------------------------------------------------------------

    def _track_stage_start(
        self,
        run_id: str | None,
        stage: PipelineStage,
        details: dict[str, Any] | None = None,
    ) -> None:
        if self.run_tracker is not None and run_id is not None:
            self.run_tracker.start_stage(run_id, stage, details=details)

    def _track_stage_complete(
        self,
        run_id: str | None,
        stage: PipelineStage,
        details: dict[str, Any] | None = None,
    ) -> None:
        if self.run_tracker is not None and run_id is not None:
            self.run_tracker.complete_stage(run_id, stage, details=details)

    def _track_stage_skip(
        self,
        run_id: str | None,
        stage: PipelineStage,
        reason: str | None = None,
    ) -> None:
        if self.run_tracker is not None and run_id is not None:
            self.run_tracker.skip_stage(run_id, stage, reason=reason)

    def _safe_update_manifest(self, run_id: str | None, **updates: Any) -> None:
        if self.run_tracker is not None and run_id is not None:
            self.run_tracker.update_manifest(run_id, **updates)

    def _safe_fail_run(
        self,
        run_id: str | None,
        error: Exception,
        failed_stage: PipelineStage | None,
    ) -> None:
        if self.run_tracker is None or run_id is None:
            return
        try:
            self.run_tracker.fail_run(run_id, error, failed_stage=failed_stage)
        except Exception as track_exc:  # noqa: BLE001
            logger.warning(
                "Failed to record failure state for run '%s': %s",
                run_id,
                track_exc,
            )

    def _resolve_eval_parent(
        self,
        config: ExperimentConfig,
        explicit_parent_run_id: str | None,
    ) -> tuple[str | None, str]:
        """
        Resolve upstream (parent_run_id, adapter_search_dir) for eval-only mode
        BEFORE initialize_run() updates the experiment's `latest` pointer.
        """
        if explicit_parent_run_id and self.run_tracker is not None:
            parent_manifest = self.run_tracker.get_manifest(explicit_parent_run_id)
            if parent_manifest is not None:
                adapter_dir = parent_manifest.adapter_dir or parent_manifest.run_dir
                return explicit_parent_run_id, adapter_dir

        base_output_dir = Path(config.artifact.output_dir)
        latest_link = base_output_dir / "latest"
        if latest_link.is_symlink() or latest_link.is_dir():
            resolved = latest_link.resolve()
            if resolved.is_dir() and resolved.parent.name == "runs":
                return resolved.name, str(resolved)

        return explicit_parent_run_id, str(base_output_dir)

    @staticmethod
    def _compute_dataset_sizes(processed_dataset: Any) -> dict[str, int]:
        if hasattr(processed_dataset, "keys"):
            return {
                split: len(processed_dataset[split]) for split in processed_dataset
            }
        if hasattr(processed_dataset, "__len__"):
            return {"train": len(processed_dataset)}
        return {}

    @staticmethod
    def _extract_train_metrics(
        train_output: Any,
    ) -> tuple[float | None, dict[str, Any] | None]:
        if train_output is None:
            return None, None
        train_loss = getattr(train_output, "training_loss", None)
        metrics = getattr(train_output, "metrics", None)
        if isinstance(train_output, dict):
            train_loss = train_output.get(
                "training_loss", train_output.get("train_loss")
            )
            metrics = train_output
        return train_loss, metrics

    @staticmethod
    def _extract_eval_dataset(processed_dataset: Any, eval_split_name: str) -> Any:
        if hasattr(processed_dataset, "get"):
            eval_dataset = processed_dataset.get(eval_split_name)
            if eval_dataset is None and eval_split_name == "test":
                eval_dataset = processed_dataset.get(
                    "validation"
                ) or processed_dataset.get("eval")
            return eval_dataset
        if hasattr(processed_dataset, "__getitem__") and hasattr(
            processed_dataset, "keys"
        ):
            return processed_dataset.get(eval_split_name)
        return None

    # ------------------------------------------------------------------
    # Pipeline Stages
    # ------------------------------------------------------------------

    def _prepare_data(self, config: ExperimentConfig) -> tuple[Any, Any]:
        """
        Execute dataset loading and chat-template formatting.

        Args:
            config: Validated experiment configuration.

        Returns:
            Tuple[Any, Any]: (processed_dataset, tokenizer)
        """
        logger.info(
            "Ingesting dataset from source '%s': '%s'...",
            config.dataset.source,
            config.dataset.dataset_name,
        )
        dataset_loader = self.dataset_loader_factory.get_loader(config.dataset.source)
        load_usecase = LoadDatasetUseCase(loader=dataset_loader)
        raw_dataset = load_usecase.execute(dataset_config=config.dataset)

        # Enterprise holdout split: if dataset lacks an eval split, auto-generate reproducible holdout partition
        eval_split_target = config.dataset.eval_split or (
            config.evaluation.eval_split if config.evaluation else "test"
        )
        if eval_split_target:
            if (
                hasattr(raw_dataset, "keys")
                and eval_split_target not in raw_dataset
                and "train" in raw_dataset
            ):
                train_len = (
                    len(raw_dataset["train"])
                    if hasattr(raw_dataset["train"], "__len__")
                    else 0
                )
                if train_len > 1:
                    test_size = 0.15 if train_len >= 5 else 1
                    logger.info(
                        "Raw dataset only contains 'train' split. Creating reproducible holdout '%s' split (seed=%d)...",
                        eval_split_target,
                        config.experiment.seed,
                    )
                    splits = raw_dataset["train"].train_test_split(
                        test_size=test_size, seed=config.experiment.seed
                    )
                    if eval_split_target != "test":
                        splits[eval_split_target] = splits.pop("test")
                    raw_dataset = splits
            elif hasattr(raw_dataset, "train_test_split") and not hasattr(
                raw_dataset, "keys"
            ):
                ds_len = len(raw_dataset) if hasattr(raw_dataset, "__len__") else 0
                if ds_len > 1:
                    test_size = 0.15 if ds_len >= 5 else 1
                    logger.info(
                        "Raw dataset is a single partition. Creating reproducible holdout '%s' split (seed=%d)...",
                        eval_split_target,
                        config.experiment.seed,
                    )
                    splits = raw_dataset.train_test_split(
                        test_size=test_size, seed=config.experiment.seed
                    )
                    if eval_split_target != "test":
                        splits[eval_split_target] = splits.pop("test")
                    raw_dataset = splits

        logger.info(
            "Initializing tokenizer for model: '%s'...", config.llm_model.llm_model_id
        )
        tokenizer = self.tokenizer_loader.get_tokenizer(
            model_name=config.llm_model.llm_model_id,
            trust_remote_code=config.llm_model.trust_remote_code,
        )

        logger.info("Applying chat template formatting to dataset...")
        formatter = ChatTemplateFormatter(tokenizer=tokenizer)
        processor = DatasetProcessor(formatter=formatter)
        preprocess_usecase = PreprocessDatasetUseCase(processor=processor)
        processed_dataset = preprocess_usecase.execute(raw_dataset)

        return processed_dataset, tokenizer

    def _prepare_model(
        self, config: ExperimentConfig, adapter_path: str | None = None
    ) -> Any:
        """
        Execute foundation model loading, precision quantization, and PEFT adapter wrapping.

        Args:
            config: Validated experiment configuration.
            adapter_path: Optional path to existing trained adapter checkpoint.

        Returns:
            Any: Configured PEFT / base model ready for training or evaluation.
        """
        model_id = config.llm_model.llm_model_id
        is_4bit = bool(config.quantization and config.quantization.load_in_4bit)

        logger.info("Loading foundation model '%s' (4-bit: %s)...", model_id, is_4bit)
        self.llm_base_model = self.llm_model_loader.load_model(
            model_id=model_id,
            quantization_config=config.quantization,
            trust_remote_code=config.llm_model.trust_remote_code,
        )

        if adapter_path:
            p = Path(adapter_path)
            candidate_dirs = [p, p / p.name]

            # Heuristic 1: If experiment name had suffixes (e.g. '-evaluation', '_eval'), check base experiment directory
            cleaned_name = (
                p.name.replace("-evaluation", "")
                .replace("_evaluation", "")
                .replace("-eval", "")
            )
            if cleaned_name != p.name and p.parent.exists():
                fallback_dir = p.parent / cleaned_name
                candidate_dirs.extend([fallback_dir, fallback_dir / cleaned_name])
                if fallback_dir.exists():
                    candidate_dirs.extend(
                        [
                            f.parent
                            for f in fallback_dir.glob("**/adapter_model.safetensors")
                        ]
                    )
                    candidate_dirs.extend(
                        [f.parent for f in fallback_dir.glob("**/adapter_model.bin")]
                    )

            # Also search any nested directories (e.g. from Kaggle unzipped outputs)
            if p.exists():
                candidate_dirs.extend(
                    [f.parent for f in p.glob("**/adapter_model.safetensors")]
                )
                candidate_dirs.extend(
                    [f.parent for f in p.glob("**/adapter_model.bin")]
                )

            # Heuristic 2: Check outputs/ root for any adapter matching the experiment prefix
            outputs_root = p.parent if p.parent.exists() else Path("outputs")
            if outputs_root.exists():
                candidate_dirs.extend(
                    [
                        f.parent
                        for f in outputs_root.glob("**/adapter_model.safetensors")
                        if "checkpoint-" not in f.parent.name
                    ]
                )

            seen_dirs = set()
            for candidate in candidate_dirs:
                cand_str = (
                    str(candidate.resolve()) if candidate.exists() else str(candidate)
                )
                if cand_str in seen_dirs:
                    continue
                seen_dirs.add(cand_str)

                if (candidate / "adapter_model.safetensors").exists() or (
                    candidate / "adapter_model.bin"
                ).exists():
                    try:
                        from peft import PeftModel

                        logger.info(
                            "Loading existing trained LoRA adapter from '%s'...",
                            candidate,
                        )
                        self.peft_model = PeftModel.from_pretrained(
                            self.llm_base_model, str(candidate)
                        )
                        return self.peft_model
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "Failed to load adapter from '%s': %s.", candidate, exc
                        )

            # Defensive failure boundary: in eval-only mode, never evaluate an untrained empty adapter
            raise ModelLoadError(
                f"No trained LoRA adapter found in '{adapter_path}' or any discovered candidate directories. "
                f"In eval-only mode, a valid trained adapter checkpoint (adapter_model.safetensors) is required. "
                f"Please ensure your experiment name matches the trained checkpoint or outputs directory."
            )

        if config.peft:
            logger.info(
                "Attaching LoRA adapters (r=%d, alpha=%d)...",
                config.peft.r,
                config.peft.lora_alpha,
            )
            self.peft_model = self.llm_model_loader.apply_peft(
                model=self.llm_base_model,
                peft_config=config.peft,
            )
            return self.peft_model

        self.peft_model = self.llm_base_model
        return self.peft_model

    def _execute_training(
        self,
        config: ExperimentConfig,
        model: Any,
        train_dataset: Any,
        tokenizer: Any,
        output_dir: str | None = None,
    ) -> Any:
        """
        Execute model training using the injected TrainModelUseCase.

        Args:
            config: Validated experiment configuration.
            model: Foundation or adapted PEFT model.
            train_dataset: Formatted training dataset (Dataset or DatasetDict).
            tokenizer: Model tokenizer.
            output_dir: Optional isolated run output directory override.

        Returns:
            Any: Framework training output metrics.
        """
        target_output_dir = output_dir or str(config.artifact.output_dir)

        # Unpack split partitions if dataset is a DatasetDict
        train_split = train_dataset
        eval_split = None
        if hasattr(train_dataset, "keys") and hasattr(train_dataset, "__getitem__"):
            train_split = train_dataset.get("train", next(iter(train_dataset.values())))
            eval_split = (
                train_dataset.get("test")
                or train_dataset.get("validation")
                or train_dataset.get("eval")
            )
            logger.info(
                "Extracted 'train' partition (%d examples) for training.",
                len(train_split),
            )
            if eval_split is not None:
                logger.info(
                    "Extracted evaluation partition (%d examples) for evaluation.",
                    len(eval_split),
                )

        logger.info(
            "Executing training stage via TrainModelUseCase (output_dir='%s')...",
            target_output_dir,
        )
        if self.train_model_usecase is None:
            raise PipelineExecutionError("train_model_usecase is not configured.")
        return self.train_model_usecase.execute(
            model=model,
            train_dataset=train_split,
            eval_dataset=eval_split,
            training_args=config.training_args,
            tokenizer=tokenizer,
            output_dir=target_output_dir,
            callbacks=self.callbacks,
            hardware_config=config.hardware,
            monitoring_config=config.monitoring,
        )
