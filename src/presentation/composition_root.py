"""
src/presentation/composition_root.py
Enterprise Composition Root for assembling the dependency graph.
Wires domain factories, infrastructure adapters, and application use cases.
"""

import os
from pathlib import Path

from src.application.usecases.evaluate_model_usecase import EvaluateModelUseCase
from src.application.usecases.merge_model_usecase import MergeModelUseCase
from src.application.usecases.register_model_usecase import RegisterModelUseCase
from src.application.usecases.submit_remote_job_usecase import SubmitRemoteJobUseCase
from src.application.usecases.sync_remote_job_usecase import SyncRemoteJobUseCase
from src.application.usecases.train_model_usecase import TrainModelUseCase
from src.application.usecases.train_pipeline import TrainPipelineUsecase
from src.domain.interfaces.compute_provider import IComputeProvider
from src.domain.interfaces.config_loader import ConfigLoaderBase
from src.domain.interfaces.run_tracker import IRunTracker
from src.domain.schemas.config_schema import ExperimentConfig
from src.infrastructure.evaluation.openai_http_evaluator import OpenAIHttpEvaluator
from src.infrastructure.factories.compute_factory import ComputeProviderFactory
from src.infrastructure.factories.dataset_factory import DatasetLoaderFactory
from src.infrastructure.factories.evaluator_factory import EvaluatorFactory
from src.infrastructure.factories.registry_factory import ModelRegistryFactory
from src.infrastructure.factories.run_tracker_factory import RunTrackerFactory
from src.infrastructure.factories.trainer_factory import TrainerFactory
from src.infrastructure.huggingface.huggingface_tokenizer import HuggingFaceTokenizer
from src.infrastructure.llm_model_loader.transformers_llm_model_loader import (
    TransformerLlmModelLoader,
)
from src.infrastructure.monitoring.callback_factory import MonitoringCallbackFactory


def build_merge_usecase(config: ExperimentConfig) -> MergeModelUseCase:
    """Centralized assembly of MergeModelUseCase with model and tokenizer loaders."""
    llm_model_loader = TransformerLlmModelLoader()
    tokenizer_loader = HuggingFaceTokenizer()
    return MergeModelUseCase(
        config=config,
        model_loader=llm_model_loader,
        tokenizer_loader=tokenizer_loader,
    )


def build_register_usecase(config: ExperimentConfig) -> RegisterModelUseCase:
    """Centralized assembly of RegisterModelUseCase with registry backend."""
    registry = ModelRegistryFactory.get_registry(config.registry.registry_type)
    return RegisterModelUseCase(registry=registry)


def build_train_pipeline(
    config: ExperimentConfig,
    config_loader: ConfigLoaderBase,
) -> TrainPipelineUsecase:
    """
    Central Composition Root assembling domain factories, loaders, and use cases
    for the primary training and evaluation pipeline.
    """
    dataset_factory = DatasetLoaderFactory()
    tokenizer_loader = HuggingFaceTokenizer()

    callbacks = MonitoringCallbackFactory.create_callbacks(
        monitoring_config=config.monitoring,
        experiment_name=config.experiment.name,
        hyperparameters=config.training_args.model_dump(),
    )

    trainer = TrainerFactory.get_trainer(config.training_args.trainer_type)
    train_model_usecase = TrainModelUseCase(trainer=trainer)

    evaluate_model_usecase = None
    if config.evaluation is not None:
        evaluator = EvaluatorFactory.get_evaluator(
            evaluator_type=config.evaluation.evaluator_type,
            dataset_name=config.dataset.dataset_name,
        )
        evaluate_model_usecase = EvaluateModelUseCase(evaluator=evaluator)

    merge_model_usecase = build_merge_usecase(config=config)

    register_model_usecase = None
    if config.registry and config.registry.auto_register:
        registry = ModelRegistryFactory.get_registry(config.registry.registry_type)
        register_model_usecase = RegisterModelUseCase(registry=registry)

    is_main_process = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))) == 0
    run_tracker = None
    if is_main_process:
        base_outputs_dir = Path(config.artifact.output_dir).parent
        if not str(base_outputs_dir) or str(base_outputs_dir) == ".":
            base_outputs_dir = Path("outputs")
        run_tracker = RunTrackerFactory.get_tracker(
            "filesystem",
            base_outputs_dir=base_outputs_dir,
        )

    return TrainPipelineUsecase(
        config_loader=config_loader,
        dataset_loader_factory=dataset_factory,
        tokenizer_loader=tokenizer_loader,
        train_model_usecase=train_model_usecase,
        evaluate_model_usecase=evaluate_model_usecase,
        merging_model_usecase=merge_model_usecase,
        register_model_usecase=register_model_usecase,
        callbacks=callbacks,
        run_tracker=run_tracker,
    )


def build_remote_usecases(
    provider_name: str,
) -> tuple[SubmitRemoteJobUseCase, SyncRemoteJobUseCase, IComputeProvider]:
    """Resolves compute backend provider and instantiates remote submission and synchronization use cases."""
    provider = ComputeProviderFactory.get_provider(provider_name)
    submit_usecase = SubmitRemoteJobUseCase(compute_provider=provider)
    sync_usecase = SyncRemoteJobUseCase(compute_provider=provider)
    return submit_usecase, sync_usecase, provider


def build_endpoint_eval_usecase(
    config: ExperimentConfig,
    endpoint_url: str,
    model_name: str | None = None,
    api_key: str | None = None,
    timeout_seconds: float = 120.0,
) -> tuple[EvaluateModelUseCase, DatasetLoaderFactory, IRunTracker]:
    """Assemble dependencies for standalone evaluation against an OpenAI-compatible HTTP endpoint."""
    evaluator = OpenAIHttpEvaluator(
        base_url=endpoint_url,
        model_name=model_name,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
    )
    eval_usecase = EvaluateModelUseCase(evaluator=evaluator)
    dataset_factory = DatasetLoaderFactory()

    base_outputs_dir = Path(config.artifact.output_dir).parent
    if not str(base_outputs_dir) or str(base_outputs_dir) == ".":
        base_outputs_dir = Path("outputs")
    run_tracker = RunTrackerFactory.get_tracker(
        "filesystem",
        base_outputs_dir=base_outputs_dir,
    )
    return eval_usecase, dataset_factory, run_tracker
