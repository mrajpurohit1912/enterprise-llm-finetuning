"""
src/presentation/handlers.py
Command and action handlers for the CLI presentation interface.
Coordinates application use cases with presentation rendering.
"""

import argparse
import os
import time
from datetime import UTC, datetime
from pathlib import Path

from src.domain.exceptions import ConfigurationError
from src.domain.schemas.compute_schema import RemoteJobStatus
from src.domain.schemas.config_schema import ExperimentConfig
from src.domain.schemas.evaluation_schema import EvaluationResult
from src.domain.schemas.pipeline_run_metadata import PipelineStage
from src.domain.schemas.pipeline_schema import TrainPipelineResult
from src.infrastructure.config.yaml_loader import YamlConfigLoader
from src.presentation.composition_root import (
    build_endpoint_eval_usecase,
    build_merge_usecase,
    build_register_usecase,
    build_remote_usecases,
    build_train_pipeline,
)
from src.presentation.presenter import ConsolePresenter


def is_remote_action(args: argparse.Namespace) -> bool:
    """Return True if any remote compute flag is specified."""
    return bool(args.remote_submit or args.remote_status or args.remote_pull or args.remote_watch)


def handle_remote_action(
    args: argparse.Namespace,
    config_path: Path,
    presenter: ConsolePresenter | None = None,
    poll_interval: int = 20,
) -> int:
    """
    Handle remote compute workflows: submit, status, pull, or watch.
    Returns 0 on success, 1 on job failure.
    """
    presenter = presenter or ConsolePresenter()
    submit_usecase, sync_usecase, provider = build_remote_usecases(args.remote_provider)

    if args.remote_submit:
        config_loader = YamlConfigLoader(config_path=config_path)
        config = config_loader.load_config()
        res = submit_usecase.execute(
            experiment_name=config.experiment.name,
            config_path=config_path,
        )
        presenter.render_remote_submission(res, provider.provider_name)
        return 0

    if args.remote_status:
        res = sync_usecase.execute(
            remote_job_id=args.remote_job_id,
            auto_download=False,
        )
        presenter.render_remote_status(res, provider.provider_name)
        return 0

    if args.remote_pull:
        res = sync_usecase.execute(
            remote_job_id=args.remote_job_id,
            auto_download=True,
        )
        presenter.render_remote_pull(res)
        return 0

    if args.remote_watch:
        presenter.render_remote_watch_header()
        while True:
            res = sync_usecase.execute(
                remote_job_id=args.remote_job_id,
                auto_download=True,
            )
            now_str = datetime.now(UTC).strftime("%H:%M:%S UTC")
            presenter.render_remote_watch_tick(now_str, res.remote_job_id, res.status.value)
            if res.status in (RemoteJobStatus.COMPLETED, RemoteJobStatus.FAILED):
                break
            time.sleep(poll_interval)

        presenter.render_remote_watch_completion(res)
        return 0 if res.status == RemoteJobStatus.COMPLETED else 1

    return 0


def handle_merge_action(
    config: ExperimentConfig,
    presenter: ConsolePresenter | None = None,
) -> int:
    """Handle standalone model merging and weights unloading."""
    merge_usecase = build_merge_usecase(config=config)
    merge_usecase.execute()
    return 0


def handle_model_registry_action(
    config: ExperimentConfig,
    presenter: ConsolePresenter | None = None,
) -> int:
    """Handle standalone model registration and publishing to model registry."""

    presenter = presenter or ConsolePresenter()
    registry_usecase = build_register_usecase(config=config)

    eval_result = None
    eval_file = Path(config.artifact.output_dir) / "evaluation_report.json"
    if eval_file.exists():
        eval_result = EvaluationResult.model_validate_json(eval_file.read_text(encoding="utf-8"))

    published_uri = registry_usecase.execute(
        artifact_path=Path(config.artifact.output_dir),
        config=config,
        evaluation_result=eval_result,
    )

    presenter.render_registry_summary(
        model_name=config.registry.model_name,
        published_uri=published_uri,
        provider_name=config.registry.registry_type,
    )

    return 0


def handle_endpoint_eval_action(
    args: argparse.Namespace,
    config: ExperimentConfig,
    presenter: ConsolePresenter | None = None,
) -> int:
    """Evaluate a live OpenAI-compatible HTTP endpoint (e.g. vLLM) with zero local GPU usage."""
    presenter = presenter or ConsolePresenter()
    if config.evaluation is None:
        raise ConfigurationError("Evaluation configuration section is missing from the YAML config.")

    endpoint_url = args.eval_endpoint
    model_name = getattr(args, "eval_model", None)
    api_key = getattr(args, "eval_api_key", None) or os.getenv("EVAL_API_KEY")
    timeout_seconds = getattr(args, "eval_timeout", 120.0)

    eval_usecase, dataset_factory, run_tracker = build_endpoint_eval_usecase(
        config=config,
        endpoint_url=endpoint_url,
        model_name=model_name,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
    )

    run_start = time.perf_counter()
    run_id, run_dir = run_tracker.initialize_run(config=config, trigger_mode="eval_endpoint")
    run_tracker.start_run(run_id)
    current_stage = PipelineStage.DATA_PREPROCESSING

    try:
        eval_split = config.evaluation.eval_split or config.dataset.eval_split
        run_tracker.start_stage(run_id, current_stage, details={"eval_split": eval_split})
        loader = dataset_factory.get_loader(config.dataset.source)
        eval_dataset = loader.load_data(
            dataset_name=config.dataset.dataset_name,
            split=eval_split,
            subset_name=config.dataset.subset_name,
        )
        split_size = len(eval_dataset) if hasattr(eval_dataset, "__len__") else 0
        run_tracker.complete_stage(run_id, current_stage, details={"eval_split_size": split_size})
        run_tracker.update_manifest(run_id, dataset_split_sizes={eval_split: split_size})

        run_tracker.skip_stage(run_id, PipelineStage.MODEL_LOAD, reason="Using remote HTTP eval endpoint")
        run_tracker.skip_stage(run_id, PipelineStage.TRAINING, reason="eval_endpoint mode")

        current_stage = PipelineStage.MODEL_EVALUATION
        run_tracker.start_stage(run_id, current_stage, details={"eval_endpoint": endpoint_url})
        eval_result = eval_usecase.execute(
            model=None,
            tokenizer=None,
            eval_dataset=eval_dataset,
            eval_config=config.evaluation,
            experiment_name=config.experiment.name,
            model_id=model_name or config.llm_model.llm_model_id,
            output_dir=str(run_dir),
        )
        run_tracker.complete_stage(
            run_id,
            current_stage,
            details={
                "exact_match": eval_result.metrics.exact_match,
                "f1_score": eval_result.metrics.f1_score,
                "passed_quality_gate": eval_result.passed_quality_gate,
            },
        )
        run_tracker.skip_stage(run_id, PipelineStage.MODEL_MERGING, reason="eval_endpoint mode")
        run_tracker.skip_stage(run_id, PipelineStage.MODEL_REGISTRY, reason="eval_endpoint mode")

        report_path = run_dir / "evaluation_report.json"
        run_tracker.complete_run(
            run_id,
            evaluation_report_path=str(report_path) if report_path.exists() else None,
            metrics=eval_result.metrics.model_dump(),
            passed_quality_gate=eval_result.passed_quality_gate,
        )
        manifest_path = run_dir / "manifest.json"
        elapsed = round(time.perf_counter() - run_start, 2)
        result = TrainPipelineResult(
            experiment_name=config.experiment.name,
            status="SUCCESS",
            output_dir=str(run_dir),
            duration_seconds=elapsed,
            dataset_size={eval_split: split_size},
            evaluation=eval_result,
            run_id=run_id,
            manifest_path=str(manifest_path) if manifest_path.exists() else None,
        )
        presenter.render_pipeline_summary(result)
        return 0
    except Exception as exc:
        run_tracker.fail_stage(run_id, current_stage, exc)
        run_tracker.fail_run(run_id, exc, failed_stage=current_stage)
        raise


def handle_pipeline_action(
    config: ExperimentConfig,
    config_loader: YamlConfigLoader,
    eval_only: bool,
    presenter: ConsolePresenter | None = None,
) -> int:
    """Handle local training and/or evaluation pipeline execution."""
    presenter = presenter or ConsolePresenter()
    pipeline = build_train_pipeline(config=config, config_loader=config_loader)
    result = pipeline.run(eval_only=eval_only)
    presenter.render_pipeline_summary(result)
    return 0


def handle_serve_action(
    args: argparse.Namespace,
    config: ExperimentConfig | None = None,
    presenter: ConsolePresenter | None = None,
) -> int:
    """Launch the OpenAI-compatible HTTP inference server with hierarchical config resolution."""
    presenter = presenter or ConsolePresenter()
    serving_cfg = config.serving if config and hasattr(config, "serving") else None

    # Precedence: Explicit CLI flag > YAML serving config > Fallback default
    engine_val = getattr(args, "engine", None) or (serving_cfg.engine if serving_cfg else "transformers")

    model_path = (
        getattr(args, "model_path", None)
        or (serving_cfg.model_path if serving_cfg and serving_cfg.model_path else None)
        or (config.registry.model_name if config and config.registry.model_name != "my-finetuned-model" else None)
        or (config.llm_model.llm_model_id if config else None)
        or "mrajpurohit1912/Llama-3.2-3B-Instruct-finqa-LoRA"
    )

    quant_raw = getattr(args, "quantization", None)
    if quant_raw is None and serving_cfg:
        quant_raw = serving_cfg.quantization

    if quant_raw and str(quant_raw).lower() in ("none", "null"):
        quant_val = None
    elif quant_raw is not None:
        quant_val = str(quant_raw)
    else:
        quant_val = None

    host = getattr(args, "host", None) or (serving_cfg.host if serving_cfg else "0.0.0.0")

    port_arg = getattr(args, "port", None)
    port = port_arg if port_arg is not None else (serving_cfg.port if serving_cfg else 8000)

    max_len_arg = getattr(args, "max_model_len", None)
    max_len = max_len_arg if max_len_arg is not None else (serving_cfg.max_model_len if serving_cfg else 1024)

    gpu_util_arg = getattr(args, "gpu_memory_utilization", None)
    gpu_util = (
        gpu_util_arg if gpu_util_arg is not None else (serving_cfg.gpu_memory_utilization if serving_cfg else 0.90)
    )

    cpu_offload_arg = getattr(args, "cpu_offload_gb", None)
    cpu_offload = (
        cpu_offload_arg if cpu_offload_arg is not None else (serving_cfg.cpu_offload_gb if serving_cfg else 0.0)
    )

    log_level = getattr(args, "log_level", "INFO")
    log_level = log_level.lower() if log_level else "info"

    presenter.render_server_header(
        host=host,
        port=port,
        model_path=model_path,
        engine=engine_val,
        quantization=quant_val,
    )

    import uvicorn

    from src.presentation.server import create_app

    app = create_app(
        model_path=model_path,
        engine_type=engine_val,
        quantization=quant_val,
        max_model_len=max_len,
        gpu_memory_utilization=gpu_util,
        cpu_offload_gb=cpu_offload,
    )

    uvicorn.run(app, host=host, port=port, log_level=log_level)
    return 0
