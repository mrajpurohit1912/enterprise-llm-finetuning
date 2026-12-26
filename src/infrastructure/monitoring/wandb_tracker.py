"""
src/infrastructure/monitoring/wandb_tracker.py
Weights & Biases experiment tracking session manager.
"""

import logging
from typing import Any

from src.domain.schemas.evaluation_schema import EvaluationResult

logger = logging.getLogger(__name__)


class WandbTracker:
    """Manages the lifecycle of Weights & Biases experiment tracking sessions."""

    _is_active: bool = False
    _init_failed: bool = False

    @classmethod
    def init_failed(cls) -> bool:
        """Return True if the most recent WandbTracker.init() attempt failed."""
        return cls._init_failed

    @classmethod
    def resolve_report_to(cls, report_to: str | list[str]) -> str | list[str]:
        """
        Disable 'wandb' in a Trainer ``report_to`` target when W&B initialization failed,
        so Hugging Face Trainer does not crash attempting its own ``wandb.init()``.
        """
        if not cls._init_failed:
            return report_to

        if isinstance(report_to, list):
            filtered = [target for target in report_to if target != "wandb"]
            if len(filtered) != len(report_to):
                fallback: str | list[str] = filtered if filtered else "none"
                logger.warning(
                    "W&B initialization failed earlier; falling back report_to from %r to %r.",
                    report_to,
                    fallback,
                )
                return fallback
            return report_to

        if report_to in {"wandb", "all"}:
            logger.warning(
                "W&B initialization failed earlier; falling back report_to from %r to 'none'.",
                report_to,
            )
            return "none"

        return report_to

    @classmethod
    def init(
        cls,
        project: str,
        run_name: str | None = None,
        config: dict[str, Any] | None = None,
        enabled: bool = True,
    ) -> bool:
        """
        Initialize a W&B experiment run if enabled.

        Args:
            project: W&B project name.
            run_name: Optional experiment run name.
            config: Experiment hyperparameters to log.
            enabled: Toggle to enable/disable W&B tracking.

        Returns:
            bool: True if W&B was initialized successfully, False otherwise.
        """
        if not enabled:
            cls._init_failed = False
            return False

        try:
            import wandb

            wandb.init(
                project=project,
                name=run_name,
                config=config or {},
            )
            cls._is_active = True
            cls._init_failed = False
            logger.info("Weights & Biases initialized for project '%s' (run: '%s').", project, run_name)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "W&B initialization failed (proceeding without W&B): %s. "
                "Ensure WANDB_API_KEY is set or run 'wandb login'.",
                exc,
            )
            cls._is_active = False
            cls._init_failed = True
            return False

    @classmethod
    def update_run_metadata(cls, metadata: dict[str, Any]) -> None:
        """
        Attach pipeline correlation metadata (e.g. pipeline_run_id, input_fingerprint,
        parent_run_id) to the active W&B run config if tracking is enabled.
        """
        if not metadata:
            return
        try:
            import wandb

            if not cls._is_active and wandb.run is None:
                return
            if wandb.run is not None:
                wandb.run.config.update(metadata, allow_val_change=True)
                logger.debug("Updated active W&B run metadata: %s", list(metadata.keys()))
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to update W&B run metadata: %s", exc)

    @classmethod
    def finish(cls) -> None:
        """Finish the active W&B run cleanly."""
        try:
            import wandb

            if cls._is_active or wandb.run is not None:
                wandb.finish()
                logger.info("Weights & Biases run closed cleanly.")
        except Exception as exc:  # noqa: BLE001
            logger.debug("W&B finish encountered an error: %s", exc)
        finally:
            cls._is_active = False
            cls._init_failed = False

    @classmethod
    def log_evaluation_summary(cls, eval_result: EvaluationResult) -> None:
        """
        Log comprehensive evaluation scorecard and interactive sample breakdown table to Weights & Biases.
        """
        try:
            import wandb

            if not cls._is_active and wandb.run is None:
                logger.debug("W&B is not active; skipping evaluation summary logging.")
                return

            summary_payload: dict[str, Any] = {
                "eval/exact_match": eval_result.metrics.exact_match,
                "eval/f1_score": eval_result.metrics.f1_score,
                "eval/rouge_l": eval_result.metrics.rouge_l or 0.0,
                "eval/latency_per_sample_ms": eval_result.latency_per_sample_ms,
                "eval/throughput_tokens_per_sec": eval_result.throughput_tokens_per_sec,
                "eval/passed_quality_gate": eval_result.passed_quality_gate,
            }

            if eval_result.metrics.tolerance_accuracy_5pct is not None:
                summary_payload["eval/tolerance_acc_5pct"] = eval_result.metrics.tolerance_accuracy_5pct
            if eval_result.metrics.tolerance_accuracy_1pct is not None:
                summary_payload["eval/strict_acc_1pct"] = eval_result.metrics.tolerance_accuracy_1pct
            if eval_result.metrics.sign_accuracy is not None:
                summary_payload["eval/sign_accuracy"] = eval_result.metrics.sign_accuracy
            if eval_result.metrics.parseable_number_rate is not None:
                summary_payload["eval/parseable_rate"] = eval_result.metrics.parseable_number_rate
            if eval_result.metrics.median_relative_error is not None:
                summary_payload["eval/median_rel_error"] = eval_result.metrics.median_relative_error
            if eval_result.metrics.mean_absolute_percentage_error is not None:
                summary_payload["eval/mean_abs_pct_error"] = eval_result.metrics.mean_absolute_percentage_error
            if eval_result.ttft_ms_p50 is not None:
                summary_payload["eval/ttft_ms_p50"] = eval_result.ttft_ms_p50
            if eval_result.ttft_ms_p95 is not None:
                summary_payload["eval/ttft_ms_p95"] = eval_result.ttft_ms_p95
            if eval_result.tpot_ms_p50 is not None:
                summary_payload["eval/tpot_ms_p50"] = eval_result.tpot_ms_p50
            if eval_result.tpot_ms_p95 is not None:
                summary_payload["eval/tpot_ms_p95"] = eval_result.tpot_ms_p95
            if eval_result.peak_memory_mb is not None:
                summary_payload["eval/peak_vram_mb"] = eval_result.peak_memory_mb

            # Delta metrics (Uplift vs base baseline)
            if eval_result.delta_metrics:
                for k, v in eval_result.delta_metrics.items():
                    summary_payload[f"eval/{k}"] = v

            # Error distribution buckets if present in custom_metrics
            if eval_result.metrics.custom_metrics:
                for k, v in eval_result.metrics.custom_metrics.items():
                    summary_payload[f"eval/distribution/{k}"] = v

            # Build Interactive Sample-Level Failure Breakdown Table
            if eval_result.sample_details:
                columns = [
                    "sample_idx",
                    "status",
                    "ground_truth",
                    "prediction",
                    "parsed_ground_truth",
                    "parsed_prediction",
                    "rel_error_pct",
                    "exact_match",
                    "f1_score",
                    "prompt_snippet",
                ]
                table = wandb.Table(columns=columns)

                for idx, sample in enumerate(eval_result.sample_details, 1):
                    # Classify sample status for visual tagging
                    if sample.within_tolerance:
                        if sample.relative_error is not None and sample.relative_error <= 0.01:
                            status = "🟢 Within 1%"
                        else:
                            status = "🟡 1% - 5%"
                    elif sample.parsed_prediction is None:
                        status = "❌ Unparseable"
                    elif (sample.relative_error or 0.0) <= 0.20:
                        status = "🟠 5% - 20%"
                    else:
                        status = "🔴 Over 20%"

                    rel_err = round(sample.relative_error * 100, 2) if sample.relative_error is not None else None
                    prompt_snippet = sample.prompt[-300:] if len(sample.prompt) > 300 else sample.prompt

                    table.add_data(
                        idx,
                        status,
                        sample.ground_truth,
                        sample.prediction,
                        sample.parsed_ground_truth,
                        sample.parsed_prediction,
                        rel_err,
                        sample.exact_match,
                        round(sample.f1_score, 4),
                        prompt_snippet,
                    )

                summary_payload["eval/samples_breakdown_table"] = table

            wandb.log(summary_payload)
            logger.info("Evaluation scorecard and interactive sample table logged to Weights & Biases successfully.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to log evaluation summary to W&B: %s", exc)
