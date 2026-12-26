"""
tests/unit/test_trainer_monitoring_wiring.py
Unit tests verifying MonitoringConfig fields are wired into SFTConfig and TrainingArguments.
"""

import unittest
from unittest.mock import MagicMock, patch

from src.domain.schemas.config_schema import (
    MonitoringConfig,
    TelemetryConfig,
    TrainingArgs,
)
from src.infrastructure.monitoring.wandb_tracker import WandbTracker
from src.infrastructure.trainer.huggingface_trainer import HuggingFaceTrainer
from src.infrastructure.trainer.trl_trainer import TrlTrainer


class TestTrainerMonitoringWiring(unittest.TestCase):
    """Ensure monitoring.eval_steps, save_total_limit, save_steps, and telemetry report_to are wired."""

    @patch("src.infrastructure.trainer.trl_trainer.SFTTrainer")
    def test_trl_trainer_wires_monitoring_config_with_eval(self, mock_sft_trainer) -> None:
        mock_instance = MagicMock()
        mock_instance.model.parameters.return_value = []
        mock_sft_trainer.return_value = mock_instance

        training_args = TrainingArgs(fp16=False, bf16=False, report_to="none")
        monitoring_config = MonitoringConfig(
            logging_steps=5,
            eval_steps=25,
            save_steps=100,
            save_total_limit=2,
            telemetry=TelemetryConfig(
                enable_wandb=True,
                enable_tensorboard=False,
                mlflow=False,
            ),
        )

        TrlTrainer().train(
            model=MagicMock(),
            train_dataset=[{"text": "hello"}],
            eval_dataset=[{"text": "world"}],
            training_args=training_args,
            tokenizer=MagicMock(),
            output_dir="/tmp/trl_test",
            monitoring_config=monitoring_config,
        )

        sft_args = mock_sft_trainer.call_args.kwargs["args"]
        self.assertEqual(sft_args.logging_steps, 5)
        self.assertEqual(sft_args.save_steps, 100)
        self.assertEqual(sft_args.save_total_limit, 2)
        self.assertEqual(sft_args.eval_strategy.value, "steps")
        self.assertEqual(sft_args.eval_steps, 25)
        self.assertEqual(sft_args.report_to, ["wandb"])

    @patch("src.infrastructure.trainer.huggingface_trainer.Trainer")
    def test_hf_trainer_wires_monitoring_config_without_eval(self, mock_hf_trainer) -> None:
        mock_hf_trainer.return_value = MagicMock()

        training_args = TrainingArgs(fp16=False, bf16=False, report_to="wandb")
        monitoring_config = MonitoringConfig(
            logging_steps=15,
            eval_steps=40,
            save_steps=80,
            save_total_limit=4,
            telemetry=TelemetryConfig(
                enable_wandb=False,
                enable_tensorboard=False,
                mlflow=False,
            ),
        )

        HuggingFaceTrainer().train(
            model=MagicMock(),
            train_dataset=[{"text": "hello"}],
            eval_dataset=None,
            training_args=training_args,
            tokenizer=MagicMock(),
            output_dir="/tmp/hf_test",
            monitoring_config=monitoring_config,
        )

        hf_args = mock_hf_trainer.call_args.kwargs["args"]
        self.assertEqual(hf_args.logging_steps, 15)
        self.assertEqual(hf_args.save_steps, 80)
        self.assertEqual(hf_args.save_total_limit, 4)
        self.assertEqual(hf_args.eval_strategy.value, "no")
        self.assertIsNone(hf_args.eval_steps)
        self.assertEqual(hf_args.report_to, [])

    @patch("src.infrastructure.trainer.trl_trainer.SFTTrainer")
    def test_trl_trainer_disables_wandb_report_to_when_init_failed(self, mock_sft_trainer) -> None:
        mock_instance = MagicMock()
        mock_instance.model.parameters.return_value = []
        mock_sft_trainer.return_value = mock_instance

        training_args = TrainingArgs(fp16=False, bf16=False, report_to="wandb")
        monitoring_config = MonitoringConfig(
            telemetry=TelemetryConfig(
                enable_wandb=True,
                enable_tensorboard=False,
                mlflow=False,
            ),
        )

        WandbTracker._init_failed = True
        try:
            TrlTrainer().train(
                model=MagicMock(),
                train_dataset=[{"text": "hello"}],
                eval_dataset=None,
                training_args=training_args,
                tokenizer=MagicMock(),
                output_dir="/tmp/trl_test_fallback",
                monitoring_config=monitoring_config,
            )
        finally:
            WandbTracker._init_failed = False

        sft_args = mock_sft_trainer.call_args.kwargs["args"]
        self.assertEqual(sft_args.report_to, [])

    @patch("src.infrastructure.trainer.huggingface_trainer.Trainer")
    def test_hf_trainer_disables_wandb_report_to_when_init_failed(self, mock_hf_trainer) -> None:
        mock_hf_trainer.return_value = MagicMock()

        training_args = TrainingArgs(fp16=False, bf16=False, report_to="wandb")
        monitoring_config = MonitoringConfig(
            telemetry=TelemetryConfig(
                enable_wandb=True,
                enable_tensorboard=False,
                mlflow=False,
            ),
        )

        WandbTracker._init_failed = True
        try:
            HuggingFaceTrainer().train(
                model=MagicMock(),
                train_dataset=[{"text": "hello"}],
                eval_dataset=None,
                training_args=training_args,
                tokenizer=MagicMock(),
                output_dir="/tmp/hf_test_fallback",
                monitoring_config=monitoring_config,
            )
        finally:
            WandbTracker._init_failed = False

        hf_args = mock_hf_trainer.call_args.kwargs["args"]
        self.assertEqual(hf_args.report_to, [])


if __name__ == "__main__":
    unittest.main()
