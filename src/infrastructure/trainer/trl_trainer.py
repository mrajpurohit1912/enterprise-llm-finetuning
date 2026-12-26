"""
src/infrastructure/trainer/trl_trainer.py
TRL SFTTrainer adapter implementing TrainerBase.
"""

import logging
from typing import Any

from trl import SFTConfig, SFTTrainer

from src.domain.interfaces.trainer import TrainerBase
from src.domain.schemas.config_schema import TrainingArgs
from src.infrastructure.monitoring.wandb_tracker import WandbTracker

logger = logging.getLogger(__name__)


class TrlTrainer(TrainerBase):
    """Concrete Trainer adapter using Hugging Face TRL SFTTrainer."""

    def train(
        self,
        model: Any,
        train_dataset: Any,
        training_args: TrainingArgs,
        tokenizer: Any | None = None,
        eval_dataset: Any | None = None,
        output_dir: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """
        Execute fine-tuning using Hugging Face TRL SFTTrainer.

        Args:
            model: Pretrained or PEFT-wrapped model to fine-tune.
            train_dataset: Preprocessed dataset for training.
            training_args: TrainingArgs domain entity containing hyperparameters.
            tokenizer: Optional model tokenizer for padding and formatting.
            eval_dataset: Optional evaluation dataset split.
            output_dir: Target directory path for saving checkpoints.
            kwargs: Additional arguments passed to SFTTrainer.

        Returns:
            Any: TrainOutput result containing training loss and runtime metrics.
        """
        save_path = output_dir or "./outputs"

        # 1. Defensively extract split if DatasetDict is provided (before building SFTConfig)
        if hasattr(train_dataset, "keys") and hasattr(train_dataset, "__getitem__") and "train" in train_dataset:
            if eval_dataset is None:
                eval_dataset = train_dataset.get("test") or train_dataset.get("validation") or train_dataset.get("eval")
            train_dataset = train_dataset["train"]

        # 2. Extract monitoring configuration (single source of truth when supplied)
        monitoring_config = kwargs.pop("monitoring_config", None)
        logging_steps = training_args.logging_steps
        save_steps = training_args.save_steps
        save_total_limit = None
        eval_strategy = "no"
        eval_steps = None
        report_to: str | list[str] = training_args.report_to

        if monitoring_config is not None:
            logging_steps = monitoring_config.logging_steps
            save_steps = monitoring_config.save_steps
            save_total_limit = monitoring_config.save_total_limit
            if eval_dataset is not None:
                eval_strategy = "steps"
                eval_steps = monitoring_config.eval_steps
            if monitoring_config.telemetry is not None:
                targets: list[str] = []
                if monitoring_config.telemetry.enable_wandb:
                    targets.append("wandb")
                if monitoring_config.telemetry.enable_tensorboard:
                    targets.append("tensorboard")
                if monitoring_config.telemetry.mlflow:
                    targets.append("mlflow")
                report_to = targets if targets else "none"
        report_to = WandbTracker.resolve_report_to(report_to)

        # 3. Extract hardware configuration
        hardware_config = kwargs.pop("hardware_config", None)
        fsdp_strategy = None
        fsdp_config_dict = None
        deepspeed_arg = None

        if hardware_config is not None:
            strategy = hardware_config.distributed_strategy

            # Handle FSDP
            if strategy == "fsdp":
                sharding = hardware_config.fsdp_config.sharding_strategy
                fsdp_strategy = f"{sharding} auto_wrap"
                if hardware_config.fsdp_config.offload_params:
                    fsdp_strategy += " offload"
                fsdp_config_dict = {
                    "min_num_params": 1e8,
                    "backward_prefetch": "backward_pre",
                    "forward_prefetch": True,
                }

            # Handle DeepSpeed
            elif strategy == "deepspeed_stage_2":
                deepspeed_arg = (
                    str(hardware_config.deepspeed_config_path)
                    if hardware_config.deepspeed_config_path
                    else "configs/ds_zero2.json"
                )
            elif strategy == "deepspeed_stage_3":
                deepspeed_arg = (
                    str(hardware_config.deepspeed_config_path)
                    if hardware_config.deepspeed_config_path
                    else "configs/ds_zero3.json"
                )

        # 4. Inject into SFTConfig
        sft_config = SFTConfig(
            output_dir=save_path,
            dataset_text_field=training_args.dataset_text_field,
            max_length=training_args.max_length,
            per_device_train_batch_size=training_args.per_device_train_batch_size,
            gradient_accumulation_steps=training_args.gradient_accumulation_steps,
            learning_rate=training_args.learning_rate,
            logging_steps=logging_steps,
            max_steps=training_args.max_steps,
            bf16=training_args.bf16,
            fp16=training_args.fp16,
            optim=training_args.optim,
            save_strategy=training_args.save_strategy,
            save_steps=save_steps,
            save_total_limit=save_total_limit,
            eval_strategy=eval_strategy,
            eval_steps=eval_steps,
            report_to=report_to,
            ddp_find_unused_parameters=False,
            fsdp=fsdp_strategy,
            fsdp_config=fsdp_config_dict,
            deepspeed=deepspeed_arg,
        )

        callbacks = kwargs.pop("callbacks", None)

        # 3. Instantiate SFTTrainer
        trainer = SFTTrainer(
            model=model,
            args=sft_config,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            callbacks=callbacks,
            **kwargs,
        )

        # Counteract TRL's unconditional bfloat16 cast for quantized models when training in FP16.
        # Under PyTorch AMP (fp16: true), optimizer master weights must be float32 so that
        # autograd accumulates float32 gradients that GradScaler can unscale natively.
        if training_args.fp16:
            logger.info(
                "Aligning trainable adapter parameters to float32 to counteract TRL SFTTrainer automatic bfloat16 cast for FP16 execution..."
            )
            import torch

            for param in trainer.model.parameters():
                if param.requires_grad:
                    param.data = param.data.to(torch.float32)

        # 4. Train model
        logger.info("Starting model training with TRL SFTTrainer (max_steps=%d)...", training_args.max_steps)
        train_result = trainer.train()

        # 5. Persist fine-tuned weights and tokenizer
        logger.info("Saving fine-tuned model and artifacts to '%s'...", save_path)
        trainer.save_model(save_path)
        if tokenizer is not None:
            tokenizer.save_pretrained(save_path)

        return train_result
