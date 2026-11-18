"""
src/domain/schemas/config_schema.py
Strongly typed configuration models for enterprise LLM fine-tuning.
Validated using Pydantic v2.
"""

from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.domain.schemas.evaluation_schema import EvaluationConfig


class DatasetSourceType(str, Enum):
    HUGGINGFACE = "huggingface"
    LOCAL = "local"
    S3 = "s3"
    KAGGLE = "kaggle"
    LAKEHOUSE = "lakehouse"


class ExperimentInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str = Field(..., description="Unique identifier for the fine-tuning experiment run")
    project: str = Field(default="enterprise-llm-finetuning", description="Project namespace")
    seed: int = Field(default=42, description="Random seed for deterministic reproducibility")
    tags: list[str] = Field(default_factory=lambda: ["lora", "sft"])


class DatasetConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    source: DatasetSourceType = Field(default=DatasetSourceType.HUGGINGFACE)
    dataset_name: str = Field(..., description="Hugging Face hub path, S3 URI, or local file path")
    subset_name: str | None = Field(default=None, description="Optional dataset configuration or subset name")
    train_split: str = Field(default="train", description="Split name for training data")
    eval_split: str | None = Field(default="test", description="Split name for evaluation data")


class LLMModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    llm_model_id: str = Field(..., description="Foundation model ID (e.g. Qwen/Qwen2.5-0.5B-Instruct)")
    trust_remote_code: bool = Field(default=False)


class QuantizationConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    load_in_4bit: bool = Field(default=True)
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = Field(default="nf4")
    bnb_4bit_compute_dtype: Literal["bfloat16", "float16", "float32"] = Field(default="bfloat16")
    bnb_4bit_use_double_quant: bool = Field(default=True)


class PEFTConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    task_type: str = Field(default="CAUSAL_LM", description="Target model task type")
    r: int = Field(default=16, ge=1, le=256, description="LoRA attention dimension rank")
    lora_alpha: int = Field(default=32, ge=1, description="LoRA scaling alpha factor")
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.5, description="LoRA dropout rate")
    bias: Literal["none", "all", "lora_only"] = Field(default="none")
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


class TrainingArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    trainer_type: Literal["huggingface_sft", "accelerate", "lightning"] = Field(default="huggingface_sft")
    per_device_train_batch_size: int = Field(default=4, ge=1)
    gradient_accumulation_steps: int = Field(default=4, ge=1)
    learning_rate: float = Field(default=2e-4, ge=1e-6, le=1e-3)
    logging_steps: int = Field(default=10, ge=1)
    max_steps: int = Field(default=1000, ge=1)
    bf16: bool = Field(default=True)
    optim: Literal["adamw_torch", "paged_adamw_8bit", "adamw_hf", "adamw_apex_fused", "adamw_anyprecision"] = Field(default="paged_adamw_8bit")
    fp16: bool = Field(default=False)
    save_strategy: Literal["steps", "epoch"] = Field(default="steps")
    save_steps: int = Field(default=50, ge=1)
    report_to: Literal["wandb", "tensorboard", "mlflow", "all", "none"] = Field(default="none")
    max_length: int = Field(default=512, ge=1)
    dataset_text_field: str = Field(default="text", description="Field name in the dataset containing text data")


class FsdpConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    sharding_strategy: Literal["full_shard", "shard_grad_op", "no_shard"] = Field(default="full_shard")
    offload_params: bool = Field(default=False)


class HardwareConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    distributed_strategy: Literal[
        "single_gpu", "fsdp", "deepspeed_stage_2", "deepspeed_stage_3"
    ] = Field(default="single_gpu")
    fsdp_config: FsdpConfig = Field(default_factory=FsdpConfig)
    deepspeed_config_path: Path | None = None


class TelemetryConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    enable_wandb: bool = Field(default=True)
    wandb_project: str = Field(default="enterprise-llm-finetuning")
    enable_prometheus: bool = Field(default=True)
    prometheus_port: int = Field(default=8000, ge=1024, le=65535)
    enable_tensorboard: bool = Field(default=True)
    mlflow: bool = Field(default=False)


class MonitoringConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    logging_steps: int = Field(default=10, ge=1)
    eval_steps: int = Field(default=50, ge=1)
    save_steps: int = Field(default=100, ge=1)
    save_total_limit: int = Field(default=3, ge=1)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)


class RegistryConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    registry_type: Literal["hf_hub", "s3", "local", "mlflow"] = Field(default="hf_hub")
    model_name: str = Field(default="my-finetuned-model")
    auto_register: bool = Field(default=True)


class ArtifactConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    output_dir: Path = Field(default=Path("./outputs/run-v1"))
    save_merged_model: bool = Field(default=True)
    export_format: Literal["safetensors", "pytorch"] = Field(default="safetensors")


class ServingConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    engine: Literal["transformers", "vllm"] = Field(
        default="transformers",
        description="Inference execution engine backend ('transformers' | 'vllm')",
    )
    model_path: str | None = Field(
        default=None,
        description="Target model path or Hugging Face repo ID. If None, auto-resolves to registry or foundation model ID",
    )
    quantization: Literal["4bit", "8bit", "none"] | None = Field(
        default="4bit",
        description="Quantization precision strategy ('4bit', '8bit', or 'none')",
    )
    host: str = Field(
        default="0.0.0.0",
        description="Network binding address for the inference server",
    )
    port: int = Field(
        default=8000,
        ge=1,
        le=65535,
        description="TCP port for HTTP serving",
    )
    max_model_len: int = Field(
        default=1024,
        ge=128,
        description="Maximum context sequence length in tokens",
    )
    gpu_memory_utilization: float = Field(
        default=0.90,
        ge=0.1,
        le=1.0,
        description="VRAM reservation factor for inference engine",
    )
    cpu_offload_gb: float = Field(
        default=0.0,
        ge=0.0,
        description="System RAM offload capacity in gigabytes for constrained GPUs",
    )


class ExperimentConfig(BaseModel):
    """Aggregate Root Configuration validating end-to-end experiment spec."""
    model_config = ConfigDict(frozen=True, extra="forbid")
    experiment: ExperimentInfo
    dataset: DatasetConfig
    llm_model: LLMModelConfig
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)
    peft: PEFTConfig = Field(default_factory=PEFTConfig)
    training_args: TrainingArgs = Field(default_factory=TrainingArgs)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    evaluation: EvaluationConfig | None = Field(default_factory=EvaluationConfig)
    registry: RegistryConfig = Field(default_factory=RegistryConfig)
    artifact: ArtifactConfig = Field(default_factory=ArtifactConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)

    @model_validator(mode="after")
    def resolve_dynamic_configurations(self) -> "ExperimentConfig":
        """
        1. Auto-generate self-describing experiment name if set to 'auto', 'default', or '{auto}'.
        2. Dynamically interpolate placeholders like '{experiment.name}' or '${experiment.name}'
           in artifact.output_dir with the validated experiment name.
        """
        # 1. Generate semantic experiment name if requested
        raw_name = self.experiment.name.strip()
        if raw_name.lower() in ("auto", "default") or "{auto}" in raw_name:
            model_slug = self.llm_model.llm_model_id.split("/")[-1].lower().replace("-instruct", "").replace("-it", "")
            data_slug = self.dataset.dataset_name.split("/")[-1].lower()
            is_qlora = bool(self.quantization and self.quantization.load_in_4bit)
            method = "qlora" if is_qlora else "lora"
            rank = f"r{self.peft.r}" if self.peft else "full"
            timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
            auto_name = f"{model_slug}_{data_slug}_{method}-{rank}_{timestamp}"

            if "{auto}" in raw_name:
                final_name = raw_name.replace("{auto}", auto_name)
            else:
                final_name = auto_name

            new_exp = self.experiment.model_copy(update={"name": final_name})
            object.__setattr__(self, "experiment", new_exp)

        # 2. Interpolate dynamic path placeholders in output_dir
        exp_name = self.experiment.name
        out_str = str(self.artifact.output_dir)
        patterns = ["${experiment.name}", "{experiment.name}", "${name}", "{name}"]
        for pat in patterns:
            if pat in out_str:
                resolved = Path(out_str.replace(pat, exp_name))
                new_artifact = self.artifact.model_copy(update={"output_dir": resolved})
                object.__setattr__(self, "artifact", new_artifact)
                break

        # 3. Auto-resolve serving model_path fallback if not explicitly set
        if not self.serving.model_path:
            fallback_model = None
            if self.registry.model_name and self.registry.model_name != "my-finetuned-model":
                fallback_model = self.registry.model_name
            elif self.llm_model.llm_model_id:
                fallback_model = self.llm_model.llm_model_id
            if fallback_model:
                new_serving = self.serving.model_copy(update={"model_path": fallback_model})
                object.__setattr__(self, "serving", new_serving)

        return self
