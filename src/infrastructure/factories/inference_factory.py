"""
src/infrastructure/factories/inference_factory.py
Factory for creating and dynamically registering inference engines lazily.
"""

import importlib
from typing import Any, ClassVar

from src.domain.exceptions import ConfigurationError
from src.domain.interfaces.inference_engine import IInferenceEngine


class InferenceEngineFactory:
    """Factory creating inference engine instances following Open-Closed Principle."""

    _registry: ClassVar[dict[str, type[IInferenceEngine] | str]] = {
        "transformers": "src.infrastructure.inference.transformers_engine:TransformersInferenceEngine",
        "vllm": "src.infrastructure.inference.vllm_engine:VLLMInferenceEngine",
    }

    @classmethod
    def register_engine(cls, name: str, engine_cls: type[IInferenceEngine]) -> None:
        """Dynamically register a new inference backend."""
        cls._registry[name.lower()] = engine_cls

    @classmethod
    def get_engine(cls, engine_type: str = "vllm", **kwargs: Any) -> IInferenceEngine:
        """Instantiate the configured inference engine lazily."""
        key = engine_type.strip().lower()
        target = cls._registry.get(key)
        if not target:
            raise ConfigurationError(
                f"Unsupported inference engine '{engine_type}'. "
                f"Valid supported types: {list(cls._registry.keys())}."
            )
        if isinstance(target, str):
            module_path, class_name = target.split(":", 1)
            try:
                module = importlib.import_module(module_path)
            except ImportError as exc:
                raise ConfigurationError(
                    f"Inference engine '{key}' requires optional serving dependencies: {exc}"
                ) from exc
            engine_cls = getattr(module, class_name)
        else:
            engine_cls = target
        return engine_cls(**kwargs)


__all__ = ["InferenceEngineFactory"]
