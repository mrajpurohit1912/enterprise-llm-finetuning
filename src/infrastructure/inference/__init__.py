"""
src/infrastructure/inference/__init__.py
Lazy exports for inference engines so training/CLI runs do not eagerly import vllm.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.infrastructure.inference.transformers_engine import (
        TransformersInferenceEngine,
    )
    from src.infrastructure.inference.vllm_engine import VLLMInferenceEngine

__all__ = [
    "TransformersInferenceEngine",
    "VLLMInferenceEngine",
]


def __getattr__(name: str) -> Any:
    if name == "TransformersInferenceEngine":
        from src.infrastructure.inference.transformers_engine import (
            TransformersInferenceEngine,
        )

        return TransformersInferenceEngine
    if name == "VLLMInferenceEngine":
        from src.infrastructure.inference.vllm_engine import VLLMInferenceEngine

        return VLLMInferenceEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
