"""
src/infrastructure/compute/__init__.py
Clean exports for remote compute adapters.
"""

from src.infrastructure.compute.kaggle import (
    KaggleApiClient,
    KaggleComputeProvider,
    KaggleKernelBuilder,
)

__all__ = [
    "KaggleApiClient",
    "KaggleComputeProvider",
    "KaggleKernelBuilder",
]
