"""
src/infrastructure/factories/run_tracker_factory.py
Factory creating IRunTracker implementations dynamically based on configuration.
Follows Open/Closed Principle (OCP) for pluggable run-tracking backends.
"""

from typing import Any, ClassVar

from src.domain.exceptions import ConfigurationError
from src.domain.interfaces.run_tracker import IRunTracker
from src.infrastructure.tracking.filesystem_run_tracker import FileSystemRunTracker


class RunTrackerFactory:
    """Factory creating IRunTracker implementations based on backend identifiers."""

    _registry: ClassVar[dict[str, type[IRunTracker]]] = {
        "filesystem": FileSystemRunTracker,
        "local": FileSystemRunTracker,
    }

    @classmethod
    def register_tracker(
        cls,
        tracker_type: str,
        tracker_cls: type[IRunTracker],
    ) -> None:
        """Dynamically register a new run tracker backend."""
        cls._registry[tracker_type.strip().lower()] = tracker_cls

    @classmethod
    def get_tracker(
        cls,
        tracker_type: str = "filesystem",
        **kwargs: Any,
    ) -> IRunTracker:
        """
        Instantiate and return the configured IRunTracker adapter.

        Args:
            tracker_type: Backend identifier ('filesystem', 'local').
            **kwargs: Backend-specific arguments passed to the adapter constructor.

        Returns:
            IRunTracker: Concrete run tracker implementation.

        Raises:
            ConfigurationError: If tracker_type is not registered.
        """
        key = (tracker_type or "filesystem").strip().lower()
        tracker_cls = cls._registry.get(key)
        if tracker_cls is None:
            valid_types = list(cls._registry.keys())
            raise ConfigurationError(
                f"Unsupported run tracker type '{tracker_type}'. "
                f"Valid supported types: {valid_types}."
            )
        return tracker_cls(**kwargs)


__all__ = ["RunTrackerFactory"]
