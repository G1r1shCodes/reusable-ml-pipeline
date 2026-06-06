"""
Base Model
==========
Abstract interface that all model wrappers must implement.
Provides a uniform API across sklearn, PyTorch, and HuggingFace models.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional

from pipeline.config import PipelineConfig


class BaseModelWrapper(ABC):
    """
    Abstract wrapper around an ML model.

    Responsibilities:
    - Build/instantiate the underlying model from config
    - Provide a uniform interface for the trainer to call
    - Handle saving/loading of model weights
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.model: Any = None
        self._is_built = False

    @abstractmethod
    def build(self, num_classes: int, input_dim: Optional[int] = None) -> None:
        """
        Instantiate the underlying model.

        Args:
            num_classes: Number of output classes (classification) or 1 (regression).
            input_dim: Number of input features (for tabular models).
        """
        ...

    @abstractmethod
    def get_model(self) -> Any:
        """Return the underlying model object."""
        ...

    @abstractmethod
    def save(self, path: Path) -> None:
        """Save model weights/artifacts to disk."""
        ...

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load model weights/artifacts from disk."""
        ...

    def ensure_built(self):
        """Guard: raise if model hasn't been built yet."""
        if not self._is_built:
            raise RuntimeError(
                "Model not built yet. Call .build() before using the model."
            )
