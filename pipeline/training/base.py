"""
Base Trainer
============
Abstract interface for training logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from pipeline.config import PipelineConfig


class BaseTrainer(ABC):
    """
    Abstract trainer that defines the training interface.

    Responsibilities:
    - Accept a model, data, and config
    - Execute the training loop (or single fit call for sklearn)
    - Return training results (metrics dict)
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.history: Dict[str, list] = {}

    @abstractmethod
    def train(
        self,
        model: Any,
        train_data: Any,
        val_data: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Run training and return metrics.

        Returns:
            Dict with training metrics (e.g. {"train_loss": [...], "val_accuracy": [...]})
        """
        ...

    @abstractmethod
    def predict(self, model: Any, data: Any) -> Any:
        """Run inference and return predictions."""
        ...
