"""
Base Data Module
================
Abstract interface that all data modules must implement.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional, Tuple

from pipeline.config import PipelineConfig


class BaseDataModule(ABC):
    """
    Abstract base class for data loading modules.
    
    Each data module is responsible for:
    1. Loading raw data from disk
    2. Splitting into train/validation/test sets
    3. Providing data in the format expected by the corresponding trainer
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self._is_loaded = False

    @abstractmethod
    def load(self) -> None:
        """Load data from the paths specified in config."""
        ...

    @abstractmethod
    def get_train_data(self) -> Any:
        """Return training data (format depends on data type)."""
        ...

    @abstractmethod
    def get_val_data(self) -> Any:
        """Return validation data (format depends on data type)."""
        ...

    @abstractmethod
    def get_test_data(self) -> Optional[Any]:
        """Return test data if available."""
        ...

    @abstractmethod
    def get_num_classes(self) -> int:
        """Return the number of classes (for classification tasks)."""
        ...

    @abstractmethod
    def get_feature_names(self) -> Optional[list]:
        """Return feature names if applicable."""
        ...

    def ensure_loaded(self):
        """Guard: raise if data hasn't been loaded yet."""
        if not self._is_loaded:
            raise RuntimeError(
                "Data not loaded yet. Call .load() before accessing data."
            )
