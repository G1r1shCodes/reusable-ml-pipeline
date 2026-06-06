"""
Base Preprocessor
=================
Abstract interface for preprocessing components.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional, Tuple

from pipeline.config import PipelineConfig


class BasePreprocessor(ABC):
    """Abstract base class for data preprocessors."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self._is_fitted = False

    @abstractmethod
    def fit(self, data: Any) -> "BasePreprocessor":
        """Fit the preprocessor on training data."""
        ...

    @abstractmethod
    def transform(self, data: Any) -> Any:
        """Transform data using the fitted preprocessor."""
        ...

    def fit_transform(self, data: Any) -> Any:
        """Fit and transform in one step."""
        self.fit(data)
        return self.transform(data)
