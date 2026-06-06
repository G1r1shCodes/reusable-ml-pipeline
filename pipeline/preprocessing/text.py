"""
Text Preprocessor
=================
Handles text-specific preprocessing — tokenization is done inside TextDataModule.
This is a thin wrapper for API consistency.
"""

from __future__ import annotations

from typing import Any

from pipeline.config import PipelineConfig
from pipeline.preprocessing.base import BasePreprocessor
from pipeline.registry import register_preprocessor


@register_preprocessor("text")
class TextPreprocessor(BasePreprocessor):
    """
    Text preprocessor — tokenization is handled inside TextDataModule.
    This class exists for API consistency and future extensions
    (e.g., custom text cleaning, spell-check, etc.).
    """

    def __init__(self, config: PipelineConfig):
        super().__init__(config)
        self._is_fitted = True

    def fit(self, data: Any) -> "TextPreprocessor":
        """No-op — tokenization happens in TextDataModule."""
        return self

    def transform(self, data: Any) -> Any:
        """No-op — returns data as-is."""
        return data
