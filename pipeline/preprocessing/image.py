"""
Image Preprocessor
==================
Handles image-specific preprocessing (transforms are built inside ImageDataModule).
This is a thin wrapper that stores config for consistency with the preprocessor interface.
"""

from __future__ import annotations

from typing import Any

from pipeline.config import PipelineConfig
from pipeline.preprocessing.base import BasePreprocessor
from pipeline.registry import register_preprocessor


@register_preprocessor("image")
class ImagePreprocessor(BasePreprocessor):
    """
    Image preprocessor — transforms are applied inside ImageDataModule's DataLoader.
    This class exists for API consistency and to allow future extensions
    (e.g., custom augmentation policies).
    """

    def __init__(self, config: PipelineConfig):
        super().__init__(config)
        self._is_fitted = True  # No fitting needed for images

    def fit(self, data: Any) -> "ImagePreprocessor":
        """No-op for images (transforms are applied in DataLoader)."""
        return self

    def transform(self, data: Any) -> Any:
        """No-op — returns data as-is."""
        return data
