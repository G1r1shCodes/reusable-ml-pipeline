"""
Text Models
===========
HuggingFace Transformers-based text classification model wrappers.

Registered models:
    - BERT
    - DistilBERT
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

from pipeline.config import PipelineConfig
from pipeline.models.base import BaseModelWrapper
from pipeline.registry import register_model

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# BERT
# ---------------------------------------------------------------------------

@register_model("BERT")
class BERTModel(BaseModelWrapper):
    """BERT wrapper using HuggingFace AutoModelForSequenceClassification."""

    def build(self, num_classes: int, input_dim: Optional[int] = None) -> None:
        from transformers import AutoModelForSequenceClassification

        model_name = self.config.model.params.get("model_name", "bert-base-uncased")

        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )

        self._is_built = True
        logger.info(f"Built BERT ({model_name}) → {num_classes} classes")

    def get_model(self) -> nn.Module:
        self.ensure_built()
        return self.model

    def save(self, path: Path) -> None:
        self.ensure_built()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(path))
        logger.info(f"Saved BERT model to {path}")

    def load(self, path: Path) -> None:
        from transformers import AutoModelForSequenceClassification

        self.model = AutoModelForSequenceClassification.from_pretrained(str(path))
        self._is_built = True
        logger.info(f"Loaded BERT model from {path}")


# ---------------------------------------------------------------------------
# DistilBERT
# ---------------------------------------------------------------------------

@register_model("DistilBERT")
class DistilBERTModel(BaseModelWrapper):
    """DistilBERT wrapper — lighter and faster than BERT."""

    def build(self, num_classes: int, input_dim: Optional[int] = None) -> None:
        from transformers import AutoModelForSequenceClassification

        model_name = self.config.model.params.get(
            "model_name", "distilbert-base-uncased"
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )

        self._is_built = True
        logger.info(f"Built DistilBERT ({model_name}) → {num_classes} classes")

    def get_model(self) -> nn.Module:
        self.ensure_built()
        return self.model

    def save(self, path: Path) -> None:
        self.ensure_built()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(path))

    def load(self, path: Path) -> None:
        from transformers import AutoModelForSequenceClassification

        self.model = AutoModelForSequenceClassification.from_pretrained(str(path))
        self._is_built = True
