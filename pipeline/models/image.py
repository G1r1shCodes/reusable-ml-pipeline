"""
Image Models
============
PyTorch-based image classification models with transfer learning support.

Registered models:
    - ResNet18
    - ResNet50
    - EfficientNetB0
    - SimpleCNN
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
# ResNet18
# ---------------------------------------------------------------------------

@register_model("ResNet18")
class ResNet18Model(BaseModelWrapper):
    """ResNet-18 wrapper with optional pretrained weights."""

    def build(self, num_classes: int, input_dim: Optional[int] = None) -> None:
        from torchvision import models

        pretrained = self.config.model.pretrained
        if pretrained:
            weights = models.ResNet18_Weights.DEFAULT
            self.model = models.resnet18(weights=weights)
        else:
            self.model = models.resnet18(weights=None)

        # Replace the final fully-connected layer
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

        self._is_built = True
        logger.info(
            f"Built ResNet18 (pretrained={pretrained}) → {num_classes} classes"
        )

    def get_model(self) -> nn.Module:
        self.ensure_built()
        return self.model

    def save(self, path: Path) -> None:
        self.ensure_built()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        logger.info(f"Saved ResNet18 to {path}")

    def load(self, path: Path) -> None:
        self.model.load_state_dict(torch.load(path, map_location="cpu"))
        self._is_built = True


# ---------------------------------------------------------------------------
# ResNet50
# ---------------------------------------------------------------------------

@register_model("ResNet50")
class ResNet50Model(BaseModelWrapper):
    """ResNet-50 wrapper with optional pretrained weights."""

    def build(self, num_classes: int, input_dim: Optional[int] = None) -> None:
        from torchvision import models

        pretrained = self.config.model.pretrained
        if pretrained:
            weights = models.ResNet50_Weights.DEFAULT
            self.model = models.resnet50(weights=weights)
        else:
            self.model = models.resnet50(weights=None)

        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

        self._is_built = True
        logger.info(
            f"Built ResNet50 (pretrained={pretrained}) → {num_classes} classes"
        )

    def get_model(self) -> nn.Module:
        self.ensure_built()
        return self.model

    def save(self, path: Path) -> None:
        self.ensure_built()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load(self, path: Path) -> None:
        self.model.load_state_dict(torch.load(path, map_location="cpu"))
        self._is_built = True


# ---------------------------------------------------------------------------
# EfficientNet-B0
# ---------------------------------------------------------------------------

@register_model("EfficientNetB0")
class EfficientNetB0Model(BaseModelWrapper):
    """EfficientNet-B0 wrapper with optional pretrained weights."""

    def build(self, num_classes: int, input_dim: Optional[int] = None) -> None:
        from torchvision import models

        pretrained = self.config.model.pretrained
        if pretrained:
            weights = models.EfficientNet_B0_Weights.DEFAULT
            self.model = models.efficientnet_b0(weights=weights)
        else:
            self.model = models.efficientnet_b0(weights=None)

        # Replace classifier head
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, num_classes)

        self._is_built = True
        logger.info(
            f"Built EfficientNet-B0 (pretrained={pretrained}) → {num_classes} classes"
        )

    def get_model(self) -> nn.Module:
        self.ensure_built()
        return self.model

    def save(self, path: Path) -> None:
        self.ensure_built()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load(self, path: Path) -> None:
        self.model.load_state_dict(torch.load(path, map_location="cpu"))
        self._is_built = True


# ---------------------------------------------------------------------------
# Simple CNN (custom, lightweight)
# ---------------------------------------------------------------------------

class _SimpleCNNNet(nn.Module):
    """A lightweight 3-block CNN for quick experiments or small datasets."""

    def __init__(self, num_classes: int, image_size: int = 224):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


@register_model("SimpleCNN")
class SimpleCNNModel(BaseModelWrapper):
    """Custom lightweight CNN for quick experiments."""

    def build(self, num_classes: int, input_dim: Optional[int] = None) -> None:
        image_size = self.config.data.image_size
        self.model = _SimpleCNNNet(num_classes=num_classes, image_size=image_size)
        self._is_built = True
        logger.info(f"Built SimpleCNN → {num_classes} classes")

    def get_model(self) -> nn.Module:
        self.ensure_built()
        return self.model

    def save(self, path: Path) -> None:
        self.ensure_built()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load(self, path: Path) -> None:
        self.model.load_state_dict(torch.load(path, map_location="cpu"))
        self._is_built = True
