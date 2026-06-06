"""
Image Data Module
=================
Loads image datasets from folder structure and returns PyTorch DataLoaders.

Expected folder structure:
    train/
        class_a/
            img1.jpg
            img2.jpg
        class_b/
            img3.jpg
    val/  (optional — auto-split from train if missing)
        class_a/
            ...
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import DataLoader, random_split

from pipeline.config import PipelineConfig
from pipeline.data.base import BaseDataModule
from pipeline.registry import register_data_module

logger = logging.getLogger(__name__)


@register_data_module("image")
class ImageDataModule(BaseDataModule):
    """
    Data module for image classification datasets.
    
    Returns PyTorch DataLoaders for train/val/test.
    """

    def __init__(self, config: PipelineConfig):
        super().__init__(config)
        self._train_loader: Optional[DataLoader] = None
        self._val_loader: Optional[DataLoader] = None
        self._test_loader: Optional[DataLoader] = None
        self._num_classes: int = 0
        self._class_names: list = []

    def _get_transforms(self, is_training: bool):
        """Build torchvision transforms based on config."""
        from torchvision import transforms
        
        img_size = self.config.data.image_size
        prep = self.config.preprocessing
        
        if is_training and prep.augmentation:
            return transforms.Compose([
                transforms.RandomResizedCrop(img_size),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=prep.normalize_mean, std=prep.normalize_std),
            ])
        else:
            return transforms.Compose([
                transforms.Resize(int(img_size * 1.14)),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=prep.normalize_mean, std=prep.normalize_std),
            ])

    def load(self) -> None:
        """Load image datasets from folder structure."""
        from torchvision.datasets import ImageFolder
        
        data_cfg = self.config.data
        train_path = Path(data_cfg.train_path)
        
        if not train_path.exists():
            raise FileNotFoundError(f"Training data path not found: {train_path}")
        
        # Build transforms
        train_transforms = self._get_transforms(is_training=True)
        val_transforms = self._get_transforms(is_training=False)
        
        # Check for explicit val/test folders
        val_path = train_path.parent / "val"
        test_path = Path(data_cfg.test_path) if data_cfg.test_path else train_path.parent / "test"
        
        # Load training set
        full_train_dataset = ImageFolder(str(train_path), transform=train_transforms)
        self._class_names = full_train_dataset.classes
        self._num_classes = len(self._class_names)
        
        logger.info(f"Loaded image dataset from {train_path}")
        logger.info(f"  → {len(full_train_dataset)} images, {self._num_classes} classes: {self._class_names}")
        
        # Val set: use explicit folder or split from train
        if val_path.exists():
            val_dataset = ImageFolder(str(val_path), transform=val_transforms)
            train_dataset = full_train_dataset
            logger.info(f"  → Using explicit val set: {len(val_dataset)} images")
        elif data_cfg.split_ratio > 0:
            total = len(full_train_dataset)
            val_size = int(total * data_cfg.split_ratio)
            train_size = total - val_size
            
            generator = torch.Generator().manual_seed(self.config.project.seed)
            train_dataset, val_dataset = random_split(
                full_train_dataset, [train_size, val_size], generator=generator
            )
            # Apply val transforms to val split
            val_dataset.dataset.transform = val_transforms
            logger.info(f"  → Auto-split: train={train_size}, val={val_size}")
        else:
            train_dataset = full_train_dataset
            val_dataset = None
        
        # Test set
        test_dataset = None
        if test_path.exists():
            test_dataset = ImageFolder(str(test_path), transform=val_transforms)
            logger.info(f"  → Test set: {len(test_dataset)} images")
        
        # Build DataLoaders
        batch_size = self.config.training.batch_size
        num_workers = data_cfg.num_workers
        
        self._train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True,
        )
        
        if val_dataset is not None:
            self._val_loader = DataLoader(
                val_dataset, batch_size=batch_size, shuffle=False,
                num_workers=num_workers, pin_memory=True,
            )
        
        if test_dataset is not None:
            self._test_loader = DataLoader(
                test_dataset, batch_size=batch_size, shuffle=False,
                num_workers=num_workers, pin_memory=True,
            )
        
        self._is_loaded = True

    def get_train_data(self) -> DataLoader:
        self.ensure_loaded()
        return self._train_loader

    def get_val_data(self) -> Optional[DataLoader]:
        self.ensure_loaded()
        return self._val_loader

    def get_test_data(self) -> Optional[DataLoader]:
        self.ensure_loaded()
        return self._test_loader

    def get_num_classes(self) -> int:
        self.ensure_loaded()
        return self._num_classes

    def get_class_names(self) -> list:
        self.ensure_loaded()
        return self._class_names

    def get_feature_names(self) -> None:
        return None  # Not applicable for images
