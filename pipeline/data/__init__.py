"""Data modules package — auto-registers all data loaders."""

from pipeline.data.tabular import TabularDataModule
from pipeline.data.image import ImageDataModule
from pipeline.data.text import TextDataModule

__all__ = ["TabularDataModule", "ImageDataModule", "TextDataModule"]
