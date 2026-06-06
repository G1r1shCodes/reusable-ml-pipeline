"""
Tabular Data Module
===================
Loads CSV/tabular data into pandas DataFrames with train/val/test splits.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pipeline.config import PipelineConfig
from pipeline.data.base import BaseDataModule
from pipeline.registry import register_data_module

logger = logging.getLogger(__name__)


@register_data_module("tabular")
class TabularDataModule(BaseDataModule):
    """
    Data module for tabular (CSV) datasets.
    
    Returns:
        Train/val data as (X: pd.DataFrame, y: pd.Series) tuples.
    """

    def __init__(self, config: PipelineConfig):
        super().__init__(config)
        self.X_train: Optional[pd.DataFrame] = None
        self.X_val: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None
        self.y_val: Optional[pd.Series] = None
        self.y_test: Optional[pd.Series] = None
        self._num_classes: int = 0
        self._feature_names: list = []
        self._label_mapping: dict = {}

    def load(self) -> None:
        """Load CSV data and split into train/val(/test)."""
        data_cfg = self.config.data
        target_col = data_cfg.target_column
        
        # Load training data
        train_path = Path(data_cfg.train_path)
        if not train_path.exists():
            raise FileNotFoundError(f"Training data not found: {train_path}")
        
        logger.info(f"Loading training data from {train_path}")
        df_train = pd.read_csv(train_path)
        logger.info(f"  → {len(df_train)} rows, {len(df_train.columns)} columns")
        
        # Separate features and target
        if target_col not in df_train.columns:
            raise ValueError(
                f"Target column '{target_col}' not found. "
                f"Available columns: {list(df_train.columns)}"
            )
        
        X = df_train.drop(columns=[target_col])
        y = df_train[target_col]
        
        # Encode string labels for classification
        if self.config.project.task == "classification" and y.dtype == object:
            unique_labels = sorted(y.unique())
            self._label_mapping = {label: i for i, label in enumerate(unique_labels)}
            y = y.map(self._label_mapping)
            logger.info(f"  → Encoded labels: {self._label_mapping}")
        
        # Handle test data
        if data_cfg.test_path:
            test_path = Path(data_cfg.test_path)
            if test_path.exists():
                df_test = pd.read_csv(test_path)
                self.X_test = df_test.drop(columns=[target_col])
                self.y_test = df_test[target_col]
                if self._label_mapping:
                    self.y_test = self.y_test.map(self._label_mapping)
        
        # Split train → train + val
        if data_cfg.split_ratio > 0:
            stratify = y if self.config.project.task == "classification" else None
            self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
                X, y,
                test_size=data_cfg.split_ratio,
                random_state=self.config.project.seed,
                stratify=stratify,
            )
        else:
            self.X_train, self.y_train = X, y
            self.X_val, self.y_val = X.iloc[:0], y.iloc[:0]  # empty val set
        
        # Store metadata
        self._feature_names = list(self.X_train.columns)
        if self.config.project.task == "classification":
            self._num_classes = int(y.nunique())
        
        logger.info(
            f"  → Train: {len(self.X_train)}, Val: {len(self.X_val)}"
            + (f", Test: {len(self.X_test)}" if self.X_test is not None else "")
        )
        
        self._is_loaded = True

    def get_train_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        self.ensure_loaded()
        return self.X_train, self.y_train

    def get_val_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        self.ensure_loaded()
        return self.X_val, self.y_val

    def get_test_data(self) -> Optional[Tuple[pd.DataFrame, pd.Series]]:
        self.ensure_loaded()
        if self.X_test is not None:
            return self.X_test, self.y_test
        return None

    def get_num_classes(self) -> int:
        self.ensure_loaded()
        return self._num_classes

    def get_feature_names(self) -> list:
        self.ensure_loaded()
        return self._feature_names

    def get_label_mapping(self) -> dict:
        """Return the label encoding mapping (string → int)."""
        return self._label_mapping
