"""
Text Data Module
================
Loads text datasets from CSV files and returns PyTorch DataLoaders
with HuggingFace tokenization.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split

from pipeline.config import PipelineConfig
from pipeline.data.base import BaseDataModule
from pipeline.registry import register_data_module

logger = logging.getLogger(__name__)


class TextDataset(Dataset):
    """PyTorch Dataset for tokenized text data."""

    def __init__(self, encodings: Dict[str, torch.Tensor], labels: torch.Tensor):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


@register_data_module("text")
class TextDataModule(BaseDataModule):
    """
    Data module for text classification datasets.
    
    Expects a CSV with a text column and a label column.
    Uses HuggingFace tokenizers for preprocessing.
    """

    def __init__(self, config: PipelineConfig):
        super().__init__(config)
        self._train_loader: Optional[DataLoader] = None
        self._val_loader: Optional[DataLoader] = None
        self._test_loader: Optional[DataLoader] = None
        self._num_classes: int = 0
        self._label_mapping: dict = {}

    def load(self) -> None:
        """Load text data, tokenize, and create DataLoaders."""
        from transformers import AutoTokenizer
        
        data_cfg = self.config.data
        text_col = data_cfg.text_column
        target_col = data_cfg.target_column
        
        # Load CSV
        train_path = Path(data_cfg.train_path)
        if not train_path.exists():
            raise FileNotFoundError(f"Training data not found: {train_path}")
        
        df = pd.read_csv(train_path)
        logger.info(f"Loaded text data from {train_path}: {len(df)} rows")
        
        # Validate columns
        for col in [text_col, target_col]:
            if col not in df.columns:
                raise ValueError(
                    f"Column '{col}' not found. Available: {list(df.columns)}"
                )
        
        texts = df[text_col].astype(str).tolist()
        labels = df[target_col]
        
        # Encode labels
        if labels.dtype == object:
            unique_labels = sorted(labels.unique())
            self._label_mapping = {label: i for i, label in enumerate(unique_labels)}
            labels = labels.map(self._label_mapping)
            logger.info(f"  → Label mapping: {self._label_mapping}")
        
        self._num_classes = int(labels.nunique())
        labels = labels.values
        
        # Split
        if data_cfg.split_ratio > 0:
            train_texts, val_texts, train_labels, val_labels = train_test_split(
                texts, labels,
                test_size=data_cfg.split_ratio,
                random_state=self.config.project.seed,
                stratify=labels,
            )
        else:
            train_texts, train_labels = texts, labels
            val_texts, val_labels = [], []
        
        # Tokenize
        tokenizer_name = self.config.preprocessing.tokenizer_name or self.config.model.name
        
        # Map common model names to HuggingFace model IDs
        tokenizer_map = {
            "BERT": "bert-base-uncased",
            "DistilBERT": "distilbert-base-uncased",
        }
        tokenizer_id = tokenizer_map.get(tokenizer_name, tokenizer_name)
        
        logger.info(f"  → Loading tokenizer: {tokenizer_id}")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
        max_length = self.config.preprocessing.max_length
        
        train_encodings = tokenizer(
            train_texts, truncation=True, padding=True,
            max_length=max_length, return_tensors="pt",
        )
        train_dataset = TextDataset(train_encodings, torch.tensor(train_labels, dtype=torch.long))
        
        batch_size = self.config.training.batch_size
        num_workers = data_cfg.num_workers
        
        self._train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers,
        )
        
        if val_texts:
            val_encodings = tokenizer(
                val_texts, truncation=True, padding=True,
                max_length=max_length, return_tensors="pt",
            )
            val_dataset = TextDataset(val_encodings, torch.tensor(val_labels, dtype=torch.long))
            self._val_loader = DataLoader(
                val_dataset, batch_size=batch_size, shuffle=False,
                num_workers=num_workers,
            )
        
        # Load test data if provided
        if data_cfg.test_path:
            test_path = Path(data_cfg.test_path)
            if test_path.exists():
                df_test = pd.read_csv(test_path)
                test_texts = df_test[text_col].astype(str).tolist()
                test_labels = df_test[target_col]
                if self._label_mapping:
                    test_labels = test_labels.map(self._label_mapping)
                
                test_encodings = tokenizer(
                    test_texts, truncation=True, padding=True,
                    max_length=max_length, return_tensors="pt",
                )
                test_dataset = TextDataset(test_encodings, torch.tensor(test_labels.values, dtype=torch.long))
                self._test_loader = DataLoader(
                    test_dataset, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers,
                )
        
        logger.info(
            f"  → Train: {len(train_texts)}, Val: {len(val_texts)}"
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

    def get_feature_names(self) -> None:
        return None  # Not applicable for text
