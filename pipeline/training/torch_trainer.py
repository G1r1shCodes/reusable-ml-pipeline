"""
PyTorch Trainer
===============
Full training loop for PyTorch models (image and text classification).

Features:
- Configurable optimizer (Adam, AdamW, SGD)
- Learning rate scheduling (Step, Cosine, Plateau)
- Early stopping with patience
- Gradient clipping
- Automatic device selection (CPU/CUDA)
- Progress logging with Rich
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from pipeline.config import PipelineConfig
from pipeline.registry import register_trainer
from pipeline.training.base import BaseTrainer

logger = logging.getLogger(__name__)


def _get_device(config: PipelineConfig) -> torch.device:
    """Resolve training device from config."""
    device_str = config.training.device
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


@register_trainer("torch")
class TorchTrainer(BaseTrainer):
    """
    PyTorch training loop with early stopping, scheduling, and gradient clipping.
    
    Works with both image and text models — expects DataLoaders as input.
    """

    def __init__(self, config: PipelineConfig):
        super().__init__(config)
        self.device = _get_device(config)
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        logger.info(f"TorchTrainer using device: {self.device}")

    def _build_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """Create optimizer from config."""
        cfg = self.config.training
        params = model.parameters()

        if cfg.optimizer == "adam":
            return torch.optim.Adam(
                params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
            )
        elif cfg.optimizer == "adamw":
            return torch.optim.AdamW(
                params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
            )
        elif cfg.optimizer == "sgd":
            return torch.optim.SGD(
                params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay,
                momentum=0.9
            )
        else:
            raise ValueError(f"Unknown optimizer: {cfg.optimizer}")

    def _build_scheduler(
        self, optimizer: torch.optim.Optimizer, steps_per_epoch: int
    ) -> Optional[Any]:
        """Create LR scheduler from config."""
        cfg = self.config.training

        if cfg.scheduler is None:
            return None
        elif cfg.scheduler == "step":
            return torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=max(1, cfg.epochs // 3), gamma=0.1
            )
        elif cfg.scheduler == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=cfg.epochs
            )
        elif cfg.scheduler == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", patience=2, factor=0.5
            )
        else:
            raise ValueError(f"Unknown scheduler: {cfg.scheduler}")

    def _train_one_epoch(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        is_text: bool = False,
    ) -> Tuple[float, float]:
        """Run one training epoch. Returns (avg_loss, accuracy)."""
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in dataloader:
            optimizer.zero_grad()

            if is_text:
                # Text batches: dict with input_ids, attention_mask, labels
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss
                logits = outputs.logits
            else:
                # Image batches: (images, labels)
                inputs, labels = batch
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)

                logits = model(inputs)
                loss = criterion(logits, labels)

            loss.backward()

            # Gradient clipping
            if self.config.training.gradient_clip is not None:
                nn.utils.clip_grad_norm_(
                    model.parameters(), self.config.training.gradient_clip
                )

            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        avg_loss = total_loss / max(total, 1)
        accuracy = correct / max(total, 1)
        return avg_loss, accuracy

    @torch.no_grad()
    def _validate(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        criterion: nn.Module,
        is_text: bool = False,
    ) -> Tuple[float, float]:
        """Run validation. Returns (avg_loss, accuracy)."""
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in dataloader:
            if is_text:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss
                logits = outputs.logits
            else:
                inputs, labels = batch
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)

                logits = model(inputs)
                loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        avg_loss = total_loss / max(total, 1)
        accuracy = correct / max(total, 1)
        return avg_loss, accuracy

    def train(
        self,
        model: nn.Module,
        train_data: DataLoader,
        val_data: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        """
        Run the full training loop.

        Args:
            model: PyTorch model (already on device)
            train_data: Training DataLoader
            val_data: Optional validation DataLoader
        
        Returns:
            Dict with training history.
        """
        cfg = self.config.training
        is_text = self.config.project.data_type == "text"

        # Move model to device
        model = model.to(self.device)

        # Build optimizer, scheduler, criterion
        optimizer = self._build_optimizer(model)
        scheduler = self._build_scheduler(optimizer, len(train_data))
        criterion = nn.CrossEntropyLoss()

        # Training history
        history: Dict[str, List[float]] = {
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
            "learning_rate": [],
        }

        self.best_val_loss = float("inf")
        self.patience_counter = 0
        best_model_state = None

        logger.info(
            f"Starting training: {cfg.epochs} epochs, "
            f"lr={cfg.learning_rate}, optimizer={cfg.optimizer}"
        )

        start_time = time.time()

        for epoch in range(1, cfg.epochs + 1):
            epoch_start = time.time()

            # --- Train ---
            train_loss, train_acc = self._train_one_epoch(
                model, train_data, optimizer, criterion, is_text
            )
            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(train_acc)

            # --- Validate ---
            val_loss, val_acc = 0.0, 0.0
            if val_data is not None:
                val_loss, val_acc = self._validate(
                    model, val_data, criterion, is_text
                )
                history["val_loss"].append(val_loss)
                history["val_accuracy"].append(val_acc)

            # --- Learning rate ---
            current_lr = optimizer.param_groups[0]["lr"]
            history["learning_rate"].append(current_lr)

            # --- Scheduler step ---
            if scheduler is not None:
                if isinstance(
                    scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
                ):
                    scheduler.step(val_loss if val_data else train_loss)
                else:
                    scheduler.step()

            epoch_time = time.time() - epoch_start

            # --- Logging ---
            msg = (
                f"Epoch {epoch:3d}/{cfg.epochs} │ "
                f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}"
            )
            if val_data is not None:
                msg += f"  │ val_loss={val_loss:.4f}  val_acc={val_acc:.4f}"
            msg += f"  │ lr={current_lr:.6f}  │ {epoch_time:.1f}s"
            logger.info(msg)

            # --- Early stopping ---
            if cfg.early_stopping and val_data is not None:
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.patience_counter = 0
                    best_model_state = {
                        k: v.clone() for k, v in model.state_dict().items()
                    }
                else:
                    self.patience_counter += 1
                    if self.patience_counter >= cfg.patience:
                        logger.info(
                            f"Early stopping at epoch {epoch} "
                            f"(patience={cfg.patience})"
                        )
                        break

        total_time = time.time() - start_time
        logger.info(f"Training completed in {total_time:.1f}s")

        # Restore best model if early stopping was used
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            logger.info("Restored best model weights (lowest val_loss)")

        self.history = {
            **{k: v for k, v in history.items() if v},
            "total_time_seconds": round(total_time, 3),
            "epochs_trained": epoch,
        }
        return self.history

    @torch.no_grad()
    def predict(self, model: nn.Module, data: DataLoader) -> np.ndarray:
        """
        Generate predictions from a DataLoader.

        Returns:
            numpy array of predicted class indices.
        """
        model.eval()
        model = model.to(self.device)
        is_text = self.config.project.data_type == "text"
        all_preds = []

        for batch in data:
            if is_text:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                logits = outputs.logits
            else:
                inputs = batch[0].to(self.device)
                logits = model(inputs)

            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)

        return np.concatenate(all_preds)

    @torch.no_grad()
    def predict_proba(self, model: nn.Module, data: DataLoader) -> np.ndarray:
        """Generate probability predictions."""
        model.eval()
        model = model.to(self.device)
        is_text = self.config.project.data_type == "text"
        all_probs = []

        for batch in data:
            if is_text:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                logits = outputs.logits
            else:
                inputs = batch[0].to(self.device)
                logits = model(inputs)

            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)

        return np.concatenate(all_probs)
