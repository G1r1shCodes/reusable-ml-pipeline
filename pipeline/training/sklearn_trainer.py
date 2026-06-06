"""
Sklearn Trainer
===============
Trainer for scikit-learn models (tabular data).
Handles fit/predict with progress logging.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

from pipeline.config import PipelineConfig
from pipeline.registry import register_trainer
from pipeline.training.base import BaseTrainer

logger = logging.getLogger(__name__)


@register_trainer("sklearn")
class SklearnTrainer(BaseTrainer):
    """
    Trainer for scikit-learn models.
    
    Simply calls model.fit() with the training data.
    Supports both classification and regression.
    """

    def train(
        self,
        model: Any,
        train_data: Tuple[np.ndarray, np.ndarray],
        val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """
        Fit the sklearn model.

        Args:
            model: A fitted sklearn estimator
            train_data: Tuple of (X_train, y_train)
            val_data: Optional tuple of (X_val, y_val) for evaluation
        
        Returns:
            Dict with training metrics and timing info.
        """
        X_train, y_train = train_data
        
        logger.info(
            f"Training sklearn model on {X_train.shape[0]} samples, "
            f"{X_train.shape[1]} features"
        )
        
        start_time = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_time

        logger.info(f"Training completed in {train_time:.2f}s")

        # Compute train score
        results: Dict[str, Any] = {
            "train_time_seconds": round(train_time, 3),
        }

        # Train accuracy/score
        train_score = model.score(X_train, y_train)
        results["train_score"] = round(train_score, 4)
        logger.info(f"Train score: {train_score:.4f}")

        # Validation score if provided
        if val_data is not None:
            X_val, y_val = val_data
            val_score = model.score(X_val, y_val)
            results["val_score"] = round(val_score, 4)
            logger.info(f"Validation score: {val_score:.4f}")

        self.history = results
        return results

    def predict(self, model: Any, data: Any) -> np.ndarray:
        """
        Generate predictions.

        Args:
            model: Fitted sklearn estimator
            data: Feature array X or (X, y) tuple
        
        Returns:
            Predictions array.
        """
        if isinstance(data, tuple):
            X = data[0]
        else:
            X = data
        
        return model.predict(X)

    def predict_proba(self, model: Any, data: Any) -> Optional[np.ndarray]:
        """
        Generate probability predictions (classification only).

        Returns None if model doesn't support predict_proba.
        """
        if isinstance(data, tuple):
            X = data[0]
        else:
            X = data
        
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)
        return None
