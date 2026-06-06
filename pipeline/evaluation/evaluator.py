"""
Evaluator
=========
Unified evaluation module that computes metrics specified in config.

Supports:
- Classification: accuracy, f1, precision, recall, confusion_matrix, classification_report
- Regression: mse, rmse, mae, r2

Generates plots (confusion matrix, training curves) and saves results as JSON.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from pipeline.config import PipelineConfig

logger = logging.getLogger(__name__)


class Evaluator:
    """
    Computes evaluation metrics and generates reports.
    
    Usage:
        evaluator = Evaluator(config)
        results = evaluator.evaluate(y_true, y_pred)
        evaluator.save_results(results, output_dir)
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.task = config.project.task
        self.requested_metrics = config.evaluation.metrics
        self.generate_plots = config.evaluation.generate_plots

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        class_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Compute all requested metrics.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional, for ROC/AUC)
            class_names: Class label names for reports
        
        Returns:
            Dict mapping metric names to their values.
        """
        results: Dict[str, Any] = {}

        if self.task == "classification":
            results = self._evaluate_classification(
                y_true, y_pred, y_proba, class_names
            )
        else:
            results = self._evaluate_regression(y_true, y_pred)

        logger.info(f"Evaluation results: {results}")
        return results

    def _evaluate_classification(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        class_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Compute classification metrics."""
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )

        results: Dict[str, Any] = {}
        is_multiclass = len(np.unique(y_true)) > 2
        avg = "weighted" if is_multiclass else "binary"

        metric_map = {
            "accuracy": lambda: accuracy_score(y_true, y_pred),
            "f1": lambda: f1_score(y_true, y_pred, average=avg, zero_division=0),
            "precision": lambda: precision_score(y_true, y_pred, average=avg, zero_division=0),
            "recall": lambda: recall_score(y_true, y_pred, average=avg, zero_division=0),
        }

        for metric_name in self.requested_metrics:
            if metric_name in metric_map:
                results[metric_name] = round(float(metric_map[metric_name]()), 4)

        # Confusion matrix (always computed for classification)
        if "confusion_matrix" in self.requested_metrics:
            cm = confusion_matrix(y_true, y_pred)
            results["confusion_matrix"] = cm.tolist()

        # Classification report
        if "classification_report" in self.requested_metrics:
            report = classification_report(
                y_true, y_pred,
                target_names=class_names,
                zero_division=0,
                output_dict=True,
            )
            results["classification_report"] = report

        # ROC AUC (requires probabilities)
        if "roc_auc" in self.requested_metrics and y_proba is not None:
            try:
                if is_multiclass:
                    auc = roc_auc_score(
                        y_true, y_proba, multi_class="ovr", average="weighted"
                    )
                else:
                    auc = roc_auc_score(y_true, y_proba[:, 1] if y_proba.ndim > 1 else y_proba)
                results["roc_auc"] = round(float(auc), 4)
            except Exception as e:
                logger.warning(f"Could not compute ROC AUC: {e}")

        return results

    def _evaluate_regression(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Dict[str, Any]:
        """Compute regression metrics."""
        from sklearn.metrics import (
            mean_absolute_error,
            mean_squared_error,
            r2_score,
        )

        results: Dict[str, Any] = {}

        metric_map = {
            "mse": lambda: mean_squared_error(y_true, y_pred),
            "rmse": lambda: float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": lambda: mean_absolute_error(y_true, y_pred),
            "r2": lambda: r2_score(y_true, y_pred),
        }

        for metric_name in self.requested_metrics:
            if metric_name in metric_map:
                results[metric_name] = round(float(metric_map[metric_name]()), 4)

        return results

    def generate_confusion_matrix_plot(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: Optional[List[str]] = None,
        output_path: Optional[Path] = None,
    ) -> Optional[Path]:
        """Generate and save a confusion matrix plot."""
        if not self.generate_plots:
            return None

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

            cm = confusion_matrix(y_true, y_pred)
            fig, ax = plt.subplots(figsize=(8, 6))
            
            disp = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=class_names,
            )
            disp.plot(ax=ax, cmap="Blues", values_format="d")
            ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
            plt.tight_layout()

            if output_path is None:
                output_path = Path("outputs/confusion_matrix.png")
            
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            
            logger.info(f"Saved confusion matrix plot to {output_path}")
            return output_path

        except ImportError:
            logger.warning("matplotlib not installed — skipping confusion matrix plot")
            return None

    def generate_training_curves_plot(
        self,
        history: Dict[str, List[float]],
        output_path: Optional[Path] = None,
    ) -> Optional[Path]:
        """Generate and save training curves (loss & accuracy)."""
        if not self.generate_plots:
            return None

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(14, 5))

            # Loss curve
            if "train_loss" in history:
                axes[0].plot(history["train_loss"], label="Train Loss", linewidth=2)
            if "val_loss" in history:
                axes[0].plot(history["val_loss"], label="Val Loss", linewidth=2)
            axes[0].set_title("Loss", fontsize=13, fontweight="bold")
            axes[0].set_xlabel("Epoch")
            axes[0].set_ylabel("Loss")
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            # Accuracy curve
            if "train_accuracy" in history:
                axes[1].plot(history["train_accuracy"], label="Train Accuracy", linewidth=2)
            if "val_accuracy" in history:
                axes[1].plot(history["val_accuracy"], label="Val Accuracy", linewidth=2)
            axes[1].set_title("Accuracy", fontsize=13, fontweight="bold")
            axes[1].set_xlabel("Epoch")
            axes[1].set_ylabel("Accuracy")
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

            plt.suptitle("Training Curves", fontsize=15, fontweight="bold")
            plt.tight_layout()

            if output_path is None:
                output_path = Path("outputs/training_curves.png")
            
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.close(fig)

            logger.info(f"Saved training curves to {output_path}")
            return output_path

        except ImportError:
            logger.warning("matplotlib not installed — skipping training curves")
            return None

    def save_results(
        self,
        results: Dict[str, Any],
        output_dir: Path,
        filename: str = "evaluation_results.json",
    ) -> Path:
        """Save evaluation results as JSON."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / filename

        # Make numpy arrays JSON-serializable
        serializable = {}
        for k, v in results.items():
            if isinstance(v, np.ndarray):
                serializable[k] = v.tolist()
            elif isinstance(v, (np.integer, np.floating)):
                serializable[k] = float(v)
            else:
                serializable[k] = v

        with open(output_path, "w") as f:
            json.dump(serializable, f, indent=2, default=str)

        logger.info(f"Saved evaluation results to {output_path}")
        return output_path
