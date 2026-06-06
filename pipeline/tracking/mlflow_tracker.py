"""
MLflow Tracker
==============
Integration with MLflow for experiment tracking.

Features:
- Creates/reuses experiments by name
- Logs all config parameters
- Logs training and evaluation metrics
- Logs model artifacts
- Logs config YAML for reproducibility
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from pipeline.config import PipelineConfig

logger = logging.getLogger(__name__)


class MLflowTracker:
    """
    MLflow experiment tracker.
    
    Usage:
        tracker = MLflowTracker(config)
        tracker.start_run()
        tracker.log_params(config.to_flat_dict())
        tracker.log_metrics({"accuracy": 0.95})
        tracker.log_artifact("model.pkl")
        tracker.end_run()
    
    Can also be used as a context manager:
        with tracker:
            tracker.log_metrics(...)
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.enabled = config.tracking.enabled
        self._run = None
        self._mlflow = None

        if self.enabled:
            try:
                import mlflow
                self._mlflow = mlflow

                # Set tracking URI if specified
                if config.tracking.tracking_uri:
                    mlflow.set_tracking_uri(config.tracking.tracking_uri)

                # Set experiment
                experiment_name = config.tracking.experiment_name or config.project.name
                mlflow.set_experiment(experiment_name)
                logger.info(f"MLflow tracking enabled: experiment='{experiment_name}'")

            except ImportError:
                logger.warning(
                    "MLflow not installed — tracking disabled. "
                    "Install with: pip install mlflow"
                )
                self.enabled = False

    def __enter__(self):
        self.start_run()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_run()
        return False

    def start_run(self, run_name: Optional[str] = None) -> None:
        """Start a new MLflow run."""
        if not self.enabled:
            return

        if run_name is None:
            run_name = f"{self.config.project.name}_{self.config.model.name}"

        self._run = self._mlflow.start_run(run_name=run_name)
        logger.info(f"Started MLflow run: {run_name}")

    def end_run(self) -> None:
        """End the current MLflow run."""
        if not self.enabled or self._run is None:
            return

        self._mlflow.end_run()
        self._run = None
        logger.info("Ended MLflow run")

    def log_params(self, params: Dict[str, Any]) -> None:
        """Log parameters to MLflow (truncates values > 500 chars)."""
        if not self.enabled:
            return

        for key, value in params.items():
            try:
                str_val = str(value)
                if len(str_val) > 500:
                    str_val = str_val[:497] + "..."
                self._mlflow.log_param(key, str_val)
            except Exception as e:
                logger.debug(f"Could not log param '{key}': {e}")

    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """Log metrics to MLflow (only numeric values)."""
        if not self.enabled:
            return

        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                try:
                    if step is not None:
                        self._mlflow.log_metric(key, value, step=step)
                    else:
                        self._mlflow.log_metric(key, value)
                except Exception as e:
                    logger.debug(f"Could not log metric '{key}': {e}")

    def log_artifact(self, path: str) -> None:
        """Log a file artifact to MLflow."""
        if not self.enabled:
            return

        try:
            self._mlflow.log_artifact(path)
            logger.info(f"Logged artifact: {path}")
        except Exception as e:
            logger.warning(f"Could not log artifact '{path}': {e}")

    def log_config_yaml(self) -> None:
        """Log the full pipeline config as a YAML artifact."""
        if not self.enabled:
            return

        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".yaml", delete=False, prefix="pipeline_config_"
            ) as f:
                yaml.dump(
                    self.config.model_dump(),
                    f,
                    default_flow_style=False,
                    sort_keys=False,
                )
                temp_path = f.name

            self._mlflow.log_artifact(temp_path, "config")
            logger.info("Logged pipeline config YAML")

            # Clean up temp file
            Path(temp_path).unlink(missing_ok=True)

        except Exception as e:
            logger.warning(f"Could not log config YAML: {e}")

    def log_model(self, model: Any, model_name: str = "model") -> None:
        """Log a model artifact to MLflow."""
        if not self.enabled:
            return

        try:
            # Try sklearn first
            try:
                from mlflow.sklearn import log_model as log_sklearn_model
                log_sklearn_model(model, model_name)
                logger.info(f"Logged sklearn model as '{model_name}'")
                return
            except Exception:
                pass

            # Try PyTorch
            try:
                from mlflow.pytorch import log_model as log_pytorch_model
                log_pytorch_model(model, model_name)
                logger.info(f"Logged PyTorch model as '{model_name}'")
                return
            except Exception:
                pass

            logger.warning(f"Could not auto-log model '{model_name}' to MLflow")

        except Exception as e:
            logger.warning(f"Could not log model: {e}")
