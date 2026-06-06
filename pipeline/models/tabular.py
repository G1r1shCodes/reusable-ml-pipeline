"""
Tabular Models
==============
Sklearn-based model wrappers for tabular data.
All models are registered in the component registry and can be
instantiated from config by name.

Registered models:
    - RandomForest
    - GradientBoosting
    - XGBoost
    - LogisticRegression
    - SVM
    - KNN
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR

from pipeline.config import PipelineConfig
from pipeline.models.base import BaseModelWrapper
from pipeline.registry import register_model

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper to pick classifier vs regressor
# ---------------------------------------------------------------------------

def _is_classification(config: PipelineConfig) -> bool:
    return config.project.task == "classification"


# ---------------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------------

@register_model("RandomForest")
class RandomForestModel(BaseModelWrapper):
    """Random Forest wrapper supporting both classification and regression."""

    def build(self, num_classes: int, input_dim: Optional[int] = None) -> None:
        params = {**self.config.model.params}
        params.setdefault("random_state", self.config.project.seed)
        params.setdefault("n_jobs", -1)

        if _is_classification(self.config):
            self.model = RandomForestClassifier(**params)
        else:
            self.model = RandomForestRegressor(**params)

        self._is_built = True
        logger.info(f"Built RandomForest ({'clf' if _is_classification(self.config) else 'reg'}) with {params}")

    def get_model(self) -> Any:
        self.ensure_built()
        return self.model

    def save(self, path: Path) -> None:
        self.ensure_built()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
        logger.info(f"Saved RandomForest model to {path}")

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        self._is_built = True
        logger.info(f"Loaded RandomForest model from {path}")


# ---------------------------------------------------------------------------
# Gradient Boosting
# ---------------------------------------------------------------------------

@register_model("GradientBoosting")
class GradientBoostingModel(BaseModelWrapper):
    """Sklearn GradientBoosting wrapper."""

    def build(self, num_classes: int, input_dim: Optional[int] = None) -> None:
        params = {**self.config.model.params}
        params.setdefault("random_state", self.config.project.seed)

        if _is_classification(self.config):
            self.model = GradientBoostingClassifier(**params)
        else:
            self.model = GradientBoostingRegressor(**params)

        self._is_built = True
        logger.info(f"Built GradientBoosting with {params}")

    def get_model(self) -> Any:
        self.ensure_built()
        return self.model

    def save(self, path: Path) -> None:
        self.ensure_built()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        self._is_built = True


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------

@register_model("XGBoost")
class XGBoostModel(BaseModelWrapper):
    """XGBoost wrapper (requires xgboost package)."""

    def build(self, num_classes: int, input_dim: Optional[int] = None) -> None:
        try:
            from xgboost import XGBClassifier, XGBRegressor
        except ImportError:
            raise ImportError(
                "XGBoost not installed. Run: pip install xgboost"
            )

        params = {**self.config.model.params}
        params.setdefault("random_state", self.config.project.seed)
        params.setdefault("n_jobs", -1)
        params.setdefault("verbosity", 0)

        if _is_classification(self.config):
            if num_classes > 2:
                params.setdefault("objective", "multi:softprob")
                params.setdefault("num_class", num_classes)
            self.model = XGBClassifier(**params)
        else:
            self.model = XGBRegressor(**params)

        self._is_built = True
        logger.info(f"Built XGBoost with {params}")

    def get_model(self) -> Any:
        self.ensure_built()
        return self.model

    def save(self, path: Path) -> None:
        self.ensure_built()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path))

    def load(self, path: Path) -> None:
        try:
            from xgboost import XGBClassifier, XGBRegressor
        except ImportError:
            raise ImportError("XGBoost not installed.")

        if _is_classification(self.config):
            self.model = XGBClassifier()
        else:
            self.model = XGBRegressor()
        self.model.load_model(str(path))
        self._is_built = True


# ---------------------------------------------------------------------------
# Logistic Regression
# ---------------------------------------------------------------------------

@register_model("LogisticRegression")
class LogisticRegressionModel(BaseModelWrapper):
    """Logistic/Linear Regression wrapper."""

    def build(self, num_classes: int, input_dim: Optional[int] = None) -> None:
        params = {**self.config.model.params}
        params.setdefault("random_state", self.config.project.seed)

        if _is_classification(self.config):
            params.setdefault("max_iter", 1000)
            self.model = SkLogisticRegression(**params)
        else:
            # Filter out params not valid for LinearRegression
            lr_params = {k: v for k, v in params.items()
                         if k not in ("random_state", "max_iter")}
            self.model = LinearRegression(**lr_params)

        self._is_built = True
        logger.info(f"Built LogisticRegression with {params}")

    def get_model(self) -> Any:
        self.ensure_built()
        return self.model

    def save(self, path: Path) -> None:
        self.ensure_built()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        self._is_built = True


# ---------------------------------------------------------------------------
# SVM
# ---------------------------------------------------------------------------

@register_model("SVM")
class SVMModel(BaseModelWrapper):
    """SVM wrapper supporting classification and regression."""

    def build(self, num_classes: int, input_dim: Optional[int] = None) -> None:
        params = {**self.config.model.params}
        params.setdefault("random_state", self.config.project.seed)

        if _is_classification(self.config):
            params.setdefault("probability", True)
            self.model = SVC(**params)
        else:
            # SVR doesn't take random_state
            params.pop("random_state", None)
            self.model = SVR(**params)

        self._is_built = True
        logger.info(f"Built SVM with {params}")

    def get_model(self) -> Any:
        self.ensure_built()
        return self.model

    def save(self, path: Path) -> None:
        self.ensure_built()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        self._is_built = True


# ---------------------------------------------------------------------------
# KNN
# ---------------------------------------------------------------------------

@register_model("KNN")
class KNNModel(BaseModelWrapper):
    """K-Nearest Neighbors wrapper."""

    def build(self, num_classes: int, input_dim: Optional[int] = None) -> None:
        params = {**self.config.model.params}
        params.setdefault("n_jobs", -1)

        if _is_classification(self.config):
            self.model = KNeighborsClassifier(**params)
        else:
            self.model = KNeighborsRegressor(**params)

        self._is_built = True
        logger.info(f"Built KNN with {params}")

    def get_model(self) -> Any:
        self.ensure_built()
        return self.model

    def save(self, path: Path) -> None:
        self.ensure_built()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        self._is_built = True
