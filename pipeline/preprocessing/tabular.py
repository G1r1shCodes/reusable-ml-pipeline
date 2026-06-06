"""
Tabular Preprocessor
====================
Builds an sklearn preprocessing pipeline based on config:
- Numeric: imputation + scaling
- Categorical: imputation + one-hot encoding
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)

from pipeline.config import PipelineConfig
from pipeline.preprocessing.base import BasePreprocessor
from pipeline.registry import register_preprocessor

logger = logging.getLogger(__name__)

SCALER_MAP = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}

IMPUTER_STRATEGY_MAP = {
    "mean": "mean",
    "median": "median",
    "mode": "most_frequent",
}


@register_preprocessor("tabular")
class TabularPreprocessor(BasePreprocessor):
    """
    Config-driven tabular preprocessor using sklearn ColumnTransformer.
    
    Automatically detects numeric and categorical features if not
    explicitly specified in config.
    """

    def __init__(self, config: PipelineConfig):
        super().__init__(config)
        self.transformer: Optional[ColumnTransformer] = None
        self._numeric_features: list = []
        self._categorical_features: list = []

    def _detect_features(self, X: pd.DataFrame) -> None:
        """Auto-detect numeric and categorical columns if not specified."""
        prep = self.config.preprocessing
        
        if prep.numeric_features:
            self._numeric_features = [f for f in prep.numeric_features if f in X.columns]
        else:
            self._numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if prep.categorical_features:
            self._categorical_features = [f for f in prep.categorical_features if f in X.columns]
        else:
            self._categorical_features = X.select_dtypes(
                include=["object", "category", "bool"]
            ).columns.tolist()
        
        logger.info(f"  → Numeric features ({len(self._numeric_features)}): {self._numeric_features}")
        logger.info(f"  → Categorical features ({len(self._categorical_features)}): {self._categorical_features}")

    def _build_transformer(self) -> ColumnTransformer:
        """Build the sklearn ColumnTransformer from config."""
        prep = self.config.preprocessing
        transformers = []
        
        # Numeric pipeline
        if self._numeric_features:
            numeric_steps = []
            
            # Imputation
            if prep.handle_missing != "none":
                strategy = IMPUTER_STRATEGY_MAP.get(prep.handle_missing, "median")
                numeric_steps.append(("imputer", SimpleImputer(strategy=strategy)))
            
            # Scaling
            if prep.scaler != "none":
                scaler_cls = SCALER_MAP.get(prep.scaler, StandardScaler)
                numeric_steps.append(("scaler", scaler_cls()))
            
            if numeric_steps:
                transformers.append(
                    ("numeric", SklearnPipeline(numeric_steps), self._numeric_features)
                )
        
        # Categorical pipeline
        if self._categorical_features:
            cat_steps = []
            
            # Imputation
            cat_steps.append(
                ("imputer", SimpleImputer(strategy="most_frequent"))
            )
            
            # Encoding
            cat_steps.append(
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            )
            
            transformers.append(
                ("categorical", SklearnPipeline(cat_steps), self._categorical_features)
            )
        
        return ColumnTransformer(
            transformers=transformers,
            remainder="passthrough",  # keep columns not explicitly listed
        )

    def fit(self, data: Any) -> "TabularPreprocessor":
        """
        Fit the preprocessor on training data.
        
        Args:
            data: pd.DataFrame (features only, no target)
        """
        X = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        
        logger.info("Fitting tabular preprocessor...")
        self._detect_features(X)
        self.transformer = self._build_transformer()
        self.transformer.fit(X)
        self._is_fitted = True
        logger.info("  → Preprocessor fitted successfully")
        
        return self

    def transform(self, data: Any) -> np.ndarray:
        """
        Transform data using the fitted preprocessor.
        
        Args:
            data: pd.DataFrame
        Returns:
            np.ndarray of transformed features
        """
        if not self._is_fitted:
            raise RuntimeError("Preprocessor not fitted. Call .fit() first.")
        
        X = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        return self.transformer.transform(X)
