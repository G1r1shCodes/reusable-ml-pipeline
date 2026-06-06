"""
Configuration System
====================
Pydantic-based configuration models that validate and parse YAML config files.
All pipeline behavior is driven by these config objects.
"""

from __future__ import annotations

import yaml
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------

class ProjectConfig(BaseModel):
    """Top-level project metadata."""
    name: str = "ml-experiment"
    task: Literal["classification", "regression"] = "classification"
    data_type: Literal["tabular", "image", "text"] = "tabular"
    seed: int = 42


class DataConfig(BaseModel):
    """Dataset paths and splitting configuration."""
    train_path: str
    test_path: Optional[str] = None
    target_column: Optional[str] = None        # required for tabular / text
    text_column: Optional[str] = None           # required for text
    split_ratio: float = Field(default=0.2, ge=0.0, le=0.5)
    num_workers: int = 0
    
    # Image-specific
    image_size: int = 224
    
    @field_validator("split_ratio")
    @classmethod
    def validate_split(cls, v: float) -> float:
        if not 0 <= v <= 0.5:
            raise ValueError("split_ratio must be between 0 and 0.5")
        return v


class PreprocessingConfig(BaseModel):
    """Preprocessing settings — fields used depend on data_type."""
    # Tabular
    numeric_features: Optional[List[str]] = None
    categorical_features: Optional[List[str]] = None
    scaler: Literal["standard", "minmax", "robust", "none"] = "standard"
    handle_missing: Literal["mean", "median", "mode", "drop", "none"] = "median"
    
    # Image
    augmentation: bool = True
    normalize_mean: List[float] = Field(default=[0.485, 0.456, 0.406])
    normalize_std: List[float] = Field(default=[0.229, 0.224, 0.225])
    
    # Text
    max_length: int = 128
    tokenizer_name: Optional[str] = None  # defaults to model name


class ModelConfig(BaseModel):
    """Model selection and hyperparameters."""
    name: str                                   # e.g. "RandomForest", "ResNet18", "BERT"
    params: Dict[str, Any] = Field(default_factory=dict)
    pretrained: bool = True                     # for image/text models


class TrainingConfig(BaseModel):
    """Training hyperparameters."""
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    optimizer: Literal["adam", "adamw", "sgd"] = "adamw"
    scheduler: Optional[Literal["step", "cosine", "plateau"]] = "cosine"
    early_stopping: bool = True
    patience: int = 5
    gradient_clip: Optional[float] = 1.0
    device: Literal["auto", "cpu", "cuda"] = "auto"


class EvaluationConfig(BaseModel):
    """Evaluation metrics to compute."""
    metrics: List[str] = Field(
        default=["accuracy", "f1", "precision", "recall"]
    )
    generate_plots: bool = True


class TrackingConfig(BaseModel):
    """MLflow experiment tracking settings."""
    enabled: bool = True
    experiment_name: Optional[str] = None       # defaults to project name
    tracking_uri: Optional[str] = None          # defaults to local ./mlruns


# ---------------------------------------------------------------------------
# Root config
# ---------------------------------------------------------------------------

class PipelineConfig(BaseModel):
    """
    Root configuration that controls the entire pipeline.
    Load from YAML with PipelineConfig.from_yaml("path/to/config.yaml").
    """
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    model: ModelConfig
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)

    @model_validator(mode="after")
    def validate_cross_fields(self) -> "PipelineConfig":
        """Cross-field validation based on data_type."""
        dt = self.project.data_type
        
        if dt == "tabular" and self.data.target_column is None:
            raise ValueError("data.target_column is required for tabular data")
        
        if dt == "text":
            if self.data.target_column is None:
                raise ValueError("data.target_column is required for text data")
            if self.data.text_column is None:
                raise ValueError("data.text_column is required for text data")
        
        # Default experiment name to project name
        if self.tracking.experiment_name is None:
            self.tracking.experiment_name = self.project.name
        
        return self

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "PipelineConfig":
        """Load and validate a pipeline config from a YAML file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        
        with open(path, "r") as f:
            raw = yaml.safe_load(f)
        
        return cls(**raw)
    
    def to_yaml(self, path: Union[str, Path]) -> None:
        """Save the config to a YAML file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False, sort_keys=False)
    
    def to_flat_dict(self) -> Dict[str, Any]:
        """Flatten config to a single-level dict for MLflow param logging."""
        flat = {}
        
        def _flatten(d: dict, prefix: str = ""):
            for k, v in d.items():
                key = f"{prefix}.{k}" if prefix else k
                if isinstance(v, dict):
                    _flatten(v, key)
                elif isinstance(v, list):
                    flat[key] = str(v)
                else:
                    flat[key] = v
        
        _flatten(self.model_dump())
        return flat
