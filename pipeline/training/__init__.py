"""Training package — auto-registers all trainers."""

from pipeline.training.sklearn_trainer import SklearnTrainer
from pipeline.training.torch_trainer import TorchTrainer

__all__ = ["SklearnTrainer", "TorchTrainer"]
