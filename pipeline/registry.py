"""
Component Registry
==================
A decorator-based registry that maps string names to component classes.
This enables the config-driven factory pattern: specify a model/preprocessor
by name in YAML, and the registry resolves it to the correct class.

Usage:
    @register_model("RandomForest")
    class RandomForestModel(BaseModel):
        ...

    # Later:
    model_cls = get_model("RandomForest")
    model = model_cls(config)
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Type

from rich.console import Console
from rich.table import Table


# ---------------------------------------------------------------------------
# Registry stores
# ---------------------------------------------------------------------------

_MODEL_REGISTRY: Dict[str, Type] = {}
_DATA_MODULE_REGISTRY: Dict[str, Type] = {}
_PREPROCESSOR_REGISTRY: Dict[str, Type] = {}
_TRAINER_REGISTRY: Dict[str, Type] = {}


# ---------------------------------------------------------------------------
# Decorator factories
# ---------------------------------------------------------------------------

def register_model(name: str) -> Callable:
    """Register a model class under the given name."""
    def decorator(cls: Type) -> Type:
        if name in _MODEL_REGISTRY:
            raise ValueError(f"Model '{name}' is already registered by {_MODEL_REGISTRY[name]}")
        _MODEL_REGISTRY[name] = cls
        cls._registry_name = name
        return cls
    return decorator


def register_data_module(name: str) -> Callable:
    """Register a data module class under the given name."""
    def decorator(cls: Type) -> Type:
        if name in _DATA_MODULE_REGISTRY:
            raise ValueError(f"DataModule '{name}' already registered")
        _DATA_MODULE_REGISTRY[name] = cls
        cls._registry_name = name
        return cls
    return decorator


def register_preprocessor(name: str) -> Callable:
    """Register a preprocessor class under the given name."""
    def decorator(cls: Type) -> Type:
        if name in _PREPROCESSOR_REGISTRY:
            raise ValueError(f"Preprocessor '{name}' already registered")
        _PREPROCESSOR_REGISTRY[name] = cls
        cls._registry_name = name
        return cls
    return decorator


def register_trainer(name: str) -> Callable:
    """Register a trainer class under the given name."""
    def decorator(cls: Type) -> Type:
        if name in _TRAINER_REGISTRY:
            raise ValueError(f"Trainer '{name}' already registered")
        _TRAINER_REGISTRY[name] = cls
        cls._registry_name = name
        return cls
    return decorator


# ---------------------------------------------------------------------------
# Lookup functions
# ---------------------------------------------------------------------------

def get_model(name: str) -> Type:
    """Retrieve a model class by its registered name."""
    if name not in _MODEL_REGISTRY:
        available = ", ".join(_MODEL_REGISTRY.keys()) or "(none registered)"
        raise KeyError(
            f"Model '{name}' not found in registry. Available: {available}"
        )
    return _MODEL_REGISTRY[name]


def get_data_module(name: str) -> Type:
    """Retrieve a data module class by its registered name."""
    if name not in _DATA_MODULE_REGISTRY:
        available = ", ".join(_DATA_MODULE_REGISTRY.keys()) or "(none registered)"
        raise KeyError(
            f"DataModule '{name}' not found. Available: {available}"
        )
    return _DATA_MODULE_REGISTRY[name]


def get_preprocessor(name: str) -> Type:
    """Retrieve a preprocessor class by its registered name."""
    if name not in _PREPROCESSOR_REGISTRY:
        available = ", ".join(_PREPROCESSOR_REGISTRY.keys()) or "(none registered)"
        raise KeyError(
            f"Preprocessor '{name}' not found. Available: {available}"
        )
    return _PREPROCESSOR_REGISTRY[name]


def get_trainer(name: str) -> Type:
    """Retrieve a trainer class by its registered name."""
    if name not in _TRAINER_REGISTRY:
        available = ", ".join(_TRAINER_REGISTRY.keys()) or "(none registered)"
        raise KeyError(
            f"Trainer '{name}' not found. Available: {available}"
        )
    return _TRAINER_REGISTRY[name]


# ---------------------------------------------------------------------------
# Introspection
# ---------------------------------------------------------------------------

def list_registered_components() -> Dict[str, list]:
    """Return all registered component names, grouped by type."""
    return {
        "models": sorted(_MODEL_REGISTRY.keys()),
        "data_modules": sorted(_DATA_MODULE_REGISTRY.keys()),
        "preprocessors": sorted(_PREPROCESSOR_REGISTRY.keys()),
        "trainers": sorted(_TRAINER_REGISTRY.keys()),
    }


def print_registry():
    """Pretty-print all registered components using Rich."""
    console = Console()
    components = list_registered_components()
    
    table = Table(title="🔧 Registered Pipeline Components", show_lines=True)
    table.add_column("Type", style="cyan bold")
    table.add_column("Registered Names", style="green")
    
    for comp_type, names in components.items():
        table.add_row(
            comp_type.replace("_", " ").title(),
            ", ".join(names) if names else "(none)"
        )
    
    console.print(table)
