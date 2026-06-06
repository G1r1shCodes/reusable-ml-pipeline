"""
run.py -- CLI Entry Point
=========================
Main entry point for the reusable ML pipeline.

Usage:
    python run.py --config configs/tabular_classification.yaml
    python run.py --config configs/image_classification.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

# Force UTF-8 output on Windows
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np


# --- Setup logging (plain, no Rich to avoid Windows encoding issues) ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")


def _banner(text: str) -> None:
    """Print a section banner."""
    width = 60
    print("\n" + "=" * width)
    print(f"  {text}")
    print("=" * width)


def run_pipeline(config_path: str) -> Dict[str, Any]:
    """
    Execute the full ML pipeline from a YAML config file.
    
    Steps:
    1. Load & validate config
    2. Load data
    3. Preprocess
    4. Build model
    5. Train
    6. Evaluate
    7. Track with MLflow
    8. Save outputs
    """
    from pipeline.config import PipelineConfig
    from pipeline.registry import (
        get_data_module,
        get_model,
        get_preprocessor,
        get_trainer,
        list_registered_components,
    )
    from pipeline.evaluation.evaluator import Evaluator
    from pipeline.tracking.mlflow_tracker import MLflowTracker

    # Import to trigger registration of all components
    import pipeline.data
    import pipeline.models
    import pipeline.preprocessing
    import pipeline.training

    total_start = time.time()

    # -----------------------------------------------------------------------
    # Step 1: Load config
    # -----------------------------------------------------------------------
    _banner("STEP 1: Loading Configuration")
    config = PipelineConfig.from_yaml(config_path)
    logger.info(f"Project: {config.project.name}")
    logger.info(f"Task: {config.project.task} | Data Type: {config.project.data_type}")
    logger.info(f"Model: {config.model.name}")

    # Show registered components
    components = list_registered_components()
    for comp_type, names in components.items():
        logger.info(f"  {comp_type}: {', '.join(names) if names else '(none)'}")

    # Output directory
    output_dir = Path("outputs") / config.project.name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the config for reproducibility
    config.to_yaml(output_dir / "config.yaml")

    # -----------------------------------------------------------------------
    # Step 2: Load data
    # -----------------------------------------------------------------------
    _banner("STEP 2: Loading Data")
    data_type = config.project.data_type

    DataModuleClass = get_data_module(data_type)
    data_module = DataModuleClass(config)
    data_module.load()

    num_classes = data_module.get_num_classes()
    logger.info(f"Number of classes: {num_classes}")

    # -----------------------------------------------------------------------
    # Step 3: Preprocess
    # -----------------------------------------------------------------------
    _banner("STEP 3: Preprocessing")
    PreprocessorClass = get_preprocessor(data_type)
    preprocessor = PreprocessorClass(config)

    if data_type == "tabular":
        train_data = data_module.get_train_data()
        X_train, y_train = train_data

        # Fit preprocessor on training data
        X_train = preprocessor.fit_transform(X_train)

        # Transform validation data
        val_data = data_module.get_val_data()
        if val_data is not None:
            X_val, y_val = val_data
            X_val = preprocessor.transform(X_val)
            val_data = (X_val, y_val)

        train_data = (X_train, y_train)

        # Input dim for model
        input_dim = X_train.shape[1]

        # Test data
        test_data = data_module.get_test_data()
        if test_data is not None:
            X_test, y_test = test_data
            X_test = preprocessor.transform(X_test)
            test_data = (X_test, y_test)
        else:
            # Use val as test if no separate test set
            test_data = val_data

    else:
        # Image / Text: preprocessing is handled inside data modules
        preprocessor.fit(None)
        train_data = data_module.get_train_data()
        val_data = data_module.get_val_data()
        test_data = data_module.get_test_data() or val_data
        input_dim = None

    # -----------------------------------------------------------------------
    # Step 4: Build model
    # -----------------------------------------------------------------------
    _banner("STEP 4: Building Model")
    ModelClass = get_model(config.model.name)
    model_wrapper = ModelClass(config)
    model_wrapper.build(num_classes=num_classes, input_dim=input_dim)
    model = model_wrapper.get_model()

    # -----------------------------------------------------------------------
    # Step 5: Train
    # -----------------------------------------------------------------------
    _banner("STEP 5: Training")
    trainer_type = "sklearn" if data_type == "tabular" else "torch"
    TrainerClass = get_trainer(trainer_type)
    trainer = TrainerClass(config)

    train_results = trainer.train(model, train_data, val_data)
    logger.info(f"Training results: {train_results}")

    # -----------------------------------------------------------------------
    # Step 6: Evaluate
    # -----------------------------------------------------------------------
    _banner("STEP 6: Evaluating")
    evaluator = Evaluator(config)

    # Get predictions on test set
    y_pred = trainer.predict(model, test_data)

    if data_type == "tabular":
        y_true = test_data[1]
    else:
        # Collect true labels from DataLoader
        y_true_list = []
        for batch in test_data:
            if isinstance(batch, dict):
                y_true_list.append(batch["labels"].numpy())
            else:
                y_true_list.append(batch[1].numpy())
        y_true = np.concatenate(y_true_list)

    # Get probabilities if available
    y_proba = None
    if hasattr(trainer, "predict_proba"):
        y_proba = trainer.predict_proba(model, test_data)

    eval_results = evaluator.evaluate(y_true, y_pred, y_proba)

    # Generate plots
    if config.project.task == "classification":
        evaluator.generate_confusion_matrix_plot(
            y_true, y_pred,
            output_path=output_dir / "confusion_matrix.png"
        )

    if isinstance(train_results, dict) and "train_loss" in train_results:
        evaluator.generate_training_curves_plot(
            train_results,
            output_path=output_dir / "training_curves.png"
        )

    # Save results
    evaluator.save_results(eval_results, output_dir)

    # -----------------------------------------------------------------------
    # Step 7: Save model
    # -----------------------------------------------------------------------
    _banner("STEP 7: Saving Model")
    model_path = output_dir / "model"
    if data_type == "tabular":
        model_path = model_path.with_suffix(".pkl")
    else:
        model_path = model_path.with_suffix(".pt")
    model_wrapper.save(model_path)

    # -----------------------------------------------------------------------
    # Step 8: Track with MLflow
    # -----------------------------------------------------------------------
    if config.tracking.enabled:
        _banner("STEP 8: Logging to MLflow")
        tracker = MLflowTracker(config)

        with tracker:
            tracker.log_params(config.to_flat_dict())
            tracker.log_metrics(eval_results)
            if isinstance(train_results, dict):
                tracker.log_metrics(
                    {k: v for k, v in train_results.items()
                     if isinstance(v, (int, float))}
                )
            tracker.log_config_yaml()

            # Log artifacts
            for artifact_file in output_dir.glob("*"):
                if artifact_file.is_file():
                    tracker.log_artifact(str(artifact_file))

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    total_time = time.time() - total_start

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Project:  {config.project.name}")
    print(f"  Model:    {config.model.name}")
    print(f"  Results:  {eval_results}")
    print(f"  Output:   {output_dir}")
    print(f"  Time:     {total_time:.1f}s")
    print("=" * 60)

    return {
        "config": config,
        "train_results": train_results,
        "eval_results": eval_results,
        "output_dir": str(output_dir),
        "total_time": round(total_time, 3),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Reusable ML Pipeline -- Configuration-driven model training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --config configs/tabular_classification.yaml
  python run.py --config configs/image_classification.yaml
  python run.py --list-models
        """
    )

    parser.add_argument(
        "--config", "-c",
        type=str,
        help="Path to YAML config file",
    )

    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List all registered models and exit",
    )

    args = parser.parse_args()

    if args.list_models:
        # Import to register
        import pipeline.data
        import pipeline.models
        import pipeline.preprocessing
        import pipeline.training
        from pipeline.registry import list_registered_components
        
        components = list_registered_components()
        print("\nRegistered Pipeline Components:")
        print("-" * 40)
        for comp_type, names in components.items():
            print(f"  {comp_type}: {', '.join(names) if names else '(none)'}")
        return

    if not args.config:
        parser.print_help()
        sys.exit(1)

    config_path = args.config
    if not Path(config_path).exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)

    try:
        results = run_pipeline(config_path)
    except Exception as e:
        print(f"Pipeline failed: {e}")
        logger.exception("Pipeline error")
        sys.exit(1)


if __name__ == "__main__":
    main()
