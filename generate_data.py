"""
Generate Sample Datasets
========================
Creates synthetic datasets for testing the pipeline.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_tabular_classification(
    n_samples: int = 500,
    output_path: str = "data/sample_tabular.csv",
    seed: int = 42,
) -> str:
    """Generate a synthetic tabular classification dataset."""
    np.random.seed(seed)
    
    data = {
        "age": np.random.randint(18, 70, n_samples),
        "income": np.random.normal(50000, 15000, n_samples).astype(int),
        "credit_score": np.random.randint(300, 850, n_samples),
        "years_employed": np.random.randint(0, 40, n_samples),
        "num_products": np.random.randint(1, 5, n_samples),
        "has_mortgage": np.random.choice([0, 1], n_samples),
        "region": np.random.choice(["North", "South", "East", "West"], n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Generate target based on features (with some noise)
    score = (
        0.3 * (df["income"] > 50000).astype(int)
        + 0.2 * (df["credit_score"] > 650).astype(int)
        + 0.2 * (df["years_employed"] > 5).astype(int)
        + 0.15 * df["has_mortgage"]
        + 0.15 * (df["num_products"] > 2).astype(int)
        + np.random.normal(0, 0.15, n_samples)
    )
    df["target"] = (score > 0.5).astype(int)
    
    # Add some missing values
    mask = np.random.random(n_samples) < 0.05
    df.loc[mask, "income"] = np.nan
    
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    
    print(f"Generated tabular classification dataset: {path}")
    print(f"  Samples: {n_samples}")
    print(f"  Features: {list(df.columns[:-1])}")
    print(f"  Target distribution: {df['target'].value_counts().to_dict()}")
    
    return str(path)


def generate_tabular_regression(
    n_samples: int = 500,
    output_path: str = "data/sample_regression.csv",
    seed: int = 42,
) -> str:
    """Generate a synthetic tabular regression dataset (house prices)."""
    np.random.seed(seed)
    
    data = {
        "sqft": np.random.randint(500, 4000, n_samples),
        "bedrooms": np.random.randint(1, 6, n_samples),
        "bathrooms": np.random.randint(1, 4, n_samples),
        "age_years": np.random.randint(0, 50, n_samples),
        "distance_to_city": np.random.uniform(0.5, 30, n_samples).round(1),
        "has_garage": np.random.choice([0, 1], n_samples),
        "neighborhood": np.random.choice(["A", "B", "C", "D"], n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Generate price based on features
    df["price"] = (
        100 * df["sqft"]
        + 15000 * df["bedrooms"]
        + 10000 * df["bathrooms"]
        - 500 * df["age_years"]
        - 2000 * df["distance_to_city"]
        + 20000 * df["has_garage"]
        + np.random.normal(0, 15000, n_samples)
    ).astype(int)
    
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    
    print(f"Generated tabular regression dataset: {path}")
    print(f"  Samples: {n_samples}")
    print(f"  Target (price) range: ${df['price'].min():,} - ${df['price'].max():,}")
    
    return str(path)


if __name__ == "__main__":
    generate_tabular_classification()
    generate_tabular_regression()
    print("\nAll sample datasets generated!")
