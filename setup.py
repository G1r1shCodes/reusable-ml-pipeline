from setuptools import setup, find_packages

setup(
    name="reusable-ml-pipeline",
    version="1.0.0",
    description="A configuration-driven, reusable ML training pipeline for tabular, image, and text data.",
    author="ML Pipeline",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "scikit-learn>=1.4.0",
        "pandas>=2.2.0",
        "numpy>=1.26.0",
        "torch>=2.2.0",
        "torchvision>=0.17.0",
        "transformers>=4.38.0",
        "pydantic>=2.6.0",
        "pyyaml>=6.0.1",
        "mlflow>=2.10.0",
        "streamlit>=1.31.0",
        "plotly>=5.18.0",
        "Pillow>=10.2.0",
        "rich>=13.7.0",
        "click>=8.1.0",
        "tqdm>=4.66.0",
    ],
    entry_points={
        "console_scripts": [
            "ml-pipeline=run:main",
        ],
    },
)
