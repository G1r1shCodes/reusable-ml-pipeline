# 🚀 Reusable ML Pipeline

A **no-code, configuration-driven machine learning pipeline** that lets anyone train AI models — even without ML experience. Just point to your data, pick a model, and click train!

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikit-learn)
![PyTorch](https://img.shields.io/badge/DL-PyTorch-EE4C2C?logo=pytorch)
![HuggingFace](https://img.shields.io/badge/NLP-HuggingFace-FFD21E?logo=huggingface)

---

## ✨ What Does This Do?

This tool helps you **train AI models** on your own data — no programming required!

| What you want to do | Example | This tool handles it |
|---|---|---|
| **Predict categories** from spreadsheet data | Will this customer leave? (yes/no) | ✅ |
| **Predict numbers** from spreadsheet data | What will the house price be? | ✅ |
| **Classify images** into categories | Is this photo a cat or a dog? | ✅ |
| **Classify text** into categories | Is this review positive or negative? | ✅ |

### Two ways to use it:
1. **🖥️ Dashboard** (recommended for beginners) — Visual interface with guided steps
2. **⌨️ Command Line** — For power users who prefer YAML configs

---

## 🚀 Quick Start (5 minutes)

### 1. Clone and Install

```bash
git clone https://github.com/YOUR_USERNAME/reusable-ml-pipeline.git
cd reusable-ml-pipeline
pip install -r requirements.txt
```

### 2. Generate Sample Data

```bash
python generate_data.py
```

### 3. Option A: Use the Dashboard (No Code!)

```bash
streamlit run dashboard/app.py
```

Then open http://localhost:8501 in your browser. The dashboard will guide you through everything!

### 3. Option B: Use the Command Line

```bash
python run.py --config configs/tabular_classification.yaml
```

---

## 🗺️ How It Works

```
┌─────────────────────────────────────────────────────────────┐
│                     YOUR WORKFLOW                           │
│                                                             │
│   1. CONFIGURE  →  2. TRAIN  →  3. VIEW RESULTS            │
│                                                             │
│   Pick data type     Click one      See accuracy,           │
│   Choose model       button!        charts, and             │
│   Point to data                     comparisons             │
└─────────────────────────────────────────────────────────────┘
```

Behind the scenes, the pipeline automatically:
1. **Loads** your data (CSV, images, or text)
2. **Prepares** it (handles missing values, scales numbers, tokenizes text)
3. **Trains** the model you picked
4. **Evaluates** how well it learned
5. **Saves** the trained model and results

---

## 🤖 Available Models

### 📊 For Spreadsheet Data (CSV files)

| Model | Best For | Speed |
|-------|----------|-------|
| **Random Forest** ⭐ | General purpose — start here | Fast |
| **Gradient Boosting** | High accuracy | Medium |
| **XGBoost** | Competition-winning accuracy | Fast |
| **Logistic Regression** | Simple problems, interpretability | Very Fast |
| **SVM** | Small-medium datasets | Slow on large data |
| **KNN** | Small datasets | Fast |

### 🖼️ For Image Data (folders of photos)

| Model | Best For | Speed |
|-------|----------|-------|
| **ResNet-18** ⭐ | Most image tasks — start here | Fast |
| **ResNet-50** | Higher accuracy, larger datasets | Medium |
| **EfficientNet-B0** | Best accuracy-to-speed ratio | Medium |
| **Simple CNN** | Very small datasets, learning | Very Fast |

### 📝 For Text Data (CSV with text column)

| Model | Best For | Speed |
|-------|----------|-------|
| **DistilBERT** ⭐ | Most text tasks — start here | Fast |
| **BERT** | Maximum accuracy | Slow |

⭐ = Recommended starting point

---

## 📁 Data Format Guide

### Spreadsheet Data (Tabular)

Your CSV file should look like this:

```csv
age,income,city,purchased
25,50000,NYC,yes
45,80000,LA,no
32,60000,NYC,yes
```

- First row = column names
- One column = the thing you want to predict (the "target")
- Other columns = features the model uses to make predictions

### Image Data

Organize your images in folders:

```
data/images/
├── train/
│   ├── cats/
│   │   ├── cat001.jpg
│   │   └── cat002.jpg
│   └── dogs/
│       ├── dog001.jpg
│       └── dog002.jpg
└── val/          (optional)
    ├── cats/
    └── dogs/
```

Each subfolder name becomes a category label.

### Text Data

Your CSV file should have a text column and a label column:

```csv
text,label
"Great product, love it!",positive
"Terrible quality, broke immediately",negative
"It's okay, nothing special",neutral
```

---

## 📁 Project Structure

```
reusable-ml-pipeline/
├── dashboard/                    # 🖥️ Streamlit web interface
│   ├── app.py                   #     Home page
│   ├── pages/
│   │   ├── 01_configure.py      #     Step-by-step config builder
│   │   ├── 02_train.py          #     One-click training
│   │   └── 03_results.py        #     Results & comparisons
│   └── components/
│       └── styles.py            #     Shared design system
│
├── pipeline/                     # ⚙️ Core ML pipeline
│   ├── config.py                #     YAML config validation
│   ├── registry.py              #     Model/component registry
│   ├── data/                    #     Data loading (tabular, image, text)
│   ├── preprocessing/           #     Data preparation
│   ├── models/                  #     12 ML models
│   ├── training/                #     Training loops
│   ├── evaluation/              #     Metrics & plotting
│   └── tracking/                #     MLflow experiment tracking
│
├── configs/                      # 📄 Example YAML configurations
├── data/                         # 📂 Your datasets go here
├── outputs/                      # 📊 Training results (auto-generated)
├── run.py                        # ⌨️ CLI entry point
├── generate_data.py              # 🔧 Sample data generator
├── requirements.txt              # 📦 Python dependencies
└── setup.py                      # 📦 Package setup
```

---

## ⌨️ CLI Usage (Advanced)

```bash
# Train with a config file
python run.py --config configs/tabular_classification.yaml

# List all available models
python run.py --list-models

# Use your own config
python run.py --config configs/my_custom_config.yaml
```

### Creating a Config File

```yaml
project:
  name: "my-experiment"
  task: "classification"     # classification or regression
  data_type: "tabular"       # tabular, image, or text

data:
  train_path: "./data/my_data.csv"
  target_column: "label"
  split_ratio: 0.2           # 20% for testing

model:
  name: "RandomForest"       # Any registered model name
  params:
    n_estimators: 100

evaluation:
  metrics: ["accuracy", "f1", "precision", "recall", "confusion_matrix"]

tracking:
  enabled: true
```

---

## 🔌 Adding Your Own Model

Want to add a custom model? Just 3 steps:

```python
# 1. Import the decorator
from pipeline.registry import register_model
from pipeline.models.base import BaseModelWrapper

# 2. Register your model with a name
@register_model("MyAwesomeModel")
class MyModel(BaseModelWrapper):
    
    def build(self, num_classes, input_dim=None):
        # Create your model here
        self.model = ...
        self._is_built = True
    
    def get_model(self):
        return self.model
    
    def save(self, path):
        # Save model to disk
        ...
    
    def load(self, path):
        # Load model from disk
        ...

# 3. Use it in your config:
# model:
#   name: "MyAwesomeModel"
```

That's it! The pipeline will automatically find and use your model.

---

## 📊 Understanding Results

### Classification Metrics

| Metric | What it means | Good values |
|--------|--------------|-------------|
| **Accuracy** | % of correct predictions | > 80% is good |
| **F1 Score** | Balance of precision & recall | > 75% is good |
| **Precision** | When it predicts "yes", how often is it right? | > 75% is good |
| **Recall** | Of all actual "yes" cases, how many did it catch? | > 75% is good |

### Regression Metrics

| Metric | What it means | Good values |
|--------|--------------|-------------|
| **R²** | How much variation the model explains (0 to 1) | > 0.70 is good |
| **MAE** | Average prediction error | Lower is better |
| **RMSE** | Average error (penalizes big mistakes) | Lower is better |

---

## 📈 MLflow Experiment Tracking (Optional)

```bash
# Install MLflow
pip install mlflow

# After training, view your experiments
mlflow ui
```

Then open http://localhost:5000 to see detailed experiment history.

---

## 🛠️ Requirements

- Python 3.9+
- See `requirements.txt` for full dependency list

### Core Dependencies

| Package | Purpose |
|---------|---------|
| scikit-learn | Tabular ML models |
| PyTorch | Image & text deep learning |
| HuggingFace Transformers | Text models (BERT, DistilBERT) |
| Streamlit | Web dashboard |
| Pydantic | Config validation |
| MLflow (optional) | Experiment tracking |

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🙏 Contributing

1. Fork the repo
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Commit your changes (`git commit -m "Add my feature"`)
4. Push to the branch (`git push origin feature/my-feature`)
5. Open a Pull Request

---

<p align="center">
  <b>Built with ❤️ using Python, scikit-learn, PyTorch, HuggingFace & Streamlit</b>
</p>
