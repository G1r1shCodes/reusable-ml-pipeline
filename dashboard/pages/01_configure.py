"""
Configure Page — Beginner-Friendly Config Builder
===================================================
Guides non-technical users through the process of setting up
a training run with plain-English explanations for every option.
"""

import streamlit as st
import yaml
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from components.styles import (
    inject_styles, page_header, help_text, step_badge,
    section_divider, info_card,
)

st.set_page_config(page_title="Configure | ML Pipeline", page_icon="⚙️", layout="wide")
inject_styles()

page_header(
    "⚙️ Configure Your Training Run",
    "Answer a few simple questions and we'll set everything up for you. "
    "Every option has a plain-English explanation — no ML knowledge needed!"
)

# =====================================================================
# STEP 1: What kind of data?
# =====================================================================
step_badge(1, "What kind of data do you have?")

help_text(
    "<b>Choose the type that matches your data:</b><br>"
    "• <b>Spreadsheet</b> — A CSV/Excel file with rows and columns (like customer records, sales data)<br>"
    "• <b>Images</b> — Folders of photos sorted into categories (like cats vs dogs)<br>"
    "• <b>Text</b> — Written text with labels (like reviews marked positive/negative)"
)

data_type_display = st.radio(
    "Select your data type:",
    ["📊 Spreadsheet (CSV)", "🖼️ Images (Folders)", "📝 Text (CSV)"],
    horizontal=True,
    help="Pick the format that best describes your dataset"
)

# Map display names to internal names
data_type_map = {
    "📊 Spreadsheet (CSV)": "tabular",
    "🖼️ Images (Folders)": "image",
    "📝 Text (CSV)": "text",
}
data_type = data_type_map[data_type_display]

section_divider()

# =====================================================================
# STEP 2: What do you want to predict?
# =====================================================================
step_badge(2, "What do you want to predict?")

if data_type == "tabular":
    help_text(
        "<b>Classification</b> = Predict a <b>category</b> (yes/no, type A/B/C, spam/not spam)<br>"
        "<b>Regression</b> = Predict a <b>number</b> (price, temperature, score)"
    )
    task_display = st.radio(
        "What are you predicting?",
        ["🏷️ A category (Classification)", "🔢 A number (Regression)"],
        horizontal=True,
    )
    task = "classification" if "category" in task_display else "regression"
else:
    task = "classification"
    st.info("ℹ️ Image and text models currently support **classification** (sorting into categories).")

section_divider()

# =====================================================================
# STEP 3: Point to your data
# =====================================================================
step_badge(3, "Where is your data?")

if data_type == "tabular":
    help_text(
        "Provide the path to your <b>CSV file</b>. "
        "The file should have column headers in the first row. "
        "One column should contain the thing you want to predict (the 'target')."
    )
    
    col1, col2 = st.columns(2)
    with col1:
        train_path = st.text_input(
            "📂 Path to your CSV file",
            "./data/sample_tabular.csv",
            help="Relative or absolute path to your CSV dataset"
        )
    with col2:
        target_column = st.text_input(
            "🎯 Target column name",
            "target",
            help="The column name that contains what you want to predict"
        )
    
    help_text(
        "💡 <b>Tip:</b> Not sure what your column names are? "
        "Open your CSV in Excel or Notepad — the first row shows the column names."
    )

elif data_type == "image":
    help_text(
        "Your images should be organized in folders like this:<br><br>"
        "<code>your_folder/train/cats/cat1.jpg, cat2.jpg ...</code><br>"
        "<code>your_folder/train/dogs/dog1.jpg, dog2.jpg ...</code><br><br>"
        "Each subfolder name becomes a category label."
    )
    
    train_path = st.text_input(
        "📂 Path to your image folder",
        "./data/images",
        help="Path to the folder containing train/ (and optionally val/) subfolders"
    )

elif data_type == "text":
    help_text(
        "Your CSV file should have at least two columns:<br>"
        "• One column with the <b>text</b> (e.g., reviews, messages)<br>"
        "• One column with the <b>label</b> (e.g., positive/negative, category name)"
    )
    
    col1, col2, col3 = st.columns(3)
    with col1:
        train_path = st.text_input(
            "📂 Path to your CSV file",
            "./data/sample_text.csv"
        )
    with col2:
        text_column = st.text_input(
            "📝 Text column name",
            "text",
            help="The column containing the text to analyze"
        )
    with col3:
        target_column = st.text_input(
            "🎯 Label column name",
            "label",
            help="The column containing the categories"
        )

# Validation split
with st.expander("⚙️ Advanced: Data Splitting", expanded=False):
    help_text(
        "We automatically set aside a portion of your data to <b>test</b> how well the model learned. "
        "This is like studying for an exam — you learn from most of the material, "
        "then test yourself on a portion you haven't seen."
    )
    split_ratio = st.slider(
        "Percentage of data to use for testing",
        10, 40, 20, 5,
        format="%d%%",
        help="20% is a good default. Higher = more thorough testing but less training data."
    )
    split_ratio_val = split_ratio / 100.0

section_divider()

# =====================================================================
# STEP 4: Choose an AI Model
# =====================================================================
step_badge(4, "Choose an AI Model")

# Model descriptions for beginners
MODEL_INFO = {
    "tabular": {
        "RandomForest": {
            "display": "🌲 Random Forest (Recommended)",
            "desc": "Creates many decision trees and combines their answers. Great all-rounder, hard to mess up.",
            "speed": "Fast",
            "best_for": "General purpose — start here if unsure",
        },
        "GradientBoosting": {
            "display": "📈 Gradient Boosting",
            "desc": "Builds models one after another, each fixing the previous one's mistakes. Often very accurate.",
            "speed": "Medium",
            "best_for": "When you need high accuracy",
        },
        "XGBoost": {
            "display": "⚡ XGBoost",
            "desc": "An optimized version of Gradient Boosting. Wins many data science competitions.",
            "speed": "Fast",
            "best_for": "Best accuracy on structured data",
        },
        "LogisticRegression": {
            "display": "📐 Logistic Regression",
            "desc": "Simple and fast. Draws a straight line to separate categories. Easy to understand.",
            "speed": "Very Fast",
            "best_for": "Simple problems, when you need speed",
        },
        "SVM": {
            "display": "🎯 SVM (Support Vector Machine)",
            "desc": "Finds the best boundary between categories. Works well on small to medium datasets.",
            "speed": "Slow on large data",
            "best_for": "Small-medium datasets",
        },
        "KNN": {
            "display": "👥 KNN (K-Nearest Neighbors)",
            "desc": "Classifies new data by looking at its closest neighbors. Simple but effective.",
            "speed": "Fast to train, slow to predict",
            "best_for": "Small datasets, quick experiments",
        },
    },
    "image": {
        "ResNet18": {
            "display": "🏗️ ResNet-18 (Recommended)",
            "desc": "A pre-trained image model from Microsoft. Already knows how to recognize visual features.",
            "speed": "Fast",
            "best_for": "Most image tasks — great starting point",
        },
        "ResNet50": {
            "display": "🏗️ ResNet-50 (Larger)",
            "desc": "A bigger version of ResNet-18. More accurate but needs more computing power.",
            "speed": "Medium",
            "best_for": "When you need higher accuracy",
        },
        "EfficientNetB0": {
            "display": "⚡ EfficientNet-B0",
            "desc": "Designed to be as accurate as possible while using minimal resources.",
            "speed": "Medium",
            "best_for": "Best accuracy-to-speed ratio",
        },
        "SimpleCNN": {
            "display": "🔰 Simple CNN (Lightweight)",
            "desc": "A basic image model built from scratch. No pre-training.",
            "speed": "Very Fast",
            "best_for": "Very small datasets, learning purposes",
        },
    },
    "text": {
        "DistilBERT": {
            "display": "⚡ DistilBERT (Recommended)",
            "desc": "A faster version of BERT that understands language almost as well. Great for most text tasks.",
            "speed": "Fast",
            "best_for": "Most text tasks — start here",
        },
        "BERT": {
            "display": "🧠 BERT (Full Size)",
            "desc": "Google's language understanding model. Maximum accuracy but slower to train.",
            "speed": "Slow",
            "best_for": "When you need the best possible accuracy",
        },
    },
}

model_info = MODEL_INFO[data_type]
model_names = list(model_info.keys())
model_displays = [model_info[m]["display"] for m in model_names]

help_text(
    "Pick a model below. If you're unsure, the <b>(Recommended)</b> option is a great choice! "
    "You can always try different models later to see which works best for your data."
)

selected_display = st.selectbox(
    "Select a model:",
    model_displays,
    index=0,
)
model_name = model_names[model_displays.index(selected_display)]
current_model = model_info[model_name]

# Show model info
st.markdown(f"""
<div class="info-card">
    <h4>{current_model['display']}</h4>
    <p>
        {current_model['desc']}<br><br>
        <b>Speed:</b> {current_model['speed']} &nbsp;|&nbsp; 
        <b>Best for:</b> {current_model['best_for']}
    </p>
</div>
""", unsafe_allow_html=True)

# Model-specific params (in an advanced section)
model_params = {}
pretrained = True

with st.expander("⚙️ Advanced: Model Parameters", expanded=False):
    help_text(
        "These are fine-tuning knobs for the model. "
        "The defaults work well for most cases — only change these if you know what you're doing."
    )
    
    if model_name == "RandomForest":
        col1, col2 = st.columns(2)
        with col1:
            model_params["n_estimators"] = st.number_input(
                "Number of Trees",
                value=100, step=50, min_value=10,
                help="More trees = more accurate but slower. 100-200 is usually good."
            )
        with col2:
            model_params["max_depth"] = st.number_input(
                "Max Tree Depth",
                value=10, step=1, min_value=1,
                help="How complex each tree can be. 10-20 is usually good."
            )

    elif model_name == "GradientBoosting":
        col1, col2, col3 = st.columns(3)
        with col1:
            model_params["n_estimators"] = st.number_input(
                "Number of Stages", value=200, step=50, min_value=10
            )
        with col2:
            model_params["max_depth"] = st.number_input(
                "Max Depth", value=5, step=1, min_value=1
            )
        with col3:
            model_params["learning_rate"] = st.number_input(
                "Learning Rate", value=0.1, step=0.01, format="%.3f",
                help="How fast the model learns. Smaller = slower but often more accurate."
            )

    elif model_name == "XGBoost":
        col1, col2 = st.columns(2)
        with col1:
            model_params["n_estimators"] = st.number_input(
                "Number of Rounds", value=100, step=50
            )
        with col2:
            model_params["max_depth"] = st.number_input(
                "Max Depth", value=6, step=1
            )

    elif model_name == "KNN":
        model_params["n_neighbors"] = st.number_input(
            "Number of Neighbors (K)",
            value=5, step=2, min_value=1,
            help="How many nearby examples to look at. 5 is a good default."
        )

    elif model_name in ("BERT", "DistilBERT"):
        default_hf = "bert-base-uncased" if model_name == "BERT" else "distilbert-base-uncased"
        model_params["model_name"] = st.text_input(
            "HuggingFace Model Name",
            default_hf,
            help="The specific pre-trained model to use. Default works great."
        )
    
    if data_type in ("image", "text"):
        pretrained = st.checkbox(
            "Use Pre-trained Weights",
            value=True,
            help="Start from a model that already knows general patterns. Almost always better."
        )

section_divider()

# =====================================================================
# STEP 5: Training Settings (only for image/text)
# =====================================================================
# Set defaults
epochs = 10
batch_size = 32
learning_rate = 0.001
optimizer = "adamw"
scheduler = "cosine"
early_stopping = True
patience = 5

if data_type != "tabular":
    step_badge(5, "Training Settings")
    
    help_text(
        "These control how the model learns. The defaults are good for most cases. "
        "Training deep learning models takes longer than spreadsheet models."
    )
    
    col1, col2 = st.columns(2)
    with col1:
        epochs = st.number_input(
            "Training Rounds (Epochs)",
            value=10 if data_type == "image" else 3,
            step=1, min_value=1,
            help="How many times the model sees the entire dataset. More = better (to a point)."
        )
    with col2:
        batch_size = st.number_input(
            "Batch Size",
            value=32 if data_type == "image" else 16,
            step=8, min_value=8,
            help="How many examples to process at once. Larger = faster but needs more memory."
        )
    
    with st.expander("⚙️ Advanced: Training Hyperparameters", expanded=False):
        col1, col2, col3 = st.columns(3)
        with col1:
            learning_rate = st.number_input(
                "Learning Rate",
                value=0.001 if data_type == "image" else 2e-5,
                format="%.6f",
                help="How fast the model adjusts. Too high = unstable, too low = slow."
            )
        with col2:
            optimizer = st.selectbox(
                "Optimizer",
                ["adamw", "adam", "sgd"],
                help="The algorithm used to update the model. AdamW is best for most cases."
            )
        with col3:
            scheduler = st.selectbox(
                "LR Scheduler",
                ["cosine", "step", "plateau", "(none)"],
                help="Gradually reduces the learning rate during training for better results."
            )
            if scheduler == "(none)":
                scheduler = None
        
        early_stopping = st.checkbox(
            "Stop early if not improving",
            value=True,
            help="Automatically stop training if the model stops getting better. Saves time!"
        )
        if early_stopping:
            patience = st.number_input(
                "Patience (rounds to wait)",
                value=5, step=1, min_value=1,
                help="How many rounds to wait for improvement before stopping."
            )
    
    section_divider()

# =====================================================================
# STEP 6: Project Name & Review
# =====================================================================
step_num = 6 if data_type != "tabular" else 5
step_badge(step_num, "Name Your Experiment & Review")

help_text(
    "Give your experiment a name so you can find it later. "
    "Then review the generated config below."
)

project_name = st.text_input(
    "📝 Experiment Name",
    f"my-{data_type}-experiment",
    help="A short, descriptive name (no spaces — use dashes instead)"
)

# --- Evaluation metrics ---
if task == "classification":
    metrics = ["accuracy", "f1", "precision", "recall", "confusion_matrix"]
else:
    metrics = ["mse", "rmse", "mae", "r2"]

section_divider()

# =====================================================================
# Build the config
# =====================================================================
config = {
    "project": {
        "name": project_name,
        "task": task,
        "data_type": data_type,
        "seed": 42,
    },
    "data": {
        "train_path": train_path,
        "split_ratio": split_ratio_val,
    },
    "preprocessing": {},
    "model": {
        "name": model_name,
        "params": model_params,
    },
    "training": {},
    "evaluation": {
        "metrics": metrics,
        "generate_plots": True,
    },
    "tracking": {
        "enabled": True,
        "experiment_name": project_name,
    },
}

# Add data-type-specific fields
if data_type in ("tabular", "text"):
    config["data"]["target_column"] = target_column
if data_type == "text":
    config["data"]["text_column"] = text_column
if data_type == "image":
    config["data"]["image_size"] = 224
    config["data"]["num_workers"] = 0

if data_type in ("image", "text"):
    config["model"]["pretrained"] = pretrained
    config["training"] = {
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "early_stopping": early_stopping,
        "patience": patience if early_stopping else 5,
        "device": "auto",
    }

# =====================================================================
# Preview & Save
# =====================================================================
st.markdown("### 📄 Your Configuration")

help_text(
    "This is the configuration file that will control your training run. "
    "You can save it and reuse it anytime — or modify it and try different settings!"
)

yaml_str = yaml.dump(config, default_flow_style=False, sort_keys=False)

with st.expander("🔍 View Generated Config (YAML)", expanded=True):
    st.code(yaml_str, language="yaml")

# --- Save & Download ---
st.markdown("### 💾 Save Your Config")

col1, col2, col3 = st.columns([2, 1, 1])

with col1:
    save_path = st.text_input(
        "Save location",
        f"configs/{project_name}.yaml",
        label_visibility="collapsed"
    )

with col2:
    if st.button("💾 Save Config", type="primary", use_container_width=True):
        save_file = Path(save_path)
        save_file.parent.mkdir(parents=True, exist_ok=True)
        with open(save_file, "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        st.success(f"Saved to `{save_path}`! Now go to the **Train** page to run it.")

with col3:
    st.download_button(
        "📥 Download",
        yaml_str,
        file_name=f"{project_name}.yaml",
        mime="text/yaml",
        use_container_width=True,
    )

# --- Next step prompt ---
section_divider()
st.markdown("""
<div class="success-card">
    <h4>✅ Config ready! What's next?</h4>
    <p>
        Go to the <b>Train</b> page (in the sidebar) to start training your model. 
        Just select your config file and click "Start Training"!
    </p>
</div>
""", unsafe_allow_html=True)
