"""
ML Pipeline Dashboard — Home Page
===================================
Beginner-friendly landing page that explains what the pipeline does
and guides users through the 3-step workflow.

Launch: streamlit run dashboard/app.py
"""

import streamlit as st
import json
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from components.styles import (
    inject_styles, page_header, stat_card, info_card,
    help_text, step_badge, section_divider,
)

# --- Page config ---
st.set_page_config(
    page_title="ML Pipeline Dashboard",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_styles()

# --- Sidebar ---
with st.sidebar:
    st.markdown("### 🧭 How to Use")
    st.markdown("""
    **3 simple steps:**
    
    **1. Configure** → Pick your data & model  
    **2. Train** → Click one button to train  
    **3. Results** → See how well it did  
    
    Use the pages in the sidebar to navigate.
    """)
    
    section_divider()
    
    st.markdown("### 💡 What is ML?")
    st.markdown("""
    **Machine Learning** teaches computers 
    to find patterns in data and make 
    predictions — like predicting if a 
    customer will leave, or what's in a photo.
    
    This tool lets you do that **without 
    writing any code!**
    """)

# --- Header ---
page_header(
    "🚀 ML Pipeline Dashboard",
    "Train machine learning models without writing code. "
    "Just point to your data, pick a model, and click train!"
)

# --- What is this? ---
st.markdown("### 👋 Welcome! What does this tool do?")

help_text(
    "This tool helps you <b>train AI models</b> on your own data. "
    "Think of it like teaching a computer to recognize patterns — "
    "for example, predicting which customers might leave, classifying images of animals, "
    "or detecting if a product review is positive or negative. "
    "No programming experience needed!"
)

# --- Stats ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    stat_card("3", "Data Types")
with col2:
    stat_card("12", "AI Models")
with col3:
    stat_card("9", "Metrics")
with col4:
    stat_card("0 Code", "Required")

st.markdown("<br>", unsafe_allow_html=True)

# --- 3-Step Workflow ---
st.markdown("### 🗺️ How It Works — 3 Simple Steps")

step_cols = st.columns(3)

with step_cols[0]:
    info_card(
        "Step 1: Configure ⚙️",
        "<b>Pick your settings.</b><br><br>"
        "Choose what type of data you have (spreadsheet, images, or text), "
        "select an AI model, and point to your data file. "
        "The app will guide you through each choice with plain-English explanations."
    )

with step_cols[1]:
    info_card(
        "Step 2: Train 🚀",
        "<b>Click one button.</b><br><br>"
        "Hit 'Start Training' and the pipeline does everything automatically — "
        "loading your data, preparing it, training the model, and measuring how well it works. "
        "Just wait for it to finish!"
    )

with step_cols[2]:
    info_card(
        "Step 3: Results 📊",
        "<b>See how it performed.</b><br><br>"
        "View accuracy scores, charts, and comparisons. "
        "The results page explains what each number means in plain English, "
        "so you know if your model is good enough to use."
    )

section_divider()

# --- What kind of data? ---
st.markdown("### 📁 What Kind of Data Can I Use?")

help_text(
    "Don't worry if you're not sure — the Configure page will ask you simple questions to figure this out. "
    "Here are the three types this tool supports:"
)

data_cols = st.columns(3)

with data_cols[0]:
    info_card(
        "📊 Spreadsheet Data (Tabular)",
        "Data in <b>CSV files</b> — rows and columns like Excel. "
        "Perfect for business data like customer info, sales records, sensor readings, etc.<br><br>"
        "<b>Example:</b> Predict if a customer will cancel their subscription based on their age, "
        "usage, and payment history."
    )

with data_cols[1]:
    info_card(
        "🖼️ Image Data",
        "Folders of <b>images</b> sorted into categories. "
        "Great for visual recognition tasks.<br><br>"
        "<b>Example:</b> Sort product photos into 'defective' vs 'good', "
        "or classify animal photos by species."
    )

with data_cols[2]:
    info_card(
        "📝 Text Data",
        "Text entries in a <b>CSV file</b> with labels. "
        "Ideal for analyzing written content.<br><br>"
        "<b>Example:</b> Classify customer reviews as positive/negative, "
        "or sort support tickets by category."
    )

section_divider()

# --- Available Models with plain-English descriptions ---
st.markdown("### 🤖 Available AI Models")

help_text(
    "Each model is like a different strategy for learning from data. "
    "Some are better for small datasets, some for large ones. "
    "If you're unsure, the <b>recommended defaults</b> on the Configure page will work great!"
)

with st.expander("📊 Models for Spreadsheet Data (click to expand)", expanded=False):
    model_data = {
        "Model": ["Random Forest", "Gradient Boosting", "XGBoost", "Logistic Regression", "SVM", "KNN"],
        "Best For": [
            "General purpose — great starting point",
            "High accuracy on structured data",
            "Competition-winning accuracy, fast",
            "Simple problems, fast training",
            "Small-medium datasets, clear boundaries",
            "Small datasets, pattern-based"
        ],
        "Speed": ["Fast ⚡", "Medium", "Fast ⚡", "Very Fast ⚡⚡", "Slow 🐢", "Fast ⚡"],
        "Difficulty": ["Easy ✅", "Easy ✅", "Easy ✅", "Easy ✅", "Medium", "Easy ✅"],
    }
    import pandas as pd
    st.dataframe(pd.DataFrame(model_data), use_container_width=True, hide_index=True)

with st.expander("🖼️ Models for Image Data", expanded=False):
    model_data = {
        "Model": ["ResNet18", "ResNet50", "EfficientNet-B0", "Simple CNN"],
        "Best For": [
            "Quick experiments, small datasets",
            "Higher accuracy, medium-large datasets",
            "Best accuracy-to-speed ratio",
            "Very small datasets, learning"
        ],
        "Speed": ["Fast ⚡", "Medium", "Medium", "Very Fast ⚡⚡"],
        "Difficulty": ["Easy ✅", "Easy ✅", "Easy ✅", "Easy ✅"],
    }
    st.dataframe(pd.DataFrame(model_data), use_container_width=True, hide_index=True)

with st.expander("📝 Models for Text Data", expanded=False):
    model_data = {
        "Model": ["DistilBERT", "BERT"],
        "Best For": [
            "Most text tasks — fast and accurate",
            "Maximum accuracy, slower"
        ],
        "Speed": ["Fast ⚡", "Slow 🐢"],
        "Difficulty": ["Easy ✅", "Easy ✅"],
    }
    st.dataframe(pd.DataFrame(model_data), use_container_width=True, hide_index=True)

section_divider()

# --- Recent experiments ---
st.markdown("### 📈 Your Recent Experiments")

outputs_dir = Path(__file__).parent.parent / "outputs"
if outputs_dir.exists():
    experiments = [d for d in outputs_dir.iterdir() if d.is_dir()]
    if experiments:
        for exp in sorted(experiments, key=lambda x: x.stat().st_mtime, reverse=True)[:5]:
            results_file = exp / "evaluation_results.json"
            if results_file.exists():
                with open(results_file) as f:
                    results = json.load(f)
                
                # Show a friendly summary
                with st.expander(f"📁 {exp.name}", expanded=False):
                    # Show key metrics as cards
                    mcols = st.columns(4)
                    idx = 0
                    for k, v in results.items():
                        if isinstance(v, (int, float)):
                            with mcols[idx % 4]:
                                st.metric(k.replace("_", " ").title(), f"{v:.4f}")
                            idx += 1
                    
                    # Show raw JSON
                    st.json(results)
            else:
                st.info(f"📁 {exp.name} — training in progress or no results yet")
    else:
        st.markdown("""
        <div class="success-card">
            <h4>🎯 Ready to start!</h4>
            <p>No experiments yet. Go to the <b>Configure</b> page to set up your first training run!</p>
        </div>
        """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="success-card">
        <h4>🎯 Ready to start!</h4>
        <p>No experiments yet. Go to the <b>Configure</b> page to set up your first training run!</p>
    </div>
    """, unsafe_allow_html=True)

# --- Footer ---
section_divider()
st.markdown(
    "<div style='text-align:center; color:rgba(255,255,255,0.3); font-size:0.8rem;'>"
    "Reusable ML Pipeline v1.0 — Built with Streamlit, scikit-learn, PyTorch & HuggingFace"
    "</div>",
    unsafe_allow_html=True,
)
