"""
Results Page — Experiment Analysis
====================================
Beginner-friendly results viewer with plain-English metric explanations.
"""

import streamlit as st
import json
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from components.styles import (
    inject_styles, page_header, help_text, step_badge,
    section_divider, info_card, stat_card,
)

st.set_page_config(page_title="Results | ML Pipeline", page_icon="📊", layout="wide")
inject_styles()

page_header(
    "📊 Experiment Results",
    "See how well your models performed. "
    "Compare different experiments and understand what the numbers mean."
)

outputs_dir = Path(__file__).parent.parent.parent / "outputs"

if not outputs_dir.exists() or not any(outputs_dir.iterdir()):
    st.markdown("""
    <div class="info-card">
        <h4>🔍 No experiments found</h4>
        <p>
            You haven't trained any models yet. Go to the <b>Configure</b> page to set up 
            a training run, then use the <b>Train</b> page to start training!
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# --- Gather experiments ---
experiments = sorted(
    [d for d in outputs_dir.iterdir() if d.is_dir()],
    key=lambda x: x.stat().st_mtime,
    reverse=True,
)

if not experiments:
    st.info("No experiment results found.")
    st.stop()

# =====================================================================
# Experiment selector
# =====================================================================
st.markdown("### 📁 Select Experiments to View")

help_text(
    "Pick one or more experiments to analyze. "
    "If you select multiple, you'll see a comparison table to find the best model!"
)

# Build display names with timestamps
exp_display = {}
for exp in experiments:
    timestamp = datetime.fromtimestamp(exp.stat().st_mtime).strftime("%b %d, %H:%M")
    exp_display[exp] = f"{exp.name}  ({timestamp})"

selected_experiments = st.multiselect(
    "Select experiments:",
    experiments,
    default=experiments[:1],
    format_func=lambda x: exp_display[x],
)

if not selected_experiments:
    st.info("Select at least one experiment above to view results.")
    st.stop()

section_divider()

# =====================================================================
# Comparison table (if multiple selected)
# =====================================================================
if len(selected_experiments) > 1:
    st.markdown("### 🏆 Model Comparison")
    
    help_text(
        "This table compares all your selected experiments side by side. "
        "Look for the <b>highest</b> accuracy/F1 (for classification) "
        "or <b>lowest</b> MAE/RMSE (for regression) to find your best model."
    )
    
    comparison_data = []
    for exp in selected_experiments:
        results_file = exp / "evaluation_results.json"
        config_file = exp / "config.yaml"
        
        if results_file.exists():
            with open(results_file) as f:
                results = json.load(f)
            
            row = {"Experiment": exp.name}
            
            # Add model name from config
            if config_file.exists():
                import yaml
                with open(config_file) as f:
                    cfg = yaml.safe_load(f)
                row["Model"] = cfg.get("model", {}).get("name", "?")
            
            for k, v in results.items():
                if isinstance(v, (int, float)):
                    row[k.replace("_", " ").title()] = round(v, 4)
            comparison_data.append(row)
    
    if comparison_data:
        import pandas as pd
        df = pd.DataFrame(comparison_data)
        
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
        )
        
        # Highlight the best
        numeric_cols = [c for c in df.columns if c not in ("Experiment", "Model")]
        if numeric_cols:
            best_col = "Accuracy" if "Accuracy" in numeric_cols else numeric_cols[0]
            if best_col in ("Mse", "Rmse", "Mae"):
                best_exp = df.loc[df[best_col].idxmin(), "Experiment"]
                st.success(f"🏆 **Best model:** {best_exp} (lowest {best_col})")
            else:
                best_exp = df.loc[df[best_col].idxmax(), "Experiment"]
                st.success(f"🏆 **Best model:** {best_exp} (highest {best_col})")
    
    section_divider()

# =====================================================================
# Individual experiment details
# =====================================================================
for exp in selected_experiments:
    st.markdown(f"### 📁 {exp.name}")
    
    timestamp = datetime.fromtimestamp(exp.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    st.caption(f"Trained on: {timestamp}")
    
    # Load config to determine task type
    config_file = exp / "config.yaml"
    task_type = "classification"
    model_name = "Unknown"
    if config_file.exists():
        import yaml
        with open(config_file) as f:
            cfg = yaml.safe_load(f)
        task_type = cfg.get("project", {}).get("task", "classification")
        model_name = cfg.get("model", {}).get("name", "Unknown")
    
    # --- Metrics ---
    results_file = exp / "evaluation_results.json"
    if results_file.exists():
        with open(results_file) as f:
            results = json.load(f)
        
        # Show model name
        st.markdown(f"**Model:** `{model_name}`")
        
        # Metric cards
        numeric_results = {k: v for k, v in results.items() if isinstance(v, (int, float))}
        
        if numeric_results:
            mcols = st.columns(min(len(numeric_results), 5))
            for idx, (k, v) in enumerate(numeric_results.items()):
                with mcols[idx % len(mcols)]:
                    label = k.replace("_", " ").title()
                    
                    # Add quality indicator
                    if task_type == "classification":
                        if k in ("accuracy", "f1", "precision", "recall"):
                            if v >= 0.90:
                                quality = "🟢 Excellent"
                            elif v >= 0.75:
                                quality = "🟡 Good"
                            elif v >= 0.60:
                                quality = "🟠 Fair"
                            else:
                                quality = "🔴 Needs work"
                            st.metric(label, f"{v:.4f}", help=quality)
                        else:
                            st.metric(label, f"{v:.4f}")
                    else:
                        if k == "r2":
                            if v >= 0.80:
                                quality = "🟢 Excellent"
                            elif v >= 0.60:
                                quality = "🟡 Good"
                            else:
                                quality = "🟠 Fair"
                            st.metric(label, f"{v:.4f}", help=quality)
                        else:
                            st.metric(label, f"{v:.4f}")
            
            # Quality summary
            if task_type == "classification" and "accuracy" in numeric_results:
                acc = numeric_results["accuracy"]
                if acc >= 0.90:
                    st.success("🎉 **Excellent!** Your model is performing very well.")
                elif acc >= 0.75:
                    st.info("👍 **Good!** Your model is reasonably accurate. You might improve it by trying a different model or adding more data.")
                elif acc >= 0.60:
                    st.warning("⚠️ **Fair.** Consider trying a more powerful model (like XGBoost or GradientBoosting) or checking your data quality.")
                else:
                    st.error("🔧 **Needs improvement.** The model is struggling. Try a different model, more data, or check if the target column is correct.")
    
    # --- Plots ---
    plot_cols = st.columns(2)
    
    cm_path = exp / "confusion_matrix.png"
    if cm_path.exists():
        with plot_cols[0]:
            st.markdown("**Confusion Matrix**")
            help_text(
                "The diagonal (top-left to bottom-right) shows <b>correct</b> predictions. "
                "Off-diagonal cells show mistakes. More blue on the diagonal = better!"
            )
            st.image(str(cm_path), width=450)
    
    curves_path = exp / "training_curves.png"
    if curves_path.exists():
        with plot_cols[1]:
            st.markdown("**Training Curves**")
            help_text(
                "Shows how the model improved during training. "
                "Loss going <b>down</b> = learning. Accuracy going <b>up</b> = getting better. "
                "If the lines diverge (train good, val bad), the model may be 'memorizing' instead of learning."
            )
            st.image(str(curves_path), width=450)
    
    # --- Config used ---
    if config_file.exists():
        with st.expander("📄 Configuration Used", expanded=False):
            with open(config_file) as f:
                st.code(f.read(), language="yaml")
    
    # --- Files ---
    with st.expander("📦 Output Files", expanded=False):
        files = list(exp.glob("*"))
        for f in files:
            size_kb = f.stat().st_size / 1024
            if size_kb > 1024:
                size_str = f"{size_kb/1024:.1f} MB"
            else:
                size_str = f"{size_kb:.1f} KB"
            st.text(f"  {f.name}  ({size_str})")
    
    section_divider()

# =====================================================================
# Tips section
# =====================================================================
st.markdown("### 💡 Tips for Better Results")

tip_cols = st.columns(3)
with tip_cols[0]:
    info_card(
        "📊 More Data = Better",
        "The more examples your model can learn from, the better it will perform. "
        "Try to have at least 100 examples per category."
    )
with tip_cols[1]:
    info_card(
        "🔄 Try Different Models",
        "Different models work better for different data. "
        "Train with 2-3 different models and compare them here!"
    )
with tip_cols[2]:
    info_card(
        "🧹 Clean Your Data",
        "Remove errors, fill in missing values, and make sure labels are consistent. "
        "Clean data makes a bigger difference than fancy models!"
    )
