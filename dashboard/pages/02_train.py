"""
Train Page — One-Click Training
=================================
Beginner-friendly training launcher with clear status feedback.
"""

import streamlit as st
import subprocess
import sys
import json
import yaml
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from components.styles import (
    inject_styles, page_header, help_text, step_badge,
    section_divider, info_card, stat_card,
)

st.set_page_config(page_title="Train | ML Pipeline", page_icon="🚀", layout="wide")
inject_styles()

page_header(
    "🚀 Train Your Model",
    "Select a config file and click one button to start training. "
    "The pipeline handles everything automatically!"
)

# --- Find available configs ---
configs_dir = Path(__file__).parent.parent.parent / "configs"
config_files = []
if configs_dir.exists():
    config_files = sorted(configs_dir.glob("*.yaml"))

if not config_files:
    st.warning(
        "⚠️ No config files found! Go to the **Configure** page first "
        "to create your training setup."
    )
    st.stop()

# =====================================================================
# STEP 1: Select config
# =====================================================================
step_badge(1, "Select Your Configuration")

help_text(
    "Pick the config file you created on the Configure page. "
    "You can preview it below to make sure everything looks right."
)

selected_config = st.selectbox(
    "Config File:",
    config_files,
    format_func=lambda x: x.name,
    help="These are saved in the configs/ folder"
)

# Show a friendly summary of the config
if selected_config:
    try:
        with open(selected_config) as f:
            config_data = yaml.safe_load(f)
        
        # Friendly summary
        project = config_data.get("project", {})
        model = config_data.get("model", {})
        data = config_data.get("data", {})
        
        summary_cols = st.columns(4)
        with summary_cols[0]:
            stat_card(project.get("data_type", "?").title(), "Data Type")
        with summary_cols[1]:
            stat_card(project.get("task", "?").title(), "Task")
        with summary_cols[2]:
            stat_card(model.get("name", "?"), "Model")
        with summary_cols[3]:
            stat_card(
                Path(data.get("train_path", "?")).name,
                "Dataset"
            )
        
        with st.expander("📄 Full Config Preview", expanded=False):
            with open(selected_config) as f:
                st.code(f.read(), language="yaml")
    except Exception:
        with st.expander("📄 Config Preview", expanded=True):
            with open(selected_config) as f:
                st.code(f.read(), language="yaml")

section_divider()

# =====================================================================
# STEP 2: Train!
# =====================================================================
step_badge(2, "Start Training")

help_text(
    "Click the button below to start training. The pipeline will:<br>"
    "1. Load your data<br>"
    "2. Prepare it for the model<br>"
    "3. Train the AI model<br>"
    "4. Test how well it learned<br>"
    "5. Save the results and model<br><br>"
    "⏱️ <b>Time estimate:</b> Spreadsheet models take seconds. "
    "Image/text models can take minutes to hours depending on dataset size."
)

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    run_button = st.button(
        "▶️  START TRAINING",
        type="primary",
        use_container_width=True,
    )

if run_button:
    section_divider()
    st.markdown("### 📺 Training Progress")
    
    project_root = Path(__file__).parent.parent.parent
    run_script = project_root / "run.py"
    
    progress_bar = st.progress(0, text="Starting pipeline...")
    status_placeholder = st.empty()
    
    with st.spinner("🔄 Training in progress — please wait..."):
        try:
            progress_bar.progress(10, text="Loading data and preparing model...")
            
            result = subprocess.run(
                [sys.executable, str(run_script), "--config", str(selected_config)],
                capture_output=True,
                text=True,
                cwd=str(project_root),
                timeout=3600,
                env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"},
            )
            
            if result.returncode == 0:
                progress_bar.progress(100, text="Training complete!")
                
                # Parse results from output
                st.markdown("""
                <div class="success-card">
                    <h4>✅ Training Completed Successfully!</h4>
                    <p>Your model has been trained and saved. Check the Results page for detailed analysis.</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Try to show the results
                try:
                    proj_name = config_data.get("project", {}).get("name", "")
                    results_file = project_root / "outputs" / proj_name / "evaluation_results.json"
                    if results_file.exists():
                        with open(results_file) as f:
                            eval_results = json.load(f)
                        
                        st.markdown("### 📊 Quick Results")
                        
                        help_text(
                            "Here's a quick summary of how your model performed. "
                            "Go to the <b>Results</b> page for full details and charts."
                        )
                        
                        mcols = st.columns(min(len(eval_results), 4))
                        idx = 0
                        for k, v in eval_results.items():
                            if isinstance(v, (int, float)):
                                with mcols[idx % len(mcols)]:
                                    # Add context for common metrics
                                    label = k.replace("_", " ").title()
                                    if k == "accuracy":
                                        label = f"Accuracy ({v*100:.1f}%)"
                                    st.metric(label, f"{v:.4f}")
                                idx += 1
                        
                        # Explain what the metrics mean
                        task_type = config_data.get("project", {}).get("task", "classification")
                        if task_type == "classification":
                            with st.expander("❓ What do these numbers mean?", expanded=False):
                                st.markdown("""
                                | Metric | What it means | Good values |
                                |--------|--------------|-------------|
                                | **Accuracy** | % of predictions that were correct | > 0.80 is good |
                                | **F1** | Balance between precision and recall | > 0.75 is good |
                                | **Precision** | When it says "yes", how often is it right? | > 0.75 is good |
                                | **Recall** | Of all actual "yes" cases, how many did it find? | > 0.75 is good |
                                
                                **In simple terms:** Higher numbers = better model. 1.0 is perfect, 0.5 is random guessing.
                                """)
                        else:
                            with st.expander("❓ What do these numbers mean?", expanded=False):
                                st.markdown("""
                                | Metric | What it means | Good values |
                                |--------|--------------|-------------|
                                | **R²** | How much of the variation the model explains | > 0.70 is good |
                                | **MAE** | Average error (in original units) | Lower is better |
                                | **RMSE** | Average error (penalizes big mistakes more) | Lower is better |
                                
                                **In simple terms:** R² closer to 1.0 = better. MAE/RMSE closer to 0 = better.
                                """)
                    
                    # Show confusion matrix if it exists
                    cm_path = project_root / "outputs" / proj_name / "confusion_matrix.png"
                    if cm_path.exists():
                        st.markdown("### 📈 Confusion Matrix")
                        help_text(
                            "This chart shows where the model got things right (diagonal) "
                            "and where it made mistakes (off-diagonal). "
                            "Darker blue = more predictions in that cell."
                        )
                        st.image(str(cm_path), width=500)
                
                except Exception:
                    pass
                
                with st.expander("📋 Full Training Log", expanded=False):
                    st.code(result.stdout, language="text")
                    if result.stderr:
                        st.code(result.stderr, language="text")
            else:
                progress_bar.progress(100, text="Training failed")
                st.error("❌ Training failed! See the error details below.")
                
                # Try to give a helpful error message
                error_text = result.stderr or result.stdout
                if "FileNotFoundError" in error_text:
                    st.warning(
                        "💡 **The data file was not found.** Check that the file path "
                        "in your config is correct and the file exists."
                    )
                elif "KeyError" in error_text:
                    st.warning(
                        "💡 **A column name was not found.** Check that the target/text column "
                        "names in your config match the actual column names in your CSV."
                    )
                
                with st.expander("🔍 Error Details", expanded=True):
                    st.code(error_text, language="text")
                
        except subprocess.TimeoutExpired:
            progress_bar.progress(100, text="Timed out")
            st.error("⏰ Training took too long (over 1 hour). Try a smaller dataset or simpler model.")
        except Exception as e:
            progress_bar.progress(100, text="Error")
            st.error(f"Something went wrong: {e}")

section_divider()

# =====================================================================
# Recent outputs
# =====================================================================
st.markdown("### 📁 Past Training Runs")

help_text(
    "Here are your previous training runs. Click on any to see the results."
)

outputs_dir = Path(__file__).parent.parent.parent / "outputs"
if outputs_dir.exists():
    experiments = sorted(
        [d for d in outputs_dir.iterdir() if d.is_dir()],
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    )
    
    if experiments:
        for exp in experiments[:5]:
            results_file = exp / "evaluation_results.json"
            timestamp = datetime.fromtimestamp(exp.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            
            if results_file.exists():
                with open(results_file) as f:
                    results = json.load(f)
                
                # Build a one-line summary
                metrics_str = " | ".join(
                    f"{k}: {v:.4f}" for k, v in results.items()
                    if isinstance(v, (int, float))
                )
                
                with st.expander(f"📊 {exp.name}  —  {timestamp}  —  {metrics_str}"):
                    mcols = st.columns(4)
                    idx = 0
                    for k, v in results.items():
                        if isinstance(v, (int, float)):
                            with mcols[idx % 4]:
                                st.metric(k.replace("_", " ").title(), f"{v:.4f}")
                            idx += 1
                    
                    # Show plots
                    for img_name in ["confusion_matrix.png", "training_curves.png"]:
                        img_path = exp / img_name
                        if img_path.exists():
                            st.image(str(img_path), caption=img_name.replace("_", " ").title().replace(".Png", ""), width=450)
            else:
                st.text(f"📁 {exp.name} — {timestamp}")
    else:
        st.info("No training runs yet. Train your first model above!")
else:
    st.info("No training runs yet. Train your first model above!")
