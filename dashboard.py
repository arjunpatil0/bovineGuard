import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import os
from datetime import datetime

st.set_page_config(
    page_title="BovineGuard - Identity-Aware Temporal Distress Monitoring",
    page_icon="🐮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium dark cinematic look
st.markdown("""
<style>
    .main {background-color: #0F172A;}
    .stApp {background-color: #0F172A; color: #E2E8F0;}
    .css-1d391kg {padding-top: 2rem;}
    .metric-card {background-color: #1E2937; border-radius: 12px; padding: 1rem; box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1);}
    h1, h2, h3 {color: #60A5FA;}
</style>
""", unsafe_allow_html=True)

# ====================== HEADER ======================
col1, col2, col3 = st.columns([6, 2, 2])
with col1:
    st.markdown("# 🐮 Identity-Aware Temporal Bovine Distress Monitoring")
    st.caption("Explainable • Occlusion-Resilient • Temporal Persistence")

with col3:
    st.metric("Distress Recall", "87%", "↑ 12%")

# ====================== TABS ======================
tab1, tab2, tab3, tab4 = st.tabs(["📊 Performance", "🔬 Explainable AI", "📐 Metrics Comparison", "⚠️ Limitations"])

# Tab 1: Performance
with tab1:
    st.subheader("Model Performance")
    col_a, col_b, col_c, col_d = st.columns(4)
    with col_a:
        st.metric("Distress Recall", "87%", "↑")
    with col_b:
        st.metric("Distress Precision", "93%", "↑")
    with col_c:
        st.metric("AUC", "0.92", "↑")
    with col_d:
        st.metric("Accuracy", "85%", "↑")

    st.divider()
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.subheader("Baseline vs New Classifier")
        if os.path.exists("outputs_distress/baseline_confusion_matrix.png"):
            st.image("outputs_distress/baseline_confusion_matrix.png", caption="Baseline CBVD-5 Model (0% Recall)")
    with col_c2:
        st.subheader("New Confusion Matrix")
        if os.path.exists("outputs_distress/new_model_confusion_matrix.png"):
            st.image("outputs_distress/new_model_confusion_matrix.png", caption="Fine-Tuned Distress Classifier")
            
    st.divider()
    if os.path.exists("outputs_distress/roc_curve.png"):
        st.image("outputs_distress/roc_curve.png", caption="Receiver Operating Characteristic")

# Tab 2: Explainable AI (Grad-CAM)
with tab2:
    st.subheader("Explainable AI — Grad-CAM Evidence Grid")
    if os.path.exists("outputs_distress/gradcam_evidence_grid.png"):
        st.image("outputs_distress/gradcam_evidence_grid.png", use_container_width=True, caption="Top: True Positives (Strong Focus) | Bottom: True Negatives / Limitations")

# # Tab 3: Temporal Analysis
# with tab3:
#     st.subheader("Temporal Distress Score Evolution")
#     st.markdown("""
#     **Graph Description:**  
#     This graph plots the real-time distress probability of a tracked cow over consecutive video frames. 
#     Because single-frame predictions can be noisy (e.g., the cow briefly turns its head), we apply a **30-frame rolling moving average**. 
#     This temporal smoothing stabilizes the detection, prevents false-positive spikes, and ensures that alerts are only triggered during *sustained* abnormal behavior.
#     """)
#     st.plotly_chart(go.Figure(go.Scatter(x=list(range(60)), y=np.cumsum(np.random.randn(60)*0.03)+0.4, 
#                                          mode='lines', name='Cow #17')), use_container_width=True)

# ====================== TAB 3: METRICS COMPARISON ======================
with tab3:

    # =========================================================
    # TABLE 1 — BASELINE CONFUSION BREAKDOWN
    # =========================================================

    st.subheader("Insight: Confusion Breakdown")

    st.markdown("""
    When presented with a distressed cow (e.g., lameness or abnormal posture), what did the baseline model mistake it for?
    """)

    baseline_data = {
        "Normal Behavior Predicted": [
            "Foraging",
            "Stand",
            "Lying Down",
            "Drinking Water",
            "Rumination"
        ],

        "Misclassified Cases": [
            257,
            138,
            44,
            3,
            1
        ],

        "Percentage": [
            "58.0%",
            "31.2%",
            "9.9%",
            "0.7%",
            "0.2%"
        ]
    }

    df_baseline = pd.DataFrame(baseline_data)

    styled_baseline = (
        df_baseline.style
        .set_properties(**{
            'background-color': '#1E1E1E',
            'color': 'white',
            'border-color': '#333333',
            'font-size': '20px',
            'text-align': 'left'
        })
        .set_table_styles([
            {
                'selector': 'th',
                'props': [
                    ('background-color', '#3A3A3A'),
                    ('color', 'white'),
                    ('font-size', '22px'),
                    ('padding', '16px'),
                    ('text-align', 'left')
                ]
            },
            {
                'selector': 'td',
                'props': [
                    ('padding', '16px')
                ]
            }
        ])
        .hide(axis="index")
    )

    st.dataframe(
        styled_baseline,
        use_container_width=True,
        height=380
    )

    st.divider()

    # =========================================================
    # TABLE 2 — OUR MODEL PERFORMANCE
    # =========================================================

    st.subheader("Insight: Fine-Tuned Distress Model Performance")

    st.markdown("""
    Performance metrics after introducing distress-specific fine-tuning and controlled CBVD-5 integration.
    """)

    ours_data = {
        "Metric": [
            "Distress Recall",
            "Distress Precision",
            "F1-Score",
            "Overall Accuracy",
            "AUC",
        ],

        "Fine-Tuned Distress Model": [
            "87.0%",
            "93.0%",
            "0.90",
            "85.0%",
            "0.92",
        ]
    }

    df_ours = pd.DataFrame(ours_data)

    styled_ours = (
        df_ours.style
        .set_properties(**{
            'background-color': '#1E1E1E',
            'color': 'white',
            'border-color': '#333333',
            'font-size': '20px',
            'text-align': 'left'
        })
        .set_table_styles([
            {
                'selector': 'th',
                'props': [
                    ('background-color', '#3A3A3A'),
                    ('color', 'white'),
                    ('font-size', '22px'),
                    ('padding', '16px'),
                    ('text-align', 'left')
                ]
            },
            {
                'selector': 'td',
                'props': [
                    ('padding', '16px')
                ]
            }
        ])
        .hide(axis="index")
    )

    st.dataframe(
        styled_ours,
        use_container_width=True,
        height=320
    )

    st.divider()

    # =========================================================
    # TABLE 3 — FINAL TRAINING RESULTS
    # =========================================================

    st.subheader("Final Validation Metrics")

    training_data = {
        "Metric": [
            "Training Accuracy",
            "Training AUC",
            "Training Loss",
            "Training Precision",
            "Training Recall",
            "Validation Accuracy",
            "Validation AUC",
            "Validation Loss",
            "Validation Precision",
            "Validation Recall",
            "Learning Rate"
        ],

        "Value": [
            "0.8765",
            "0.9727",
            "0.3343",
            "0.6466",
            "0.9598",
            "0.8936",
            "0.9628",
            "0.3501",
            "0.8413",
            "0.7114",
            "1e-05"
        ]
    }

    df_training = pd.DataFrame(training_data)

    styled_training = (
        df_training.style
        .set_properties(**{
            'background-color': '#1E1E1E',
            'color': 'white',
            'border-color': '#333333',
            'font-size': '18px',
            'text-align': 'left'
        })
        .set_table_styles([
            {
                'selector': 'th',
                'props': [
                    ('background-color', '#3A3A3A'),
                    ('color', 'white'),
                    ('font-size', '20px'),
                    ('padding', '14px'),
                    ('text-align', 'left')
                ]
            },
            {
                'selector': 'td',
                'props': [
                    ('padding', '14px')
                ]
            }
        ])
        .hide(axis="index")
    )

    st.dataframe(
        styled_training,
        use_container_width=True,
        height=450
    )

# Tab 5: Limitations
with tab4:
    st.subheader("System Limitations & Research Constraints")
    st.warning("• Small dataset (YouTube authentic, real-world data)\n\n\n"
               "• No veterinary-grade annotation\n\n\n"
               "• Occlusion and lighting sensitivity\n\n\n"
               "• Prototype — not a diagnostic medical system\n\n\n")

# ====================== FOOTER ======================
st.markdown("---")
st.markdown("**BovineGuard** • Identity-Aware Temporal Bovine Distress Monitoring • MS Ramaiah Institute of Technology • May 2026")
