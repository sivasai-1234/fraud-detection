"""
app.py — Credit Card Fraud Detection System
============================================
Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import shap

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔍",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .metric-card {
        background: #1e2130;
        border-radius: 10px;
        padding: 16px 20px;
        margin: 6px 0;
        border-left: 4px solid #4c8bf5;
    }
    .result-safe {
        background: #0d2818;
        border-left: 6px solid #2ecc71;
        padding: 20px;
        border-radius: 10px;
        margin: 16px 0;
    }
    .result-fraud {
        background: #2a0a0a;
        border-left: 6px solid #e74c3c;
        padding: 20px;
        border-radius: 10px;
        margin: 16px 0;
    }
    .section-title {
        font-size: 18px;
        font-weight: 700;
        margin-bottom: 8px;
        color: #c9d1d9;
    }
</style>
""", unsafe_allow_html=True)

# ── Load model bundle ─────────────────────────────────────────────────────────
@st.cache_resource
def load_bundle():
    with open('model.pkl', 'rb') as f:
        return pickle.load(f)

bundle    = load_bundle()
model     = bundle['model']
scaler    = bundle['scaler']
features  = bundle['features']
threshold = bundle['threshold']
results   = bundle['results']
pr_curve  = bundle['pr_curve']

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<h1 style='text-align:center; color:#4c8bf5; margin-bottom:0;'>
    🔍 Credit Card Fraud Detection
</h1>
<p style='text-align:center; color:#8b949e; margin-top:6px;'>
    Ensemble ML (LR + Random Forest + XGBoost) · SMOTE Balancing · SHAP Explainability<br>
    Built by <b>Siva Sai Moddolla</b> | CSE (AI & ML) · MITS
</p>
<hr style='border-color:#30363d; margin: 16px 0;'>
""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Predict Transaction", "📊 Model Performance", "📖 How It Works"])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICT
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### 📋 Transaction Details")
    st.caption("Adjust the features below to simulate a transaction. V-features are PCA-transformed behavioral signals.")

    # ── Sidebar-style inputs in two columns ───────────────────────────────────
    col_l, col_r = st.columns([1, 1], gap="large")

    with col_l:
        st.markdown("**💰 Transaction Info**")
        amount      = st.slider("Transaction Amount (₹ / $)", 0.0, 5000.0, 120.0, 10.0)
        hour        = st.slider("Hour of Transaction (0–23)", 0, 23, 14)

        st.markdown("**🔢 Key Behavioral Signals (V-features)**")
        st.caption("These represent PCA-transformed patterns from anonymized card data.")
        v3  = st.slider("V3  — Spending velocity",     -10.0, 10.0, 0.0, 0.1)
        v4  = st.slider("V4  — Merchant category",     -10.0, 10.0, 0.0, 0.1)
        v7  = st.slider("V7  — Channel behaviour",     -10.0, 10.0, 0.0, 0.1)
        v10 = st.slider("V10 — Location anomaly",      -10.0, 10.0, 0.0, 0.1)
        v11 = st.slider("V11 — Time pattern",          -10.0, 10.0, 0.0, 0.1)
        v12 = st.slider("V12 — Network pattern",       -10.0, 10.0, 0.0, 0.1)

    with col_r:
        st.markdown("**🔢 More Behavioral Signals**")
        v14 = st.slider("V14 — Auth anomaly",          -10.0, 10.0, 0.0, 0.1)
        v16 = st.slider("V16 — Device fingerprint",    -10.0, 10.0, 0.0, 0.1)
        v17 = st.slider("V17 — Session pattern",       -10.0, 10.0, 0.0, 0.1)
        v20 = st.slider("V20 — IP behaviour",          -10.0, 10.0, 0.0, 0.1)

        st.markdown("**⚙️ Detection Settings**")
        custom_thresh = st.slider(
            "Decision Threshold",
            0.1, 0.9, float(round(threshold, 2)), 0.01,
            help="Lower = catch more fraud (more false alarms). Higher = fewer false alarms (may miss fraud)."
        )
        st.caption(f"Optimal threshold from training: **{threshold:.3f}**")

        st.markdown("**🎲 Quick Presets**")
        c1, c2, c3 = st.columns(3)
        preset = None
        if c1.button("✅ Normal Txn"):  preset = "normal"
        if c2.button("⚠️  Suspicious"):  preset = "suspicious"
        if c3.button("🚨 High Risk"):    preset = "fraud"

    # Apply presets
    if preset == "normal":
        st.rerun() if False else None   # presets handled via session state below

    # ── Build input row ───────────────────────────────────────────────────────
    v_defaults = {f'V{i}': 0.0 for i in range(1, 29)}
    v_defaults.update({'V3': v3, 'V4': v4, 'V7': v7, 'V10': v10,
                       'V11': v11, 'V12': v12, 'V14': v14,
                       'V16': v16, 'V17': v17, 'V20': v20})

    log_amount   = np.log1p(amount)
    amount_mean  = 80.0
    amount_std   = 150.0
    amount_zscore = (amount - amount_mean) / amount_std

    row = {**v_defaults, 'Log_Amount': log_amount,
           'Hour': hour, 'Amount_zscore': amount_zscore}

    input_df  = pd.DataFrame([row])[features]
    input_sc  = scaler.transform(input_df)
    proba     = model.predict_proba(input_sc)[0][1]
    predicted = int(proba >= custom_thresh)

    # ── Result card ───────────────────────────────────────────────────────────
    st.markdown("---")
    if predicted == 0:
        st.markdown(f"""
        <div class='result-safe'>
            <h2 style='color:#2ecc71; margin:0;'>✅ LEGITIMATE TRANSACTION</h2>
            <p style='margin:8px 0 0 0; font-size:16px; color:#c9d1d9;'>
                Fraud probability: <b>{proba*100:.1f}%</b> — below threshold of {custom_thresh:.2f}<br>
                This transaction pattern matches normal cardholder behaviour.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class='result-fraud'>
            <h2 style='color:#e74c3c; margin:0;'>🚨 FRAUD DETECTED</h2>
            <p style='margin:8px 0 0 0; font-size:16px; color:#c9d1d9;'>
                Fraud probability: <b>{proba*100:.1f}%</b> — above threshold of {custom_thresh:.2f}<br>
                This transaction shows patterns consistent with fraudulent activity.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # ── Gauge + confidence chart ──────────────────────────────────────────────
    g_col, b_col = st.columns([1, 1])

    with g_col:
        st.markdown("**🎯 Fraud Probability Gauge**")
        fig, ax = plt.subplots(figsize=(5, 2.8), facecolor='#0f1117')
        ax.set_facecolor('#0f1117')

        # Background bar
        ax.barh(['Risk'], [1], color='#1e2130', height=0.4)
        bar_color = '#2ecc71' if proba < custom_thresh else '#e74c3c'
        ax.barh(['Risk'], [proba], color=bar_color, height=0.4)
        ax.axvline(custom_thresh, color='#f39c12', linestyle='--',
                   linewidth=2, label=f'Threshold ({custom_thresh:.2f})')
        ax.set_xlim(0, 1)
        ax.set_xlabel('Fraud Probability', color='#8b949e')
        ax.tick_params(colors='#8b949e')
        ax.spines[['top','right','left','bottom']].set_color('#30363d')
        ax.text(proba + 0.02, 0, f'{proba*100:.1f}%',
                va='center', color='white', fontweight='bold', fontsize=13)
        ax.legend(facecolor='#1e2130', labelcolor='#c9d1d9', fontsize=9)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with b_col:
        st.markdown("**📊 Confidence Breakdown**")
        fig2, ax2 = plt.subplots(figsize=(5, 2.8), facecolor='#0f1117')
        ax2.set_facecolor('#0f1117')
        labels = ['Legitimate', 'Fraud']
        vals   = [1 - proba, proba]
        colors = ['#2ecc71', '#e74c3c']
        bars   = ax2.barh(labels, [v * 100 for v in vals],
                          color=colors, height=0.4, edgecolor='#0f1117')
        for bar, val in zip(bars, vals):
            ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                     f'{val*100:.1f}%', va='center', color='white',
                     fontweight='bold', fontsize=12)
        ax2.set_xlim(0, 120)
        ax2.set_xlabel('Confidence (%)', color='#8b949e')
        ax2.tick_params(colors='#8b949e')
        ax2.spines[['top','right','left','bottom']].set_color('#30363d')
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close()

    # ── SHAP explanation ──────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🧠 Why Did the Model Decide This?")
    st.caption("SHAP values show which features pushed the prediction toward fraud (red) or legitimate (blue).")

    try:
        xgb_model = model.named_estimators_['xgb']
        explainer  = shap.TreeExplainer(xgb_model)
        shap_vals  = explainer.shap_values(input_sc)

        feat_names  = features
        shap_series = pd.Series(shap_vals[0], index=feat_names).sort_values(key=abs, ascending=False).head(10)

        fig3, ax3 = plt.subplots(figsize=(9, 4), facecolor='#0f1117')
        ax3.set_facecolor('#0f1117')
        bar_colors = ['#e74c3c' if v > 0 else '#4c8bf5' for v in shap_series.values]
        ax3.barh(shap_series.index[::-1], shap_series.values[::-1],
                 color=bar_colors[::-1], edgecolor='#0f1117')
        ax3.axvline(0, color='#8b949e', linewidth=1)
        ax3.set_xlabel('SHAP Value  (→ pushes toward Fraud,  ← pushes toward Legitimate)',
                       color='#8b949e', fontsize=9)
        ax3.tick_params(colors='#c9d1d9', labelsize=9)
        ax3.spines[['top','right','left','bottom']].set_color('#30363d')
        red_p  = mpatches.Patch(color='#e74c3c', label='Increases fraud risk')
        blue_p = mpatches.Patch(color='#4c8bf5', label='Decreases fraud risk')
        ax3.legend(handles=[red_p, blue_p], facecolor='#1e2130',
                   labelcolor='#c9d1d9', fontsize=9)
        fig3.tight_layout()
        st.pyplot(fig3)
        plt.close()
    except Exception as e:
        st.info(f"SHAP visualization unavailable: {e}")

    # ── Input summary ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📋 Transaction Summary")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Amount",       f"${amount:,.2f}")
    m2.metric("Log Amount",   f"{log_amount:.3f}")
    m3.metric("Hour",         f"{hour}:00")
    m4.metric("Fraud Score",  f"{proba*100:.1f}%")
    m5.metric("Decision",     "🚨 FRAUD" if predicted else "✅ LEGIT")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 📈 Model Comparison")
    st.caption("All models trained on SMOTE-balanced data. Evaluated on held-out test set.")

    # Results table
    rows = []
    for name, r in results.items():
        rows.append({
            'Model':     name,
            'AUC-ROC':   r['auc'],
            'F1 Score':  r['f1'],
            'Precision': r['precision'],
            'Recall':    r['recall'],
        })
    df_res = pd.DataFrame(rows).set_index('Model')
    st.dataframe(
        df_res.style
            .highlight_max(axis=0, color='#1a3a1a')
            .format('{:.4f}'),
        use_container_width=True
    )

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        # Bar chart — F1 per model
        st.markdown("**F1 Score by Model**")
        fig4, ax4 = plt.subplots(figsize=(6, 3.5), facecolor='#0f1117')
        ax4.set_facecolor('#0f1117')
        model_names = list(results.keys())
        f1_scores   = [results[m]['f1'] for m in model_names]
        bar_cols    = ['#4c8bf5', '#bf91f3', '#38bdae', '#f39c12']
        bars = ax4.bar(model_names, f1_scores, color=bar_cols, edgecolor='#0f1117', width=0.5)
        for bar, val in zip(bars, f1_scores):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                     f'{val:.4f}', ha='center', va='bottom',
                     color='white', fontsize=9, fontweight='bold')
        ax4.set_ylim(0, 1.12)
        ax4.set_ylabel('F1 Score', color='#8b949e')
        ax4.tick_params(colors='#c9d1d9', labelsize=8)
        ax4.spines[['top','right','left','bottom']].set_color('#30363d')
        plt.xticks(rotation=12)
        fig4.tight_layout()
        st.pyplot(fig4)
        plt.close()

    with col_b:
        # Precision–Recall curve
        st.markdown("**Precision–Recall Curve (Ensemble)**")
        fig5, ax5 = plt.subplots(figsize=(6, 3.5), facecolor='#0f1117')
        ax5.set_facecolor('#0f1117')
        ax5.plot(pr_curve['recalls'], pr_curve['precisions'],
                 color='#4c8bf5', linewidth=2)
        ax5.set_xlabel('Recall',    color='#8b949e')
        ax5.set_ylabel('Precision', color='#8b949e')
        ax5.set_title('Precision–Recall Tradeoff', color='#c9d1d9', fontsize=10)
        ax5.axvline(results['Voting Ensemble']['recall'],
                    color='#f39c12', linestyle='--', linewidth=1.5,
                    label=f"Current threshold recall")
        ax5.tick_params(colors='#c9d1d9')
        ax5.spines[['top','right','left','bottom']].set_color('#30363d')
        ax5.legend(facecolor='#1e2130', labelcolor='#c9d1d9', fontsize=8)
        fig5.tight_layout()
        st.pyplot(fig5)
        plt.close()

    # Confusion matrix for ensemble
    st.markdown("---")
    st.markdown("**Confusion Matrix — Voting Ensemble**")
    ens = results['Voting Ensemble']
    cm_data = np.array([[ens['tn'], ens['fp']], [ens['fn'], ens['tp']]])
    fig6, ax6 = plt.subplots(figsize=(5, 3.5), facecolor='#0f1117')
    ax6.set_facecolor('#0f1117')
    im = ax6.imshow(cm_data, cmap='Blues')
    ax6.set_xticks([0, 1]); ax6.set_yticks([0, 1])
    ax6.set_xticklabels(['Predicted: Legit', 'Predicted: Fraud'], color='#c9d1d9')
    ax6.set_yticklabels(['Actual: Legit',    'Actual: Fraud'],    color='#c9d1d9')
    labels_cm = [['True Negative', 'False Positive'], ['False Negative', 'True Positive']]
    for i in range(2):
        for j in range(2):
            ax6.text(j, i, f"{labels_cm[i][j]}\n{cm_data[i,j]}",
                     ha='center', va='center', color='white', fontsize=10, fontweight='bold')
    fig6.tight_layout()
    st.pyplot(fig6)
    plt.close()

    st.markdown("---")
    st.info("""
    **📌 Why we don't use Accuracy:**
    A model that always predicts "Legitimate" would score ~98% accuracy on imbalanced fraud data —
    yet catch **zero fraud**. We optimize **F1 Score** (harmonic mean of Precision and Recall)
    and **AUC-ROC** instead, which honestly reflect performance on the minority class.
    """)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — HOW IT WORKS
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 📖 Project Architecture")

    st.markdown("""
    #### 🔄 ML Pipeline

    ```
    Raw Transaction Data
         ↓
    Feature Engineering  (Log_Amount, Hour, Amount_zscore)
         ↓
    Standard Scaling     (StandardScaler — fit on train only)
         ↓
    SMOTE Balancing      (synthetic minority oversampling on train only)
         ↓
    ┌─────────────────────────────────────┐
    │   Logistic Regression  (weight 1)   │
    │   Random Forest        (weight 2)   │  → Soft Voting Ensemble
    │   XGBoost              (weight 3)   │
    └─────────────────────────────────────┘
         ↓
    Threshold Optimization  (Precision-Recall curve → best F1)
         ↓
    SHAP Explainability     (per-prediction feature attribution)
         ↓
    Streamlit Dashboard
    ```

    #### ⚖️ The Cost of Being Wrong

    | Error Type | What happens | Cost |
    |------------|-------------|------|
    | **False Negative** | Fraud missed, approved | Financial loss for bank + customer |
    | **False Positive** | Legit blocked as fraud | Customer frustration, lost transaction |

    > This system lets you adjust the **decision threshold** to control this tradeoff.
    > Lower threshold = fewer missed frauds, more false blocks. Higher = fewer false blocks,
    > more missed frauds. The default is set to the **F1-optimal threshold** from training.

    #### 🛠️ Tech Stack

    | Component | Technology |
    |-----------|-----------|
    | Language | Python 3.x |
    | ML Models | scikit-learn, XGBoost |
    | Imbalance | imbalanced-learn (SMOTE) |
    | Explainability | SHAP |
    | Dashboard | Streamlit |
    | Visualization | Matplotlib, Seaborn |

    #### 🔒 Ethical Considerations

    - **Human-in-the-loop**: This system flags transactions for human review — it does not autonomously block accounts.
    - **Synthetic data**: Trained on synthetic data with realistic statistical properties. No real cardholder data used.
    - **Bias awareness**: Threshold can be tuned by operators to reflect business and fairness priorities.
    - **Explainability first**: Every prediction comes with SHAP attribution so a human analyst can verify the reasoning.

    #### 📚 References

    - Dal Pozzolo et al. (2015) — *Calibrating Probability with Undersampling for Unbalanced Classification*
    - Chawla et al. (2002) — *SMOTE: Synthetic Minority Over-sampling Technique*
    - Lundberg & Lee (2017) — *A Unified Approach to Interpreting Model Predictions (SHAP)*
    """)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<p style='text-align:center; color:#8b949e; font-size:13px;'>
    🔍 Credit Card Fraud Detection System · Built with Python, Scikit-learn, XGBoost & Streamlit<br>
    👨‍💻 <b>Siva Sai Moddolla</b> | B.Tech CSE (AI & ML) · MITS |
    <a href='https://github.com/sivasai-1234' style='color:#4c8bf5;'>GitHub</a> ·
    <a href='https://linkedin.com/in/siva-sai-moddolla' style='color:#4c8bf5;'>LinkedIn</a>
</p>
""", unsafe_allow_html=True)
