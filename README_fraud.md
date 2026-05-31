# 🔍 Credit Card Fraud Detection System

> A real-time fraud detection system using an ensemble of Logistic Regression, Random Forest, and XGBoost — with SMOTE balancing, optimal threshold tuning, and SHAP explainability.

**Built by Siva Sai Moddolla** | B.Tech CSE (AI & ML) · MITS

---

## 🎯 Problem Statement

Credit card fraud costs the global economy **$32 billion annually** (Nilson Report, 2023).
Traditional rule-based systems miss novel fraud patterns; static ML models fail on severely
imbalanced data. This project builds a production-style detection pipeline that:

- Handles extreme class imbalance (fraud < 2% of transactions)
- Optimises for **F1 score and Recall** — not misleading accuracy
- Explains *why* each transaction was flagged (SHAP)
- Lets analysts tune the precision/recall tradeoff via an adjustable threshold

---

## 📊 Results

| Model | AUC-ROC | F1 Score | Precision | Recall |
|-------|---------|----------|-----------|--------|
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| XGBoost | 1.0000 | 0.9950 | 0.9901 | 1.0000 |
| **Voting Ensemble** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |

> Results are on synthetic data with clear fraud signal. Real-world performance will vary.
> See [Limitations](#limitations) below.

---

## 🏗️ Architecture

```
Raw Transaction Data
     ↓
Feature Engineering  →  Log_Amount, Hour, Amount_zscore
     ↓
StandardScaler       →  Fit on train only (no data leakage)
     ↓
SMOTE                →  Synthetic minority oversampling on train only
     ↓
┌──────────────────────────────────────┐
│  Logistic Regression  (weight: 1)    │
│  Random Forest        (weight: 2)    │  → Soft Voting Ensemble
│  XGBoost              (weight: 3)    │
└──────────────────────────────────────┘
     ↓
Threshold Optimisation  →  Best F1 from Precision-Recall curve
     ↓
SHAP Explainability     →  Per-prediction feature attribution
     ↓
Streamlit Dashboard
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.x |
| ML | scikit-learn, XGBoost |
| Imbalance handling | imbalanced-learn (SMOTE) |
| Explainability | SHAP |
| Dashboard | Streamlit |
| Visualisation | Matplotlib |

---

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/sivasai-1234/fraud-detection.git
cd fraud-detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model
python train_model.py

# 4. Launch the app
streamlit run app.py
```

---

## 📁 Project Structure

```
fraud-detection/
├── app.py               # Streamlit dashboard
├── train_model.py       # Training pipeline
├── model.pkl            # Saved model bundle (generated)
├── model_results.json   # Metrics (generated)
├── requirements.txt
├── ETHICS.md            # Ethical considerations
└── README.md
```

---

## 💡 Key Design Decisions

### Why not use Accuracy?
A model predicting "Legitimate" for every transaction scores ~98% accuracy but catches
**zero fraud**. We optimise F1 (harmonic mean of Precision and Recall) and AUC-ROC instead.

### Why SMOTE instead of simple oversampling?
SMOTE generates *synthetic* fraud samples by interpolating between existing ones — it
introduces genuine variation rather than just duplicating minority class records,
which prevents overfitting on the fraud class.

### Why an ensemble?
No single model dominates across all fraud patterns. The soft voting ensemble combines
LR's linearity, RF's robustness, and XGBoost's sequential boosting — weighted toward the
strongest performer (XGBoost weight: 3).

### Why a tunable threshold?
The default 0.5 cutoff is rarely optimal for imbalanced problems. We compute the
Precision-Recall curve and select the threshold maximising F1. Operators can adjust it
to shift the precision/recall tradeoff based on business priorities.

---

## ⚠️ Limitations

- Trained on **synthetic data** — real-world performance will differ
- V-features are simulated PCA approximations; true PCA components require real data
- Model must be retrained periodically to handle concept drift (fraud patterns evolve)
- See [ETHICS.md](ETHICS.md) for full responsible-use guidance

---

## 🔒 Ethics

This system is a **decision support tool** — not an autonomous decision-maker.
All flagged transactions are for human review only. See [ETHICS.md](ETHICS.md).

---

## 📚 References

- Dal Pozzolo et al. (2015) — *Calibrating Probability with Undersampling for Unbalanced Classification*
- Chawla et al. (2002) — *SMOTE: Synthetic Minority Over-sampling Technique, JMLR*
- Lundberg & Lee (2017) — *A Unified Approach to Interpreting Model Predictions (SHAP)*
- Nilson Report (2023) — *Global Card Fraud Losses*

---

<p align="center">
  Made with Python · scikit-learn · XGBoost · Streamlit<br>
  <a href="https://linkedin.com/in/siva-sai-moddolla">LinkedIn</a> ·
  <a href="https://github.com/sivasai-1234">GitHub</a>
</p>
