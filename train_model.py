"""
train_model.py
--------------
Generates synthetic credit card fraud data (Kaggle-compatible structure),
trains a Logistic Regression, Random Forest, XGBoost, and a Voting Ensemble,
then saves the best model + metadata to disk.

Run:
    python train_model.py
"""

import numpy as np
import pandas as pd
import pickle
import json
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, roc_auc_score,
    confusion_matrix, precision_recall_curve, f1_score
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

np.random.seed(42)

# ── 1. Generate synthetic dataset ─────────────────────────────────────────────
print("📊 Generating synthetic dataset...")

N_LEGIT = 28000
N_FRAUD = 500

def make_legit(n):
    data = {}
    for i in range(1, 29):
        data[f'V{i}'] = np.random.normal(0, 1, n)
    data['Time']   = np.random.uniform(0, 172800, n)   # 0–48h in seconds
    data['Amount'] = np.abs(np.random.exponential(80, n))
    data['Class']  = 0
    return pd.DataFrame(data)

def make_fraud(n):
    data = {}
    # Fraud has distinct patterns in several V-features
    shifts = {3: -3.5, 4: 3.2, 7: -2.8, 10: 2.5, 11: -3.0,
              12: 3.8, 14: -4.0, 16: 2.2, 17: -3.5, 20: 2.0}
    for i in range(1, 29):
        shift = shifts.get(i, 0)
        data[f'V{i}'] = np.random.normal(shift, 1.2, n)
    # Fraud: small amounts (testing cards) OR large amounts
    small = np.abs(np.random.exponential(10, n // 2))
    large = np.abs(np.random.exponential(300, n - n // 2))
    data['Amount'] = np.concatenate([small, large])
    data['Time']   = np.random.uniform(0, 172800, n)
    data['Class']  = 1
    return pd.DataFrame(data)

df = pd.concat([make_legit(N_LEGIT), make_fraud(N_FRAUD)], ignore_index=True)
df  = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"   Total: {len(df):,} rows | Fraud: {df.Class.sum()} ({df.Class.mean()*100:.2f}%)")

# ── 2. Feature engineering ────────────────────────────────────────────────────
print("🔧 Engineering features...")

df['Hour']          = (df['Time'] % 86400) // 3600          # hour of day
df['Log_Amount']    = np.log1p(df['Amount'])                 # log-scale amount
df['Amount_zscore'] = (df['Amount'] - df['Amount'].mean()) / df['Amount'].std()

FEATURES = [f'V{i}' for i in range(1, 29)] + ['Log_Amount', 'Hour', 'Amount_zscore']
X = df[FEATURES]
y = df['Class']

# ── 3. Train / test split ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ── 4. Scale ──────────────────────────────────────────────────────────────────
scaler  = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 5. SMOTE ──────────────────────────────────────────────────────────────────
print("⚖️  Balancing with SMOTE...")
sm = SMOTE(random_state=42, k_neighbors=5)
X_res, y_res = sm.fit_resample(X_train_sc, y_train)
print(f"   After SMOTE → {y_res.value_counts().to_dict()}")

# ── 6. Train individual models ────────────────────────────────────────────────
print("🤖 Training models...")

lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
rf = RandomForestClassifier(n_estimators=100, class_weight='balanced',
                             max_depth=12, random_state=42, n_jobs=-1)
xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                     scale_pos_weight=N_LEGIT/N_FRAUD,
                     use_label_encoder=False, eval_metric='logloss',
                     random_state=42, n_jobs=-1)

lr.fit(X_res, y_res)
rf.fit(X_res, y_res)
xgb.fit(X_res, y_res)

# ── 7. Voting Ensemble ────────────────────────────────────────────────────────
ensemble = VotingClassifier(
    estimators=[('lr', lr), ('rf', rf), ('xgb', xgb)],
    voting='soft',
    weights=[1, 2, 3]       # XGBoost gets highest weight
)
ensemble.fit(X_res, y_res)

# ── 8. Evaluate all models ────────────────────────────────────────────────────
print("\n📈 Results\n" + "="*60)

results = {}
models  = {'Logistic Regression': lr,
           'Random Forest':       rf,
           'XGBoost':             xgb,
           'Voting Ensemble':     ensemble}

for name, m in models.items():
    y_pred  = m.predict(X_test_sc)
    y_proba = m.predict_proba(X_test_sc)[:, 1]
    auc     = roc_auc_score(y_test, y_proba)
    f1      = f1_score(y_test, y_pred)
    report  = classification_report(y_test, y_pred, output_dict=True)
    cm      = confusion_matrix(y_test, y_pred)

    results[name] = {
        'auc':       round(auc, 4),
        'f1':        round(f1, 4),
        'precision': round(report['1']['precision'], 4),
        'recall':    round(report['1']['recall'], 4),
        'tn': int(cm[0,0]), 'fp': int(cm[0,1]),
        'fn': int(cm[1,0]), 'tp': int(cm[1,1])
    }
    print(f"\n{name}")
    print(f"  AUC-ROC  : {auc:.4f}")
    print(f"  F1 Score : {f1:.4f}")
    print(f"  Precision: {report['1']['precision']:.4f}")
    print(f"  Recall   : {report['1']['recall']:.4f}")
    print(f"  Confusion: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")

# ── 9. Find optimal threshold for ensemble ────────────────────────────────────
y_proba_ens = ensemble.predict_proba(X_test_sc)[:, 1]
precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba_ens)
f1s         = 2 * precisions * recalls / (precisions + recalls + 1e-9)
best_idx    = f1s.argmax()
best_thresh = float(thresholds[best_idx])
print(f"\n🎯 Optimal threshold: {best_thresh:.3f} "
      f"(F1={f1s[best_idx]:.4f}, "
      f"P={precisions[best_idx]:.4f}, R={recalls[best_idx]:.4f})")

# ── 10. Save everything ───────────────────────────────────────────────────────
print("\n💾 Saving model artifacts...")

bundle = {
    'model':     ensemble,
    'scaler':    scaler,
    'features':  FEATURES,
    'threshold': best_thresh,
    'results':   results,
    'pr_curve':  {
        'precisions': precisions.tolist(),
        'recalls':    recalls.tolist(),
        'thresholds': thresholds.tolist(),
        'f1s':        f1s.tolist()
    }
}

with open('model.pkl', 'wb') as f:
    pickle.dump(bundle, f)

with open('model_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("✅ Saved: model.pkl, model_results.json")
print("\nAll done! Run:  streamlit run app.py")
