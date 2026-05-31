# Ethical Considerations

## Human-in-the-Loop Design
This system is designed as a **decision support tool**, not an autonomous decision-maker.
Every flagged transaction is intended for human review. The system never autonomously
blocks, freezes, or penalises a cardholder.

## Data Privacy
- Trained on **synthetic data** with statistically realistic properties
- No real cardholder PII (names, card numbers, addresses) is used or stored
- V1–V28 features mirror the anonymised PCA-transformed structure of real fraud datasets

## Bias & Fairness
- The decision threshold is **configurable** by operators to reflect fairness priorities
- Lower thresholds increase recall (catch more fraud) at the cost of more false positives,
  which disproportionately affects legitimate users — operators should tune carefully
- Periodic retraining on representative data is recommended to prevent concept drift

## Misuse Prevention
This tool must not be used to:
- Discriminate based on protected characteristics
- Make automated adverse decisions without human review
- Profile individuals beyond the stated fraud detection purpose

## Transparency
- All predictions include **SHAP explanations** so analysts can verify model reasoning
- Model performance metrics (F1, AUC, confusion matrix) are openly reported
- Limitations of synthetic training data are clearly documented

## Recommended Deployment Safeguards
1. Human analyst reviews all flagged transactions before action
2. Appeal mechanism for customers whose transactions are incorrectly blocked
3. Quarterly model audits for drift and fairness
4. Data minimisation — collect only features necessary for fraud detection

---
*This document follows the principles of the EU AI Act (high-risk AI systems) and
the NIST AI Risk Management Framework.*
