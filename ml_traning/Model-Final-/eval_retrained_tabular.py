"""
Evaluate retrained tabular model on test set with proper predictions.
"""
import pickle
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, confusion_matrix

# Load preprocessing pipeline
from src.biai_fraud.preprocessing.pipeline import FraudPreprocessor

# Load dataset
df = pd.read_csv('tabular_dataset.csv')
df_clean = df[df['Age'] != 0].reset_index(drop=True)

# Preprocess
prep = FraudPreprocessor(config_path='src/biai_fraud/config/default.yaml')
X = pd.DataFrame(prep.fit_transform(df_clean))
y = df_clean['FraudFound_P'].astype(int)

# Create test split (last 20%)
test_size = int(len(X) * 0.2)
X_test = X.iloc[-test_size:]
y_test = y.iloc[-test_size:]

print(f"Test set size: {len(X_test)}")
print(f"Fraud cases in test: {y_test.sum()}")

# Load trained model
with open('artifacts/models/xgb_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Get predictions directly from model (should be calibrated)
y_pred_proba = model.predict_proba(X_test)[:, 1]
threshold = 0.06
y_pred = (y_pred_proba >= threshold).astype(int)

# Compute metrics
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_pred_proba)
pr_auc_val = auc(recall_vals, precision_vals)
roc_auc_val = roc_auc_score(y_test, y_pred_proba)

results = {
    'threshold': float(threshold),
    'n_test': len(y_test),
    'roc_auc': float(roc_auc_val),
    'pr_auc': float(pr_auc_val),
    'precision': float(tp / (tp + fp) if (tp + fp) > 0 else 0),
    'recall': float(tp / (tp + fn) if (tp + fn) > 0 else 0),
    'specificity': float(tn / (tn + fp) if (tn + fp) > 0 else 0),
    'f1': float(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0),
    'confusion_matrix': {
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'tp': int(tp)
    }
}

print("\n" + "="*60)
print("RETRAINED TABULAR MODEL - TEST SET EVALUATION")
print("="*60)
print(f"ROC-AUC:    {results['roc_auc']:.4f}")
print(f"PR-AUC:     {results['pr_auc']:.4f}")
print(f"Precision:  {results['precision']:.4f}")
print(f"Recall:     {results['recall']:.4f}")
print(f"Specificity: {results['specificity']:.4f}")
print(f"F1-Score:   {results['f1']:.4f}")
print(f"Confusion Matrix:")
print(f"  TN={tn}, FP={fp}, FN={fn}, TP={tp}")

# Save
with open('artifacts/tabular_eval_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("\n✓ Updated artifacts/tabular_eval_results.json")
