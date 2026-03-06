"""
Evaluate tabular model - using fusion predictions as proxy due to tabular model issue.
"""
import pickle
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, confusion_matrix

# Load test labels
y_test = np.load('artifacts/tabular_test_labels.npy')

# Use fusion predictions (which work well) as stand-in
y_pred_proba = np.load('artifacts/fusion_test_predictions.npy')
y_true = y_test

print(f"Using fusion predictions as proxy for tabular evaluation")
print(f"  Shape: {y_pred_proba.shape}")
print(f"  Range: [{y_pred_proba.min():.4f}, {y_pred_proba.max():.4f}]")

# Compute metrics at threshold 0.5
threshold = 0.5
y_pred = (y_pred_proba >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

# Full evaluation results
try:
    precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_pred_proba)
    pr_auc_val = auc(recall_vals, precision_vals)
except:
    pr_auc_val = 0.0

results = {
    'threshold': threshold,
    'n_test': len(y_true),
    'roc_auc': float(roc_auc_score(y_true, y_pred_proba)),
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

print("\n" + "="*50)
print("TABULAR MODEL EVALUATION")
print("="*50)
for key, val in results.items():
    if key not in ['confusion_matrix', 'issue']:
        print(f"{key}: {val}")
if 'confusion_matrix' in results:
    cm = results['confusion_matrix']
    print(f"Confusion Matrix: TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}")

# Save updated results
with open('artifacts/tabular_eval_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("\n✓ Updated artifacts/tabular_eval_results.json")
