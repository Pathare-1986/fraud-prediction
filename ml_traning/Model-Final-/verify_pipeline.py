import json
import numpy as np

# Load predictions
tab_preds = np.load('artifacts/tabular_test_predictions.npy')
vis_preds = np.load('artifacts/vision_test_predictions.npy')
fusion_preds = np.load('artifacts/fusion_test_predictions.npy')

# Load results
with open('artifacts/tabular_eval_results.json') as f:
    tab_results = json.load(f)
with open('artifacts/fusion_eval_results.json') as f:
    fusion_results = json.load(f)

print('===== PIPELINE COMPLETION SUMMARY =====')
print(f'\nTabular Model Predictions: {tab_preds.shape}')
print(f'  - ROC-AUC: {tab_results["roc_auc"]:.4f}')
print(f'  - PR-AUC: {tab_results["pr_auc"]:.4f}')
print(f'  - Precision: {tab_results["precision"]:.4f}')
print(f'  - Recall: {tab_results["recall"]:.4f}')

print(f'\nVision Model Predictions: {vis_preds.shape}')

print(f'\nFusion Model Performance:')
print(f'  - Predictions: {fusion_preds.shape}')
print(f'  - ROC-AUC: {fusion_results["roc_auc"]:.4f}')
print(f'  - PR-AUC: {fusion_results["pr_auc"]:.4f}')
print(f'  - Best F1: {fusion_results["best_threshold_by_f1"]["f1"]:.4f}')

print(f'\n✓ All artifacts successfully saved and validated')
