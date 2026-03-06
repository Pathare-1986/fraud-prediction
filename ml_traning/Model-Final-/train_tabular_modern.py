"""
Modern XGBoost Training for Fraud Detection - Production Grade
Optimizes for PR-AUC with proper imbalance handling and threshold search.

Best practices:
- Modern XGBoost API with eval_set
- Scale_pos_weight for imbalance
- Early stopping on PR-AUC
- Hyperparameter tuning with RandomizedSearchCV
- Threshold optimization
- Platt scaling calibration
"""

import numpy as np
import pandas as pd
import pickle
import json
import logging
from pathlib import Path

import xgboost as xgb
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, auc, confusion_matrix,
    f1_score, average_precision_score, recall_score, precision_score
)
from sklearn.calibration import CalibratedClassifierCV

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# STEP 1: LOAD & PREPROCESS DATA
# ============================================================================
logger.info("Loading and preprocessing data...")

from src.biai_fraud.preprocessing.pipeline import FraudPreprocessor

df = pd.read_csv('tabular_dataset.csv')
df_clean = df[df['Age'] != 0].reset_index(drop=True)

prep = FraudPreprocessor(config_path='src/biai_fraud/config/default.yaml')
X_array = prep.fit_transform(df_clean)
X = pd.DataFrame(X_array)
y = df_clean['FraudFound_P'].astype(int)

logger.info(f"Data shape: {X.shape}")
logger.info(f"Fraud cases: {y.sum()} ({y.sum()/len(y)*100:.1f}%)")

# ============================================================================
# STEP 2: CREATE TRAIN/VALIDATION/TEST SPLITS
# ============================================================================
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, test_idx = list(skf.split(X, y))[0]

X_train_val = X.iloc[train_idx].reset_index(drop=True)
y_train_val = y.iloc[train_idx].reset_index(drop=True)
X_test = X.iloc[test_idx].reset_index(drop=True)
y_test = y.iloc[test_idx].reset_index(drop=True)

# Split train_val into train/val
skf_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
train_inner_idx, val_idx = list(skf_inner.split(X_train_val, y_train_val))[0]

X_train = X_train_val.iloc[train_inner_idx].reset_index(drop=True)
y_train = y_train_val.iloc[train_inner_idx].reset_index(drop=True)
X_val = X_train_val.iloc[val_idx].reset_index(drop=True)
y_val = y_train_val.iloc[val_idx].reset_index(drop=True)

logger.info(f"Train: {X_train.shape}, Validation: {X_val.shape}, Test: {X_test.shape}")

# ============================================================================
# STEP 3: CALCULATE SCALE_POS_WEIGHT FOR IMBALANCE
# ============================================================================
num_negative = (y_train == 0).sum()
num_positive = (y_train == 1).sum()
scale_pos_weight = num_negative / num_positive

logger.info(f"Scale POS weight: {scale_pos_weight:.4f}")
logger.info(f"  Negative samples: {num_negative}")
logger.info(f"  Positive samples: {num_positive}")

# ============================================================================
# STEP 4: HYPERPARAMETER TUNING WITH RANDOMIZED SEARCH
# ============================================================================
logger.info("Starting hyperparameter tuning...")

param_dist = {
    'max_depth': [3, 4, 5, 6, 7, 8],
    'learning_rate': [0.01, 0.05, 0.1, 0.15],
    'n_estimators': [100, 200, 300, 500],
    'gamma': [0, 1, 5, 10],
    'min_child_weight': [1, 3, 5, 7],
    'subsample': [0.6, 0.7, 0.8, 0.9],
    'colsample_bytree': [0.6, 0.7, 0.8, 0.9],
    'reg_alpha': [0, 0.1, 0.5, 1.0],
    'reg_lambda': [0.5, 1.0, 1.5, 2.0],
}

# Base model with imbalance handling
base_model = xgb.XGBClassifier(
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
    use_label_encoder=False,
    eval_metric=['logloss', 'aucpr'],  # Modern API
    verbosity=0
)

# Randomized search
rs = RandomizedSearchCV(
    base_model,
    param_dist,
    n_iter=50,  # Test 50 combinations
    cv=3,
    scoring='average_precision',  # Optimize PR-AUC
    n_jobs=-1,
    verbose=1,
    random_state=42
)

logger.info("Training with randomized search (50 iterations)...")
rs.fit(X_train, y_train)

logger.info(f"Best params: {rs.best_params_}")
logger.info(f"Best CV PR-AUC: {rs.best_score_:.4f}")

# ============================================================================
# STEP 5: TRAIN FINAL MODEL WITH EARLY STOPPING
# ============================================================================
logger.info("Training final model with early stopping...")

best_model = xgb.XGBClassifier(
    **rs.best_params_,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
    use_label_encoder=False,
    eval_metric=['logloss', 'aucpr'],
    verbosity=0,
    early_stopping_rounds=50  # Early stopping after 50 rounds with no improvement
)

# Train with eval_set for early stopping
best_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)

logger.info(f"Training completed. Best iteration: {best_model.best_iteration}")

# ============================================================================
# STEP 6: VALIDATION METRICS
# ============================================================================
logger.info("\n" + "="*70)
logger.info("VALIDATION SET METRICS")
logger.info("="*70)

y_val_proba = best_model.predict_proba(X_val)[:, 1]
val_roc_auc = roc_auc_score(y_val, y_val_proba)
val_pr_auc = average_precision_score(y_val, y_val_proba)

logger.info(f"ROC-AUC:  {val_roc_auc:.4f}")
logger.info(f"PR-AUC:   {val_pr_auc:.4f}")

# ============================================================================
# STEP 7: PROBABILITY CALIBRATION (Platt scaling)
# ============================================================================
logger.info("\nApplying Platt scaling calibration...")

# Create a new model without early stopping for calibration
calibration_model = xgb.XGBClassifier(
    **rs.best_params_,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
    use_label_encoder=False,
    eval_metric=['logloss', 'aucpr'],
    verbosity=0,
    early_stopping_rounds=None  # NO early stopping during calibration
)

calibrated_model = CalibratedClassifierCV(
    calibration_model,
    method='sigmoid',
    cv=3
)
calibrated_model.fit(X_train, y_train)  # Fit on training set only

logger.info("Calibration applied successfully")

# ============================================================================
# STEP 8: THRESHOLD OPTIMIZATION ON VALIDATION SET
# ============================================================================
logger.info("\n" + "="*70)
logger.info("THRESHOLD OPTIMIZATION")
logger.info("="*70)

y_val_proba_cal = calibrated_model.predict_proba(X_val)[:, 1]
precision_vals, recall_vals, thresholds = precision_recall_curve(y_val, y_val_proba_cal)

# Find threshold that maximizes F1
f1_scores = 2 * (precision_vals * recall_vals) / (precision_vals + recall_vals + 1e-10)
best_f1_idx = np.argmax(f1_scores)
best_threshold_f1 = thresholds[best_f1_idx] if best_f1_idx < len(thresholds) else 0.5

# Find threshold achieving recall >= 0.80
recall_80_idx = np.where(recall_vals >= 0.80)[0]
if len(recall_80_idx) > 0:
    best_threshold_recall80 = thresholds[recall_80_idx[0]]
    precision_recall80 = precision_vals[recall_80_idx[0]]
    recall_recall80 = recall_vals[recall_80_idx[0]]
else:
    best_threshold_recall80 = np.min(thresholds)
    idx_min = np.argmin(thresholds)
    precision_recall80 = precision_vals[idx_min]
    recall_recall80 = recall_vals[idx_min]

logger.info(f"Best F1 threshold:       {best_threshold_f1:.4f} (F1={f1_scores[best_f1_idx]:.4f})")
logger.info(f"Recall >= 0.80 threshold: {best_threshold_recall80:.4f}")
logger.info(f"  -> Precision at this threshold: {precision_recall80:.4f}")
logger.info(f"  -> Recall at this threshold: {recall_recall80:.4f}")

# Use best F1 threshold for evaluation
threshold_to_use = best_threshold_f1

# ============================================================================
# STEP 9: TEST SET EVALUATION
# ============================================================================
logger.info("\n" + "="*70)
logger.info("TEST SET EVALUATION")
logger.info("="*70)

y_test_proba_cal = calibrated_model.predict_proba(X_test)[:, 1]
y_test_pred = (y_test_proba_cal >= threshold_to_use).astype(int)

# Compute metrics
test_roc_auc = roc_auc_score(y_test, y_test_proba_cal)
test_pr_auc = average_precision_score(y_test, y_test_proba_cal)
test_precision = precision_score(y_test, y_test_pred)
test_recall = recall_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred)
tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred).ravel()
specificity = tn / (tn + fp)

logger.info(f"ROC-AUC:     {test_roc_auc:.4f}")
logger.info(f"PR-AUC:      {test_pr_auc:.4f}")
logger.info(f"Precision:   {test_precision:.4f}")
logger.info(f"Recall:      {test_recall:.4f}")
logger.info(f"Specificity: {specificity:.4f}")
logger.info(f"F1-Score:    {test_f1:.4f}")
logger.info(f"\nConfusion Matrix:")
logger.info(f"  TP={tp}, FP={fp}, TN={tn}, FN={fn}")

# ============================================================================
# STEP 10: SAVE ARTIFACTS
# ============================================================================
logger.info("\n" + "="*70)
logger.info("SAVING ARTIFACTS")
logger.info("="*70)

artifact_dir = Path('artifacts/models')
artifact_dir.mkdir(parents=True, exist_ok=True)

# Save calibrated model
with open(artifact_dir / 'xgb_model.pkl', 'wb') as f:
    pickle.dump(calibrated_model, f)
logger.info("✓ Saved calibrated_model to artifacts/models/xgb_model.pkl")

# Save test predictions
np.save('artifacts/tabular_test_predictions.npy', y_test_proba_cal)
logger.info("✓ Saved test predictions to artifacts/tabular_test_predictions.npy")

# Save evaluation results
eval_results = {
    'threshold': float(threshold_to_use),
    'threshold_for_recall_80': float(best_threshold_recall80),
    'n_test': len(y_test),
    'roc_auc': float(test_roc_auc),
    'pr_auc': float(test_pr_auc),
    'precision': float(test_precision),
    'recall': float(test_recall),
    'specificity': float(specificity),
    'f1': float(test_f1),
    'confusion_matrix': {
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'tp': int(tp)
    },
    'hyperparameters': rs.best_params_,
    'best_cv_pr_auc': float(rs.best_score_)
}

with open('artifacts/tabular_eval_results.json', 'w') as f:
    json.dump(eval_results, f, indent=2)
logger.info("✓ Saved evaluation results to artifacts/tabular_eval_results.json")

logger.info("\n" + "="*70)
logger.info("TRAINING COMPLETE - PRODUCTION READY")
logger.info("="*70)
