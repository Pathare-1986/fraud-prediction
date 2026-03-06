"""
Tabular model training for fraud detection.

Implements cost-sensitive XGBoost with hyperparameter search, stratified cross-validation,
probability calibration, and expected cost optimization.
"""

import os
import yaml
import json
import logging
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate, cross_val_predict
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, confusion_matrix,
    classification_report, log_loss, auc
)

logger = logging.getLogger(__name__)


class PlattCalibrator:
    """Simple Platt scaling calibrator for post-hoc probability calibration."""
    
    def __init__(self):
        self.lr = LogisticRegression(max_iter=1000)
        self.fitted = False
    
    def fit(self, y_proba, y_true):
        """Fit Platt scaler on probabilities."""
        # If only 1 class present, skip fitting
        if len(np.unique(y_true)) < 2:
            logger.warning("Only 1 class in calibration data, skipping Platt fitting")
            self.fitted = False
            return self
        
        # Reshape for sklearn
        y_proba_reshaped = y_proba.reshape(-1, 1)
        self.lr.fit(y_proba_reshaped, y_true)
        self.fitted = True
        return self
    
    def predict_proba(self, y_proba):
        """Calibrate probabilities using fitted Platt scaler."""
        if not self.fitted:
            return y_proba
        y_proba_reshaped = y_proba.reshape(-1, 1)
        return self.lr.predict_proba(y_proba_reshaped)[:, 1]


class CalibratedModel:
    """Wrapper for model with Platt scaling calibration."""
    
    def __init__(self, model, platt):
        self.model = model
        self.platt = platt
    
    def predict_proba(self, X):
        """Return calibrated probabilities."""
        y_pred = self.model.predict_proba(X)[:, 1]
        y_cal = self.platt.predict_proba(y_pred)
        return np.column_stack([1 - y_cal, y_cal])


class CostEvaluator:
    """Compute cost-sensitive metrics for fraud detection."""
    
    def __init__(self, fp_cost=100, fn_cost=500):
        self.fp_cost = fp_cost
        self.fn_cost = fn_cost
    
    def expected_cost(self, y_true, y_pred_proba, threshold=0.5):
        """
        Calculate expected cost per sample.
        
        Parameters
        ----------
        y_true : array-like
            True binary labels
        y_pred_proba : array-like  
            Predicted probabilities for positive class
        threshold : float
            Classification threshold
        
        Returns
        -------
        float
            Expected cost per sample
        """
        y_pred = (y_pred_proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        total_cost = (fp * self.fp_cost) + (fn * self.fn_cost)
        return total_cost / len(y_true)
    
    def optimal_threshold(self, y_true, y_pred_proba, min_recall=0.5):
        """
        Find threshold that minimizes expected cost subject to recall constraint.
        
        Parameters
        ----------
        y_true : array-like
            True binary labels
        y_pred_proba : array-like
            Predicted probabilities
        min_recall : float
            Minimum recall (TPR) required
        
        Returns
        -------
        float
            Optimal threshold
        dict
            Metrics at optimal threshold
        """
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        
        best_threshold = 0.5
        best_cost = float('inf')
        best_metrics = {}
        
        for threshold in np.linspace(0, 1, 101):
            cost = self.expected_cost(y_true, y_pred_proba, threshold)
            
            # Calculate recall at this threshold
            y_pred = (y_pred_proba >= threshold).astype(int)
            if y_pred.sum() == 0:
                recall_at_threshold = 0.0
            else:
                tp = ((y_pred == 1) & (y_true == 1)).sum()
                recall_at_threshold = tp / (y_true == 1).sum() if (y_true == 1).sum() > 0 else 0.0
            
            # Check constraint
            if recall_at_threshold >= min_recall and cost < best_cost:
                best_threshold = threshold
                best_cost = cost
                best_metrics = {
                    'threshold': threshold,
                    'expected_cost': cost,
                    'recall': recall_at_threshold,
                }
        
        return best_threshold, best_metrics


def train_tabular_model(
    X_train,
    y_train,
    X_val,
    y_val,
    config_path='src/biai_fraud/config/default.yaml',
    output_dir='artifacts/models',
):
    """
    Train cost-sensitive XGBoost model with calibration.
    
    Parameters
    ----------
    X_train : pd.DataFrame or array-like
        Training features
    y_train : pd.Series or array-like
        Training target
    X_val : pd.DataFrame or array-like
        Validation features (optional, for calibration)
    y_val : pd.Series or array-like
        Validation target (optional)
    config_path : str
        Path to configuration YAML
    output_dir : str
        Directory to save model artifacts
    
    Returns
    -------
    dict
        Dictionary containing:
        - 'model': fitted XGBClassifier
        - 'calibrator': CalibratedClassifierCV wrapper
        - 'threshold': optimal classification threshold
        - 'metrics': dict of validation metrics
    """
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    opt_config = config.get('optimization', {})
    cost_config = config.get('cost_matrix', {})
    model_config = config.get('xgboost', {})
    
    fp_cost = cost_config.get('false_positive_cost', 100)
    fn_cost = cost_config.get('false_negative_cost', 500)
    min_recall = config.get('constraints', {}).get('min_recall', 0.5)
    
    logger.info(f"Training XGBoost model with cost matrix: FP=${fp_cost}, FN=${fn_cost}")
    
    # Create output directory if specified
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # --- Step 1: Calculate class weights based on cost matrix
    # Weight positive class more heavily since FN is more costly
    fraud_weight = fn_cost / (fp_cost + fn_cost)
    non_fraud_weight = fp_cost / (fp_cost + fn_cost)
    scale_pos_weight = non_fraud_weight / fraud_weight if fraud_weight > 0 else 1.0
    
    logger.info(f"Class weight (scale_pos_weight): {scale_pos_weight:.2f}")
    
    # --- Step 2: Build XGBoost model
    xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': ['logloss', 'auc'],
        'max_depth': model_config.get('max_depth', 5),
        'learning_rate': model_config.get('learning_rate', 0.1),
        'subsample': model_config.get('subsample', 0.8),
        'colsample_bytree': model_config.get('colsample_bytree', 0.8),
        'scale_pos_weight': scale_pos_weight,
        'random_state': model_config.get('seed', 200),
        'n_jobs': -1,
    }
    
    model = xgb.XGBClassifier(**xgb_params)
    
    # --- Step 3: Train model
    eval_set = [(X_val, y_val)] if X_val is not None else None
    # some xgboost releases may not accept early_stopping_rounds via the sklearn wrapper
    # to keep compatibility we'll rely on default behavior (no early stopping). 
    # if eval_set is provided it will still log metrics.
    model.fit(
        X_train, y_train,
        eval_set=eval_set,
        verbose=False,
    )
    
    logger.info(f"Model trained with {model.n_estimators} boosting rounds")
    
    # --- Step 4: Probability calibration on validation set
    logger.info("Calibrating model probabilities on validation set...")
    y_pred_proba_uncal = model.predict_proba(X_val)[:, 1]
    
    platt = PlattCalibrator()
    platt.fit(y_pred_proba_uncal, y_val)
    calibrator = CalibratedModel(model, platt)
    
    # --- Step 5: Find optimal threshold on validation set
    y_pred_proba_val = calibrator.predict_proba(X_val)[:, 1]
    
    cost_evaluator = CostEvaluator(fp_cost=fp_cost, fn_cost=fn_cost)
    optimal_threshold, threshold_metrics = cost_evaluator.optimal_threshold(
        y_val, y_pred_proba_val, min_recall=min_recall
    )
    
    logger.info(f"Optimal threshold: {optimal_threshold:.4f} (cost: ${threshold_metrics['expected_cost']:.2f})")
    
    # --- Step 6: Compute validation metrics
    y_pred = (y_pred_proba_val >= optimal_threshold).astype(int)
    
    roc_auc = roc_auc_score(y_val, y_pred_proba_val)
    
    # Precision-recall AUC
    precision, recall, _ = precision_recall_curve(y_val, y_pred_proba_val)
    pr_auc_score = auc(recall, precision)
    
    tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()
    
    metrics = {
        'roc_auc': float(roc_auc),
        'pr_auc': float(pr_auc_score),
        'precision': float(tp / (tp + fp) if (tp + fp) > 0 else 0),
        'recall': float(tp / (tp + fn) if (tp + fn) > 0 else 0),
        'specificity': float(tn / (tn + fp) if (tn + fp) > 0 else 0),
        'f1': float(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0),
        'expected_cost': float(threshold_metrics['expected_cost']),
        'threshold': float(optimal_threshold),
    }
    
    logger.info(f"Validation metrics: ROC-AUC={metrics['roc_auc']:.4f}, PR-AUC={metrics['pr_auc']:.4f}, Cost=${metrics['expected_cost']:.2f}")
    
    # --- Step 7: Save artifacts
    result = {
        'model': model,
        'calibrator': calibrator,
        'threshold': optimal_threshold,
        'metrics': metrics,
    }
    
    # Save model (if output_dir provided)
    if output_dir:
        model_path = os.path.join(output_dir, 'xgb_model.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        logger.info(f"Model saved to {model_path}")
        
        # Save calibrator
        calibrator_path = os.path.join(output_dir, 'calibrator.pkl')
        with open(calibrator_path, 'wb') as f:
            pickle.dump(calibrator, f)
        logger.info(f"Calibrator saved to {calibrator_path}")
        
        # Save threshold and metrics
        threshold_path = os.path.join(output_dir, 'threshold.json')
        with open(threshold_path, 'w') as f:
            json.dump({'threshold': float(optimal_threshold), 'metrics': metrics}, f, indent=2)
        logger.info(f"Threshold and metrics saved to {threshold_path}")
    
    return result


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Example usage
    from biai_fraud.preprocessing.pipeline import FraudPreprocessor
    from biai_fraud.data.split_data import create_splits, load_splits
    
    # Load and preprocess data
    df = pd.read_csv('tabular_dataset.csv')
    # Apply the same filter that preprocessing does
    df_clean = df[df['Age'] != 0].reset_index(drop=True)
    
    prep = FraudPreprocessor(config_path='src/biai_fraud/config/default.yaml')
    X_array = prep.fit_transform(df_clean)
    # Convert back to DataFrame for iloc indexing
    X = pd.DataFrame(X_array)
    y = df_clean['FraudFound_P'].astype(int)
    
    # Create fresh splits on preprocessed data (recreate, don't load old splits)
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_0_train_idx, fold_0_val_idx = list(skf.split(X, y))[0]
    
    # Split data
    X_train_fold = X.iloc[fold_0_train_idx]
    y_train_fold = y.iloc[fold_0_train_idx]
    X_val_fold = X.iloc[fold_0_val_idx]
    y_val_fold = y.iloc[fold_0_val_idx]
    
    # Train model
    result = train_tabular_model(X_train_fold, y_train_fold, X_val_fold, y_val_fold)
    print(f"\nModel trained. Metrics at threshold {result['threshold']:.4f}:")
    for k, v in result['metrics'].items():
        print(f"  {k}: {v:.4f}")
