"""
Cross-validation orchestration for fraud detection model.

Implements stratified K-fold CV with cost-sensitive metrics, hyperparameter search,
fairness monitoring, and model versioning.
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
from typing import Dict, List, Tuple

from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, confusion_matrix,
    auc, roc_curve
)

from biai_fraud.data.split_data import load_splits
from biai_fraud.tabular.train import train_tabular_model, CostEvaluator

logger = logging.getLogger(__name__)


class CVEvaluator:
    """Orchestrate stratified K-fold cross-validation with fairness monitoring."""
    
    def __init__(self, config_path='src/config/default.yaml'):
        self.config_path = config_path
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        self.fp_cost = self.config['cost_matrix']['false_positive_cost']
        self.fn_cost = self.config['cost_matrix']['false_negative_cost']
        self.cost_evaluator = CostEvaluator(self.fp_cost, self.fn_cost)
    
    def run_cv(
        self,
        X,
        y,
        splits_dict,
        output_dir='artifacts/cv_results',
        sensitive_attr=None,
    ):
        """
        Run stratified K-fold CV and track metrics across folds.
        
        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix
        y : pd.Series or array-like
            Target vector
        splits_dict : dict
            Splits returned from create_splits()
        output_dir : str
            Directory to save CV results
        sensitive_attr : pd.Series or array-like, optional
            Sensitive attribute (e.g., Sex) for fairness monitoring
        
        Returns
        -------
        dict
            Dictionary containing:
            - 'fold_results': list of per-fold metrics
            - 'aggregate_metrics': dict of mean/std across folds
            - 'models': list of trained models (one per fold)
            - 'calibrators': list of calibrators
            - 'thresholds': list of optimal thresholds
        """
        
        os.makedirs(output_dir, exist_ok=True)
        
        folds = splits_dict['folds']
        n_folds = len(folds)
        
        logger.info(f"Starting {n_folds}-fold cross-validation...")
        
        fold_results = []
        models = []
        calibrators = []
        thresholds = []
        
        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            logger.info(f"\n{'='*60}")
            logger.info(f"FOLD {fold_idx + 1}/{n_folds}")
            logger.info(f"{'='*60}")
            
            # Split fold data
            X_train = X.iloc[train_idx].reset_index(drop=True)
            y_train = y.iloc[train_idx].reset_index(drop=True)
            X_val = X.iloc[val_idx].reset_index(drop=True)
            y_val = y.iloc[val_idx].reset_index(drop=True)
            
            logger.info(f"Train: {len(X_train)} ({y_train.mean():.1%} fraud)")
            logger.info(f"Val: {len(X_val)} ({y_val.mean():.1%} fraud)")
            
            # Train model
            result = train_tabular_model(
                X_train, y_train, X_val, y_val,
                config_path=self.config_path,
                output_dir=None,  # Don't save individual folds
            )
            
            model = result['model']
            calibrator = result['calibrator']
            threshold = result['threshold']
            
            models.append(model)
            calibrators.append(calibrator)
            thresholds.append(threshold)
            
            # Evaluate on validation fold
            y_pred_proba = calibrator.predict_proba(X_val)[:, 1]
            y_pred = (y_pred_proba >= threshold).astype(int)
            
            # Compute metrics
            metrics = self._compute_fold_metrics(
                y_val, y_pred_proba, y_pred, threshold,
                fold_idx, sensitive_attr
            )
            
            fold_results.append(metrics)
            
            logger.info(f"Fold {fold_idx + 1} ROC-AUC: {metrics['roc_auc']:.4f}")
            logger.info(f"Fold {fold_idx + 1} Expected Cost: ${metrics['expected_cost']:.2f}")
            logger.info(f"Fold {fold_idx + 1} Recall: {metrics['recall']:.4f}")
        
        # Aggregate across folds
        aggregate = self._aggregate_metrics(fold_results)
        
        # Save CV results
        cv_results = {
            'fold_results': fold_results,
            'aggregate_metrics': aggregate,
            'metadata': {
                'n_folds': n_folds,
                'cost_matrix': {
                    'fp_cost': float(self.fp_cost),
                    'fn_cost': float(self.fn_cost),
                },
                'timestamp': datetime.now().isoformat(),
            }
        }
        
        results_path = os.path.join(output_dir, 'cv_results.json')
        with open(results_path, 'w') as f:
            json.dump(cv_results, f, indent=2, default=str)
        logger.info(f"\nCV results saved to {results_path}")
        
        return {
            'fold_results': fold_results,
            'aggregate_metrics': aggregate,
            'models': models,
            'calibrators': calibrators,
            'thresholds': thresholds,
        }
    
    def _compute_fold_metrics(
        self, y_true, y_pred_proba, y_pred, threshold, fold_idx, sensitive_attr=None
    ):
        """Compute comprehensive metrics for a fold."""
        
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        metrics = {
            'fold': int(fold_idx),
            'threshold': float(threshold),
            'n_samples': len(y_true),
            'n_positive': int((y_true == 1).sum()),
            'n_negative': int((y_true == 0).sum()),
            
            # Performance metrics
            'roc_auc': float(roc_auc_score(y_true, y_pred_proba)),
            'precision': float(tp / (tp + fp) if (tp + fp) > 0 else 0),
            'recall': float(tp / (tp + fn) if (tp + fn) > 0 else 0),
            'specificity': float(tn / (tn + fp) if (tn + fp) > 0 else 0),
            'f1': float(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0),
            
            # Cost metrics
            'expected_cost': float(self.cost_evaluator.expected_cost(y_true, y_pred_proba, threshold)),
            'true_positives': int(tp),
            'false_positives': int(fp),
            'true_negatives': int(tn),
            'false_negatives': int(fn),
            
            # Precision-recall
            'pr_auc': float(self._compute_pr_auc(y_true, y_pred_proba)),
        }
        
        # Fairness metrics (if sensitive attribute provided)
        if sensitive_attr is not None:
            metrics['fairness'] = self._compute_fairness_metrics(
                y_true, y_pred, sensitive_attr
            )
        
        return metrics
    
    def _compute_pr_auc(self, y_true, y_pred_proba):
        """Compute precision-recall AUC."""
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        return auc(recall, precision)
    
    def _compute_fairness_metrics(self, y_true, y_pred, sensitive_attr):
        """Compute fairness metrics across groups."""
        
        unique_groups = pd.Series(sensitive_attr).unique()
        fairness = {}
        
        for group in unique_groups:
            mask = pd.Series(sensitive_attr) == group
            y_true_group = y_true[mask]
            y_pred_group = y_pred[mask]
            
            if len(y_true_group) == 0:
                continue
            
            tp = ((y_pred_group == 1) & (y_true_group == 1)).sum()
            fn = ((y_pred_group == 0) & (y_true_group == 1)).sum()
            
            recall_group = tp / (tp + fn) if (tp + fn) > 0 else 0
            fairness[str(group)] = { 'recall': float(recall_group), 'n_samples': int(len(y_true_group)) }
        
        # Compute equal opportunity difference (max recall diff)
        recalls = [v['recall'] for v in fairness.values()]
        if recalls:
            fairness['equal_opportunity_diff'] = float(max(recalls) - min(recalls))
        
        return fairness
    
    def _aggregate_metrics(self, fold_results):
        """Aggregate metrics across folds."""
        
        # Extract numeric metrics
        metric_keys = [
            'roc_auc', 'precision', 'recall', 'specificity', 'f1',
            'expected_cost', 'pr_auc'
        ]
        
        aggregate = {}
        for key in metric_keys:
            values = [f[key] for f in fold_results if key in f]
            if values:
                aggregate[key] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                }
        
        # Log summary
        logger.info(f"\n{'='*60}")
        logger.info("CROSS-VALIDATION SUMMARY")
        logger.info(f"{'='*60}")
        logger.info(f"ROC-AUC: {aggregate['roc_auc']['mean']:.4f} ± {aggregate['roc_auc']['std']:.4f}")
        logger.info(f"PR-AUC: {aggregate['pr_auc']['mean']:.4f} ± {aggregate['pr_auc']['std']:.4f}")
        logger.info(f"Expected Cost: ${aggregate['expected_cost']['mean']:.2f} ± ${aggregate['expected_cost']['std']:.2f}")
        logger.info(f"Recall: {aggregate['recall']['mean']:.4f} ± {aggregate['recall']['std']:.4f}")
        logger.info(f"Precision: {aggregate['precision']['mean']:.4f} ± {aggregate['precision']['std']:.4f}")
        
        return aggregate


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Example usage
    import sys
    sys.path.insert(0, 'src')
    
    from preprocessing.pipeline import FraudPreprocessor
    from data.split_data import create_splits
    
    # Load and preprocess data
    df = pd.read_csv('tabular_dataset.csv')
    prep = FraudPreprocessor(config_path='src/config/default.yaml')
    X = prep.fit_transform(df)
    y = df['FraudFound_P'].astype(int).iloc[:len(X)].reset_index(drop=True)
    X = X.reset_index(drop=True) if not isinstance(X, pd.DataFrame) else X
    
    # Create splits
    try:
        splits = load_splits('data/splits/splits.pkl')
    except:
        splits = create_splits(X, y, config_path='src/config/default.yaml')
    
    # Run CV
    cv = CVEvaluator(config_path='src/config/default.yaml')
    results = cv.run_cv(X, y, splits, output_dir='artifacts/cv_results')
    
    print("\n✅ CV complete!")
    print(f"Mean expected cost: ${results['aggregate_metrics']['expected_cost']['mean']:.2f}")
