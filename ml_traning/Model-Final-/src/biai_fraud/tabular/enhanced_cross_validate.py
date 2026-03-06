"""
Enhanced cross-validation with advanced metrics.

Extends CVEvaluator with:
- Threshold stability analysis
- Feature importance tracking
- SHAP analysis
- Ensemble predictions
- Drift sensitivity simulation
- Calibration diagnostics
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
from biai_fraud.tabular.advanced_metrics import (
    ThresholdStabilityAnalysis,
    FeatureImportanceAnalysis,
    SHAPAnalyzer,
    EnsemblePredictor,
    DriftSimulator,
    CalibrationDiagnostics,
)

logger = logging.getLogger(__name__)


class EnhancedCVEvaluator:
    """
    Orchestrate stratified K-fold CV with comprehensive production metrics.
    
    Extends base CV with:
    - Threshold stability audit
    - Feature importance analysis
    - SHAP explainability
    - Ensemble strategy comparison
    - Drift sensitivity testing
    - Calibration diagnostics
    """
    
    def __init__(self, config_path='src/config/default.yaml'):
        self.config_path = config_path
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        self.fp_cost = self.config['cost_matrix']['false_positive_cost']
        self.fn_cost = self.config['cost_matrix']['false_negative_cost']
        self.cost_evaluator = CostEvaluator(self.fp_cost, self.fn_cost)
    
    def run_enhanced_cv(
        self,
        X,
        y,
        splits_dict,
        feature_names=None,
        output_dir='artifacts/enhanced_cv',
        sensitive_attr=None,
        compute_shap=True,
        simulate_drift=True,
    ):
        """
        Run enhanced cross-validation with all production metrics.
        
        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix
        y : pd.Series or array-like
            Target vector
        splits_dict : dict
            Splits from create_splits()
        feature_names : list of str, optional
            Feature names (extracted from X if not provided)
        output_dir : str
            Directory for all results
        sensitive_attr : pd.Series, optional
            Sensitive attribute for fairness monitoring
        compute_shap : bool
            Whether to compute SHAP values (slower)
        simulate_drift : bool
            Whether to run drift simulation
        
        Returns
        -------
        dict
            Comprehensive CV results including all advanced metrics
        """
        
        os.makedirs(output_dir, exist_ok=True)
        
        if feature_names is None:
            feature_names = X.columns.tolist() if hasattr(X, 'columns') else [f'f{i}' for i in range(X.shape[1])]
        
        folds = splits_dict['folds']
        n_folds = len(folds)
        
        logger.info(f"Starting enhanced {n_folds}-fold CV with advanced metrics...")
        
        # Storage
        fold_results = []
        models = []
        calibrators = []
        thresholds = []
        importances = []
        uncalibrated_probas = []
        calibrated_probas = []
        
        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            logger.info(f"\n{'='*70}")
            logger.info(f"FOLD {fold_idx + 1}/{n_folds}")
            logger.info(f"{'='*70}")
            
            # Split data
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
                output_dir=None,
            )
            
            model = result['model']
            calibrator = result['calibrator']
            threshold = result['threshold']
            
            models.append(model)
            calibrators.append(calibrator)
            thresholds.append(threshold)
            
            # Get predictions
            y_pred_uncalibrated = model.predict_proba(X_val)[:, 1]
            y_pred_proba = calibrator.predict_proba(X_val)[:, 1]
            y_pred = (y_pred_proba >= threshold).astype(int)
            
            uncalibrated_probas.append(y_pred_uncalibrated)
            calibrated_probas.append(y_pred_proba)
            
            # Extract feature importance
            try:
                importance = FeatureImportanceAnalysis.extract_importance(model, feature_names)
                importances.append(importance)
            except Exception as e:
                logger.warning(f"Could not extract importance: {e}")
                importances.append({})
            
            # Compute metrics
            metrics = self._compute_enhanced_fold_metrics(
                y_val, y_pred_uncalibrated, y_pred_proba, y_pred, threshold,
                fold_idx, sensitive_attr
            )
            
            fold_results.append(metrics)
            
            logger.info(f"Fold {fold_idx + 1} ROC-AUC: {metrics['roc_auc']:.4f}")
            logger.info(f"Fold {fold_idx + 1} Expected Cost: ${metrics['expected_cost']:.2f}")
            logger.info(f"Fold {fold_idx + 1} Recall: {metrics['recall']:.4f}")
            logger.info(f"Fold {fold_idx + 1} Threshold: {threshold:.4f}")
        
        # AGGREGATE ACROSS FOLDS
        aggregate = self._aggregate_metrics_enhanced(fold_results)
        
        # THRESHOLD STABILITY ANALYSIS
        threshold_stability = ThresholdStabilityAnalysis.compute_stability(thresholds)
        logger.info(f"\nThreshold Stability: Mean={threshold_stability['mean_threshold']:.4f} "
                   f"Std={threshold_stability['std_threshold']:.4f} "
                   f"Status={threshold_stability['status']}")
        
        # FEATURE IMPORTANCE ANALYSIS
        feature_importance_agg = FeatureImportanceAnalysis.aggregate_importance(importances, n_top=15)
        logger.info(f"Top 15 features identified; stability: "
                   f"{feature_importance_agg['feature_stability']['stable_features']} stable, "
                   f"{feature_importance_agg['feature_stability']['unstable_features']} unstable")
        
        # ENSEMBLE PREDICTIONS
        ensemble_predictor = EnsemblePredictor(models, calibrators)
        ensemble_threshold = threshold_stability['mean_threshold']
        logger.info(f"Ensemble predictor initialized with {len(models)} fold models")
        
        # CALIBRATION DIAGNOSTICS
        y_all = np.concatenate([y.iloc[val_idx].values for _, val_idx in folds])
        y_uncal_all = np.concatenate(uncalibrated_probas)
        y_cal_all = np.concatenate(calibrated_probas)
        
        calibration_diag = CalibrationDiagnostics.compute_brier_score(
            y_all, y_uncal_all, y_cal_all
        )
        calibration_reliability = CalibrationDiagnostics.compute_reliability_curve(y_all, y_cal_all)
        logger.info(f"Calibration: Brier improved by {calibration_diag['improvement_percent']:.1f}% "
                   f"(ECE={calibration_reliability['expected_calibration_error']:.4f})")
        
        # DRIFT SENSITIVITY SIMULATION
        drift_results = None
        if simulate_drift:
            drift_simulator = DriftSimulator(self.cost_evaluator)
            drift_results = drift_simulator.simulate_drift(
                y_all, y_cal_all, ensemble_threshold,
                fraud_rate_scenarios=[0.04, 0.06, 0.08, 0.10]
            )
            logger.info(f"Drift simulation: {drift_results['constraint_status']}")
        
        # SHAP ANALYSIS (optional, slower)
        shap_analysis = None
        if compute_shap and len(models) > 0:
            try:
                logger.info("Computing SHAP analysis (this may take a moment)...")
                X_val_last = X.iloc[folds[-1][1]].reset_index(drop=True)
                shap_analysis = SHAPAnalyzer.compute_shap_values(models[0], X_val_last, n_samples=100)
                if shap_analysis:
                    logger.info("SHAP analysis complete")
            except Exception as e:
                logger.warning(f"SHAP computation skipped: {e}")
        
        # ENSEMBLE VS SINGLE MODEL COMPARISON
        test_indices = splits_dict.get('test_indices', [])
        ensemble_comparison = None
        if len(test_indices) > 0:
            X_test = X.iloc[test_indices].reset_index(drop=True)
            y_test = y.iloc[test_indices].reset_index(drop=True)
            
            ensemble_proba = ensemble_predictor.predict_proba_ensemble(X_test)
            best_model_idx = np.argmax([r['roc_auc'] for r in fold_results])
            best_model_proba = calibrators[best_model_idx].predict_proba(X_test)[:, 1]
            
            ensemble_comparison = {
                'ensemble_roc_auc': float(roc_auc_score(y_test, ensemble_proba)),
                'best_single_roc_auc': float(roc_auc_score(y_test, best_model_proba)),
                'improvement': float(roc_auc_score(y_test, ensemble_proba) - roc_auc_score(y_test, best_model_proba)),
            }
            logger.info(f"Ensemble improvement: +{ensemble_comparison['improvement']:.4f} ROC-AUC")
        
        # COMPREHENSIVE RESULTS
        enhanced_results = {
            'fold_results': fold_results,
            'aggregate_metrics': aggregate,
            'threshold_stability': threshold_stability,
            'feature_importance': feature_importance_agg,
            'calibration_diagnostics': {
                'brier_score': calibration_diag,
                'reliability_curve': calibration_reliability,
            },
            'ensemble_strategy': {
                'n_models': len(models),
                'mean_threshold': float(ensemble_threshold),
                'comparison_vs_single': ensemble_comparison,
            },
            'drift_sensitivity': drift_results,
            'shap_analysis': shap_analysis,
            'metadata': {
                'n_folds': n_folds,
                'cost_matrix': {
                    'fp_cost': float(self.fp_cost),
                    'fn_cost': float(self.fn_cost),
                },
                'timestamp': datetime.now().isoformat(),
                'compute_shap': compute_shap,
                'simulate_drift': simulate_drift,
            }
        }
        
        # Save enhanced results
        results_path = os.path.join(output_dir, 'enhanced_cv_results.json')
        with open(results_path, 'w') as f:
            json.dump(enhanced_results, f, indent=2, default=str)
        logger.info(f"\nEnhanced CV results saved to {results_path}")
        
        # Save models and calibrators
        models_path = os.path.join(output_dir, 'fold_models.pkl')
        with open(models_path, 'wb') as f:
            pickle.dump({'models': models, 'calibrators': calibrators}, f)
        logger.info(f"Fold models saved to {models_path}")
        
        return {
            'fold_results': fold_results,
            'aggregate_metrics': aggregate,
            'models': models,
            'calibrators': calibrators,
            'thresholds': thresholds,
            'ensemble_predictor': ensemble_predictor,
            'threshold_stability': threshold_stability,
            'feature_importance': feature_importance_agg,
            'calibration_diagnostics': {
                'brier_score': calibration_diag,
                'reliability_curve': calibration_reliability,
            },
            'drift_results': drift_results,
            'shap_analysis': shap_analysis,
            'enhanced_results': enhanced_results,
        }
    
    def _compute_enhanced_fold_metrics(
        self, y_true, y_pred_uncal, y_pred_proba, y_pred, threshold, fold_idx, sensitive_attr=None
    ):
        """Compute metrics including calibration info."""
        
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
        
        if sensitive_attr is not None:
            metrics['fairness'] = self._compute_fairness_metrics(
                y_true, y_pred, sensitive_attr
            )
        
        return metrics
    
    def _aggregate_metrics_enhanced(self, fold_results):
        """Aggregate metrics with enhanced reporting."""
        
        numeric_keys = [
            'roc_auc', 'precision', 'recall', 'specificity', 'f1', 'pr_auc',
            'expected_cost', 'true_positives', 'false_positives', 'true_negatives', 'false_negatives'
        ]
        
        aggregate = {}
        
        for key in numeric_keys:
            values = [r[key] for r in fold_results if key in r]
            if values:
                aggregate[key] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                }
        
        return aggregate
    
    def _compute_pr_auc(self, y_true, y_pred_proba):
        """Compute precision-recall AUC."""
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        return auc(recall, precision)
    
    def _compute_fairness_metrics(self, y_true, y_pred, sensitive_attr):
        """Compute fairness metrics by group."""
        
        unique_groups = np.unique(sensitive_attr)
        fairness = {}
        
        for group in unique_groups:
            group_mask = sensitive_attr == group
            y_true_group = y_true[group_mask]
            y_pred_group = y_pred[group_mask]
            
            tp = ((y_pred_group == 1) & (y_true_group == 1)).sum()
            fn = ((y_pred_group == 0) & (y_true_group == 1)).sum()
            
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            fairness[f'group_{group}_recall'] = float(recall)
        
        # Compute equal opportunity difference
        recalls = [fairness[k] for k in fairness.keys()]
        fairness['equal_opportunity_difference'] = float(np.max(recalls) - np.min(recalls))
        
        return fairness


if __name__ == '__main__':
    print("Enhanced CV module loaded.")
