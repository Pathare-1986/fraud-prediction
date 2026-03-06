"""
Advanced evaluation metrics for production fraud detection.

Includes threshold stability analysis, feature importance tracking,
ensemble strategies, and drift sensitivity testing.
"""

import logging
import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Tuple

import xgboost as xgb
from sklearn.metrics import brier_score_loss, roc_auc_score

logger = logging.getLogger(__name__)


class ThresholdStabilityAnalysis:
    """Analyze threshold consistency across folds."""
    
    @staticmethod
    def compute_stability(thresholds: List[float]) -> Dict:
        """
        Compute threshold stability metrics.
        
        Parameters
        ----------
        thresholds : list of float
            Optimal threshold from each fold
        
        Returns
        -------
        dict
            Stability metrics with alert flags
        """
        thresholds = np.array(thresholds)
        
        mean_threshold = float(np.mean(thresholds))
        std_threshold = float(np.std(thresholds))
        cv_threshold = float(std_threshold / mean_threshold) if mean_threshold > 0 else 0
        
        metrics = {
            'mean_threshold': mean_threshold,
            'std_threshold': std_threshold,
            'cv_threshold': cv_threshold,  # Coefficient of variation
            'min_threshold': float(np.min(thresholds)),
            'max_threshold': float(np.max(thresholds)),
            'range_threshold': float(np.max(thresholds) - np.min(thresholds)),
            'individual_thresholds': [float(t) for t in thresholds],
        }
        
        # Alert flags for production readiness
        metrics['is_stable'] = std_threshold <= 0.05
        metrics['stability_alert'] = std_threshold > 0.05
        metrics['status'] = 'STABLE' if metrics['is_stable'] else 'UNSTABLE'
        
        return metrics


class FeatureImportanceAnalysis:
    """Extract and analyze feature importance across folds."""
    
    @staticmethod
    def extract_importance(model: xgb.XGBClassifier, feature_names: List[str]) -> Dict:
        """
        Extract feature importance from XGBoost model.
        
        Parameters
        ----------
        model : XGBClassifier
            Trained XGBoost model
        feature_names : list of str
            Feature names in order
        
        Returns
        -------
        dict
            Feature importance by different metrics (gain, cover, frequency)
        """
        try:
            booster = model.get_booster()
            
            # Get different importance types
            importance_gain = booster.get_score(importance_type='gain')
            importance_cover = booster.get_score(importance_type='cover')
            importance_freq = booster.get_score(importance_type='frequency')
            
            # Convert to feature-indexed dictionaries
            importance = {
                'gain': {feature_names[int(k.replace('f', ''))]: v 
                        for k, v in importance_gain.items()},
                'cover': {feature_names[int(k.replace('f', ''))]: v 
                         for k, v in importance_cover.items()},
                'frequency': {feature_names[int(k.replace('f', ''))]: v 
                             for k, v in importance_freq.items()},
            }
            
            return importance
        except Exception as e:
            logger.warning(f"Could not extract importance: {e}")
            return {'gain': {}, 'cover': {}, 'frequency': {}}
    
    @staticmethod
    def aggregate_importance(fold_importances: List[Dict], n_top: int = 15) -> Dict:
        """
        Aggregate feature importance across folds.
        
        Parameters
        ----------
        fold_importances : list of dict
            Importance dicts from each fold
        n_top : int
            Number of top features to report
        
        Returns
        -------
        dict
            Aggregated importance with stability metrics
        """
        
        # Aggregate gain importance
        all_gains = {}
        for fold_imp in fold_importances:
            for feat, gain in fold_imp.get('gain', {}).items():
                if feat not in all_gains:
                    all_gains[feat] = []
                all_gains[feat].append(gain)
        
        # Compute mean and std for each feature
        aggregated = {}
        for feat, gains in all_gains.items():
            aggregated[feat] = {
                'mean_gain': float(np.mean(gains)),
                'std_gain': float(np.std(gains)),
                'cv_gain': float(np.std(gains) / np.mean(gains)) if np.mean(gains) > 0 else 0,
                'n_folds': len(gains),
            }
        
        # Sort by mean gain
        sorted_features = sorted(aggregated.items(), 
                                key=lambda x: x[1]['mean_gain'], 
                                reverse=True)
        
        top_features = dict(sorted_features[:n_top])
        
        return {
            'top_features': top_features,
            'n_features_tracked': len(aggregated),
            'feature_stability': {
                'stable_features': sum(1 for f in top_features.values() if f['cv_gain'] <= 0.2),
                'unstable_features': sum(1 for f in top_features.values() if f['cv_gain'] > 0.2),
            }
        }


class SHAPAnalyzer:
    """SHAP value analysis for model explainability."""
    
    @staticmethod
    def compute_shap_values(model: xgb.XGBClassifier, X_val: pd.DataFrame, n_samples: int = 100):
        """
        Compute SHAP values (requires shap package).
        
        Parameters
        ----------
        model : XGBClassifier
            Trained model
        X_val : pd.DataFrame
            Validation data
        n_samples : int
            Number of samples for explainer (for speed)
        
        Returns
        -------
        dict or None
            SHAP analysis or None if shap unavailable
        """
        try:
            import shap
            
            # Use subset for speed
            X_sample = X_val.iloc[:min(n_samples, len(X_val))]
            
            # Create explainer
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
            
            # Get mean absolute SHAP values per feature
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # For binary classification
            
            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            
            feature_importance_shap = {
                X_val.columns[i]: float(mean_abs_shap[i])
                for i in range(len(X_val.columns))
            }
            
            # Sort by importance
            sorted_shap = dict(sorted(feature_importance_shap.items(),
                                     key=lambda x: x[1], reverse=True))
            
            return {
                'top_features_shap': dict(list(sorted_shap.items())[:15]),
                'mean_abs_shap': feature_importance_shap,
            }
        
        except ImportError:
            logger.warning("SHAP not installed. Skipping SHAP analysis. Install with: pip install shap")
            return None
        except Exception as e:
            logger.warning(f"SHAP computation failed: {e}")
            return None


class EnsemblePredictor:
    """Ensemble predictions from multiple fold models."""
    
    def __init__(self, models_list: List, calibrators_list: List):
        """
        Initialize ensemble.
        
        Parameters
        ----------
        models_list : list of XGBClassifier
            Trained models from each fold
        calibrators_list : list of CalibratedModel
            Calibrators from each fold
        """
        self.models = models_list
        self.calibrators = calibrators_list
        self.n_models = len(models_list)
    
    def predict_proba_ensemble(self, X) -> np.ndarray:
        """
        Average probabilities across all fold models.
        
        Parameters
        ----------
        X : pd.DataFrame or array-like
            Features to predict
        
        Returns
        -------
        array
            Averaged probabilities for positive class
        """
        proba_list = []
        
        for model, calibrator in zip(self.models, self.calibrators):
            y_proba = calibrator.predict_proba(X)[:, 1]
            proba_list.append(y_proba)
        
        # Average across folds
        ensemble_proba = np.mean(proba_list, axis=0)
        
        return ensemble_proba
    
    def predict_ensemble(self, X, threshold: float = 0.5) -> np.ndarray:
        """
        Make binary predictions using ensemble.
        
        Parameters
        ----------
        X : pd.DataFrame or array-like
            Features
        threshold : float
            Classification threshold
        
        Returns
        -------
        array
            Binary predictions
        """
        proba = self.predict_proba_ensemble(X)
        return (proba >= threshold).astype(int)


class DriftSimulator:
    """Simulate fraud rate drift and test model robustness."""
    
    def __init__(self, cost_evaluator):
        """
        Initialize simulator.
        
        Parameters
        ----------
        cost_evaluator : CostEvaluator
            Cost evaluator instance
        """
        self.cost_evaluator = cost_evaluator
    
    def simulate_drift(self, y_true, y_pred_proba, threshold, 
                      fraud_rate_scenarios=[0.04, 0.06, 0.10]) -> Dict:
        """
        Simulate model performance under different fraud rates.
        
        Parameters
        ----------
        y_true : array-like
            True labels from real data
        y_pred_proba : array-like
            Model predictions
        threshold : float
            Classification threshold
        fraud_rate_scenarios : list of float
            Fraud rates to simulate
        
        Returns
        -------
        dict
            Performance metrics at each fraud rate
        """
        
        original_fraud_rate = np.mean(y_true)
        results = {}
        
        for target_rate in fraud_rate_scenarios:
            # Resample to match target fraud rate
            n_fraud = max(1, int(len(y_true) * target_rate))
            n_non_fraud = len(y_true) - n_fraud
            
            fraud_indices = np.where(y_true == 1)[0]
            non_fraud_indices = np.where(y_true == 0)[0]
            
            if len(fraud_indices) < n_fraud:
                fraud_sample_idx = np.random.choice(fraud_indices, n_fraud, replace=True)
            else:
                fraud_sample_idx = np.random.choice(fraud_indices, n_fraud, replace=False)
            
            if len(non_fraud_indices) < n_non_fraud:
                non_fraud_sample_idx = np.random.choice(non_fraud_indices, n_non_fraud, replace=True)
            else:
                non_fraud_sample_idx = np.random.choice(non_fraud_indices, n_non_fraud, replace=False)
            
            sample_idx = np.concatenate([fraud_sample_idx, non_fraud_sample_idx])
            
            y_sample = y_true[sample_idx]
            proba_sample = y_pred_proba[sample_idx]
            
            # Compute metrics
            y_pred = (proba_sample >= threshold).astype(int)
            
            tn, fp, fn, tp = np.array([(y_pred == 0) & (y_sample == 0)]).sum(), \
                             np.array([(y_pred == 1) & (y_sample == 0)]).sum(), \
                             np.array([(y_pred == 0) & (y_sample == 1)]).sum(), \
                             np.array([(y_pred == 1) & (y_sample == 1)]).sum()
            
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            cost = self.cost_evaluator.expected_cost(y_sample, proba_sample, threshold)
            
            results[f'{target_rate:.0%}'] = {
                'fraud_rate': float(target_rate),
                'recall': float(recall),
                'fpr': float(fpr),
                'expected_cost': float(cost),
                'n_samples': len(y_sample),
            }
        
        # Alert if recall drops below constraint
        results['constraint_violations'] = sum(
            1 for r in results.values() 
            if isinstance(r, dict) and r.get('recall', 1) < 0.50
        )
        results['constraint_status'] = 'PASS' if results['constraint_violations'] == 0 else 'FAIL'
        
        return results


class CalibrationDiagnostics:
    """Diagnose calibration quality."""
    
    @staticmethod
    def compute_brier_score(y_true, y_pred_proba_uncalibrated, y_pred_proba_calibrated) -> Dict:
        """
        Compare calibration before and after.
        
        Parameters
        ----------
        y_true : array-like
            True labels
        y_pred_proba_uncalibrated : array-like
            Uncalibrated probabilities
        y_pred_proba_calibrated : array-like
            Calibrated probabilities
        
        Returns
        -------
        dict
            Brier scores and improvement metrics
        """
        
        brier_uncal = float(brier_score_loss(y_true, y_pred_proba_uncalibrated))
        brier_cal = float(brier_score_loss(y_true, y_pred_proba_calibrated))
        improvement = float((brier_uncal - brier_cal) / brier_uncal * 100) if brier_uncal > 0 else 0
        
        return {
            'brier_uncalibrated': brier_uncal,
            'brier_calibrated': brier_cal,
            'improvement_percent': improvement,
            'calibration_helped': improvement > 5,  # >5% improvement threshold
        }
    
    @staticmethod
    def compute_reliability_curve(y_true, y_pred_proba, n_bins=10) -> Dict:
        """
        Compute reliability curve (expected vs observed frequency).
        
        Parameters
        ----------
        y_true : array-like
            True labels
        y_pred_proba : array-like
            Predicted probabilities
        n_bins : int
            Number of bins
        
        Returns
        -------
        dict
            Reliability metrics by bin
        """
        
        bins = np.linspace(0, 1, n_bins + 1)
        reliability = {}
        
        for i in range(n_bins):
            bin_mask = (y_pred_proba >= bins[i]) & (y_pred_proba < bins[i+1])
            if bin_mask.sum() == 0:
                continue
            
            expected_prob = (bins[i] + bins[i+1]) / 2
            observed_freq = np.mean(y_true[bin_mask])
            
            reliability[f'bin_{i}'] = {
                'expected_prob': float(expected_prob),
                'observed_freq': float(observed_freq),
                'calibration_error': abs(float(expected_prob - observed_freq)),
                'n_samples': int(bin_mask.sum()),
            }
        
        # Compute expected calibration error
        ece = float(np.mean([v['calibration_error'] for v in reliability.values()]))
        reliability['expected_calibration_error'] = ece
        
        return reliability


if __name__ == '__main__':
    print("Advanced evaluation metrics module loaded.")
