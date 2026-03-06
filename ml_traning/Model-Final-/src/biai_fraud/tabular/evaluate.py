"""
Holdout evaluation and inference utilities for final validation and deployment.

Phase 4 requirements:
- Evaluate ensemble on held-out test set
- Verify business constraints and fairness
- Provide simple inference pipeline for production
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from typing import List, Optional, Dict
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, confusion_matrix, auc
)

from biai_fraud.tabular.train import CostEvaluator

logger = logging.getLogger(__name__)


def _compute_pr_auc(y_true, y_pred_proba):
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    return auc(recall, precision)


def _compute_fairness_metrics(y_true, y_pred, sensitive_attr):
    unique = np.unique(sensitive_attr)
    fairness = {}
    for group in unique:
        mask = sensitive_attr == group
        y_t = y_true[mask]
        y_p = y_pred[mask]
        tp = ((y_p == 1) & (y_t == 1)).sum()
        fn = ((y_p == 0) & (y_t == 1)).sum()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        fairness[f'group_{group}_recall'] = float(recall)
    recalls = [fairness[k] for k in fairness]
    fairness['equal_opportunity_difference'] = float(np.max(recalls) - np.min(recalls))
    return fairness


def evaluate_holdout(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    models: List,
    calibrators: List,
    threshold: float,
    cost_evaluator: CostEvaluator,
    sensitive_attr: Optional[pd.Series] = None,
) -> Dict:
    """
    Evaluate models on held-out set using ensemble.

    Parameters
    ----------
    X_test : DataFrame of features for holdout set
    y_test : Series of true labels
    models : list
        Trained XGBoost models (per fold)
    calibrators : list
        Corresponding Platt calibrators
    threshold : float
        Classification threshold to use on ensemble
    cost_evaluator : CostEvaluator
        Evaluator instantiated with business costs
    sensitive_attr : Series, optional
        Sensitive attribute for fairness metrics

    Returns
    -------
    dict
        Dictionary of evaluation metrics
    """

    # ensemble probabilities
    proba_list = []
    for model, cal in zip(models, calibrators):
        p = cal.predict_proba(X_test)[:, 1]
        proba_list.append(p)
    ensemble_proba = np.mean(proba_list, axis=0)
    ensemble_pred = (ensemble_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, ensemble_pred).ravel()

    metrics = {
        'n_samples': len(y_test),
        'roc_auc': float(roc_auc_score(y_test, ensemble_proba)),
        'pr_auc': float(_compute_pr_auc(y_test, ensemble_proba)),
        'precision': float(tp / (tp + fp) if (tp + fp) > 0 else 0),
        'recall': float(tp / (tp + fn) if (tp + fn) > 0 else 0),
        'specificity': float(tn / (tn + fp) if (tn + fp) > 0 else 0),
        'f1': float(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0),
        'true_positives': int(tp),
        'false_positives': int(fp),
        'true_negatives': int(tn),
        'false_negatives': int(fn),
        'expected_cost': float(cost_evaluator.expected_cost(y_test, ensemble_proba, threshold)),
        'threshold': float(threshold),
    }

    if sensitive_attr is not None:
        metrics['fairness'] = _compute_fairness_metrics(y_test, ensemble_pred, sensitive_attr)

    return metrics


class InferenceEngine:
    """Simple ensemble inference pipeline for deployment."""

    def __init__(
        self,
        models: List,
        calibrators: List,
        threshold: float,
        feature_names: Optional[List[str]] = None,
    ):
        self.models = models
        self.calibrators = calibrators
        self.threshold = threshold
        self.feature_names = feature_names

    def predict_proba(self, X) -> np.ndarray:
        """Return ensemble probability of positive class."""
        if isinstance(X, pd.DataFrame) and self.feature_names is not None:
            # ensure column order matches
            X = X[self.feature_names]

        proba_list = []
        for model, cal in zip(self.models, self.calibrators):
            p = cal.predict_proba(X)[:, 1]
            proba_list.append(p)
        return np.mean(proba_list, axis=0)

    def predict(self, X) -> np.ndarray:
        """Binary predictions using the ensemble threshold."""
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def save(self, path: str):
        """Serialize engine (models, calibrators, threshold, features)."""
        import pickle
        data = {
            'models': self.models,
            'calibrators': self.calibrators,
            'threshold': self.threshold,
            'feature_names': self.feature_names,
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        logger.info(f"Inference engine saved to {path}")

    @classmethod
    def load(cls, path: str) -> 'InferenceEngine':
        import pickle
        with open(path, 'rb') as f:
            data = pickle.load(f)
        engine = cls(
            models=data['models'],
            calibrators=data['calibrators'],
            threshold=data['threshold'],
            feature_names=data.get('feature_names'),
        )
        return engine


if __name__ == '__main__':
    print("Evaluate and inference utilities loaded.")
