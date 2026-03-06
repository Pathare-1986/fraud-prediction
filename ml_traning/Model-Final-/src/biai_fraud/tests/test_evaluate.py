"""
Tests for holdout evaluation and inference pipeline.
"""

import pytest
import numpy as np
import pandas as pd
import tempfile

from biai_fraud.tabular.evaluate import evaluate_holdout, InferenceEngine
from biai_fraud.tabular.train import CostEvaluator


class TestEvaluateHoldout:
    def test_evaluate_holdout_basic(self):
        # simple dataset
        y = np.array([0] * 90 + [1] * 10)
        X = pd.DataFrame(np.random.randn(100, 5), columns=[f'f{i}' for i in range(5)])
        models = []
        calibrators = []
        # create dummy calibrator returning random probs
        class DummyCal:
            def predict_proba(self, X):
                n = X.shape[0]
                return np.column_stack([np.random.rand(n), np.random.rand(n)])
        for _ in range(3):
            models.append(None)
            calibrators.append(DummyCal())
        threshold = 0.5
        cost = CostEvaluator(fp_cost=100, fn_cost=500)

        metrics = evaluate_holdout(X, y, models, calibrators, threshold, cost)
        assert 'roc_auc' in metrics
        assert 'expected_cost' in metrics
        assert 0 <= metrics['roc_auc'] <= 1
        assert metrics['threshold'] == threshold

    def test_evaluate_with_fairness(self):
        y = np.array([0,1,0,1,0,1])
        X = pd.DataFrame(np.zeros((6,3)))
        models = [None]
        class DummyCal:
            def predict_proba(self, X):
                return np.column_stack([np.zeros(len(X)), np.array([0,1,0,1,0,1])])
        calibrators = [DummyCal()]
        threshold = 0.5
        cost = CostEvaluator(100,500)
        sensitive = np.array(['A','B','A','B','A','B'])
        metrics = evaluate_holdout(X, y, models, calibrators, threshold, cost, sensitive_attr=sensitive)
        assert 'fairness' in metrics
        assert 'equal_opportunity_difference' in metrics['fairness']


class TestInferenceEngine:
    def test_predict_consistency(self):
        # two calibrators that output fixed offsets
        class Cal1:
            def predict_proba(self, X):
                n = len(X)
                return np.column_stack([np.full(n,0.5), np.full(n,0.6)])
        class Cal2:
            def predict_proba(self, X):
                n = len(X)
                return np.column_stack([np.full(n,0.5), np.full(n,0.4)])
        models=[None,None]
        calibrators=[Cal1(),Cal2()]
        engine = InferenceEngine(models, calibrators, threshold=0.55, feature_names=["a","b"])
        X = pd.DataFrame(np.random.randn(3,2), columns=["a","b"])
        proba = engine.predict_proba(X)
        assert np.allclose(proba, 0.5)
        pred = engine.predict(X)
        assert (pred == 1).sum() == 0  # threshold=0.55, proba=0.5 -> predict=0
        # test that threshold and feature_names are preserved
        assert engine.threshold == 0.55
        assert engine.feature_names == ["a","b"]


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
