"""
Tests for advanced metrics and enhanced CV.

Tests:
1. Threshold stability analysis
2. Feature importance aggregation
3. SHAP analysis (if available)
4. Ensemble predictions
5. Drift simulation
6. Calibration diagnostics
7. Enhanced CV orchestration
"""

import pytest
import numpy as np
import pandas as pd
import json
import tempfile
import os
from pathlib import Path

from biai_fraud.tabular.advanced_metrics import (
    ThresholdStabilityAnalysis,
    FeatureImportanceAnalysis,
    EnsemblePredictor,
    DriftSimulator,
    CalibrationDiagnostics,
)
from biai_fraud.tabular.train import CostEvaluator
from biai_fraud.data.split_data import create_splits
import xgboost as xgb


class TestThresholdStabilityAnalysis:
    """Test threshold stability metrics."""
    
    def test_stable_thresholds(self):
        """Test that consistent thresholds are marked as stable."""
        thresholds = [0.50, 0.51, 0.49, 0.50, 0.52]
        result = ThresholdStabilityAnalysis.compute_stability(thresholds)
        
        assert result['is_stable'] == True
        assert result['std_threshold'] <= 0.05
        assert 0.48 <= result['mean_threshold'] <= 0.52
        assert result['status'] == 'STABLE'
    
    def test_unstable_thresholds(self):
        """Test that varying thresholds trigger alert."""
        thresholds = [0.30, 0.50, 0.65, 0.20, 0.75]
        result = ThresholdStabilityAnalysis.compute_stability(thresholds)
        
        assert result['is_stable'] == False
        assert result['stability_alert'] == True
        assert result['status'] == 'UNSTABLE'
    
    def test_threshold_range_metrics(self):
        """Test range and CV metrics."""
        thresholds = [0.40, 0.50, 0.60]
        result = ThresholdStabilityAnalysis.compute_stability(thresholds)
        
        assert 'min_threshold' in result
        assert 'max_threshold' in result
        assert np.isclose(result['max_threshold'] - result['min_threshold'], 0.20)
        assert 0 <= result['cv_threshold'] <= 1


class TestFeatureImportanceAnalysis:
    """Test feature importance extraction and aggregation."""
    
    def test_aggregate_importance_produces_top_features(self):
        """Test that aggregation produces top 15 features."""
        # Mock importance dicts for 2 folds
        fold1_imp = {
            'gain': {f'feature_{i}': 100 - i for i in range(20)},
            'cover': {f'feature_{i}': 50 - i for i in range(20)},
        }
        fold2_imp = {
            'gain': {f'feature_{i}': 95 - i for i in range(20)},
            'cover': {f'feature_{i}': 48 - i for i in range(20)},
        }
        
        agg = FeatureImportanceAnalysis.aggregate_importance([fold1_imp, fold2_imp], n_top=15)
        
        assert 'top_features' in agg
        assert len(agg['top_features']) == 15
        assert 'feature_0' in agg['top_features']
    
    def test_importance_stability_metrics(self):
        """Test that stability metrics are computed."""
        fold1_imp = {'gain': {f'f{i}': 100 - i*10 for i in range(10)}}
        fold2_imp = {'gain': {f'f{i}': 105 - i*10 for i in range(10)}}
        
        agg = FeatureImportanceAnalysis.aggregate_importance([fold1_imp, fold2_imp], n_top=10)
        
        assert 'feature_stability' in agg
        assert 'stable_features' in agg['feature_stability']
        assert 'unstable_features' in agg['feature_stability']


class TestEnsemblePredictor:
    """Test ensemble prediction aggregation."""
    
    def test_ensemble_proba_averaging(self):
        """Test that ensemble averages fold probabilities."""
        # Create mock models and calibrators
        from biai_fraud.tabular.train import CalibratedModel
        
        np.random.seed(42)
        X_test = np.random.randn(100, 10)
        
        # Mock calibrators that return fixed probabilities
        class MockCalibrator:
            def __init__(self, proba_offset):
                self.offset = proba_offset
            
            def predict_proba(self, X):
                n = X.shape[0]
                p_neg = 0.5 - self.offset
                p_pos = 0.5 + self.offset
                return np.column_stack([np.full(n, p_neg), np.full(n, p_pos)])
        
        calibrators = [
            MockCalibrator(0.0),
            MockCalibrator(0.05),
            MockCalibrator(-0.05),
        ]
        models = [None] * 3  # Dummy
        
        ensemble = EnsemblePredictor(models, calibrators)
        proba = ensemble.predict_proba_ensemble(X_test)
        
        assert proba.shape == (100,)
        assert np.all((proba >= 0) & (proba <= 1))
        assert 0.45 <= proba.mean() <= 0.55  # Should average around 0.5
    
    def test_ensemble_binary_predictions(self):
        """Test ensemble binary predictions."""
        class MockCalibrator:
            def predict_proba(self, X):
                n = X.shape[0]
                return np.column_stack([np.random.rand(n), np.random.rand(n)])
        
        calibrators = [MockCalibrator() for _ in range(3)]
        models = [None] * 3
        
        ensemble = EnsemblePredictor(models, calibrators)
        y_pred = ensemble.predict_ensemble(np.random.randn(50, 10), threshold=0.5)
        
        assert y_pred.shape == (50,)
        assert np.all((y_pred == 0) | (y_pred == 1))


class TestDriftSimulator:
    """Test drift sensitivity simulation."""
    
    def test_drift_simulation_produces_metrics(self):
        """Test that drift simulator generates metrics for each rate."""
        cost_evaluator = CostEvaluator(100, 500)
        simulator = DriftSimulator(cost_evaluator)
        
        y_true = np.array([0] * 94 + [1] * 6)  # 6% fraud
        y_pred_proba = np.random.rand(100)
        threshold = 0.5
        
        results = simulator.simulate_drift(
            y_true, y_pred_proba, threshold,
            fraud_rate_scenarios=[0.04, 0.06, 0.10]
        )
        
        assert '4%' in results
        assert '6%' in results
        assert '10%' in results
        assert results['constraint_status'] in ['PASS', 'FAIL']
    
    def test_drift_recall_constraint(self):
        """Test that recall constraint violations are tracked."""
        cost_evaluator = CostEvaluator(100, 500)
        simulator = DriftSimulator(cost_evaluator)
        
        # Construct data where high fraud rate will hurt recall
        y_true = np.array([0] * 900 + [1] * 100)
        y_pred_proba = np.random.rand(1000)
        threshold = 0.9  # Very high threshold = low recall
        
        results = simulator.simulate_drift(
            y_true, y_pred_proba, threshold,
            fraud_rate_scenarios=[0.10]
        )
        
        assert 'constraint_violations' in results


class TestCalibrationDiagnostics:
    """Test calibration quality metrics."""
    
    def test_brier_score_improvement(self):
        """Test that Brier score is computed."""
        y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        y_uncal = np.array([0.4, 0.6, 0.3, 0.7, 0.2, 0.8, 0.1, 0.9])
        y_cal = np.array([0.3, 0.7, 0.25, 0.75, 0.15, 0.85, 0.05, 0.95])
        
        result = CalibrationDiagnostics.compute_brier_score(y_true, y_uncal, y_cal)
        
        assert 'brier_uncalibrated' in result
        assert 'brier_calibrated' in result
        assert 'calibration_helped' in result
        assert result['brier_uncalibrated'] >= 0
        assert result['brier_calibrated'] >= 0
    
    def test_reliability_curve(self):
        """Test reliability curve computation."""
        y_true = np.array([0] * 50 + [1] * 50)
        y_pred_proba = np.concatenate([
            np.random.uniform(0, 0.4, 50),
            np.random.uniform(0.6, 1.0, 50),
        ])
        
        result = CalibrationDiagnostics.compute_reliability_curve(y_true, y_pred_proba, n_bins=5)
        
        assert 'expected_calibration_error' in result
        assert 0 <= result['expected_calibration_error'] <= 1
        assert len([k for k in result.keys() if k.startswith('bin_')]) > 0


class TestEnhancedCVIntegration:
    """Integration tests for enhanced CV."""
    
    def test_enhanced_cv_produces_threshold_stability(self):
        """Test that enhanced CV tracks threshold stability."""
        # Create simple dataset
        np.random.seed(42)
        n_samples = 200
        n_features = 10
        
        X = pd.DataFrame(np.random.randn(n_samples, n_features), 
                        columns=[f'feature_{i}' for i in range(n_features)])
        y = pd.Series(np.random.binomial(1, 0.1, n_samples))
        
        # Create splits
        with tempfile.TemporaryDirectory() as tmpdir:
            splits_dict = create_splits(
                X, y, config_path='src/config/default.yaml',
                output_dir=tmpdir, seed=100
            )
            
            # Import enhanced CV
            from biai_fraud.tabular.enhanced_cross_validate import EnhancedCVEvaluator
            
            evaluator = EnhancedCVEvaluator()
            
            # Run enhanced CV (limit to 2 folds for speed)
            splits_dict['folds'] = splits_dict['folds'][:2]
            
            result = evaluator.run_enhanced_cv(
                X, y, splits_dict,
                feature_names=X.columns.tolist(),
                output_dir=tmpdir,
                compute_shap=False,
                simulate_drift=False,
            )
            
            assert 'threshold_stability' in result
            assert 'mean_threshold' in result['threshold_stability']
            assert 'std_threshold' in result['threshold_stability']
            assert 'status' in result['threshold_stability']


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
