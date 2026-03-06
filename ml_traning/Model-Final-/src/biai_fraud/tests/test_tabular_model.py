import pytest
import numpy as np
import pandas as pd
import tempfile
from pathlib import Path

from biai_fraud.tabular.train import train_tabular_model, CostEvaluator
from biai_fraud.data.split_data import create_splits
from biai_fraud.preprocessing.pipeline import FraudPreprocessor


CONFIG_PATH = "src/config/default.yaml"


def prepare_test_data(n=200):
    """Prepare preprocessed X and matching y for testing."""
    df = pd.read_csv("tabular_dataset.csv")
    df = df.head(n).copy()
    prep = FraudPreprocessor(config_path=CONFIG_PATH)
    X = prep.fit_transform(df)
    y = df['FraudFound_P'].astype(int).iloc[:len(X)].reset_index(drop=True)
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    X = X.reset_index(drop=True)
    return X, y


class TestCostEvaluator:
    """Tests for cost-sensitive metric computation."""
    
    def test_expected_cost_calculation(self):
        """Test expected cost calculation."""
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred_proba = np.array([0.1, 0.9, 0.8, 0.2, 0.7])
        
        evaluator = CostEvaluator(fp_cost=100, fn_cost=500)
        cost = evaluator.expected_cost(y_true, y_pred_proba, threshold=0.5)
        
        # With threshold 0.5:
        # Predictions: [0, 1, 1, 0, 1] (matches y_true exactly)
        # FP=0, FN=0, so cost should be 0
        assert cost == 0.0
    
    def test_optimal_threshold_respects_recall(self):
        """Test that optimal threshold respects minimum recall constraint."""
        y_true = np.array([0]*95 + [1]*5)  # Highly imbalanced
        y_pred_proba = np.concatenate([
            np.random.uniform(0, 0.3, 95),  # Negatives
            np.random.uniform(0.7, 1.0, 5),  # Positives  
        ])
        
        evaluator = CostEvaluator(fp_cost=100, fn_cost=500)
        threshold, metrics = evaluator.optimal_threshold(y_true, y_pred_proba, min_recall=0.5)
        
        # Verify recall is >= 0.5
        assert metrics['recall'] >= 0.5
        assert 0 <= threshold <= 1


class TestTabularModel:
    """Tests for tabular model training."""
    
    def test_train_model_returns_artifacts(self):
        """Test that training returns all required artifacts."""
        X, y = prepare_test_data(500)  # Larger sample for more fraud cases
        
        # Split into train/val
        splits = create_splits(X, y, output_dir=tempfile.mkdtemp())
        train_idx, val_idx = splits['folds'][0]
        
        X_train = X.iloc[train_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        X_val = X.iloc[val_idx].reset_index(drop=True)
        y_val = y.iloc[val_idx].reset_index(drop=True)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            result = train_tabular_model(X_train, y_train, X_val, y_val, output_dir=tmpdir)
        
        # Check all artifacts present
        assert 'model' in result
        assert 'calibrator' in result
        assert 'threshold' in result
        assert 'metrics' in result
        
        # Check model has expected methods
        assert hasattr(result['model'], 'predict_proba')
        assert hasattr(result['calibrator'], 'predict_proba')
    
    def test_model_saves_artifacts(self):
        """Test that model artifacts are saved to disk."""
        X, y = prepare_test_data(500)
        
        splits = create_splits(X, y, output_dir=tempfile.mkdtemp())
        train_idx, val_idx = splits['folds'][0]
        
        X_train = X.iloc[train_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        X_val = X.iloc[val_idx].reset_index(drop=True)
        y_val = y.iloc[val_idx].reset_index(drop=True)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            result = train_tabular_model(X_train, y_train, X_val, y_val, output_dir=tmpdir)
            
            # Check files exist
            assert Path(tmpdir, 'xgb_model.pkl').exists()
            assert Path(tmpdir, 'calibrator.pkl').exists()
            assert Path(tmpdir, 'threshold.json').exists()
    
    def test_model_produces_valid_probabilities(self):
        """Test that model produces valid probability predictions."""
        X, y = prepare_test_data(500)
        
        splits = create_splits(X, y, output_dir=tempfile.mkdtemp())
        train_idx, val_idx = splits['folds'][0]
        
        X_train = X.iloc[train_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        X_val = X.iloc[val_idx].reset_index(drop=True)
        y_val = y.iloc[val_idx].reset_index(drop=True)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            result = train_tabular_model(X_train, y_train, X_val, y_val, output_dir=tmpdir)
        
        # Get predictions
        y_pred_proba = result['calibrator'].predict_proba(X_val)[:, 1]
        
        # Check valid probabilities
        assert np.all(y_pred_proba >= 0) and np.all(y_pred_proba <= 1)
        assert not np.isnan(y_pred_proba).any()
    
    def test_threshold_in_valid_range(self):
        """Test that optimal threshold is in [0, 1]."""
        X, y = prepare_test_data(500)
        
        splits = create_splits(X, y, output_dir=tempfile.mkdtemp())
        train_idx, val_idx = splits['folds'][0]
        
        X_train = X.iloc[train_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        X_val = X.iloc[val_idx].reset_index(drop=True)
        y_val = y.iloc[val_idx].reset_index(drop=True)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            result = train_tabular_model(X_train, y_train, X_val, y_val, output_dir=tmpdir)
        
        assert 0 <= result['threshold'] <= 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
