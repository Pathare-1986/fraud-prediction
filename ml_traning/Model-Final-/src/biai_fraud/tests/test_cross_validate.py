import pytest
import numpy as np
import pandas as pd
import tempfile
import json
from pathlib import Path

from biai_fraud.tabular.cross_validate import CVEvaluator
from biai_fraud.tabular.hyperopt import hyperparameter_search, CostSensitiveScorer
from biai_fraud.data.split_data import create_splits
from biai_fraud.preprocessing.pipeline import FraudPreprocessor


CONFIG_PATH = "src/config/default.yaml"


def prepare_test_data(n=500):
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


class TestCostSensitiveScorer:
    """Tests for cost-sensitive scoring."""
    
    def test_scorer_returns_negative_cost(self):
        """Test that scorer returns negative cost."""
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred_proba = np.array([0.1, 0.9, 0.8, 0.2, 0.7])
        
        scorer = CostSensitiveScorer(fp_cost=100, fn_cost=500, threshold=0.5)
        score = scorer(y_true, y_pred_proba)
        
        # Score should be negative (negative cost)
        assert score <= 0


class TestCVEvaluator:
    """Tests for cross-validation orchestration."""
    
    def test_cv_runs_successfully(self):
        """Test that CV completes without errors."""
        X, y = prepare_test_data(300)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            splits = create_splits(X, y, output_dir=tmpdir)
            
            cv = CVEvaluator(config_path=CONFIG_PATH)
            results = cv.run_cv(X, y, splits, output_dir=tmpdir)
        
        assert 'fold_results' in results
        assert 'aggregate_metrics' in results
        assert 'models' in results
        assert len(results['fold_results']) == 5  # 5 folds
    
    def test_cv_produces_metrics(self):
        """Test that CV produces all required metrics."""
        X, y = prepare_test_data(300)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            splits = create_splits(X, y, output_dir=tmpdir)
            
            cv = CVEvaluator(config_path=CONFIG_PATH)
            results = cv.run_cv(X, y, splits, output_dir=tmpdir)
        
        # Check first fold has all metrics
        fold_0 = results['fold_results'][0]
        required_metrics = [
            'fold', 'threshold', 'n_samples', 'roc_auc',
            'precision', 'recall', 'expected_cost', 'pr_auc'
        ]
        for metric in required_metrics:
            assert metric in fold_0
    
    def test_cv_aggregate_metrics(self):
        """Test that aggregation produces mean and std."""
        X, y = prepare_test_data(300)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            splits = create_splits(X, y, output_dir=tmpdir)
            
            cv = CVEvaluator(config_path=CONFIG_PATH)
            results = cv.run_cv(X, y, splits, output_dir=tmpdir)
        
        agg = results['aggregate_metrics']
        
        # Check structure
        assert 'roc_auc' in agg
        assert agg['roc_auc']['mean'] > 0
        assert agg['roc_auc']['std'] >= 0
    
    def test_cv_saves_results(self):
        """Test that CV results are saved to disk."""
        X, y = prepare_test_data(300)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            splits = create_splits(X, y, output_dir=tmpdir)
            
            cv = CVEvaluator(config_path=CONFIG_PATH)
            results = cv.run_cv(X, y, splits, output_dir=tmpdir)
            
            # Check file exists
            results_path = Path(tmpdir) / 'cv_results.json'
            assert results_path.exists()
            
            # Verify JSON is valid
            with open(results_path) as f:
                data = json.load(f)
            assert 'fold_results' in data
            assert 'aggregate_metrics' in data
    
    def test_cv_models_are_trained(self):
        """Test that all fold models are trained."""
        X, y = prepare_test_data(300)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            splits = create_splits(X, y, output_dir=tmpdir)
            
            cv = CVEvaluator(config_path=CONFIG_PATH)
            results = cv.run_cv(X, y, splits, output_dir=tmpdir)
        
        # Check models
        assert len(results['models']) == 5
        assert all(hasattr(m, 'predict_proba') for m in results['models'])


class TestHyperparameterSearch:
    """Tests for hyperparameter optimization."""
    
    def test_hyperopt_runs_successfully(self):
        """Test that hyperparameter search completes."""
        X, y = prepare_test_data(300)
        
        splits = create_splits(X, y, output_dir=tempfile.mkdtemp())
        train_idx, val_idx = splits['folds'][0]
        
        X_train = X.iloc[train_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        X_val = X.iloc[val_idx].reset_index(drop=True)
        y_val = y.iloc[val_idx].reset_index(drop=True)
        
        # Small grid for testing
        param_grid = {
            'max_depth': [3, 5],
            'learning_rate': [0.1],
        }
        
        result = hyperparameter_search(
            X_train, y_train, X_val, y_val,
            param_grid=param_grid,
            cv_folds=2,
        )
        
        assert 'best_model' in result
        assert 'best_params' in result
        assert 'best_score' in result
    
    def test_hyperopt_best_model_is_fitted(self):
        """Test that best model is already fitted."""
        X, y = prepare_test_data(300)
        
        splits = create_splits(X, y, output_dir=tempfile.mkdtemp())
        train_idx, val_idx = splits['folds'][0]
        
        X_train = X.iloc[train_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        X_val = X.iloc[val_idx].reset_index(drop=True)
        y_val = y.iloc[val_idx].reset_index(drop=True)
        
        param_grid = {
            'max_depth': [3, 5],
            'learning_rate': [0.1],
        }
        
        result = hyperparameter_search(
            X_train, y_train, X_val, y_val,
            param_grid=param_grid,
            cv_folds=2,
        )
        
        # Test predictions work
        y_pred = result['best_model'].predict(X_val)
        assert len(y_pred) == len(X_val)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
