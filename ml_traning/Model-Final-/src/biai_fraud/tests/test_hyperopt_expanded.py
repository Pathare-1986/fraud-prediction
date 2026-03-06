"""
Tests for expanded hyperparameter search.

Tests:
1. Stage 1 coarse search
2. Stage 2 fine search
3. Stage 3 regularization search
4. Multi-stage pipeline
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from biai_fraud.tabular.hyperopt_expanded import (
    ExpandedHyperparameterSearch,
    hyperparameter_search,
)


class TestCostSensitiveScorer:
    """Test cost-sensitive scoring."""
    
    def test_scorer_returns_negative_cost(self):
        """Test that scorer returns negative expected cost."""
        from biai_fraud.tabular.hyperopt_expanded import CostSensitiveScorer
        
        scorer = CostSensitiveScorer(fp_cost=100, fn_cost=500)
        
        # Mock estimator
        class MockModel:
            def predict_proba(self, X):
                return np.column_stack([
                    np.full(len(X), 0.4),
                    np.full(len(X), 0.6),
                ])
        
        X = np.random.randn(100, 10)
        y = np.random.binomial(1, 0.1, 100)
        
        score = scorer(MockModel(), X, y)
        
        assert score < 0  # Should be negative
        assert isinstance(score, (float, np.floating))


class TestStage1CoarseSearch:
    """Test Stage 1 coarse hyperparameter search."""
    
    def test_stage_1_completes(self):
        """Test that Stage 1 search completes successfully."""
        # Create toy dataset
        X, y = make_classification(
            n_samples=200, n_features=20, n_informative=10,
            n_redundant=5, n_classes=2, weights=[0.9, 0.1],
            random_state=42
        )
        
        search = ExpandedHyperparameterSearch(
            fp_cost=100, fn_cost=500,
            cv_folds=2, n_jobs=1
        )
        
        params, search_obj, results = search.stage_1_coarse_search(X, y)
        
        assert isinstance(params, dict)
        assert 'max_depth' in params
        assert 'learning_rate' in params
        assert 'subsample' in params
        assert params['max_depth'] in [3, 5, 7, 10]
        assert params['learning_rate'] in [0.05, 0.1, 0.2]
        assert params['subsample'] in [0.6, 0.8, 1.0]


class TestStage2FineSearch:
    """Test Stage 2 fine hyperparameter search."""
    
    def test_stage_2_completes(self):
        """Test that Stage 2 search completes."""
        X, y = make_classification(
            n_samples=200, n_features=20, n_informative=10,
            n_redundant=5, n_classes=2, weights=[0.9, 0.1],
            random_state=42
        )
        
        search = ExpandedHyperparameterSearch(
            fp_cost=100, fn_cost=500,
            cv_folds=2, n_jobs=1
        )
        
        # Stage 1 params
        stage1_params = {
            'max_depth': 5,
            'learning_rate': 0.1,
            'subsample': 0.8,
        }
        
        params, search_obj, results = search.stage_2_fine_search(X, y, stage1_params)
        
        assert isinstance(params, dict)
        assert params['max_depth'] == 5  # Should preserve Stage 1
        assert 'min_child_weight' in params
        assert 'gamma' in params
        assert 'colsample_bytree' in params
        assert 'reg_alpha' in params


class TestStage3RegularizationSearch:
    """Test Stage 3 regularization search."""
    
    def test_stage_3_completes(self):
        """Test that Stage 3 search completes."""
        X, y = make_classification(
            n_samples=200, n_features=20, n_informative=10,
            n_redundant=5, n_classes=2, weights=[0.9, 0.1],
            random_state=42
        )
        
        search = ExpandedHyperparameterSearch(
            fp_cost=100, fn_cost=500,
            cv_folds=2, n_jobs=1
        )
        
        # Stage 2 params
        stage2_params = {
            'max_depth': 5,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'min_child_weight': 3,
            'gamma': 0,
            'colsample_bytree': 0.8,
            'reg_alpha': 0,
        }
        
        params, search_obj, results = search.stage_3_regularization_search(X, y, stage2_params)
        
        assert isinstance(params, dict)
        assert 'reg_lambda' in params
        assert params['reg_lambda'] in [0, 0.1, 0.5, 1.0, 2.0]


class TestMultiStageSearch:
    """Test complete multi-stage pipeline."""
    
    def test_full_search_all_stages(self):
        """Test that full search runs all stages."""
        X, y = make_classification(
            n_samples=200, n_features=20, n_informative=10,
            n_redundant=5, n_classes=2, weights=[0.9, 0.1],
            random_state=42
        )
        
        search = ExpandedHyperparameterSearch(
            fp_cost=100, fn_cost=500,
            cv_folds=2, n_jobs=1
        )
        
        result = search.run_full_search(X, y, stages=[1, 2, 3])
        
        assert 'best_params' in result
        assert 'search_history' in result
        assert len(result['search_history']) == 3
        assert 'stage_1' in result['search_history']
        assert 'stage_2' in result['search_history']
        assert 'stage_3' in result['search_history']
        
        # Check all required params in final result
        final_params = result['best_params']
        assert 'max_depth' in final_params
        assert 'learning_rate' in final_params
        assert 'subsample' in final_params
        assert 'reg_lambda' in final_params
    
    def test_full_search_single_stage(self):
        """Test that full search can run single stage."""
        X, y = make_classification(
            n_samples=200, n_features=20, n_informative=10,
            n_redundant=5, n_classes=2, weights=[0.9, 0.1],
            random_state=42
        )
        
        search = ExpandedHyperparameterSearch(
            fp_cost=100, fn_cost=500,
            cv_folds=2, n_jobs=1
        )
        
        result = search.run_full_search(X, y, stages=[1])
        
        assert 'best_params' in result
        assert len(result['search_history']) == 1


class TestHyperoptConvenience:
    """Test convenience function."""
    
    def test_hyperparameter_search_function(self):
        """Test hyperparameter_search convenience function."""
        X, y = make_classification(
            n_samples=200, n_features=20, n_informative=10,
            n_redundant=5, n_classes=2, weights=[0.9, 0.1],
            random_state=42
        )
        
        result = hyperparameter_search(
            X, y,
            fp_cost=100, fn_cost=500,
            cv_folds=2,
            stages=[1, 2],
            n_jobs=1
        )
        
        assert 'best_params' in result
        assert 'search_history' in result


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
