"""
Expanded hyperparameter search for XGBoost with deeper tuning.

Includes:
- Extended grid over more parameters
- Multi-stage search (coarse to fine)
- Cost-sensitive optimization
- Hyperparameter stability analysis
"""

import numpy as np
import logging
from typing import Dict, List, Tuple

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import make_scorer
import xgboost as xgb

logger = logging.getLogger(__name__)


class CostSensitiveScorer:
    """Custom scorer for cost-sensitive classification."""
    
    def __init__(self, fp_cost, fn_cost):
        self.fp_cost = fp_cost
        self.fn_cost = fn_cost
    
    def __call__(self, estimator, X, y):
        """
        Compute expected cost (for GridSearchCV, return negative for maximization).
        
        Parameters
        ----------
        estimator : XGBClassifier
            Fitted estimator
        X : array-like
            Features
        y : array-like
            True labels
        
        Returns
        -------
        float
            Negative expected cost (GridSearchCV maximizes)
        """
        y_proba = estimator.predict_proba(X)[:, 1]
        
        # Compute cost per sample
        fp_count = ((y_proba >= 0.5) & (y == 0)).sum()
        fn_count = ((y_proba < 0.5) & (y == 1)).sum()
        
        total_cost = self.fp_cost * fp_count + self.fn_cost * fn_count
        avg_cost = total_cost / len(y)
        
        return -avg_cost  # Negative because GridSearchCV maximizes


class ExpandedHyperparameterSearch:
    """Multi-stage expanded hyperparameter search."""
    
    def __init__(self, fp_cost, fn_cost, cv_folds=3, n_jobs=-1):
        """
        Initialize search.
        
        Parameters
        ----------
        fp_cost : float
            False positive cost
        fn_cost : float
            False negative cost
        cv_folds : int
            Number of CV folds for hyperopt
        n_jobs : int
            Parallel jobs (-1 for all)
        """
        self.fp_cost = fp_cost
        self.fn_cost = fn_cost
        self.cv_folds = cv_folds
        self.n_jobs = n_jobs
        self.scorer = CostSensitiveScorer(fp_cost, fn_cost)
    
    def stage_1_coarse_search(self, X, y, random_state=200):
        """
        Stage 1: Coarse-grained search to identify promising regions.
        
        Searches:
        - max_depth: [3, 5, 7, 10]
        - learning_rate: [0.05, 0.1, 0.2]
        - subsample: [0.6, 0.8, 1.0]
        
        Parameters
        ----------
        X : array-like
            Features
        y : array-like
            Target
        random_state : int
            Random seed
        
        Returns
        -------
        tuple
            (best_params, search_object, grid_search_results)
        """
        
        logger.info("="*70)
        logger.info("STAGE 1: COARSE HYPERPARAMETER SEARCH")
        logger.info("="*70)
        
        param_grid = {
            'max_depth': [3, 5, 7, 10],
            'learning_rate': [0.05, 0.1, 0.2],
            'subsample': [0.6, 0.8, 1.0],
        }
        
        base_model = xgb.XGBClassifier(
            objective='binary:logistic',
            eval_metric='logloss',
            random_state=random_state,
            early_stopping_rounds=0,  # Disable for coarse search
            n_estimators=100,
            verbosity=0,
        )
        
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=random_state),
            scoring=self.scorer,
            n_jobs=self.n_jobs,
            verbose=1,
        )
        
        grid_search.fit(X, y)
        
        logger.info(f"\nStage 1 Best Params: {grid_search.best_params_}")
        logger.info(f"Stage 1 Best Score: {-grid_search.best_score_:.4f} (neg expected cost)")
        
        return grid_search.best_params_, grid_search, grid_search.cv_results_
    
    def stage_2_fine_search(self, X, y, stage1_params, random_state=200):
        """
        Stage 2: Fine-tuned search around Stage 1 winner.
        
        Adds:
        - min_child_weight: [1, 3, 5, 7]
        - gamma: [0, 1, 3, 5]
        - colsample_bytree: [0.6, 0.8, 1.0]
        - reg_alpha: [0, 0.1, 0.5, 1.0]
        
        Parameters
        ----------
        X : array-like
            Features
        y : array-like
            Target
        stage1_params : dict
            Best params from Stage 1
        random_state : int
            Random seed
        
        Returns
        -------
        tuple
            (best_params, search_object, grid_search_results)
        """
        
        logger.info("\n" + "="*70)
        logger.info("STAGE 2: FINE HYPERPARAMETER SEARCH")
        logger.info("="*70)
        
        param_grid = {
            'min_child_weight': [1, 3, 5, 7],
            'gamma': [0, 1, 3, 5],
            'colsample_bytree': [0.6, 0.8, 1.0],
            'reg_alpha': [0, 0.1, 0.5, 1.0],
        }
        
        # Start with Stage 1 winners
        base_model = xgb.XGBClassifier(
            max_depth=stage1_params['max_depth'],
            learning_rate=stage1_params['learning_rate'],
            subsample=stage1_params['subsample'],
            objective='binary:logistic',
            eval_metric='logloss',
            random_state=random_state,
            early_stopping_rounds=0,
            n_estimators=150,
            verbosity=0,
        )
        
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=random_state),
            scoring=self.scorer,
            n_jobs=self.n_jobs,
            verbose=1,
        )
        
        grid_search.fit(X, y)
        
        logger.info(f"\nStage 2 Best Params: {grid_search.best_params_}")
        logger.info(f"Stage 2 Best Score: {-grid_search.best_score_:.4f} (neg expected cost)")
        
        # Merge params
        merged_params = {**stage1_params, **grid_search.best_params_}
        
        return merged_params, grid_search, grid_search.cv_results_
    
    def stage_3_regularization_search(self, X, y, stage2_params, random_state=200):
        """
        Stage 3: Regularization and shrinkage optimization.
        
        Tests:
        - reg_lambda: [0, 0.1, 0.5, 1.0, 2.0]
        - learning_rate fine: [0.01, 0.05, 0.1, 0.15, 0.2]
        - subsample variations: [0.5, 0.7, 0.9]
        
        Parameters
        ----------
        X : array-like
            Features
        y : array-like
            Target
        stage2_params : dict
            Params from Stage 2
        random_state : int
            Random seed
        
        Returns
        -------
        tuple
            (best_params, search_object, grid_search_results)
        """
        
        logger.info("\n" + "="*70)
        logger.info("STAGE 3: REGULARIZATION & SHRINKAGE SEARCH")
        logger.info("="*70)
        
        param_grid = {
            'reg_lambda': [0, 0.1, 0.5, 1.0, 2.0],
            'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
            'subsample': [0.5, 0.7, 0.9],
        }
        
        base_model = xgb.XGBClassifier(
            max_depth=stage2_params['max_depth'],
            min_child_weight=stage2_params.get('min_child_weight', 1),
            gamma=stage2_params.get('gamma', 0),
            colsample_bytree=stage2_params.get('colsample_bytree', 1.0),
            reg_alpha=stage2_params.get('reg_alpha', 0),
            objective='binary:logistic',
            eval_metric='logloss',
            random_state=random_state,
            early_stopping_rounds=0,
            n_estimators=200,
            verbosity=0,
        )
        
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=random_state),
            scoring=self.scorer,
            n_jobs=self.n_jobs,
            verbose=1,
        )
        
        grid_search.fit(X, y)
        
        logger.info(f"\nStage 3 Best Params: {grid_search.best_params_}")
        logger.info(f"Stage 3 Best Score: {-grid_search.best_score_:.4f} (neg expected cost)")
        
        # Merge params
        merged_params = {**stage2_params, **grid_search.best_params_}
        
        return merged_params, grid_search, grid_search.cv_results_
    
    def run_full_search(self, X, y, stages=[1, 2, 3], random_state=200):
        """
        Run multi-stage hyperparameter search.
        
        Parameters
        ----------
        X : array-like
            Features
        y : array-like
            Target
        stages : list of int
            Which stages to run [1, 2, 3]
        random_state : int
            Random seed
        
        Returns
        -------
        dict
            Final best params and all search history
        """
        
        best_params = {}
        search_history = {}
        
        if 1 in stages:
            best_params, search1, results1 = self.stage_1_coarse_search(X, y, random_state)
            search_history['stage_1'] = {
                'best_params': best_params,
                'best_score': -search1.best_score_,
                'n_combinations': len(search1.cv_results_['params']),
            }
        
        if 2 in stages and len(best_params) > 0:
            best_params, search2, results2 = self.stage_2_fine_search(X, y, best_params, random_state)
            search_history['stage_2'] = {
                'best_params': best_params,
                'best_score': -search2.best_score_,
                'n_combinations': len(search2.cv_results_['params']),
            }
        
        if 3 in stages and len(best_params) > 0:
            best_params, search3, results3 = self.stage_3_regularization_search(X, y, best_params, random_state)
            search_history['stage_3'] = {
                'best_params': best_params,
                'best_score': -search3.best_score_,
                'n_combinations': len(search3.cv_results_['params']),
            }
        
        logger.info("\n" + "="*70)
        logger.info("HYPERPARAMETER OPTIMIZATION COMPLETE")
        logger.info("="*70)
        logger.info(f"\nFinal Best Parameters:")
        for k, v in best_params.items():
            logger.info(f"  {k}: {v}")
        
        return {
            'best_params': best_params,
            'search_history': search_history,
        }


def hyperparameter_search(
    X, y,
    fp_cost=100, fn_cost=500,
    cv_folds=3,
    stages=[1, 2, 3],
    random_state=200,
    n_jobs=-1,
):
    """
    Convenience function for expanded hyperparameter search.
    
    Parameters
    ----------
    X : array-like
        Features
    y : array-like
        Target
    fp_cost : float
        False positive cost
    fn_cost : float
        False negative cost
    cv_folds : int
        CV folds for search
    stages : list of int
        Which search stages to run
    random_state : int
        Random seed
    n_jobs : int
        Parallel jobs
    
    Returns
    -------
    dict
        Best parameters and search results
    """
    
    search = ExpandedHyperparameterSearch(
        fp_cost, fn_cost, cv_folds=cv_folds, n_jobs=n_jobs
    )
    
    return search.run_full_search(X, y, stages=stages, random_state=random_state)


if __name__ == '__main__':
    print("Expanded hyperparameter search module loaded.")
