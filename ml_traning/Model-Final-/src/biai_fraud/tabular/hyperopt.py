"""
Hyperparameter search for XGBoost fraud detection model.

Uses GridSearchCV with cost-sensitive objective to find optimal hyperparameters.
"""

import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import make_scorer
import xgboost as xgb

from biai_fraud.tabular.train import CostEvaluator

logger = logging.getLogger(__name__)


class CostSensitiveScorer:
    """Custom scorer for cost-sensitive model selection."""
    
    def __init__(self, fp_cost=100, fn_cost=500, threshold=0.5):
        self.fp_cost = fp_cost
        self.fn_cost = fn_cost
        self.threshold = threshold
        self.cost_evaluator = CostEvaluator(fp_cost, fn_cost)
    
    def __call__(self, y_true, y_pred_proba):
        """Return negative cost for sklearn's maximization convention."""
        # sklearn's GridSearchCV maximizes score, so we return negative cost
        cost = self.cost_evaluator.expected_cost(y_true, y_pred_proba, self.threshold)
        return -cost  # Negative because we want to minimize cost


def hyperparameter_search(
    X_train,
    y_train,
    X_val,
    y_val,
    fp_cost=100,
    fn_cost=500,
    param_grid=None,
    cv_folds=3,
):
    """
    Perform grid search over XGBoost hyperparameters.
    
    Parameters
    ----------
    X_train : pd.DataFrame
        Training features
    y_train : pd.Series or array-like
        Training target
    X_val : pd.DataFrame
        Validation features (for early stopping)
    y_val : pd.Series or array-like
        Validation target
    fp_cost : float
        False positive cost
    fn_cost : float
        False negative cost
    param_grid : dict, optional
        Hyperparameter grid. If None, uses default grid.
    cv_folds : int
        Number of CV folds for parameter search
    
    Returns
    -------
    dict
        Dictionary containing:
        - 'best_model': fitted XGBClassifier with best parameters
        - 'best_params': best parameters found
        - 'best_score': best cross-validation score (negative cost)
        - 'search_results': full GridSearchCV results
    """
    
    if param_grid is None:
        param_grid = {
            'max_depth': [3, 5, 7],
            'learning_rate': [0.05, 0.1, 0.2],
            'subsample': [0.6, 0.8, 1.0],
            'colsample_bytree': [0.6, 0.8, 1.0],
        }
    
    # Calculate class weight
    fraud_rate = y_train.mean()
    scale_pos_weight = (1 - fraud_rate) / fraud_rate if fraud_rate > 0 else 1.0
    
    # Base model (no early stopping for GridSearchCV - it doesn't provide eval sets)
    base_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        scale_pos_weight=scale_pos_weight,
        random_state=200,
        n_jobs=-1,
        n_estimators=100,  # Fixed number for GridSearchCV
    )
    
    # Custom scorer
    scorer = CostSensitiveScorer(fp_cost, fn_cost, threshold=0.5)
    
    # Grid search
    logger.info(f"Starting hyperparameter search with grid: {param_grid}")
    
    grid_search = GridSearchCV(
        base_model,
        param_grid,
        scoring=make_scorer(scorer),
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42),
        n_jobs=-1,
        verbose=1,
    )
    
    grid_search.fit(X_train, y_train)
    
    logger.info(f"Best parameters: {grid_search.best_params_}")
    logger.info(f"Best CV score (negative cost): {grid_search.best_score_:.4f}")
    
    return {
        'best_model': grid_search.best_estimator_,
        'best_params': grid_search.best_params_,
        'best_score': grid_search.best_score_,
        'search_results': grid_search.cv_results_,
    }


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    from biai_fraud.preprocessing.pipeline import FraudPreprocessor
    from biai_fraud.data.split_data import create_splits, load_splits
    
    # Load data
    df = pd.read_csv('tabular_dataset.csv')
    prep = FraudPreprocessor(config_path='src/config/default.yaml')
    X = prep.fit_transform(df)
    y = df['FraudFound_P'].astype(int).iloc[:len(X)].reset_index(drop=True)
    X = X.reset_index(drop=True) if not isinstance(X, pd.DataFrame) else X
    
    # Get splits
    try:
        splits = load_splits('data/splits/splits.pkl')
    except:
        splits = create_splits(X, y)
    
    # Use first fold for hyperopt
    train_idx, val_idx = splits['folds'][0]
    X_train = X.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    X_val = X.iloc[val_idx].reset_index(drop=True)
    y_val = y.iloc[val_idx].reset_index(drop=True)
    
    # Search
    result = hyperparameter_search(X_train, y_train, X_val, y_val)
    print(f"\n✅ Search complete. Best parameters: {result['best_params']}")
