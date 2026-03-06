"""
Data splitting logic for stratified K-fold + holdout.

Ensures reproducible, statified splits for production training with full audit trail.
"""

import os
import yaml
import pickle
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from pathlib import Path

logger = logging.getLogger(__name__)


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_splits(
    X, 
    y, 
    config_path='src/config/default.yaml',
    output_dir='data/splits',
    seed=None,
):
    """
    Create stratified K-fold splits with held-out test set.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix (after preprocessing)
    y : pd.Series
        Target vector
    config_path : str
        Path to config file with split settings
    output_dir : str
        Directory to save split indices
    seed : int, optional
        Random seed (from config if not provided)
    
    Returns
    -------
    dict
        Dictionary containing:
        - 'train_indices': indices for full training set (before K-fold)
        - 'test_indices': indices for held-out test set
        - 'folds': list of (train_idx, val_idx) tuples for cross-validation
        - 'metadata': dict with split info
    
    Notes
    -----
    Stratification is applied at all levels to preserve fraud class balance.
    Seed is used to ensure reproducibility; internal seeds are derived via SeedSequence.
    """
    
    # Load config
    config = load_config(config_path)
    split_config = config.get('split', {})
    
    # Extract hyperparameters
    holdout_frac = split_config.get('holdout_fraction', 0.2)
    n_splits = split_config.get('n_folds', 5)
    stratified = split_config.get('stratified', True)
    if seed is None:
        seed = split_config.get('seed', 100)
    
    assert 0 < holdout_frac < 1, f"holdout_fraction must be in (0, 1), got {holdout_frac}"
    assert n_splits >= 2, f"n_folds must be >= 2, got {n_splits}"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info(f"Creating stratified splits: holdout={holdout_frac:.1%}, n_folds={n_splits}, seed={seed}")
    
    # --- Step 1: Holdout split
    if stratified:
        train_idx, test_idx = train_test_split(
            range(len(X)),
            test_size=holdout_frac,
            stratify=y,
            random_state=seed,
        )
    else:
        train_idx, test_idx = train_test_split(
            range(len(X)),
            test_size=holdout_frac,
            random_state=seed,
        )
    
    # Convert to numpy arrays for indexing
    train_idx = np.array(train_idx)
    test_idx = np.array(test_idx)
    
    X_train = X.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    
    logger.info(f"Holdout split: train={len(X_train)} ({y_train.mean():.1%} fraud), test={len(X_test)} ({y_test.mean():.1%} fraud)")
    
    # --- Step 2: K-fold on training set
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    
    for fold_idx, (train_fold_idx, val_fold_idx) in enumerate(skf.split(X_train, y_train)):
        # Map back to original indices
        train_fold_orig = train_idx[train_fold_idx]
        val_fold_orig = train_idx[val_fold_idx]
        
        y_train_fold = y.iloc[train_fold_orig]
        y_val_fold = y.iloc[val_fold_orig]
        
        folds.append((train_fold_orig, val_fold_orig))
        logger.info(
            f"  Fold {fold_idx+1}: train={len(train_fold_orig)} ({y_train_fold.mean():.1%} fraud), "
            f"val={len(val_fold_orig)} ({y_val_fold.mean():.1%} fraud)"
        )
    
    # --- Step 3: Prepare output
    splits_dict = {
        'train_indices': np.array(train_idx),  # all training indices (before K-fold)
        'test_indices': np.array(test_idx),    # held-out test indices
        'folds': folds,                         # list of (train_idx, val_idx) tuples
        'metadata': {
            'n_samples': len(X),
            'n_train': len(X_train),
            'n_test': len(X_test),
            'train_fraud_rate': float(y_train.mean()),
            'test_fraud_rate': float(y_test.mean()),
            'holdout_fraction': float(holdout_frac),
            'n_folds': int(n_splits),
            'seed': int(seed),
            'stratified': bool(stratified),
        }
    }
    
    # --- Step 4: Save splits
    splits_path = os.path.join(output_dir, 'splits.pkl')
    with open(splits_path, 'wb') as f:
        pickle.dump(splits_dict, f)
    logger.info(f"Splits saved to {splits_path}")
    
    # --- Step 5: Save metadata as YAML for inspection
    metadata_path = os.path.join(output_dir, 'splits_metadata.yaml')
    with open(metadata_path, 'w') as f:
        yaml.dump(splits_dict['metadata'], f, default_flow_style=False)
    logger.info(f"Metadata saved to {metadata_path}")
    
    return splits_dict


def load_splits(splits_path='data/splits/splits.pkl'):
    """Load saved splits from pickle file."""
    with open(splits_path, 'rb') as f:
        splits_dict = pickle.load(f)
    logger.info(f"Loaded splits from {splits_path}")
    return splits_dict


if __name__ == '__main__':
    # Example usage
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Load data
    df = pd.read_csv('tabular_dataset.csv')
    from biai_fraud.preprocessing.pipeline import FraudPreprocessor
    
    # Preprocess
    prep = FraudPreprocessor(config_path='src/config/default.yaml')
    X = prep.fit_transform(df)
    y = df['FraudFound_P'].astype(int)
    
    # Create splits
    splits = create_splits(X, y, config_path='src/config/default.yaml', output_dir='data/splits')
    print(f"\nSplits created: {len(splits['folds'])} folds")
    print(f"Test set: {len(splits['test_indices'])} samples ({splits['metadata']['test_fraud_rate']:.1%} fraud)")
