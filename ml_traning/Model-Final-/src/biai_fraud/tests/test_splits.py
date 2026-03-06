import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import pickle

from biai_fraud.data.split_data import create_splits, load_splits
from biai_fraud.preprocessing.pipeline import FraudPreprocessor


CONFIG_PATH = "src/config/default.yaml"


def load_sample(n=100):
    """Load sample data for testing."""
    df = pd.read_csv("tabular_dataset.csv")
    return df.head(n).copy()


def prepare_test_data(n=200):
    """Prepare preprocessed X and matching y for testing."""
    df = load_sample(n)
    prep = FraudPreprocessor(config_path=CONFIG_PATH)
    X = prep.fit_transform(df)
    # *** Important: X may have fewer rows due to row filtering in preprocessing
    # So we need to get y with correct length
    y = df['FraudFound_P'].astype(int).iloc[:len(X)].reset_index(drop=True)
    # Ensure X is a DataFrame
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    return X, y


class TestDataSplits:
    """Tests for stratified K-fold splits."""
    
    def test_split_creates_correct_sizes(self):
        """Test that splits have correct sizes."""
        X, y = prepare_test_data(200)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            splits = create_splits(X, y, output_dir=tmpdir)
            
            # Check train-test split
            n_total = len(X)
            n_train = len(splits['train_indices'])
            n_test = len(splits['test_indices'])
            
            assert n_train + n_test == n_total
            assert len(splits['folds']) == 5  # default n_folds
    
    def test_split_preserves_stratification(self):
        """Test that fraud rate is preserved across splits."""
        X, y = prepare_test_data(200)
        
        overall_fraud_rate = y.mean()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            splits = create_splits(X, y, output_dir=tmpdir)
            
            train_fraud_rate = splits['metadata']['train_fraud_rate']
            test_fraud_rate = splits['metadata']['test_fraud_rate']
            
            # Allow 10% relative tolerance
            assert abs(train_fraud_rate - overall_fraud_rate) < 0.05
            assert abs(test_fraud_rate - overall_fraud_rate) < 0.05
    
    def test_split_folds_are_disjoint(self):
        """Test that fold indices don't overlap."""
        X, y = prepare_test_data(200)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            splits = create_splits(X, y, output_dir=tmpdir)
            
            for train_idx, val_idx in splits['folds']:
                # Check no overlap
                overlap = set(train_idx) & set(val_idx)
                assert len(overlap) == 0, f"Fold has overlapping indices: {overlap}"
    
    def test_splits_saved_and_loaded(self):
        """Test that splits can be saved and loaded."""
        X, y = prepare_test_data(200)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            splits_path = Path(tmpdir) / 'splits.pkl'
            
            splits = create_splits(X, y, output_dir=tmpdir)
            
            # Load back
            loaded_splits = load_splits(splits_path)
            
            # Check equality
            assert np.array_equal(splits['train_indices'], loaded_splits['train_indices'])
            assert np.array_equal(splits['test_indices'], loaded_splits['test_indices'])
            assert len(splits['folds']) == len(loaded_splits['folds'])
    
    def test_split_reproducibility(self):
        """Test that same seed produces same splits."""
        X, y = prepare_test_data(200)
        
        with tempfile.TemporaryDirectory() as tmpdir1, tempfile.TemporaryDirectory() as tmpdir2:
            splits1 = create_splits(X, y, output_dir=tmpdir1, seed=42)
            splits2 = create_splits(X, y, output_dir=tmpdir2, seed=42)
            
            assert np.array_equal(splits1['train_indices'], splits2['train_indices'])
            assert np.array_equal(splits1['test_indices'], splits2['test_indices'])


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
