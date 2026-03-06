"""
Tests for vision dataset loader.
"""

import pytest
import tempfile
import os
import json
import numpy as np

from biai_fraud.vision.dataset import VisionDataset


class TestVisionDataset:
    def test_init_and_info(self):
        """Test dataset initialization."""
        ds = VisionDataset('images_labels.csv', 'images_dataset')
        info = ds.get_info()
        
        assert info['total_samples'] == 8079
        assert info['class_0_count'] == 7614
        assert info['class_1_count'] == 465
        assert info['splits_created'] == False

    def test_create_splits(self):
        """Test stratified split creation."""
        ds = VisionDataset('images_labels.csv', 'images_dataset', seed=100)
        splits = ds.create_splits(train_size=0.7, val_size=0.15, test_size=0.15)
        
        # Check split sizes
        train_size = len(splits['train']['indices'])
        val_size = len(splits['val']['indices'])
        test_size = len(splits['test']['indices'])
        
        assert abs(train_size / 8079 - 0.7) < 0.01
        assert abs(val_size / 8079 - 0.15) < 0.01
        assert abs(test_size / 8079 - 0.15) < 0.01
        
        # Check stratification (class ratios preserved)
        for split_name in ['train', 'val', 'test']:
            counts = splits[split_name]['class_counts']
            total = counts[0] + counts[1]
            ratio = counts[1] / counts[0]
            assert ratio < 0.1, f"{split_name} should have ~16:1 negative:positive ratio"

    def test_get_class_weights(self):
        """Test class weight calculation."""
        ds = VisionDataset('images_labels.csv', 'images_dataset')
        ds.create_splits()
        
        weights = ds.get_class_weights(split='train')
        assert 'weight' in str(weights) or 0 in weights
        assert weights[0] > 0
        assert weights[1] > 0
        # Minority class should have higher weight
        assert weights[1] > weights[0]

    def test_load_image(self):
        """Test single image loading."""
        ds = VisionDataset('images_labels.csv', 'images_dataset')
        img = ds.load_image(0)
        
        assert isinstance(img, np.ndarray)
        assert img.ndim == 3
        assert img.shape[2] == 3  # RGB
        assert img.dtype == np.uint8

    def test_load_batch(self):
        """Test batch image loading."""
        ds = VisionDataset('images_labels.csv', 'images_dataset')
        indices = [0, 1, 2]
        images, labels = ds.load_batch(indices)
        
        assert images.shape[0] == 3
        assert images.shape[3] == 3  # RGB channels
        assert len(labels) == 3
        assert labels.dtype == np.int64

    def test_get_split_indices_and_labels(self):
        """Test split index/label retrieval."""
        ds = VisionDataset('images_labels.csv', 'images_dataset', seed=100)
        ds.create_splits()
        
        train_idx = ds.get_split_indices('train')
        train_labels = ds.get_split_labels('train')
        
        assert len(train_idx) == len(train_labels)
        assert train_idx.min() >= 0
        assert train_idx.max() < 8079

    def test_save_and_load_splits(self):
        """Test splits persistence."""
        ds = VisionDataset('images_labels.csv', 'images_dataset', seed=100)
        ds.create_splits()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'splits.json')
            ds.save_splits(path)
            
            loaded = VisionDataset.load_splits(path)
            assert len(loaded['train']['indices']) > 0
            assert loaded['seed'] == 100
            assert loaded['python_splits_created'] == True or 'train' in loaded

    def test_reproducibility(self):
        """Test that same seed produces same splits."""
        ds1 = VisionDataset('images_labels.csv', 'images_dataset', seed=100)
        splits1 = ds1.create_splits()
        
        ds2 = VisionDataset('images_labels.csv', 'images_dataset', seed=100)
        splits2 = ds2.create_splits()
        
        assert splits1['train']['indices'] == splits2['train']['indices']
        assert splits1['val']['indices'] == splits2['val']['indices']
        assert splits1['test']['indices'] == splits2['test']['indices']


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
