"""
Vision dataset loader with stratified splits and imbalance handling.
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import StratifiedShuffleSplit
from PIL import Image

logger = logging.getLogger(__name__)


class VisionDataset:
    """Load and manage image dataset with stratified splits."""

    def __init__(
        self,
        csv_path: str = 'images_labels.csv',
        img_dir: str = 'images_dataset',
        seed: int = 100,
    ):
        """
        Initialize vision dataset.

        Parameters
        ----------
        csv_path : str
            Path to images_labels.csv
        img_dir : str
            Path to images_dataset directory
        seed : int
            Random seed for reproducibility
        """
        self.csv_path = csv_path
        self.img_dir = img_dir
        self.seed = seed
        self.df = pd.read_csv(csv_path)
        self.n_samples = len(self.df)
        self.splits = {}
        logger.info(f"Loaded {self.n_samples} images from {csv_path}")

    def create_splits(
        self,
        train_size: float = 0.7,
        val_size: float = 0.15,
        test_size: float = 0.15,
    ) -> Dict:
        """
        Create stratified train/val/test splits.

        Parameters
        ----------
        train_size, val_size, test_size : float
            Proportions summing to 1.0

        Returns
        -------
        dict
            Splits with indices and metadata
        """
        assert abs(train_size + val_size + test_size - 1.0) < 1e-6

        indices = np.arange(self.n_samples)
        labels = self.df['label'].values

        # First split: train vs temp (val+test)
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=1-train_size, random_state=self.seed)
        train_idx, temp_idx = next(sss1.split(indices, labels))

        # Second split: val vs test from temp
        temp_labels = labels[temp_idx]
        val_ratio = val_size / (val_size + test_size)
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=1-val_ratio, random_state=self.seed)
        val_idx_rel, test_idx_rel = next(sss2.split(temp_idx, temp_labels))
        val_idx = temp_idx[val_idx_rel]
        test_idx = temp_idx[test_idx_rel]

        self.splits = {
            'train': {
                'indices': train_idx.tolist(),
                'size': len(train_idx),
                'class_counts': self._count_classes(labels[train_idx]),
            },
            'val': {
                'indices': val_idx.tolist(),
                'size': len(val_idx),
                'class_counts': self._count_classes(labels[val_idx]),
            },
            'test': {
                'indices': test_idx.tolist(),
                'size': len(test_idx),
                'class_counts': self._count_classes(labels[test_idx]),
            },
            'seed': self.seed,
            'img_dir': self.img_dir,
            'csv_path': self.csv_path,
        }

        logger.info(f"Created splits: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
        for split_name in ['train', 'val', 'test']:
            counts = self.splits[split_name]['class_counts']
            logger.info(f"{split_name}: class_0={counts[0]}, class_1={counts[1]}")

        return self.splits

    def save_splits(self, path: str = 'artifacts/vision_splits.json'):
        """Save splits to JSON."""
        if not self.splits:
            raise ValueError("Run create_splits() first")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.splits, f, indent=2)
        logger.info(f"Saved splits to {path}")

    @staticmethod
    def load_splits(path: str = 'artifacts/vision_splits.json') -> Dict:
        """Load splits from JSON."""
        with open(path, 'r') as f:
            splits = json.load(f)
        logger.info(f"Loaded splits from {path}")
        return splits

    def get_class_weights(self, split: str = 'train') -> Dict:
        """
        Compute class weights for imbalance handling.
        
        Parameters
        ----------
        split : str
            'train', 'val', or 'test'
            
        Returns
        -------
        dict
            Weights per class (inverse frequency)
        """
        if not self.splits:
            raise ValueError("Run create_splits() first")

        counts = self.splits[split]['class_counts']
        total = sum(counts.values())
        weights = {
            0: total / (2 * counts[0]),
            1: total / (2 * counts[1]),
        }
        return weights

    def load_image(self, idx: int) -> np.ndarray:
        """
        Load single image by index.

        Parameters
        ----------
        idx : int
            Row index in CSV

        Returns
        -------
        np.ndarray
            Image array (H, W, 3)
        """
        row = self.df.iloc[idx]
        fname = row['filename']
        fpath = os.path.join(self.img_dir, fname)

        img = Image.open(fpath).convert('RGB')
        return np.array(img, dtype=np.uint8)

    def load_batch(self, indices: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load batch of images.

        Parameters
        ----------
        indices : list of int
            Row indices to load

        Returns
        -------
        images : np.ndarray (N, H, W, 3)
        labels : np.ndarray (N,)
        """
        images = []
        labels = []
        for idx in indices:
            img = self.load_image(idx)
            label = self.df.iloc[idx]['label']
            images.append(img)
            labels.append(label)

        return np.array(images, dtype=np.uint8), np.array(labels, dtype=np.int64)

    def get_split_indices(self, split: str) -> np.ndarray:
        """Get indices for a split."""
        if not self.splits:
            raise ValueError("Run create_splits() first")
        return np.array(self.splits[split]['indices'])

    def get_split_labels(self, split: str) -> np.ndarray:
        """Get labels for a split."""
        indices = self.get_split_indices(split)
        return self.df.iloc[indices]['label'].values

    def _count_classes(self, labels: np.ndarray) -> Dict:
        """Count class occurrences."""
        unique, counts = np.unique(labels, return_counts=True)
        return {int(u): int(c) for u, c in zip(unique, counts)}

    def get_info(self) -> Dict:
        """Return dataset information."""
        return {
            'total_samples': self.n_samples,
            'class_0_count': (self.df['label'] == 0).sum(),
            'class_1_count': (self.df['label'] == 1).sum(),
            'img_dir': self.img_dir,
            'csv_path': self.csv_path,
            'splits_created': bool(self.splits),
        }
