"""
PyTorch Dataset wrapper for vision data.
"""

import logging
import torch
from torch.utils.data import Dataset
from typing import Callable, Optional

import numpy as np
from PIL import Image

from biai_fraud.vision.dataset import VisionDataset
from biai_fraud.vision.transforms import get_transforms

logger = logging.getLogger(__name__)


class VisionFraudDataset(Dataset):
    """PyTorch Dataset for image fraud detection."""

    def __init__(
        self,
        vision_dataset: VisionDataset,
        split: str = 'train',
        transform: Optional[Callable] = None,
    ):
        """
        Initialize PyTorch dataset.

        Parameters
        ----------
        vision_dataset : VisionDataset
            VisionDataset instance with splits created
        split : str
            'train', 'val', or 'test'
        transform : Callable, optional
            Custom transform; if None, default is used
        """
        self.vision_dataset = vision_dataset
        self.split = split
        
        if not vision_dataset.splits:
            raise ValueError("Create splits first via vision_dataset.create_splits()")
        
        self.indices = vision_dataset.get_split_indices(split)
        self.labels = vision_dataset.get_split_labels(split)
        
        if transform is None:
            transform = get_transforms(split)
        self.transform = transform
        
        logger.info(f"Initialized {split} dataset with {len(self.indices)} samples")

    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple:
        """
        Get sample.

        Parameters
        ----------
        idx : int
            Index in split

        Returns
        -------
        image : torch.Tensor (3, 224, 224)
        label : int (0 or 1)
        """
        sample_idx = self.indices[idx]
        image = self.vision_dataset.load_image(sample_idx)
        label = self.labels[idx]
        
        # ensure we always hand a PIL Image to torchvision transforms
        if not isinstance(image, Image.Image):
            # load_image returns numpy array so this will convert
            image = Image.fromarray(np.array(image))
        
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(label, dtype=torch.long)
