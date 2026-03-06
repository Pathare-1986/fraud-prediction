"""
Image preprocessing and augmentation transforms.
"""

import logging
import torch
import numpy as np
from torchvision import transforms
from PIL import Image
from typing import Callable, Dict

logger = logging.getLogger(__name__)


class ImageTransforms:
    """Image preprocessing and augmentation pipelines."""

    # ImageNet normalization statistics
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]
    IMAGE_SIZE = 224

    @staticmethod
    def get_train_transforms() -> Callable:
        """
        Get training transforms with augmentation.

        Augmentations:
        - Resize to 224x224
        - Random horizontal flip (p=0.5)
        - Random rotation (±15 degrees)
        - Random color jitter
        - Normalize to ImageNet statistics

        Returns
        -------
        Compose
            PyTorch transform pipeline
        """
        return transforms.Compose([
            transforms.Resize((ImageTransforms.IMAGE_SIZE, ImageTransforms.IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            ),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=ImageTransforms.IMAGENET_MEAN,
                std=ImageTransforms.IMAGENET_STD
            ),
        ])

    @staticmethod
    def get_val_transforms() -> Callable:
        """
        Get validation transforms (no augmentation).

        Transforms:
        - Resize to 224x224
        - Normalize to ImageNet statistics

        Returns
        -------
        Compose
            PyTorch transform pipeline
        """
        return transforms.Compose([
            transforms.Resize((ImageTransforms.IMAGE_SIZE, ImageTransforms.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=ImageTransforms.IMAGENET_MEAN,
                std=ImageTransforms.IMAGENET_STD
            ),
        ])

    @staticmethod
    def get_test_transforms() -> Callable:
        """
        Get test transforms (same as validation).

        Returns
        -------
        Compose
            PyTorch transform pipeline
        """
        return ImageTransforms.get_val_transforms()

    @staticmethod
    def apply_transform(image: np.ndarray, transform: Callable) -> torch.Tensor:
        """
        Apply transform to numpy image.

        Parameters
        ----------
        image : np.ndarray
            Image array (H, W, 3) with dtype uint8
        transform : Callable
            Transform pipeline

        Returns
        -------
        torch.Tensor
            Transformed tensor (3, 224, 224)
        """
        pil_img = Image.fromarray(image, mode='RGB')
        return transform(pil_img)

    @staticmethod
    def denormalize(tensor: torch.Tensor) -> np.ndarray:
        """
        Denormalize ImageNet-normalized tensor to [0, 255] uint8.

        Parameters
        ----------
        tensor : torch.Tensor
            Normalized tensor (3, 224, 224) or (N, 3, 224, 224)

        Returns
        -------
        np.ndarray
            Denormalized array in [0, 255]
        """
        denorm = transforms.Compose([
            transforms.Normalize(
                mean=[-m / s for m, s in zip(ImageTransforms.IMAGENET_MEAN, ImageTransforms.IMAGENET_STD)],
                std=[1 / s for s in ImageTransforms.IMAGENET_STD]
            ),
            transforms.ToPILImage(),
        ])

        if tensor.dim() == 3:
            return np.array(denorm(tensor))
        elif tensor.dim() == 4:
            # Batch
            return np.array([np.array(denorm(t)) for t in tensor])
        else:
            raise ValueError(f"Expected 3D or 4D tensor, got {tensor.dim()}D")


class AugmentationConfig:
    """Configuration for augmentation strength."""

    def __init__(
        self,
        rotation: float = 15,
        translation: float = 0.1,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.2,
        hue: float = 0.1,
        flip_prob: float = 0.5,
    ):
        self.rotation = rotation
        self.translation = translation
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
        self.flip_prob = flip_prob

    def get_train_transforms(self) -> Callable:
        """Get augmented transforms with custom config."""
        return transforms.Compose([
            transforms.Resize((ImageTransforms.IMAGE_SIZE, ImageTransforms.IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=self.flip_prob),
            transforms.RandomRotation(degrees=self.rotation),
            transforms.ColorJitter(
                brightness=self.brightness,
                contrast=self.contrast,
                saturation=self.saturation,
                hue=self.hue
            ),
            transforms.RandomAffine(degrees=0, translate=(self.translation, self.translation)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=ImageTransforms.IMAGENET_MEAN,
                std=ImageTransforms.IMAGENET_STD
            ),
        ])


def get_transforms(split: str, augment_config: AugmentationConfig = None) -> Callable:
    """
    Get transforms for a given split.

    Parameters
    ----------
    split : str
        'train', 'val', or 'test'
    augment_config : AugmentationConfig, optional
        Custom augmentation config (only used for train)

    Returns
    -------
    Callable
        Transform pipeline
    """
    if split == 'train':
        if augment_config:
            return augment_config.get_train_transforms()
        return ImageTransforms.get_train_transforms()
    elif split in ['val', 'test']:
        return ImageTransforms.get_val_transforms()
    else:
        raise ValueError(f"Unknown split: {split}")
