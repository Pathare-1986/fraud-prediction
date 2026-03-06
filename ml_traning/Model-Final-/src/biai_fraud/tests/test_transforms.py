"""
Tests for image preprocessing and transforms.
"""

import pytest
import torch
import numpy as np
from PIL import Image

from biai_fraud.vision.transforms import ImageTransforms, get_transforms, AugmentationConfig
from biai_fraud.vision.dataset import VisionDataset
from biai_fraud.vision.pytorch_dataset import VisionFraudDataset


class TestImageTransforms:
    def test_train_transforms(self):
        """Test training transform pipeline."""
        transform = ImageTransforms.get_train_transforms()
        
        # Create dummy RGB image
        img = Image.new('RGB', (256, 256), color='red')
        tensor = transform(img)
        
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 224, 224)
        assert tensor.dtype == torch.float32
        assert tensor.min() >= -3  # Normalized range approx
        assert tensor.max() <= 3

    def test_val_transforms(self):
        """Test validation transform pipeline (no augmentation)."""
        transform = ImageTransforms.get_val_transforms()
        
        img = Image.new('RGB', (256, 256), color='blue')
        tensor = transform(img)
        
        assert tensor.shape == (3, 224, 224)
        assert tensor.dtype == torch.float32

    def test_test_transforms_same_as_val(self):
        """Test that test transforms match val transforms."""
        val_t = ImageTransforms.get_val_transforms()
        test_t = ImageTransforms.get_test_transforms()
        
        img = Image.new('RGB', (300, 300), color='green')
        val_tensor = val_t(img)
        test_tensor = test_t(img)
        
        # Should produce same deterministic output
        assert torch.allclose(val_tensor, test_tensor)

    def test_apply_transform_with_numpy(self):
        """Test applying transform to numpy array."""
        img_np = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
        transform = ImageTransforms.get_train_transforms()
        
        tensor = ImageTransforms.apply_transform(img_np, transform)
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 224, 224)

    def test_denormalize_single_image(self):
        """Test denormalization of single image."""
        # Create normalized tensor
        normalized = torch.randn(3, 224, 224)
        
        denorm = ImageTransforms.denormalize(normalized)
        assert isinstance(denorm, np.ndarray)
        assert denorm.shape == (224, 224, 3)

    def test_augmentation_config(self):
        """Test custom augmentation configuration."""
        config = AugmentationConfig(
            rotation=30,
            flip_prob=0.8,
            brightness=0.5
        )
        
        transform = config.get_train_transforms()
        img = Image.new('RGB', (256, 256), color='yellow')
        tensor = transform(img)
        
        assert tensor.shape == (3, 224, 224)

    def test_get_transforms_function(self):
        """Test get_transforms helper function."""
        train_t = get_transforms('train')
        val_t = get_transforms('val')
        test_t = get_transforms('test')
        
        assert callable(train_t)
        assert callable(val_t)
        assert callable(test_t)
        
        img = Image.new('RGB', (256, 256))
        train_out = train_t(img)
        val_out = val_t(img)
        
        assert train_out.shape == val_out.shape == (3, 224, 224)


class TestVisionFraudDataset:
    def test_pytorch_dataset_creation(self):
        """Test PyTorch dataset initialization."""
        ds = VisionDataset('images_labels.csv', 'images_dataset', seed=100)
        ds.create_splits(train_size=0.7, val_size=0.15, test_size=0.15)
        
        pytorch_ds = VisionFraudDataset(ds, split='train')
        
        assert len(pytorch_ds) == len(ds.splits['train']['indices'])
        assert len(pytorch_ds) > 0

    def test_pytorch_dataset_getitem(self):
        """Test getting single sample from dataset."""
        ds = VisionDataset('images_labels.csv', 'images_dataset', seed=100)
        ds.create_splits()
        
        pytorch_ds = VisionFraudDataset(ds, split='train')
        image, label = pytorch_ds[0]
        
        assert isinstance(image, torch.Tensor)
        assert image.shape == (3, 224, 224)
        assert isinstance(label, torch.Tensor)
        assert label.item() in [0, 1]

    def test_pytorch_dataset_all_splits(self):
        """Test dataset creation for all splits."""
        ds = VisionDataset('images_labels.csv', 'images_dataset', seed=100)
        ds.create_splits()
        
        for split in ['train', 'val', 'test']:
            pytorch_ds = VisionFraudDataset(ds, split=split)
            assert len(pytorch_ds) > 0
            
            # Sample one item
            img, label = pytorch_ds[0]
            assert img.shape == (3, 224, 224)
            assert label.item() in [0, 1]

    def test_pytorch_dataset_with_custom_transform(self):
        """Test dataset with custom transform."""
        ds = VisionDataset('images_labels.csv', 'images_dataset')
        ds.create_splits()
        
        custom_transform = ImageTransforms.get_train_transforms()
        pytorch_ds = VisionFraudDataset(ds, split='train', transform=custom_transform)
        
        img, label = pytorch_ds[0]
        assert img.shape == (3, 224, 224)

    def test_pytorch_dataset_batch_loading(self):
        """Test batch loading via DataLoader."""
        from torch.utils.data import DataLoader
        
        ds = VisionDataset('images_labels.csv', 'images_dataset', seed=100)
        ds.create_splits()
        
        pytorch_ds = VisionFraudDataset(ds, split='val')
        loader = DataLoader(pytorch_ds, batch_size=4, shuffle=False)
        
        batch_img, batch_label = next(iter(loader))
        assert batch_img.shape == (4, 3, 224, 224)
        assert batch_label.shape == (4,)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
