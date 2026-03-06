"""
Complete CNN training pipeline for vision fraud detection.

Executes 2-stage training:
- Stage 1: Freeze backbone, train head (5-8 epochs)
- Stage 2: Fine-tune with lower learning rate (5-10 epochs)
"""

import logging
import torch
from torch.utils.data import DataLoader

from biai_fraud.vision.dataset import VisionDataset
from biai_fraud.vision.pytorch_dataset import VisionFraudDataset
from biai_fraud.vision.model import ResNet18FraudDetector
from biai_fraud.vision.trainer import Trainer

logger = logging.getLogger(__name__)


def train_vision_model(
    csv_path: str = 'images_labels.csv',
    img_dir: str = 'images_dataset',
    output_dir: str = 'artifacts',
    batch_size: int = 8,
    seed: int = 100,
    device: str = 'cpu',
):
    """
    Train vision fraud detection model.

    Parameters
    ----------
    csv_path : str
        Path to images_labels.csv
    img_dir : str
        Path to images_dataset directory
    output_dir : str
        Output directory for artifacts
    batch_size : int
        Batch size for training
    seed : int
        Random seed
    device : str
        'cpu' or 'cuda'

    Returns
    -------
    dict
        Training results
    """

    logger.info("=" * 70)
    logger.info("VISION FRAUD DETECTION MODEL TRAINING")
    logger.info("=" * 70)

    # 1. Load dataset and create splits
    logger.info("\n[1/5] Loading dataset...")
    vision_dataset = VisionDataset(csv_path, img_dir, seed=seed)
    splits = vision_dataset.create_splits(train_size=0.7, val_size=0.15, test_size=0.15)

    # 2. Create PyTorch datasets
    logger.info("\n[2/5] Creating data loaders...")
    train_pytorch_ds = VisionFraudDataset(vision_dataset, split='train')
    val_pytorch_ds = VisionFraudDataset(vision_dataset, split='val')

    train_loader = DataLoader(
        train_pytorch_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )
    val_loader = DataLoader(
        val_pytorch_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader)}")

    # 3. Create model
    logger.info("\n[3/5] Creating model...")
    model = ResNet18FraudDetector(num_classes=1, pretrained=True)
    params = model.count_parameters()
    logger.info(f"Total parameters: {params['total']:,}")
    logger.info(f"Trainable: {params['trainable']:,}")

    # 4. Create trainer
    logger.info("\n[4/5] Initializing trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        output_dir=output_dir
    )

    # Get class weight from dataset
    class_weights = vision_dataset.get_class_weights('train')
    pos_weight = class_weights[1] / class_weights[0]
    logger.info(f"Pos weight (BCEWithLogitsLoss): {pos_weight:.2f}")

    # 5. Execute 2-stage training
    logger.info("\n[5/5] Starting 2-stage training...")

    trainer.train_stage1(epochs=5, lr=1e-3, pos_weight=pos_weight)
    trainer.train_stage2(epochs=3, lr=5e-5, pos_weight=pos_weight)

    # 6. Save results
    logger.info("\nSaving training artifacts...")
    trainer.save_metrics()
    trainer.load_best_model()

    logger.info("\n" + "=" * 70)
    logger.info("✓ Training complete!")
    logger.info("=" * 70)
    logger.info(f"Best model saved to: {output_dir}/best_model.pth")
    logger.info(f"Metrics saved to: {output_dir}/training_metrics.json")
    logger.info(f"Curves saved to: {output_dir}/training_curves.png")

    return {
        'model': trainer.model,
        'metrics': trainer.metrics.metrics,
        'best_pr_auc': trainer.metrics.get_best_value('val_pr_auc'),
        'best_epoch': trainer.metrics.get_best_epoch('val_pr_auc'),
    }


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s'
    )

    device = 'cpu'
    logger.info(f"Using device: {device}")
    logger.info("CPU-only training with memory optimization enabled")

    results = train_vision_model(device=device)

    logger.info(f"\nFinal Results:")
    logger.info(f"  Best PR-AUC: {results['best_pr_auc']:.4f}")
    logger.info(f"  Best epoch: {results['best_epoch'] + 1}")
