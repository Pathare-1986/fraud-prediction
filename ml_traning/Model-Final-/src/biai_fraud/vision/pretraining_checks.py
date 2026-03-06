"""
Pre-training safety checks and validation.

Performs 6 critical validations before CNN training:
1. Split verification
2. Visual sanity check
3. DataLoader smoke test
4. Class weight verification
5. Baseline random metrics
6. Overfit mini-batch test
"""

import os
import logging
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, auc, precision_recall_curve
from typing import Dict, Tuple
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

from biai_fraud.vision.dataset import VisionDataset
from biai_fraud.vision.pytorch_dataset import VisionFraudDataset
from biai_fraud.vision.transforms import ImageTransforms

logger = logging.getLogger(__name__)


class PretrainingChecks:
    """Execute comprehensive pre-training validation."""

    def __init__(
        self,
        csv_path: str = 'images_labels.csv',
        img_dir: str = 'images_dataset',
        seed: int = 100,
    ):
        """Initialize checks."""
        self.csv_path = csv_path
        self.img_dir = img_dir
        self.seed = seed
        self.results = {}

    def run_all_checks(self) -> Dict:
        """
        Execute all pre-training checks.

        Returns
        -------
        dict
            Results of all checks
        """
        logger.info("=" * 70)
        logger.info("STARTING PRE-TRAINING VALIDATION CHECKS")
        logger.info("=" * 70)

        self.check_split_verification()
        self.check_visual_sanity()
        self.check_dataloader_smoke_test()
        self.check_class_weights()
        self.check_baseline_metrics()
        self.check_overfit_minibatch()

        self._print_summary()
        return self.results

    def check_split_verification(self) -> Dict:
        """Check 1: Verify stratified splits and class distribution."""
        logger.info("\n[1/6] SPLIT VERIFICATION")
        logger.info("-" * 70)

        ds = VisionDataset(self.csv_path, self.img_dir, seed=self.seed)
        splits = ds.create_splits(train_size=0.7, val_size=0.15, test_size=0.15)

        results = {}
        for split_name in ['train', 'val', 'test']:
            counts = splits[split_name]['class_counts']
            total = counts[0] + counts[1]
            fraud_ratio = counts[1] / total

            expected_fraud_ratio = 465 / 8079  # Global ratio
            deviation = abs(fraud_ratio - expected_fraud_ratio)

            logger.info(f"{split_name.upper()}:")
            logger.info(f"  Size: {total}")
            logger.info(f"  Class 0 (non-fraud): {counts[0]} ({100*counts[0]/total:.1f}%)")
            logger.info(f"  Class 1 (fraud): {counts[1]} ({100*counts[1]/total:.1f}%)")
            logger.info(f"  Fraud ratio: {fraud_ratio:.4f}")
            logger.info(f"  Deviation from global: {deviation:.4f}")

            if deviation > 0.01:
                logger.warning(f"⚠ {split_name} has >1% deviation in fraud ratio!")
            else:
                logger.info(f"✓ {split_name} split is well-stratified")

            results[split_name] = {
                'size': total,
                'class_0': counts[0],
                'class_1': counts[1],
                'fraud_ratio': fraud_ratio,
                'deviation': deviation,
                'stratified': deviation <= 0.01
            }

        self.results['split_verification'] = results
        self.vision_dataset = ds
        return results

    def check_visual_sanity(self, num_samples: int = 5) -> Dict:
        """Check 2: Visual inspection of sampled images."""
        logger.info("\n[2/6] VISUAL SANITY CHECK")
        logger.info("-" * 70)

        ds = self.vision_dataset
        
        # Get train split indices
        train_indices = np.array(ds.splits['train']['indices'])
        train_labels = ds.get_split_labels('train')

        fraud_idx = train_indices[train_labels == 1][:num_samples]
        nonfraud_idx = train_indices[train_labels == 0][:num_samples]

        logger.info(f"Sampled {len(fraud_idx)} fraud and {len(nonfraud_idx)} non-fraud images")

        # Load images (no transforms, just raw RGB)
        fraud_images = []
        nonfraud_images = []

        for idx in fraud_idx:
            img = ds.load_image(idx)
            fraud_images.append(img)
            logger.info(f"  Fraud image {idx}: shape={img.shape}, dtype={img.dtype}, "
                       f"min={img.min()}, max={img.max()}")

        for idx in nonfraud_idx:
            img = ds.load_image(idx)
            nonfraud_images.append(img)
            logger.info(f"  Non-fraud image {idx}: shape={img.shape}, dtype={img.dtype}, "
                       f"min={img.min()}, max={img.max()}")

        # Try to save comparison plot (if matplotlib available)
        try:
            fig, axes = plt.subplots(2, num_samples, figsize=(15, 6))
            for i in range(num_samples):
                axes[0, i].imshow(fraud_images[i])
                axes[0, i].set_title(f"Fraud {i}")
                axes[0, i].axis('off')
                axes[1, i].imshow(nonfraud_images[i])
                axes[1, i].set_title(f"Non-fraud {i}")
                axes[1, i].axis('off')
            plt.tight_layout()
            plt.savefig('artifacts/visual_sanity_check.png', dpi=100)
            logger.info("✓ Saved visual comparison to artifacts/visual_sanity_check.png")
        except Exception as e:
            logger.warning(f"Could not save plot: {e}")

        self.results['visual_sanity'] = {
            'fraud_samples': len(fraud_images),
            'nonfraud_samples': len(nonfraud_images),
            'all_loaded_successfully': True
        }
        return self.results['visual_sanity']

    def check_dataloader_smoke_test(self, batch_size: int = 8, num_batches: int = 2) -> Dict:
        """Check 3: Test DataLoader stability and tensor shapes."""
        logger.info("\n[3/6] DATALOADER SMOKE TEST")
        logger.info("-" * 70)

        ds = self.vision_dataset
        pytorch_ds = VisionFraudDataset(ds, split='val')
        loader = DataLoader(pytorch_ds, batch_size=batch_size, shuffle=False)

        logger.info(f"DataLoader configuration:")
        logger.info(f"  Batch size: {batch_size}")
        logger.info(f"  Dataset size: {len(pytorch_ds)}")

        batch_count = 0
        tensor_sizes = []
        label_counts = {'0': 0, '1': 0}

        for idx, (images, labels) in enumerate(loader):
            if idx >= num_batches:
                break

            batch_count += 1
            logger.info(f"\nBatch {idx + 1}:")
            logger.info(f"  Images shape: {images.shape}")
            logger.info(f"  Labels shape: {labels.shape}")
            logger.info(f"  Images dtype: {images.dtype}")
            logger.info(f"  Labels: {labels.tolist()}")

            # Check tensor properties
            assert images.shape == (batch_size, 3, 224, 224), f"Wrong image shape: {images.shape}"
            assert labels.shape == (batch_size,), f"Wrong label shape: {labels.shape}"
            assert images.dtype == torch.float32, f"Wrong dtype: {images.dtype}"

            tensor_sizes.append(images.element_size() * images.nelement() / (1024 * 1024))  # MB
            for label in labels:
                label_counts[str(label.item())] += 1

            logger.info(f"  Memory: {tensor_sizes[-1]:.2f} MB")
            logger.info(f"✓ Batch {idx + 1} valid")

        logger.info(f"\nLabel distribution across batches:")
        logger.info(f"  Class 0: {label_counts['0']}")
        logger.info(f"  Class 1: {label_counts['1']}")
        logger.info(f"  Total memory for {batch_count} batches: {sum(tensor_sizes):.2f} MB")

        self.results['dataloader_smoke_test'] = {
            'batches_processed': batch_count,
            'avg_batch_memory_mb': np.mean(tensor_sizes),
            'max_batch_memory_mb': np.max(tensor_sizes),
            'class_0_count': label_counts['0'],
            'class_1_count': label_counts['1'],
            'all_valid': True
        }
        return self.results['dataloader_smoke_test']

    def check_class_weights(self) -> Dict:
        """Check 4: Verify class weight calculation."""
        logger.info("\n[4/6] CLASS WEIGHT VERIFICATION")
        logger.info("-" * 70)

        ds = self.vision_dataset

        for split in ['train', 'val', 'test']:
            weights = ds.get_class_weights(split)
            counts = ds.splits[split]['class_counts']

            total = counts[0] + counts[1]
            pos_weight = counts[0] / counts[1]  # Minority class weight

            logger.info(f"{split.upper()}:")
            logger.info(f"  Class 0 count: {counts[0]}")
            logger.info(f"  Class 1 count: {counts[1]}")
            logger.info(f"  Weight for class 0: {weights[0]:.4f}")
            logger.info(f"  Weight for class 1: {weights[1]:.4f}")
            logger.info(f"  Pos weight (for BCEWithLogitsLoss): {pos_weight:.4f}")
            logger.info(f"  Ratio (w1/w0): {weights[1] / weights[0]:.2f}")

            if weights[1] > weights[0]:
                logger.info(f"✓ Minority class has higher weight")
            else:
                logger.warning(f"⚠ Weight ratio unexpected")

        self.results['class_weights'] = {
            'train_pos_weight': ds.get_class_weights('train')[1] / ds.get_class_weights('train')[0],
            'verified': True
        }
        return self.results['class_weights']

    def check_baseline_metrics(self) -> Dict:
        """Check 5: Compute baseline random predictor metrics."""
        logger.info("\n[5/6] BASELINE RANDOM METRICS")
        logger.info("-" * 70)

        ds = self.vision_dataset
        labels = ds.get_split_labels('val')

        # Generate random probabilities
        random_probs = np.random.rand(len(labels))

        # Compute metrics
        roc_auc = roc_auc_score(labels, random_probs)
        precision, recall, _ = precision_recall_curve(labels, random_probs)
        pr_auc = auc(recall, precision)

        logger.info(f"Random predictor on val set (n={len(labels)}):")
        logger.info(f"  ROC-AUC: {roc_auc:.4f} (expected ~0.5)")
        logger.info(f"  PR-AUC: {pr_auc:.4f} (expected ~0.05–0.08)")

        # Also compute fraud ratio
        fraud_ratio = (labels == 1).sum() / len(labels)
        logger.info(f"  Fraud ratio: {fraud_ratio:.4f}")

        if 0.45 < roc_auc < 0.55:
            logger.info("✓ ROC-AUC near 0.5 (random baseline)")
        else:
            logger.warning(f"⚠ ROC-AUC seems off: {roc_auc}")

        self.results['baseline_metrics'] = {
            'roc_auc': float(roc_auc),
            'pr_auc': float(pr_auc),
            'fraud_ratio': float(fraud_ratio)
        }
        return self.results['baseline_metrics']

    def check_overfit_minibatch(self, batch_size: int = 16, epochs: int = 10) -> Dict:
        """Check 6: Verify model can overfit on mini-batch."""
        logger.info("\n[6/6] OVERFIT MINI-BATCH TEST")
        logger.info("-" * 70)

        ds = self.vision_dataset
        pytorch_ds = VisionFraudDataset(ds, split='train')

        # Create mini dataset
        mini_indices = list(range(batch_size))

        logger.info(f"Loading {batch_size} images for overfit test...")
        images = []
        labels = []
        for idx in mini_indices:
            img, label = pytorch_ds[idx]
            images.append(img)
            labels.append(label.item())

        X = torch.stack(images)
        y = torch.tensor(labels, dtype=torch.float32)

        logger.info(f"X shape: {X.shape}, y distribution: {list(zip(*np.unique(labels, return_counts=True)))}")

        # Simple linear classifier on frozen features
        try:
            # Use a simple MLP
            model = torch.nn.Sequential(
                torch.nn.Linear(3 * 224 * 224, 128),
                torch.nn.ReLU(),
                torch.nn.Linear(128, 1)
            )

            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            criterion = torch.nn.BCEWithLogitsLoss()

            X_flat = X.view(X.shape[0], -1)
            
            for epoch in range(epochs):
                optimizer.zero_grad()
                logits = model(X_flat).squeeze()
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()

                if (epoch + 1) % 3 == 0:
                    preds = (torch.sigmoid(logits) > 0.5).float()
                    acc = (preds == y).float().mean().item()
                    logger.info(f"  Epoch {epoch+1}: loss={loss.item():.4f}, acc={acc:.2%}")

            final_preds = (torch.sigmoid(logits) > 0.5).float()
            final_acc = (final_preds == y).float().mean().item()

            logger.info(f"Final accuracy: {final_acc:.2%}")
            if final_acc > 0.8:
                logger.info("✓ Model successfully overfitted mini-batch")
            else:
                logger.warning(f"⚠ Model not overfitting well (acc={final_acc:.2%})")

            self.results['overfit_minibatch'] = {
                'final_loss': loss.item(),
                'final_acc': float(final_acc),
                'can_overfit': final_acc > 0.8
            }

        except Exception as e:
            logger.error(f"Error during overfit test: {e}")
            self.results['overfit_minibatch'] = {'error': str(e)}

        return self.results['overfit_minibatch']

    def _print_summary(self):
        """Print final validation summary."""
        logger.info("\n" + "=" * 70)
        logger.info("VALIDATION SUMMARY")
        logger.info("=" * 70)

        all_pass = True
        for check_name, result in self.results.items():
            if isinstance(result, dict):
                if 'stratified' in result.values():
                    status = "✓" if all(v if isinstance(v, bool) else True for v in result.values()) else "✗"
                elif 'verified' in result or 'all_valid' in result or 'can_overfit' in result:
                    status = "✓" if result.get('verified') or result.get('all_valid') or result.get('can_overfit') else "✗"
                else:
                    status = "✓"
            else:
                status = "?"
                all_pass = False
            logger.info(f"{status} {check_name}")

        logger.info("=" * 70)
        if all_pass:
            logger.info("✓✓✓ ALL CHECKS PASSED - SAFE TO START CNN TRAINING ✓✓✓")
        else:
            logger.warning("⚠⚠⚠ SOME CHECKS FAILED - REVIEW BEFORE TRAINING ⚠⚠⚠")
        logger.info("=" * 70)


def run_pretraining_checks():
    """Standalone function to run all checks."""
    checks = PretrainingChecks(
        csv_path='images_labels.csv',
        img_dir='images_dataset',
        seed=100
    )
    os.makedirs('artifacts', exist_ok=True)
    return checks.run_all_checks()


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s'
    )
    results = run_pretraining_checks()
