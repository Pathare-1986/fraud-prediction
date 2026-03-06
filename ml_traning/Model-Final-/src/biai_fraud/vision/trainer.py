"""
CNN training pipeline for vision fraud detection.

Implements:
- Trainer class with 2-stage training
- Early stopping
- Model checkpointing
- Metric tracking
- Comprehensive logging
"""

import os
import json
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, confusion_matrix
from typing import Dict, Tuple, List, Optional
import numpy as np

logger = logging.getLogger(__name__)


class MetricTracker:
    """Track training and validation metrics."""

    def __init__(self):
        self.metrics = {
            'train_loss': [],
            'val_loss': [],
            'val_roc_auc': [],
            'val_pr_auc': [],
            'val_recall': [],
            'val_precision': [],
            'val_f1': [],
        }

    def update(self, metric_name: str, value: float):
        """Record metric value."""
        if metric_name in self.metrics:
            self.metrics[metric_name].append(value)

    def get_best_epoch(self, key: str = 'val_pr_auc') -> int:
        """Get epoch with best metric value."""
        if not self.metrics[key]:
            return 0
        return np.argmax(self.metrics[key])

    def get_best_value(self, key: str = 'val_pr_auc') -> float:
        """Get best metric value."""
        if not self.metrics[key]:
            return 0.0
        return max(self.metrics[key])

    def save(self, path: str):
        """Save metrics to JSON."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        logger.info(f"Saved metrics to {path}")

    def plot_training_curve(self, path: str = 'artifacts/training_curves.png'):
        """Plot loss and metric curves (skipped due to matplotlib compatibility issues)."""
        logger.info("Matplotlib plotting skipped; metrics saved to JSON instead")


class EarlyStopping:
    """Early stopping based on validation metric."""

    def __init__(self, patience: int = 5, verbose: bool = True):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_score: float) -> bool:
        """
        Check if training should stop.

        Parameters
        ----------
        val_score : float
            Validation metric (PR-AUC)

        Returns
        -------
        bool
            True if should stop early
        """
        if self.best_score is None:
            self.best_score = val_score
        elif val_score > self.best_score:
            self.best_score = val_score
            self.counter = 0
            if self.verbose:
                logger.info(f"✓ Validation score improved to {val_score:.4f}")
        else:
            self.counter += 1
            if self.verbose:
                logger.info(f"  Validation score not improved for {self.counter}/{self.patience} epochs")
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    logger.info(f"Early stopping triggered after {self.patience} epochs of no improvement")

        return self.early_stop


class ModelCheckpoint:
    """Save best model based on validation metric."""

    def __init__(self, save_path: str = 'artifacts/best_model.pth'):
        self.save_path = save_path
        self.best_score = None

    def __call__(self, model: nn.Module, score: float):
        """
        Save model if score improved.

        Parameters
        ----------
        model : nn.Module
            Model to save
        score : float
            Validation metric (PR-AUC)
        """
        if self.best_score is None or score > self.best_score:
            self.best_score = score
            os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
            torch.save(model.state_dict(), self.save_path)
            logger.info(f"✓ Model saved to {self.save_path} (PR-AUC={score:.4f})")


class Trainer:
    """CNN training orchestrator."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = 'cpu',
        output_dir: str = 'artifacts',
    ):
        """
        Initialize trainer.

        Parameters
        ----------
        model : nn.Module
            Model to train
        train_loader : DataLoader
            Training data loader
        val_loader : DataLoader
            Validation data loader
        device : str
            'cpu' or 'cuda'
        output_dir : str
            Directory for artifacts
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.output_dir = output_dir

        self.metrics = MetricTracker()
        self.early_stopping = EarlyStopping(patience=5, verbose=True)
        self.checkpoint = ModelCheckpoint(
            save_path=os.path.join(output_dir, 'best_model.pth')
        )

        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Trainer initialized | device={device} | output_dir={output_dir}")

    def train_stage1(self, epochs: int = 5, lr: float = 1e-3, pos_weight: float = 16.38):
        """
        Stage 1: Freeze backbone, train head only.

        Parameters
        ----------
        epochs : int
            Number of epochs
        lr : float
            Learning rate
        pos_weight : float
            Class weight for fraud (minority)
        """
        logger.info("\n" + "=" * 70)
        logger.info("STAGE 1: TRAINING HEAD (FROZEN BACKBONE)")
        logger.info("=" * 70)

        # Freeze backbone
        for name, param in self.model.named_parameters():
            if 'fc' not in name:  # Freeze all except final layer
                param.requires_grad = False

        # Count trainable params
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Trainable parameters: {trainable:,}")

        self._train_loop(epochs=epochs, lr=lr, pos_weight=pos_weight, stage=1)

    def train_stage2(self, epochs: int = 3, lr: float = 5e-5, pos_weight: float = 16.38):
        """
        Stage 2: Unfreeze layer4 and head only, fine-tune (no layer3).

        Parameters
        ----------
        epochs : int
            Number of epochs
        lr : float
            Learning rate (lower than stage 1)
        pos_weight : float
            Class weight for fraud (minority)
        """
        logger.info("\n" + "=" * 70)
        logger.info("STAGE 2: FINE-TUNING (LAYER4 + HEAD ONLY)")
        logger.info("=" * 70)

        # Reset early stopping counter
        self.early_stopping.counter = 0
        self.early_stopping.best_score = None

        # Unfreeze only layer4 and fc (head), keep layer1-3 frozen
        for name, param in self.model.named_parameters():
            if 'layer4' in name or 'fc' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Trainable parameters: {trainable:,}")

        self._train_loop(epochs=epochs, lr=lr, pos_weight=pos_weight, stage=2)

    def _train_loop(
        self,
        epochs: int,
        lr: float,
        pos_weight: float,
        stage: int,
    ):
        """Execute training loop."""
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=1e-4
        )

        pos_weight_tensor = torch.tensor([pos_weight], device=self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

        logger.info(f"Optimizer: AdamW (lr={lr})")
        logger.info(f"Loss: BCEWithLogitsLoss (pos_weight={pos_weight:.2f})")
        logger.info(f"Training for {epochs} epochs...\n")

        for epoch in range(epochs):
            logger.info(f"Epoch {epoch + 1}/{epochs}")

            # Train
            train_loss = self._train_epoch(optimizer, criterion)
            self.metrics.update('train_loss', train_loss)

            # Validate
            val_loss, val_metrics = self._validate_epoch(criterion)
            self.model.train()  # Restore training mode after validation
            self.metrics.update('val_loss', val_loss)
            self.metrics.update('val_roc_auc', val_metrics['roc_auc'])
            self.metrics.update('val_pr_auc', val_metrics['pr_auc'])
            self.metrics.update('val_recall', val_metrics['recall'])
            self.metrics.update('val_precision', val_metrics['precision'])
            self.metrics.update('val_f1', val_metrics['f1'])

            # Log metrics
            logger.info(f"  train_loss: {train_loss:.4f}")
            logger.info(f"  val_loss: {val_loss:.4f}")
            logger.info(f"  val_roc_auc: {val_metrics['roc_auc']:.4f}")
            logger.info(f"  val_pr_auc: {val_metrics['pr_auc']:.4f} ⭐")
            logger.info(f"  val_recall: {val_metrics['recall']:.4f}")
            logger.info(f"  val_precision: {val_metrics['precision']:.4f}")
            logger.info(f"  val_f1: {val_metrics['f1']:.4f}")

            # Checkpoint & early stop
            self.checkpoint(self.model, val_metrics['pr_auc'])
            if self.early_stopping(val_metrics['pr_auc']):
                logger.warning(f"Early stopping at epoch {epoch + 1}")
                break

        logger.info(f"\nStage {stage} complete")

    def _train_epoch(self, optimizer, criterion) -> float:
        self.model.train()
        total_loss = 0.0

        for batch_idx, (images, labels) in enumerate(self.train_loader):
            images = images.to(self.device)
            labels = labels.to(self.device).float().unsqueeze(1)

            optimizer.zero_grad()
            logits = self.model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            
            # Memory: delete intermediate tensors
            del images, labels, logits, loss

        return total_loss / len(self.train_loader)

    def _validate_epoch(self, criterion) -> Tuple[float, Dict]:
        """Validate for one epoch with memory efficiency."""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device).float().unsqueeze(1)

                logits = self.model(images)
                loss = criterion(logits, labels)
                total_loss += loss.item()

                probs = torch.sigmoid(logits).cpu().numpy()
                all_preds.append(probs)
                all_labels.append(labels.cpu().numpy())
                
                # Memory: delete intermediate tensors
                del images, labels, logits

        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)

        # Compute metrics (store only scalars)
        roc_auc = float(roc_auc_score(all_labels, all_preds))
        precision, recall, _ = precision_recall_curve(all_labels, all_preds)
        pr_auc = float(auc(recall, precision))

        # Use threshold 0.5 for binary metrics
        binary_preds = (all_preds > 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(all_labels, binary_preds).ravel()

        recall_score = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision_score = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1_score = 2 * (precision_score * recall_score) / (precision_score + recall_score) if (precision_score + recall_score) > 0 else 0.0

        # Memory: release numpy arrays
        del all_preds, all_labels
        
        return total_loss / len(self.val_loader), {
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'recall': float(recall_score),
            'precision': float(precision_score),
            'f1': float(f1_score),
        }

    def save_metrics(self):
        """Save training metrics to JSON (skip plotting for memory efficiency)."""
        metrics_path = os.path.join(self.output_dir, 'training_metrics.json')
        self.metrics.save(metrics_path)
        logger.info(f"Saved metrics to {metrics_path}")

    def load_best_model(self) -> nn.Module:
        """Load best checkpoint."""
        best_path = os.path.join(self.output_dir, 'best_model.pth')
        self.model.load_state_dict(torch.load(best_path, map_location=self.device))
        logger.info(f"Loaded best model from {best_path}")
        return self.model
