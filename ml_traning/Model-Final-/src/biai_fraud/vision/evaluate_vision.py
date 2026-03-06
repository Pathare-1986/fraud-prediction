"""
Vision model evaluation on holdout test set.

Phase 5.5: Evaluate best trained CNN on test split.
"""

import os
import json
import logging
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, auc, confusion_matrix,
    classification_report, roc_curve
)

from biai_fraud.vision.dataset import VisionDataset
from biai_fraud.vision.pytorch_dataset import VisionFraudDataset
from biai_fraud.vision.model import ResNet18FraudDetector

logger = logging.getLogger(__name__)


def evaluate_vision_model(
    model_path: str = 'artifacts/best_model.pth',
    csv_path: str = 'images_labels.csv',
    img_dir: str = 'images_dataset',
    output_dir: str = 'artifacts',
    batch_size: int = 8,
    device: str = 'cpu',
):
    """
    Evaluate CNN model on test set.

    Parameters
    ----------
    model_path : str
        Path to best trained model
    csv_path : str
        Path to CSV labels
    img_dir : str
        Path to images directory
    output_dir : str
        Output directory for results
    batch_size : int
        Batch size for inference
    device : str
        'cpu' or 'cuda'

    Returns
    -------
    dict
        Evaluation results
    """

    logger.info("=" * 70)
    logger.info("PHASE 5.5: VISION MODEL EVALUATION (HOLDOUT TEST)")
    logger.info("=" * 70)

    # 1. Load dataset
    logger.info("\n[1/4] Loading dataset...")
    vision_dataset = VisionDataset(csv_path, img_dir, seed=100)
    vision_dataset.create_splits(train_size=0.7, val_size=0.15, test_size=0.15)

    # 2. Create test dataset & loader
    logger.info("[2/4] Creating test loader...")
    test_pytorch_ds = VisionFraudDataset(vision_dataset, split='test')
    test_loader = DataLoader(
        test_pytorch_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )
    logger.info(f"Test samples: {len(test_pytorch_ds)}")
    logger.info(f"Test batches: {len(test_loader)}")

    # 3. Load model
    logger.info("\n[3/4] Loading best model...")
    model = ResNet18FraudDetector(num_classes=1, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    logger.info(f"Loaded model from {model_path}")

    # 4. Run inference
    logger.info("\n[4/4] Running inference on test set...")
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy()

            all_preds.append(probs)
            all_labels.append(labels.cpu().numpy())

            if (batch_idx + 1) % 50 == 0:
                logger.info(f"  Processed {batch_idx + 1}/{len(test_loader)} batches")

            # Memory cleanup
            del images, labels, logits

    all_preds = np.concatenate(all_preds).ravel()
    all_labels = np.concatenate(all_labels).ravel()

    logger.info(f"\nTotal predictions: {len(all_preds)}")
    logger.info(f"Fraud samples: {np.sum(all_labels)} ({100 * np.sum(all_labels) / len(all_labels):.2f}%)")
    logger.info(f"Non-fraud samples: {len(all_labels) - np.sum(all_labels)}")

    # Compute metrics
    logger.info("\n" + "=" * 70)
    logger.info("EVALUATION METRICS (TEST SET)")
    logger.info("=" * 70)

    # Probability-based metrics
    roc_auc = roc_auc_score(all_labels, all_preds)
    precision_curve, recall_curve, _ = precision_recall_curve(all_labels, all_preds)
    pr_auc = auc(recall_curve, precision_curve)

    logger.info(f"ROC-AUC: {roc_auc:.4f}")
    logger.info(f"PR-AUC: {pr_auc:.4f} ⭐")

    # Binary predictions at threshold 0.5
    binary_preds = (all_preds > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(all_labels, binary_preds).ravel()

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

    logger.info(f"\nAt threshold 0.5:")
    logger.info(f"  Recall (Sensitivity): {recall:.4f}")
    logger.info(f"  Precision: {precision:.4f}")
    logger.info(f"  Specificity: {specificity:.4f}")
    logger.info(f"  False Negative Rate: {fnr:.4f}")
    logger.info(f"  F1 Score: {f1:.4f}")

    # Confusion matrix
    logger.info(f"\nConfusion Matrix:")
    logger.info(f"  True Negatives:  {tn}")
    logger.info(f"  False Positives: {fp}")
    logger.info(f"  False Negatives: {fn}")
    logger.info(f"  True Positives:  {tp}")

    # Find optimal threshold (best F1)
    f1_scores = []
    thresholds = np.linspace(0, 1, 101)
    for thresh in thresholds:
        preds_thresh = (all_preds > thresh).astype(int)
        tn_t, fp_t, fn_t, tp_t = confusion_matrix(all_labels, preds_thresh).ravel()
        recall_t = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0
        prec_t = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 0
        f1_t = 2 * (prec_t * recall_t) / (prec_t + recall_t) if (prec_t + recall_t) > 0 else 0
        f1_scores.append(f1_t)

    best_idx = np.argmax(f1_scores)
    best_thresh = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]

    logger.info(f"\nOptimal threshold (max F1): {best_thresh:.3f}")
    logger.info(f"  F1 at optimal: {best_f1:.4f}")

    preds_optimal = (all_preds > best_thresh).astype(int)
    tn_opt, fp_opt, fn_opt, tp_opt = confusion_matrix(all_labels, preds_optimal).ravel()
    recall_opt = tp_opt / (tp_opt + fn_opt) if (tp_opt + fn_opt) > 0 else 0
    prec_opt = tp_opt / (tp_opt + fp_opt) if (tp_opt + fp_opt) > 0 else 0

    logger.info(f"  Recall at optimal: {recall_opt:.4f}")
    logger.info(f"  Precision at optimal: {prec_opt:.4f}")

    # Prepare results dictionary
    results = {
        'test_set_size': len(all_labels),
        'fraud_count': int(np.sum(all_labels)),
        'non_fraud_count': int(len(all_labels) - np.sum(all_labels)),
        'metrics': {
            'roc_auc': float(roc_auc),
            'pr_auc': float(pr_auc),
            'recall_at_0.5': float(recall),
            'precision_at_0.5': float(precision),
            'specificity': float(specificity),
            'fnr': float(fnr),
            'f1_at_0.5': float(f1),
        },
        'confusion_matrix_at_0.5': {
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'tp': int(tp),
        },
        'optimal_threshold': float(best_thresh),
        'metrics_at_optimal': {
            'f1': float(best_f1),
            'recall': float(recall_opt),
            'precision': float(prec_opt),
            'tn': int(tn_opt),
            'fp': int(fp_opt),
            'fn': int(fn_opt),
            'tp': int(tp_opt),
        },
    }

    # Save results
    logger.info("\n" + "=" * 70)
    logger.info("SAVING RESULTS")
    logger.info("=" * 70)

    os.makedirs(output_dir, exist_ok=True)

    results_path = os.path.join(output_dir, 'vision_eval_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"✓ Saved evaluation results to {results_path}")

    # Save predictions
    preds_path = os.path.join(output_dir, 'vision_test_predictions.npy')
    np.save(preds_path, all_preds)
    logger.info(f"✓ Saved predictions to {preds_path}")

    labels_path = os.path.join(output_dir, 'vision_test_labels.npy')
    np.save(labels_path, all_labels)
    logger.info(f"✓ Saved true labels to {labels_path}")

    logger.info("\n" + "=" * 70)
    logger.info("✓ PHASE 5.5 COMPLETE")
    logger.info("=" * 70)

    return results


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s'
    )

    device = 'cpu'
    logger.info(f"Using device: {device}\n")

    results = evaluate_vision_model(device=device)

    logger.info(f"\n{'='*70}")
    logger.info("SUMMARY")
    logger.info(f"{'='*70}")
    logger.info(f"Test PR-AUC: {results['metrics']['pr_auc']:.4f}")
    logger.info(f"Test ROC-AUC: {results['metrics']['roc_auc']:.4f}")
    logger.info(f"Recall @ 0.5: {results['metrics']['recall_at_0.5']:.4f}")
    logger.info(f"Precision @ 0.5: {results['metrics']['precision_at_0.5']:.4f}")
    logger.info(f"Optimal threshold: {results['optimal_threshold']:.3f}")
    logger.info(f"F1 @ optimal: {results['metrics_at_optimal']['f1']:.4f}")
