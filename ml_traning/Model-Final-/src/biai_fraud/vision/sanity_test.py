"""
Sanity Inference Test (Phase 5.6 Pre-Flight Check #3).

Test single-image inference on:
1. One fraud image from test set
2. One non-fraud image from test set

Validates:
- Model loading
- Transform pipeline
- Inference correctness
- Device handling
- No shape/type errors
"""

import os
import logging
import numpy as np
import torch
from torch.utils.data import DataLoader

from biai_fraud.vision.dataset import VisionDataset
from biai_fraud.vision.pytorch_dataset import VisionFraudDataset
from biai_fraud.vision.model import ResNet18FraudDetector
from biai_fraud.vision.inference_config import (
    MODEL_VERSION, INFERENCE_THRESHOLDS, get_risk_band, get_decision, get_confidence
)

logger = logging.getLogger(__name__)


def sanity_inference_test(
    csv_path: str = 'images_labels.csv',
    img_dir: str = 'images_dataset',
    model_path: str = 'artifacts/best_model.pth',
    device: str = 'cpu',
):
    """
    Run sanity check on single-image inference.

    Parameters
    ----------
    csv_path : str
        Path to labels CSV
    img_dir : str
        Path to images directory
    model_path : str
        Path to best model
    device : str
        'cpu' or 'cuda'

    Returns
    -------
    dict
        Test results
    """

    logger.info("=" * 70)
    logger.info("SANITY INFERENCE TEST (Phase 5.6 Pre-Flight Check #3)")
    logger.info("=" * 70)

    # 1. Load dataset and create splits
    logger.info("\n[1/5] Loading dataset...")
    vision_dataset = VisionDataset(csv_path, img_dir, seed=100)
    vision_dataset.create_splits(train_size=0.7, val_size=0.15, test_size=0.15)

    # 2. Create test dataset
    logger.info("[2/5] Creating test dataset...")
    test_pytorch_ds = VisionFraudDataset(vision_dataset, split='test')

    # Find one fraud and one non-fraud image
    fraud_idx = None
    non_fraud_idx = None

    test_loader = DataLoader(test_pytorch_ds, batch_size=1, shuffle=False)
    logger.info("Searching for fraud and non-fraud test samples...")

    for idx, (image, label) in enumerate(test_loader):
        if label.item() == 1 and fraud_idx is None:
            fraud_idx = idx
            logger.info(f"  ✓ Found fraud image at index {idx}")
        elif label.item() == 0 and non_fraud_idx is None:
            non_fraud_idx = idx
            logger.info(f"  ✓ Found non-fraud image at index {idx}")

        if fraud_idx is not None and non_fraud_idx is not None:
            break

    if fraud_idx is None or non_fraud_idx is None:
        raise ValueError("Could not find both fraud and non-fraud samples in test set")

    # 3. Load model
    logger.info("\n[3/5] Loading model...")
    model = ResNet18FraudDetector(num_classes=1, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    logger.info(f"✓ Loaded model from {model_path}")

    # 4. Run inference
    logger.info("\n[4/5] Running single-image inference...")

    results = {}

    with torch.no_grad():
        for description, test_idx in [("FRAUD", fraud_idx), ("NON-FRAUD", non_fraud_idx)]:
            logger.info(f"\n  Testing {description} image (index {test_idx})...")

            image, label = test_pytorch_ds[test_idx]
            assert isinstance(
                image, torch.Tensor
            ), f"Image type mismatch: expected torch.Tensor, got {type(image)}"
            assert image.shape == (
                3,
                224,
                224,
            ), f"Image shape mismatch: expected (3, 224, 224), got {image.shape}"

            # Add batch dimension
            image = image.unsqueeze(0).to(device)
            true_label = label.item()

            # Forward pass
            logits = model(image)
            assert logits.shape == (1, 1), f"Logits shape mismatch: expected (1, 1), got {logits.shape}"

            # Probability
            prob = torch.sigmoid(logits).item()
            assert 0 <= prob <= 1, f"Probability out of bounds: {prob}"

            # Make decisions
            decision_balanced = get_decision(prob, threshold=INFERENCE_THRESHOLDS["default_threshold"])
            decision_high_prec = get_decision(prob, threshold=INFERENCE_THRESHOLDS["high_precision_threshold"])
            risk_band = get_risk_band(prob)
            confidence = get_confidence(prob, threshold=INFERENCE_THRESHOLDS["default_threshold"])

            results[description] = {
                "true_label": "FRAUD" if true_label == 1 else "NON_FRAUD",
                "fraud_probability": float(prob),
                "decision_at_0.5": decision_balanced,
                "decision_at_0.84": decision_high_prec,
                "risk_band": risk_band,
                "confidence": float(confidence),
                "correct_prediction": decision_balanced == ("FRAUD" if true_label == 1 else "NON_FRAUD"),
            }

            logger.info(f"    True label: {results[description]['true_label']}")
            logger.info(f"    Fraud probability: {prob:.4f}")
            logger.info(f"    Decision @ 0.5: {decision_balanced}")
            logger.info(f"    Decision @ 0.84: {decision_high_prec}")
            logger.info(f"    Risk band: {risk_band}")
            logger.info(f"    Confidence: {confidence:.4f}")
            logger.info(f"    ✓ Prediction correct: {results[description]['correct_prediction']}")

            # Cleanup
            del image, logits

    # 5. Validation checks
    logger.info("\n[5/5] Validation checks...")
    checks = []

    # Check 1: Both predictions were made
    checks.append(("Both predictions completed", len(results) == 2))

    # Check 2: Probabilities in valid range
    fraud_prob_valid = 0 <= results["FRAUD"]["fraud_probability"] <= 1
    non_fraud_prob_valid = 0 <= results["NON-FRAUD"]["fraud_probability"] <= 1
    checks.append(("Probabilities in [0, 1] range", fraud_prob_valid and non_fraud_prob_valid))

    # Check 3: Fraud prob > non-fraud prob (expected)
    fraud_higher = results["FRAUD"]["fraud_probability"] > results["NON-FRAUD"]["fraud_probability"]
    checks.append(("Fraud probability > non-fraud probability", fraud_higher))

    # Check 4: Predictions are consistent
    fraud_correct = results["FRAUD"]["correct_prediction"]
    non_fraud_correct = results["NON-FRAUD"]["correct_prediction"]
    checks.append(("Both predictions correct", fraud_correct and non_fraud_correct))

    # Check 5: Risk bands assigned
    checks.append(
        ("Risk bands assigned", results["FRAUD"]["risk_band"] and results["NON-FRAUD"]["risk_band"])
    )

    logger.info("\n" + "=" * 70)
    logger.info("VALIDATION RESULTS")
    logger.info("=" * 70)
    all_passed = True
    for check_name, passed in checks:
        status = "✓ PASS" if passed else "✗ FAIL"
        logger.info(f"{status}: {check_name}")
        if not passed:
            all_passed = False

    logger.info("\n" + "=" * 70)
    if all_passed:
        logger.info("✓ ALL SANITY CHECKS PASSED - READY FOR INFERENCE ENGINE")
    else:
        logger.info("✗ SOME CHECKS FAILED - FIX BEFORE PROCEEDING")
    logger.info("=" * 70)

    return {
        "passed": all_passed,
        "checks": checks,
        "test_results": results,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    logger.info(f"Using device: cpu\n")

    result = sanity_inference_test(device="cpu")

    logger.info(f"\n{'='*70}")
    logger.info("INFERENCE ENGINE CONFIGURATION (Locked)")
    logger.info(f"{'='*70}")
    logger.info(f"Model: {MODEL_VERSION['model_file']}")
    logger.info(f"Status: {MODEL_VERSION['status']}")
    logger.info(f"Default threshold: {INFERENCE_THRESHOLDS['default_threshold']}")
    logger.info(f"High-precision threshold: {INFERENCE_THRESHOLDS['high_precision_threshold']}")
