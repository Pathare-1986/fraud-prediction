"""
Vision Inference Engine (Phase 5.6).

Batch inference system for fraud detection on images.

Accepts:
- Directory of images
- List of image paths
- Batch or single image

Returns:
- fraud_probability
- decision (FRAUD/NON_FRAUD)
- risk_band (LOW/MEDIUM/HIGH)
- confidence score
"""

import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Union, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from biai_fraud.vision.model import ResNet18FraudDetector
from biai_fraud.vision.transforms import get_transforms
from biai_fraud.vision.inference_config import (
    MODEL_VERSION,
    INFERENCE_THRESHOLDS,
    get_risk_band,
    get_decision,
    get_confidence,
)

logger = logging.getLogger(__name__)


class ImagePathDataset(Dataset):
    """PyTorch dataset for image files from paths."""

    def __init__(self, image_paths: List[str], transform=None):
        """
        Initialize dataset from image paths.

        Parameters
        ----------
        image_paths : list of str
            Full paths to image files
        transform : callable, optional
            PyTorch transforms
        """
        self.image_paths = image_paths
        self.transform = transform if transform else get_transforms("val")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        """
        Load and transform image.

        Returns
        -------
        image : torch.Tensor (3, 224, 224)
        path : str (original image path)
        """
        from PIL import Image

        path = self.image_paths[idx]
        image = Image.open(path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, path


class VisionInferenceEngine:
    """Batch inference engine for vision fraud detection."""

    def __init__(
        self,
        model_path: str = "artifacts/best_model.pth",
        device: str = "cpu",
        batch_size: int = 8,
        threshold: str = "default",
    ):
        """
        Initialize inference engine.

        Parameters
        ----------
        model_path : str
            Path to best model checkpoint
        device : str
            'cpu' or 'cuda'
        batch_size : int
            Batch size for inference
        threshold : str
            'default' (0.5) or 'high_precision' (0.84)
        """
        self.device = device
        self.batch_size = batch_size

        # Set threshold
        if threshold == "default":
            self.threshold = INFERENCE_THRESHOLDS["default_threshold"]
            self.threshold_name = "default (0.5)"
        elif threshold == "high_precision":
            self.threshold = INFERENCE_THRESHOLDS["high_precision_threshold"]
            self.threshold_name = "high_precision (0.84)"
        else:
            raise ValueError(f"Unknown threshold: {threshold}")

        # Load model
        logger.info(f"Loading model from {model_path}...")
        self.model = ResNet18FraudDetector(num_classes=1, pretrained=False)
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.to(device)
        self.model.eval()
        # Deterministic settings for reproducible inference
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        logger.info(f"✓ Model loaded. Threshold: {self.threshold_name}")
        logger.info(f"✓ Model version: {MODEL_VERSION}")

    def predict_batch(
        self,
        image_paths: List[str],
    ) -> List[Dict]:
        """
        Run inference on batch of images.

        Parameters
        ----------
        image_paths : list of str
            List of image file paths

        Returns
        -------
        list of dict
            Predictions for each image
        """
        logger.info(f"Running inference on {len(image_paths)} images...")

        # Create dataset and loader
        dataset = ImagePathDataset(image_paths)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
        )

        predictions = []

        with torch.no_grad():
            for batch_idx, (images, paths) in enumerate(loader):
                images = images.to(self.device)

                # Forward pass
                logits = self.model(images)
                probs = torch.sigmoid(logits).cpu().numpy().ravel()

                # Make decisions for each image
                for path, prob in zip(paths, probs):
                    pred = self._make_prediction(path, prob)
                    predictions.append(pred)

                if (batch_idx + 1) % max(1, len(loader) // 10) == 0:
                    logger.info(
                        f"  Processed {min((batch_idx + 1) * self.batch_size, len(image_paths))}/{len(image_paths)} images"
                    )

                # Memory cleanup
                del images, logits

        logger.info(f"✓ Inference complete ({len(predictions)} predictions)")
        return predictions

    def predict_directory(
        self,
        directory: str,
        extensions: Tuple[str] = (".jpg", ".jpeg", ".png", ".bmp"),
    ) -> List[Dict]:
        """
        Run inference on all images in directory.

        Parameters
        ----------
        directory : str
            Path to directory containing images
        extensions : tuple of str
            Image file extensions to process

        Returns
        -------
        list of dict
            Predictions for all images
        """
        logger.info(f"Scanning directory: {directory}")

        # Find all image files
        image_paths = []
        for root, dirs, files in os.walk(directory):
            for file in files:
                if file.lower().endswith(extensions):
                    image_paths.append(os.path.join(root, file))

        logger.info(f"Found {len(image_paths)} images")

        if not image_paths:
            logger.warning("No images found in directory")
            return []

        return self.predict_batch(image_paths)

    def predict_single(self, image_path: str) -> Dict:
        """
        Run inference on single image.

        Parameters
        ----------
        image_path : str
            Path to image file

        Returns
        -------
        dict
            Prediction for image
        """
        predictions = self.predict_batch([image_path])
        return predictions[0] if predictions else None

    def _make_prediction(self, image_path: str, probability: float) -> Dict:
        """Make structured prediction from probability."""
        decision = get_decision(probability, self.threshold)
        risk_band = get_risk_band(probability)
        confidence = get_confidence(probability, self.threshold)

        return {
            "image_path": image_path,
            "filename": os.path.basename(image_path),
            "fraud_probability": round(float(probability), 6),
            "decision": decision,
            "risk_band": risk_band,
            "confidence": round(float(confidence), 6),
            "threshold_used": self.threshold,
        }

    def save_results(
        self,
        predictions: List[Dict],
        output_dir: str = "artifacts",
        output_name: str = "inference_results",
    ):
        """
        Save predictions to JSON and CSV.

        Parameters
        ----------
        predictions : list of dict
            Predictions from inference
        output_dir : str
            Output directory
        output_name : str
            Base filename (without extension)
        """
        os.makedirs(output_dir, exist_ok=True)

        # JSON
        json_path = os.path.join(output_dir, f"{output_name}.json")
        with open(json_path, "w") as f:
            json.dump(predictions, f, indent=2)
        logger.info(f"✓ Saved JSON results to {json_path}")

        # CSV
        try:
            import csv

            csv_path = os.path.join(output_dir, f"{output_name}.csv")
            with open(csv_path, "w", newline="") as f:
                if predictions:
                    writer = csv.DictWriter(f, fieldnames=predictions[0].keys())
                    writer.writeheader()
                    writer.writerows(predictions)
            logger.info(f"✓ Saved CSV results to {csv_path}")
        except Exception as e:
            logger.warning(f"Could not save CSV: {e}")

    def get_summary(self, predictions: List[Dict]) -> Dict:
        """
        Generate summary statistics.

        Parameters
        ----------
        predictions : list of dict
            Predictions from inference

        Returns
        -------
        dict
            Summary statistics
        """
        if not predictions:
            return {}

        probs = np.array([p["fraud_probability"] for p in predictions])
        decisions = np.array([p["decision"] == "FRAUD" for p in predictions])
        risk_bands = [p["risk_band"] for p in predictions]

        fraud_count = np.sum(decisions)
        non_fraud_count = len(decisions) - fraud_count

        return {
            "total_images": len(predictions),
            "fraud_detected": int(fraud_count),
            "non_fraud_detected": int(non_fraud_count),
            "fraud_rate": float(fraud_count / len(predictions)),
            "probability_stats": {
                "min": float(np.min(probs)),
                "max": float(np.max(probs)),
                "mean": float(np.mean(probs)),
                "median": float(np.median(probs)),
                "std": float(np.std(probs)),
            },
            "risk_distribution": {
                "LOW": risk_bands.count("LOW"),
                "MEDIUM": risk_bands.count("MEDIUM"),
                "HIGH": risk_bands.count("HIGH"),
            },
            "threshold_used": self.threshold_name,
        }


def main():
    """Example usage of inference engine."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    logger.info("=" * 70)
    logger.info("PHASE 5.6: VISION INFERENCE ENGINE (Example Usage)")
    logger.info("=" * 70)

    # Initialize engine
    engine = VisionInferenceEngine(device="cpu", threshold="default")

    # Example: Run on images_dataset directory
    logger.info("\n[Example] Running inference on all images in dataset...")

    try:
        predictions = engine.predict_directory("images_dataset")

        # Save results
        engine.save_results(predictions, output_name="inference_batch_001")

        # Print summary
        summary = engine.get_summary(predictions)
        logger.info("\n" + "=" * 70)
        logger.info("INFERENCE SUMMARY")
        logger.info("=" * 70)
        logger.info(f"Total images: {summary['total_images']}")
        logger.info(f"Fraud detected: {summary['fraud_detected']}")
        logger.info(f"Non-fraud: {summary['non_fraud_detected']}")
        logger.info(f"Fraud rate: {summary['fraud_rate']:.2%}")
        logger.info(f"\nRisk distribution:")
        for band, count in summary["risk_distribution"].items():
            logger.info(f"  {band}: {count}")

    except Exception as e:
        logger.error(f"Error during inference: {e}", exc_info=True)


if __name__ == "__main__":
    main()
