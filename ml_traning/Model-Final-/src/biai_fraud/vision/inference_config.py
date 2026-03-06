"""
Model Version Lock & Threshold Configuration for Inference Engine.

Phase 5.6 Pre-Flight Checks Complete:
✅ Model locked: best_model.pth
✅ Metrics versioned separately (training vs eval)
✅ Threshold decision: LOCKED
"""

import json
from datetime import datetime

# ============================================================
# MODEL VERSION LOCK
# ============================================================
MODEL_VERSION = {
    "model_file": "artifacts/best_model.pth",
    "locked_at": datetime.now().isoformat(),
    "training_config": {
        "stage1_epochs": 5,
        "stage1_lr": 1e-3,
        "stage2_epochs": 3,
        "stage2_lr": 5e-5,
        "batch_size": 8,
        "weight_decay": 1e-4,
        "pos_weight": 16.40,
    },
    "training_results": {
        "best_stage2_pr_auc": 0.8745,
        "best_stage2_roc_auc": 0.9888,
        "best_epoch": 8,
    },
    "test_results": {
        "test_pr_auc": 0.8892,
        "test_roc_auc": 0.9875,
        "test_recall_at_0.5": 0.8714,
        "test_precision_at_0.5": 0.6778,
        "test_f1_at_0.5": 0.7625,
    },
    "status": "LOCKED_FOR_PRODUCTION",
}

# ============================================================
# THRESHOLD DECISION
# ============================================================
# Trade-off analysis:
# - Threshold 0.5: Balanced (recall=87.1%, precision=67.8%)
# - Threshold 0.84: High precision (recall=75.7%, precision=91.4%)
#
# DECISION: Use DUAL THRESHOLD SYSTEM
# ============================================================

INFERENCE_THRESHOLDS = {
    "default_threshold": 0.50,  # Balanced mode for general screening
    "high_precision_threshold": 0.84,  # Alert mode for investigations
    "rationale": {
        "default": "Maximizes fraud detection (87% recall); acceptable false alarm rate",
        "high_precision": "Minimizes false alerts (91% precision); for high-cost interventions",
    },
}

# Risk Bands (for decision output)
RISK_BANDS = {
    "LOW": {
        "probability_range": [0.0, 0.3],
        "description": "Low fraud risk",
        "action": "APPROVE",
    },
    "MEDIUM": {
        "probability_range": [0.3, 0.7],
        "description": "Medium fraud risk",
        "action": "REVIEW",
    },
    "HIGH": {
        "probability_range": [0.7, 1.0],
        "description": "High fraud risk",
        "action": "BLOCK",
    },
}

# ============================================================
# INFERENCE ENGINE CONFIGURATION
# ============================================================

INFERENCE_CONFIG = {
    "model_path": MODEL_VERSION["model_file"],
    "device": "cpu",
    "batch_size": 8,
    "default_threshold": INFERENCE_THRESHOLDS["default_threshold"],
    "high_precision_threshold": INFERENCE_THRESHOLDS["high_precision_threshold"],
    "risk_bands": RISK_BANDS,
    "return_format": {
        "image_id": "str (filename or ID)",
        "fraud_probability": "float [0, 1]",
        "decision": "str (FRAUD / NON_FRAUD)",
        "risk_band": "str (LOW / MEDIUM / HIGH)",
        "confidence": "float [0, 1] (distance from threshold)",
    },
}


def get_risk_band(probability: float) -> str:
    """Determine risk band from fraud probability."""
    for band, config in RISK_BANDS.items():
        lower, upper = config["probability_range"]
        if lower <= probability < upper:
            return band
    return "HIGH"  # Edge case: p=1.0


def get_decision(probability: float, threshold: float = 0.50) -> str:
    """Get inference decision at threshold."""
    return "FRAUD" if probability >= threshold else "NON_FRAUD"


def get_confidence(probability: float, threshold: float = 0.50) -> float:
    """Get confidence score (distance from decision threshold)."""
    return abs(probability - threshold)


if __name__ == "__main__":
    print("=" * 70)
    print("MODEL VERSION LOCK (Phase 5.6 Pre-Flight)")
    print("=" * 70)
    print(f"Model file: {MODEL_VERSION['model_file']}")
    print(f"Status: {MODEL_VERSION['status']}")
    print(f"Locked at: {MODEL_VERSION['locked_at']}")
    
    print("\n" + "=" * 70)
    print("TEST SET PERFORMANCE")
    print("=" * 70)
    for k, v in MODEL_VERSION["test_results"].items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    
    print("\n" + "=" * 70)
    print("INFERENCE THRESHOLDS")
    print("=" * 70)
    print(f"Default threshold: {INFERENCE_THRESHOLDS['default_threshold']}")
    print(f"High-precision threshold: {INFERENCE_THRESHOLDS['high_precision_threshold']}")
    
    print("\n" + "=" * 70)
    print("RISK BANDS")
    print("=" * 70)
    for band, config in RISK_BANDS.items():
        prob_range = config["probability_range"]
        print(f"{band}: {prob_range[0]:.2f}-{prob_range[1]:.2f} → {config['action']}")
