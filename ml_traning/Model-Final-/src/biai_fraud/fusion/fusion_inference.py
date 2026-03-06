"""Inference helper for the fusion (stacking) model with business-rule override.

Rule applied:
- If tabular_prob > 0.95 -> auto-block (label=1, fraud_prob=1.0, risk_band='HIGH')
- Otherwise use the LR stacking model to produce probability and label.

This module exposes `predict_final(tabular_prob, vision_prob, model_path=None)` and a CLI.
"""
from pathlib import Path
import joblib
import numpy as np
import json
import argparse
from typing import Optional

try:
    from biai_fraud.vision.inference_config import get_risk_band
except Exception:
    # fallback if module path resolution differs
    from biai_fraud.vision.inference_config import get_risk_band


def load_model(model_path: Optional[str] = None):
    p = Path(model_path or "artifacts/fusion_model.pkl")
    if not p.exists():
        raise FileNotFoundError(f"Fusion model not found at {p}")
    return joblib.load(p)


def predict_final(tabular_prob: float, vision_prob: float, model=None):
    """Return dict with fraud_prob, decision_label (0/1), risk_band, source.

    Business rule: tabular_prob > 0.95 -> auto-block (HIGH risk)
    """
    if tabular_prob is None:
        raise ValueError("tabular_prob is required")

    if tabular_prob > 0.95:
        return {
            "fraud_prob": 1.0,
            "decision_label": 1,
            "risk_band": "HIGH",
            "source": "tabular_override",
        }

    if model is None:
        model = load_model()

    X = np.array([[float(tabular_prob), float(vision_prob)]])
    prob = float(model.predict_proba(X)[0, 1])
    label = int(prob >= 0.5)
    risk = get_risk_band(prob)
    return {
        "fraud_prob": prob,
        "decision_label": label,
        "risk_band": risk,
        "source": "stacking_lr",
    }


def _cli():
    p = argparse.ArgumentParser()
    p.add_argument("--tabular_prob", type=float, required=True)
    p.add_argument("--vision_prob", type=float, required=True)
    p.add_argument("--model", default=None)
    args = p.parse_args()
    model = None
    if args.model:
        model = load_model(args.model)
    out = predict_final(args.tabular_prob, args.vision_prob, model=model)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    _cli()
