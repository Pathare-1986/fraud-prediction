"""Train a logistic regression stacking model on holdout tabular + vision probabilities.

Expected artifacts (defaults):
- artifacts/vision_test_predictions.npy
- artifacts/vision_test_labels.npy
- artifacts/tabular_test_predictions.npy (or several alternative names)

Outputs:
- artifacts/fusion_model.pkl
- artifacts/fusion_test_predictions.npy
- artifacts/fusion_eval_results.json
"""
from pathlib import Path
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, precision_score, recall_score, f1_score
import joblib
import argparse


def find_tabular_candidate(base_dir: Path):
    candidates = [
        base_dir / "tabular_test_predictions.npy",
        base_dir / "tabular_test_probs.npy",
        base_dir / "tabular_holdout_predictions.npy",
        base_dir / "tabular_holdout_probs.npy",
        base_dir / "tabular_predictions.npy",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def load_arrays(artifacts_dir: Path):
    vis_p = artifacts_dir / "vision_test_predictions.npy"
    labels_p = artifacts_dir / "vision_test_labels.npy"
    if not vis_p.exists() or not labels_p.exists():
        raise FileNotFoundError(f"Missing vision artifacts at {vis_p} or {labels_p}")
    vis = np.load(vis_p)
    labels = np.load(labels_p)

    tab_p = find_tabular_candidate(artifacts_dir)
    if tab_p is None:
        raise FileNotFoundError(
            "Could not find tabular holdout predictions. Please create one of: tabular_test_predictions.npy, tabular_test_probs.npy, tabular_holdout_predictions.npy"
        )
    tab = np.load(tab_p)

    # handle mismatched lengths by truncating to the smallest array
    n_tab = len(tab)
    n_vis = len(vis)
    n_lab = len(labels)
    if not (n_tab == n_vis == n_lab):
        min_len = min(n_tab, n_vis, n_lab)
        print(f"Warning: mismatched lengths (tab={n_tab}, vis={n_vis}, lab={n_lab}), truncating to {min_len}")
        tab = tab.ravel()[:min_len]
        vis = vis.ravel()[:min_len]
        labels = labels.ravel()[:min_len]
        return tab, vis, labels

    return tab.ravel(), vis.ravel(), labels.ravel()


def find_best_threshold(y_true, probs):
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    f1_scores = (2 * precisions * recalls) / (precisions + recalls + 1e-12)
    best_idx = np.nanargmax(f1_scores)
    if best_idx >= len(thresholds):
        # happens when best is at threshold beyond last thresh -> fallback
        return 0.5
    return float(thresholds[best_idx])


def main(artifacts_dir: str, out_model: str = None):
    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)

    tab, vis, labels = load_arrays(artifacts)

    X = np.vstack([tab, vis]).T

    model = LogisticRegression(solver="liblinear")
    model.fit(X, labels)

    probs = model.predict_proba(X)[:, 1]

    roc_auc = float(roc_auc_score(labels, probs))
    pr_auc = float(average_precision_score(labels, probs))

    # default 0.5 metrics
    preds_50 = (probs >= 0.5).astype(int)
    precision_50 = float(precision_score(labels, preds_50, zero_division=0))
    recall_50 = float(recall_score(labels, preds_50, zero_division=0))
    f1_50 = float(f1_score(labels, preds_50, zero_division=0))

    # find best threshold by F1 on holdout
    best_thresh = find_best_threshold(labels, probs)
    preds_best = (probs >= best_thresh).astype(int)
    precision_best = float(precision_score(labels, preds_best, zero_division=0))
    recall_best = float(recall_score(labels, preds_best, zero_division=0))
    f1_best = float(f1_score(labels, preds_best, zero_division=0))

    out_model = out_model or str(artifacts / "fusion_model.pkl")
    joblib.dump(model, out_model)

    np.save(artifacts / "fusion_test_predictions.npy", probs)

    results = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "threshold_0.5": {
            "precision": precision_50,
            "recall": recall_50,
            "f1": f1_50,
        },
        "best_threshold_by_f1": {
            "threshold": float(best_thresh),
            "precision": precision_best,
            "recall": recall_best,
            "f1": f1_best,
        },
        "model_path": out_model,
    }

    with open(artifacts / "fusion_eval_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", default="artifacts", help="Artifacts directory")
    p.add_argument("--out", default=None, help="Output model path (optional)")
    args = p.parse_args()
    main(args.artifacts, args.out)
