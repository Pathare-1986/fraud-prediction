"""Train tabular model on folds and save holdout test probabilities for fusion.

Saves:
- artifacts/tabular_test_predictions.npy
- artifacts/tabular_test_labels.npy
- artifacts/tabular_eval_results.json
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from biai_fraud.data.split_data import create_splits, load_splits
from biai_fraud.preprocessing.pipeline import FraudPreprocessor
from biai_fraud.tabular.train import train_tabular_model, CostEvaluator


def main(artifacts_dir: str = "artifacts", data_path: str = "tabular_dataset.csv"):
    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    y = df['FraudFound_P'].astype(int)

    # Create or load splits on raw dataframe to preserve indexing
    try:
        splits = load_splits('data/splits/splits.pkl')
    except Exception:
        splits = create_splits(df, y, config_path='src/biai_fraud/config/default.yaml', output_dir='data/splits')

    # Build and fit preprocessor on training portion only
    prep = FraudPreprocessor(config_path='src/biai_fraud/config/default.yaml')
    train_idx = splits['train_indices']
    X_train_raw = df.iloc[train_idx]
    y_train_raw = y.iloc[train_idx]
    prep.fit(X_train_raw, y_train_raw)

    # Apply preprocessing to folds
    fold_train_idx, fold_val_idx = splits['folds'][0]
# transform training/validation using pipeline directly to keep mode='train'
    prep.pipeline.named_steps['row_filter'].mode = 'train'
    # transform train fold and align labels
    X_train_fold = prep.pipeline.transform(df.iloc[fold_train_idx])
    y_train_fold = y.iloc[fold_train_idx].reset_index(drop=True)
    if X_train_fold.shape[0] != len(y_train_fold):
        print(f"Dropped {len(y_train_fold)-X_train_fold.shape[0]} rows from train fold during preprocessing")
        y_train_fold = y_train_fold.iloc[: X_train_fold.shape[0]]

    # transform val fold and align labels
    X_val_fold = prep.pipeline.transform(df.iloc[fold_val_idx])
    y_val_fold = y.iloc[fold_val_idx].reset_index(drop=True)
    if X_val_fold.shape[0] != len(y_val_fold):
        print(f"Dropped {len(y_val_fold)-X_val_fold.shape[0]} rows from val fold during preprocessing")
        y_val_fold = y_val_fold.iloc[: X_val_fold.shape[0]]
    # now transform test set using prep.transform (switches to inference mode inside)
    test_idx = splits['test_indices']
    try:
        X_test = prep.transform(df.iloc[test_idx])
    except ValueError as e:
        print(f"Warning during preprocessing test set: {e}")
        # fall back to transform with train mode (drops problematic rows)
        prep.pipeline.named_steps['row_filter'].mode = 'train'
        X_test = prep.pipeline.transform(df.iloc[test_idx])
        # drop labels corresponding to removed rows
        if X_test.shape[0] != len(test_idx):
            print(f"Dropped {len(test_idx) - X_test.shape[0]} invalid test rows during transform")
        prep.pipeline.named_steps['row_filter'].mode = 'inference'
    y_test = y.iloc[test_idx][: X_test.shape[0]]

    # Train model (this will save model artifacts under artifacts/models by default)
    result = train_tabular_model(
        X_train_fold,
        y_train_fold,
        X_val_fold,
        y_val_fold,
        config_path='src/biai_fraud/config/default.yaml',
        output_dir=str(artifacts / 'models'),
    )

    model = result['model']
    calibrator = result['calibrator']
    threshold = result['threshold']

    # Get calibrated probabilities on preprocessed test set (already handled above)
    proba_test = calibrator.predict_proba(X_test)[:, 1]

    # Save artifacts for fusion
    np.save(artifacts / 'tabular_test_predictions.npy', proba_test)
    np.save(artifacts / 'tabular_test_labels.npy', y_test.values)

    eval_results = {
        'threshold': float(threshold),
        'n_test': int(len(y_test)),
    }
    with open(artifacts / 'tabular_eval_results.json', 'w') as f:
        json.dump(eval_results, f, indent=2)

    print(f"Saved tabular test probabilities to {artifacts / 'tabular_test_predictions.npy'}")


if __name__ == '__main__':
    main()
