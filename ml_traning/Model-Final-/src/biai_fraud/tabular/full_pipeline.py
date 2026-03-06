import json
import logging
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import TransformerMixin, BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (OneHotEncoder, RobustScaler,
                                   StandardScaler)
from sklearn.metrics import (auc, confusion_matrix, f1_score, precision_score,
                             precision_recall_curve, recall_score, roc_auc_score,
                             average_precision_score)

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import shap

# for imbalance handling
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek

# logging
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# output directories
def_path = Path(__file__).parents[2] / "artifacts"
def_path.mkdir(exist_ok=True, parents=True)
models_dir = def_path / "models"
models_dir.mkdir(exist_ok=True)

# -----------------------------------------------------------------------------
# Phase 1: Data Audit & Diagnostics
# -----------------------------------------------------------------------------

def audit_data(df: pd.DataFrame, target: str):
    stats = {}
    stats['n_rows'] = len(df)
    stats['n_columns'] = df.shape[1]
    stats['class_counts'] = df[target].value_counts().to_dict()
    stats['class_ratio'] = df[target].value_counts(normalize=True).to_dict()

    # missing values
    stats['missing'] = df.isna().sum().to_dict()

    # basic feature stats
    numeric = df.select_dtypes(include=[np.number]).columns.drop(target)
    stats['numeric_stats'] = df[numeric].describe().to_dict()

    # variance
    variances = df[numeric].var()
    stats['variance'] = variances.to_dict()

    # mutual information
    try:
        from sklearn.feature_selection import mutual_info_classif
        mi = mutual_info_classif(df[numeric].fillna(0), df[target])
        stats['mutual_info'] = dict(zip(numeric, mi.tolist()))
    except Exception as e:
        logger.warning(f"Unable to compute mutual information: {e}")

    # correlations (numeric only)
    numeric_df = df[numeric].copy()
    corr = numeric_df.corr()
    corr.to_csv(def_path / "feature_correlation_matrix.csv")
    stats['high_correlation_pairs'] = []
    for i, col in enumerate(corr.columns):
        for j in range(i + 1, len(corr.columns)):
            if abs(corr.iloc[i, j]) > 0.95:
                stats['high_correlation_pairs'].append((col, corr.columns[j], float(corr.iloc[i, j])))

    # remove constant / near constant
    low_var = variances[variances < 1e-5].index.tolist()
    stats['low_variance_features'] = low_var

    # save statistics
    with open(def_path / 'feature_statistics.json', 'w') as f:
        json.dump(stats, f, indent=2)
    logger.info("Saved feature_statistics.json")

    return stats, corr


# -----------------------------------------------------------------------------
# Phase 2: Feature Engineering
# -----------------------------------------------------------------------------

class FeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.numeric_cols = None
        self.cat_cols = None
        self.scaler = RobustScaler()
        # note: scikit-learn 1.2+ uses sparse_output instead of sparse
        self.ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    def fit(self, X, y=None):
        df = X.copy()
        self.numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        if self.cat_cols:
            self.ohe.fit(df[self.cat_cols].fillna("<NA>"))
        self.scaler.fit(df[self.numeric_cols].fillna(0))
        return self

    def transform(self, X):
        df = X.copy()
        # log/ratio/interaction features example
        if 'VehiclePrice' in df.columns and 'Deductible' in df.columns:
            # ensure numeric before division
            vp = pd.to_numeric(df['VehiclePrice'], errors='coerce').fillna(0)
            ded = pd.to_numeric(df['Deductible'], errors='coerce').fillna(0)
            df['price_to_deductible'] = vp / (ded + 1)
        # log transform skewed
        for col in self.numeric_cols:
            if (df[col] > 0).all():
                df[col + '_log'] = np.log1p(df[col])
        # scaling
        df[self.numeric_cols] = self.scaler.transform(df[self.numeric_cols].fillna(0))
        # encoding
        if self.cat_cols:
            cat_data = self.ohe.transform(df[self.cat_cols].fillna("<NA>"))
            cat_df = pd.DataFrame(cat_data, columns=self.ohe.get_feature_names_out(self.cat_cols), index=df.index)
            df = pd.concat([df.drop(columns=self.cat_cols), cat_df], axis=1)
        return df


# -----------------------------------------------------------------------------
# Phase 3: Imbalance Handling helpers
# -----------------------------------------------------------------------------

def compute_scale_pos_weight(y):
    neg = (y == 0).sum()
    pos = (y == 1).sum()
    return neg / pos if pos > 0 else 1.0


# -----------------------------------------------------------------------------
# Phase 4: Model training & comparison
# -----------------------------------------------------------------------------

def train_and_tune(X_train, y_train, X_val, y_val, scale_pos_weight):
    # candidates: xgb, lgbm, catboost
    models = {}

    param_dist = {
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.05, 0.1],
        'n_estimators': [100, 200, 300],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'min_child_weight': [1, 3, 5],
        'gamma': [0, 1, 5],
        'reg_alpha': [0, 0.1, 1.0],
        'reg_lambda': [1.0, 1.5, 2.0],
    }

    # XGBoost
    xgb_cls = xgb.XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        use_label_encoder=False,
        eval_metric='aucpr',
        n_jobs=-1,
        random_state=42
    )
    rs_xgb = RandomizedSearchCV(
        xgb_cls,
        param_dist,
        n_iter=30,
        scoring='average_precision',
        cv=3,
        n_jobs=-1,
        verbose=0,
        random_state=42
    )
    rs_xgb.fit(X_train, y_train)
    models['xgb'] = rs_xgb.best_estimator_
    logger.info(f"xgb best cv pr_auc {rs_xgb.best_score_:.4f}")

    # LightGBM
    lgb_cls = lgb.LGBMClassifier(
        is_unbalance=True,
        n_jobs=-1,
        random_state=42
    )
    rs_lgb = RandomizedSearchCV(
        lgb_cls,
        param_dist,
        n_iter=30,
        scoring='average_precision',
        cv=3,
        n_jobs=-1,
        verbose=0,
        random_state=42
    )
    rs_lgb.fit(X_train, y_train)
    models['lgb'] = rs_lgb.best_estimator_
    logger.info(f"lgb best cv pr_auc {rs_lgb.best_score_:.4f}")

    # CatBoost omitted due to parameter differences; focus on xgb and lgb
    # If needed later, define a separate grid matching CatBoost's valid options.
    return models


# -----------------------------------------------------------------------------
# Phase 6: Threshold optimization
# -----------------------------------------------------------------------------

def find_thresholds(y_true, proba):
    precision, recall, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)
    best_idx = np.argmax(f1)
    best_thr = thr[best_idx] if best_idx < len(thr) else 0.5
    recall80_idx = np.where(recall >= 0.8)[0]
    if len(recall80_idx) > 0:
        thr80 = thr[recall80_idx[0]]
    else:
        thr80 = best_thr
    return best_thr, thr80, f1[best_idx]


# -----------------------------------------------------------------------------
# Phase orchestration
# -----------------------------------------------------------------------------

def run_full_pipeline():
    df = pd.read_csv('tabular_dataset.csv')
    target = 'FraudFound_P'

    # phase 1
    stats, corr = audit_data(df, target)

    # remove constant/low variance
    drop_cols = stats['low_variance_features']
    df = df.drop(columns=drop_cols)

    # phase 2
    fe = FeatureEngineer()
    X_full = fe.fit_transform(df.drop(columns=[target]))
    y_full = df[target].astype(int)

    # train/val/test split
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X_full, y_full, stratify=y_full, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, stratify=y_trainval, test_size=0.2, random_state=42
    )

    # phase 3
    scale_weight = compute_scale_pos_weight(y_train)
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    # phase 4
    models = train_and_tune(X_train_res, y_train_res, X_val, y_val, scale_weight)

    # choose best by validation PR-AUC
    best_name = None
    best_score = -1
    for name, m in models.items():
        val_proba = m.predict_proba(X_val)[:, 1]
        score = average_precision_score(y_val, val_proba)
        logger.info(f"{name} validation PR-AUC {score:.4f}")
        if score > best_score:
            best_score = score
            best_name = name
    best_model = models[best_name]
    logger.info(f"Selected best model: {best_name}")

    # phase 5 calibration
    calibrator = CalibratedClassifierCV(best_model, method='sigmoid', cv=3)
    calibrator.fit(X_val, y_val)

    # phase 6 thresholds
    val_proba = calibrator.predict_proba(X_val)[:, 1]
    thr_f1, thr80, f1val = find_thresholds(y_val, val_proba)

    # phase 7 evaluation
    test_proba = calibrator.predict_proba(X_test)[:, 1]
    thr_use = thr_f1
    y_test_pred = (test_proba >= thr_use).astype(int)
    eval_dict = {
        'roc_auc': roc_auc_score(y_test, test_proba),
        'pr_auc': average_precision_score(y_test, test_proba),
        'precision': precision_score(y_test, y_test_pred),
        'recall': recall_score(y_test, y_test_pred),
        'f1': f1_score(y_test, y_test_pred),
        'confusion_matrix': confusion_matrix(y_test, y_test_pred).tolist(),
        'threshold': thr_use,
        'threshold_recall80': thr80
    }
    with open(def_path / 'tabular_eval_results.json', 'w') as f:
        json.dump(eval_dict, f, indent=2)

    # phase 8 feature importance (SHAP)
    explainer = shap.TreeExplainer(best_model)
    shap_vals = explainer.shap_values(X_train)
    importance = np.abs(shap_vals).mean(axis=0)
    feat_imp = dict(zip(X_train.columns, importance))
    sorted_imp = sorted(feat_imp.items(), key=lambda x: x[1], reverse=True)[:20]
    with open(def_path / 'tabular_feature_importance.json', 'w') as f:
        json.dump(sorted_imp, f, indent=2)

    # phase 9 save model
    with open(models_dir / 'tabular_best_model.pkl', 'wb') as f:
        pickle.dump(calibrator, f)
    np.save(def_path / 'tabular_test_predictions.npy', test_proba)

    logger.info("Full pipeline complete")


if __name__ == '__main__':
    run_full_pipeline()
