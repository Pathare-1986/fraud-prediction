# 🔧 QUICK REFERENCE GUIDE - CRITICAL IMPROVEMENTS

Fast reference for using all 5 production improvements in your code.

---

## 1️⃣ THRESHOLD STABILITY AUDIT

**When to use:** After cross-validation to check threshold consistency

```python
from src.tabular.advanced_metrics import ThresholdStabilityAnalysis

# After CV, you have: thresholds = [0.50, 0.51, 0.49, 0.52, 0.50]
stability = ThresholdStabilityAnalysis.compute_stability(thresholds)

# Check results
print(f"Mean Threshold: {stability['mean_threshold']:.4f}")
print(f"Std Deviation: {stability['std_threshold']:.4f}")
print(f"Status: {stability['status']}")  # STABLE or UNSTABLE

# Alert if unstable
if stability['stability_alert']:
    print("⚠️  WARNING: Thresholds vary too much - check model fit!")
else:
    print("✅ Thresholds are stable - use mean for production")
    
# Get production threshold
production_threshold = stability['mean_threshold']  # e.g., 0.504
```

**Output Example:**
```
Mean Threshold: 0.5040
Std Deviation: 0.0102
CV (Coeff Variation): 0.0202
Status: STABLE
Production Threshold: 0.504 ± 0.010
```

---

## 2️⃣ FEATURE IMPORTANCE + SHAP

### Part A: Extract Feature Importance from Models

```python
from src.tabular.advanced_metrics import FeatureImportanceAnalysis

# During training loop, collect importances from each fold
fold_importances = []
for fold_idx, model in enumerate(fold_models):
    imp = FeatureImportanceAnalysis.extract_importance(model, feature_names)
    fold_importances.append(imp)

# Aggregate across all folds
agg = FeatureImportanceAnalysis.aggregate_importance(fold_importances, n_top=15)

# View top features
for rank, (feat, metrics) in enumerate(agg['top_features'].items(), 1):
    stability = "✅" if metrics['cv_gain'] <= 0.2 else "⚠️"
    print(f"{rank:2}. {feat:30} gain={metrics['mean_gain']:8.2f} {stability}")

# Check overall stability
print(f"\nFeature Stability: {agg['feature_stability']['stable_features']}/15 stable")
```

**Output Example:**
```
 1. Amount                         gain=  156.43 ✅
 2. Age                            gain=   98.21 ✅
 3. MerchantId                     gain=   87.65 ✅
...
Feature Stability: 14/15 stable
```

### Part B: SHAP Value Analysis (Optional)

```python
from src.tabular.advanced_metrics import SHAPAnalyzer

# Requires: pip install shap
shap_analysis = SHAPAnalyzer.compute_shap_values(model, X_val, n_samples=100)

if shap_analysis:
    print("Top Features by SHAP Impact:")
    for feat, importance in list(shap_analysis['top_features_shap'].items())[:5]:
        print(f"  {feat}: {importance:.4f}")
    
    # Use for individual prediction explanation:
    # "Transaction flagged because: Amount was high (100 points), 
    #  Age was young (80 points), Type was unusual (60 points)"
```

---

## 3️⃣ ENSEMBLE FOLD MODELS

**When to use:** For final predictions in production (using all 5 fold models)

```python
from src.tabular.advanced_metrics import EnsemblePredictor

# Initialize ensemble with all 5 fold models and calibrators
ensemble = EnsemblePredictor(
    models_list=[model_fold1, model_fold2, model_fold3, model_fold4, model_fold5],
    calibrators_list=[cal1, cal2, cal3, cal4, cal5]
)

# Get ensemble probabilities (average of 5 fold predictions)
X_new = pd.DataFrame(...)  # New transactions to score
ensemble_proba = ensemble.predict_proba_ensemble(X_new)  # Shape: (N,)

# Make binary predictions with optimal threshold
ensemble_predictions = ensemble.predict_ensemble(X_new, threshold=0.504)

# Compare to single model
single_model_proba = calibrators[0].predict_proba(X_new)[:, 1]
single_predictions = (single_model_proba >= 0.504).astype(int)

print(f"Ensemble ROC-AUC: {roc_auc_score(y_true, ensemble_proba):.4f}")
print(f"Single ROC-AUC:   {roc_auc_score(y_true, single_model_proba):.4f}")
# Expected: Ensemble is ~0.02-0.03 higher
```

---

## 4️⃣ EXPANDED HYPERPARAMETER SEARCH

**When to use:** During initial training or periodic retuning

### Option A: Full Multi-Stage Search (Recommended)

```python
from src.tabular.hyperopt_expanded import hyperparameter_search

# Run full 3-stage hyperparameter search
result = hyperparameter_search(
    X, y,
    fp_cost=100,              # False positive cost
    fn_cost=500,              # False negative cost
    cv_folds=3,               # Cross-validation folds
    stages=[1, 2, 3],         # Run all stages
    random_state=200,
    n_jobs=-1                 # Use all CPU cores
)

best_params = result['best_params']

# Use best parameters for model training
model = xgb.XGBClassifier(
    **best_params,
    objective='binary:logistic',
    eval_metric='logloss',
    n_estimators=200,
)
model.fit(X_train, y_train)
```

### Option B: Manual Stage-by-Stage

```python
from src.tabular.hyperopt_expanded import ExpandedHyperparameterSearch

search = ExpandedHyperparameterSearch(fp_cost=100, fn_cost=500, cv_folds=3, n_jobs=-1)

# Stage 1: Coarse search (quick)
params1, search_obj1, results1 = search.stage_1_coarse_search(X, y)
print(f"Stage 1 Winner: {params1}")

# Stage 2: Fine tuning (medium)
params2, search_obj2, results2 = search.stage_2_fine_search(X, y, params1)
print(f"Stage 2 Winner: {params2}")

# Stage 3: Regularization (detailed)
params3, search_obj3, results3 = search.stage_3_regularization_search(X, y, params2)
print(f"Stage 3 Winner: {params3}")

# Use params3 for final training
```

**Output Example:**
```
Stage 1: max_depth=7, learning_rate=0.1, subsample=0.9
Stage 2: adding min_child_weight=3, gamma=1, colsample_bytree=0.8, reg_alpha=0.1
Stage 3: adding reg_lambda=0.5
```

---

## 5️⃣ DRIFT SENSITIVITY SIMULATION

**When to use:** Before deployment to validate robustness; monthly to check drift

### Part A: Simulate Fraud Rate Drift

```python
from src.tabular.advanced_metrics import DriftSimulator

simulator = DriftSimulator(cost_evaluator)

# Simulate performance across different fraud rates
drift_results = simulator.simulate_drift(
    y_true,              # True labels
    y_pred_proba,        # Model predictions (probabilities)
    threshold=0.504,     # Optimal threshold
    fraud_rate_scenarios=[0.03, 0.04, 0.06, 0.10, 0.15]
)

# Check constraint satisfaction
for rate_key in ['3%', '4%', '6%', '10%', '15%']:
    if rate_key in drift_results:
        r = drift_results[rate_key]
        status = "✅" if r['recall'] >= 0.50 else "❌"
        print(f"{rate_key}: Recall={r['recall']:.3f} FPR={r['fpr']:.3f} {status}")

# Overall status
print(f"\nConstraint Status: {drift_results['constraint_status']}")
if drift_results['constraint_status'] == 'PASS':
    print("✅ Model is robust across fraud rate scenarios")
else:
    print("⚠️  Model constraints violated in some scenarios - consider retraining")
```

**Output Example:**
```
3%:  Recall=0.620 FPR=0.180 ✅
4%:  Recall=0.590 FPR=0.190 ✅
6%:  Recall=0.560 FPR=0.190 ✅
10%: Recall=0.530 FPR=0.200 ✅
15%: Recall=0.510 FPR=0.210 ⚠️  Marginal
```

### Part B: Calibration Diagnostics

```python
from src.tabular.advanced_metrics import CalibrationDiagnostics

# Compare calibration before and after Platt scaling
diag = CalibrationDiagnostics.compute_brier_score(
    y_true, 
    y_uncalibrated,      # Raw model probabilities
    y_calibrated         # After Platt scaling
)

print(f"Brier Score (uncal): {diag['brier_uncalibrated']:.4f}")
print(f"Brier Score (cal):   {diag['brier_calibrated']:.4f}")
print(f"Improvement:         {diag['improvement_percent']:.1f}%")

if diag['calibration_helped']:
    print("✅ Calibration improved probability estimates")
else:
    print("ℹ️  Calibration did not significantly improve (already well-calibrated)")

# Get reliability curve
reliability = CalibrationDiagnostics.compute_reliability_curve(y_true, y_calibrated)
print(f"Expected Calibration Error: {reliability['expected_calibration_error']:.4f}")
```

---

## 🔗 COMPLETE WORKFLOW: ENHANCED CV

**Use this for full production-grade cross-validation:**

```python
from src.tabular.enhanced_cross_validate import EnhancedCVEvaluator
import yaml

# Load config
with open('src/config/default.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Create splits
from src.data.split_data import create_splits
splits_dict = create_splits(X, y, output_dir='artifacts')

# Run enhanced CV (includes ALL improvements)
evaluator = EnhancedCVEvaluator()
results = evaluator.run_enhanced_cv(
    X, y, splits_dict,
    feature_names=X.columns.tolist(),
    output_dir='artifacts/enhanced_cv',
    sensitive_attr=y_sensitive,           # E.g., Sex for fairness
    compute_shap=True,                     # Optional: slower
    simulate_drift=True,                   # Optional: test robustness
)

# Extract results
print("=== THRESHOLD STABILITY ===")
print(f"Status: {results['threshold_stability']['status']}")

print("\n=== TOP FEATURES ===")
for feat, metrics in list(results['feature_importance']['top_features'].items())[:5]:
    print(f"  {feat}: gain={metrics['mean_gain']:.2f}")

print("\n=== ENSEMBLE BOOST ===")
if results['ensemble_strategy']['comparison_vs_single']:
    comp = results['ensemble_strategy']['comparison_vs_single']
    print(f"  Improvement: +{comp['improvement']:.4f} ROC-AUC")

print("\n=== DRIFT ROBUSTNESS ===")
if results['drift_results']:
    print(f"  Status: {results['drift_results']['constraint_status']}")

print("\n=== JSON EXPORT ===")
# All results saved to: artifacts/enhanced_cv/enhanced_cv_results.json
# Models saved to: artifacts/enhanced_cv/fold_models.pkl
```

---

## 🚨 Production Deployment Checklist

Before deploying to production, verify:

```python
# 1. Threshold Stability
assert stability['is_stable'] == True, "Thresholds unstable!"
assert stability['std_threshold'] <= 0.05, "Threshold variance too high!"

# 2. Feature Importance
assert len(agg['top_features']) == 15, "Need 15 top features"
stable_count = agg['feature_stability']['stable_features']
assert stable_count >= 12, f"Only {stable_count}/15 features stable"

# 3. Ensemble Performance
assert ensemble_roc > best_single_roc, "Ensemble not improving"
assert ensemble_roc >= 0.80, "ROC-AUC target not met"

# 4. Drift Robustness
assert drift_results['constraint_status'] == 'PASS', "Drift constraints violated"

# 5. Recall Promise
assert overall_recall >= 0.50, "Recall constraint broken"

# 6. FPR Promise
assert overall_fpr <= 0.20, "FPR constraint broken"

print("✅ All production checks passed - Safe to deploy!")
```

---

## 📊 Monitoring in Production

```python
# Monthly monitoring script

from src.tabular.advanced_metrics import ThresholdStabilityAnalysis, DriftSimulator

# 1. Check if current fraud rate has drifted
current_fraud_rate = y_recent.mean()
if abs(current_fraud_rate - 0.06) > 0.02:  # Drift > 2%
    print(f"⚠️  ALERT: Fraud rate drifted to {current_fraud_rate:.1%}!")
    print("   Recommendation: Schedule retraining")

# 2. Check threshold stability on recent data
recent_thresholds = [...]  # From recent fold validations
stability = ThresholdStabilityAnalysis.compute_stability(recent_thresholds)
if not stability['is_stable']:
    print("⚠️  ALERT: Thresholds becoming unstable!")
    print("   Recommendation: Check model fitting quality")

# 3. Simulate drift to check robustness
simulator = DriftSimulator(cost_evaluator)
drift_results = simulator.simulate_drift(y_recent, y_proba_recent, threshold)
if drift_results['constraint_status'] == 'FAIL':
    print("⚠️  ALERT: Model constraints violated under drift!")
    print("   Recommendation: Immediate retraining required")
```

---

## 📚 Full API Reference

```
ThresholdStabilityAnalysis.compute_stability(thresholds)

FeatureImportanceAnalysis.extract_importance(model, feature_names)
FeatureImportanceAnalysis.aggregate_importance(fold_importances, n_top=15)

SHAPAnalyzer.compute_shap_values(model, X_val, n_samples=100)

EnsemblePredictor(models_list, calibrators_list)
  .predict_proba_ensemble(X)
  .predict_ensemble(X, threshold=0.5)

DriftSimulator(cost_evaluator)
  .simulate_drift(y_true, y_pred_proba, threshold, fraud_rate_scenarios)

CalibrationDiagnostics.compute_brier_score(y_true, y_uncal, y_cal)
CalibrationDiagnostics.compute_reliability_curve(y_true, y_pred_proba, n_bins)

ExpandedHyperparameterSearch(fp_cost, fn_cost, cv_folds, n_jobs)
  .stage_1_coarse_search(X, y, random_state)
  .stage_2_fine_search(X, y, stage1_params, random_state)
  .stage_3_regularization_search(X, y, stage2_params, random_state)
  .run_full_search(X, y, stages, random_state)

hyperparameter_search(X, y, fp_cost, fn_cost, cv_folds, stages, random_state, n_jobs)

EnhancedCVEvaluator()
  .run_enhanced_cv(X, y, splits_dict, feature_names, output_dir, 
                   sensitive_attr, compute_shap, simulate_drift)
```

---

**Last Updated:** 2026-03-01  
**System Status:** ✅ Production-Ready  
**Questions?** See CRITICAL_IMPROVEMENTS_REPORT.md for detailed documentation
