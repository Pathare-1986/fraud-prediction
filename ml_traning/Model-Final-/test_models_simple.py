"""
Quick test of fraud detection models.
Tests tabular, vision, and fusion models end-to-end.
"""
import torch
import pickle
import pandas as pd
import numpy as np
from pathlib import Path

# Load tabular model
print("=" * 60)
print("Testing Fraud Detection Models")
print("=" * 60)

# 1. Tabular Model
print("\n1. Testing Tabular Model (XGBoost)...")
try:
    with open('artifacts/xgboost_model.pkl', 'rb') as f:
        xgb_model = pickle.load(f)
    print(f"   ✓ Tabular model loaded: {type(xgb_model).__name__}")
except Exception as e:
    print(f"   ✗ Failed to load tabular model: {e}")

# 2. Vision Model
print("\n2. Testing Vision Model (ResNet18)...")
try:
    vision_model = torch.jit.load('artifacts/vision_model.pt')
    vision_model.eval()
    print(f"   ✓ Vision model loaded (ResNet18)")
    # Test inference
    dummy_img = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = vision_model(dummy_img)
    print(f"   ✓ Vision model inference works: output shape {out.shape}")
except Exception as e:
    print(f"   ✗ Failed with vision model: {e}")

# 3. Fusion Model
print("\n3. Testing Fusion Model (Stacking LR)...")
try:
    with open('artifacts/fusion_model.pkl', 'rb') as f:
        fusion_model = pickle.load(f)
    print(f"   ✓ Fusion model loaded: {type(fusion_model).__name__}")
except Exception as e:
    print(f"   ✗ Failed to load fusion model: {e}")

# 4. Test data loading
print("\n4. Testing Data Loading...")
try:
    df = pd.read_csv('tabular_dataset.csv')
    print(f"   ✓ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"   ✓ Sample columns: {df.columns[:5].tolist()}")
except Exception as e:
    print(f"   ✗ Failed to load dataset: {e}")

# 5. Test preprocessing
print("\n5. Testing Preprocessing...")
try:
    from src.biai_fraud.preprocessing.pipeline import FraudPreprocessor
    prep = FraudPreprocessor()
    sample_row = df.iloc[0:1].copy()
    X_proc = prep.preprocess(sample_row)
    print(f"   ✓ Preprocessing works: input shape {sample_row.shape} -> {X_proc.shape}")
except Exception as e:
    print(f"   ✗ Preprocessing failed: {e}")

# 6. End-to-end prediction
print("\n6. Testing End-to-End Prediction...")
try:
    sample_row = df.iloc[0:1].copy()
    X_proc = prep.preprocess(sample_row)
    tabular_pred = xgb_model.predict_proba(X_proc)[0]
    print(f"   ✓ Tabular prediction: {tabular_pred}")
    print(f"   ✓ Fraud probability: {tabular_pred[1]:.4f}")
except Exception as e:
    print(f"   ✗ Prediction failed: {e}")

print("\n" + "=" * 60)
print("Test Complete!")
print("=" * 60)
