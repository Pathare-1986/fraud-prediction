import torch
import pickle
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

ML_DIR = Path(r"c:\Users\patha\OneDrive\Desktop\project1\ml_traning\Model-Final-\artifacts")
TABULAR_MODEL_PATH = ML_DIR / "models" / "xgb_model.pkl"
VISION_MODEL_PATH = ML_DIR / "best_model.pth"
FUSION_MODEL_PATH = ML_DIR / "fusion_model.pkl"

def test_load():
    print("--- TESTING MODELS ---")
    
    # TABULAR
    try:
        xgb = joblib.load(TABULAR_MODEL_PATH)
        print(f"Tabular (joblib) OK: {type(xgb)}")
    except Exception as e1:
        try:
            with open(TABULAR_MODEL_PATH, "rb") as f:
                xgb = pickle.load(f)
            print(f"Tabular (pickle) OK: {type(xgb)}")
        except Exception as e2:
            print(f"Tabular FAILED. joblib: {e1}, pickle: {e2}")

    # VISION
    try:
        v_model = torch.load(VISION_MODEL_PATH, map_location='cpu')
        print(f"Vision (torch.load) OK: {type(v_model)}")
    except Exception as e1:
        try:
            v_model = torch.jit.load(str(VISION_MODEL_PATH), map_location='cpu')
            print(f"Vision (torch.jit.load) OK: {type(v_model)}")
        except Exception as e2:
            print(f"Vision FAILED. torch.load: {e1}, torch.jit.load: {e2}")

    # FUSION
    try:
        fusion = joblib.load(FUSION_MODEL_PATH)
        print(f"Fusion (joblib) OK: {type(fusion)}")
    except Exception as e1:
        try:
            with open(FUSION_MODEL_PATH, "rb") as f:
                fusion = pickle.load(f)
            print(f"Fusion (pickle) OK: {type(fusion)}")
        except Exception as e2:
            print(f"Fusion FAILED. joblib: {e1}, pickle: {e2}")

if __name__ == "__main__":
    test_load()
