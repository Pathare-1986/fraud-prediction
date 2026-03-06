import joblib
import pickle
import xgboost as xgb
from pathlib import Path

ML_DIR = Path(r"c:\Users\patha\OneDrive\Desktop\project1\ml_traning\Model-Final-\artifacts")
TABULAR_MODEL_PATH = ML_DIR / "models" / "xgb_model.pkl"

def check_features():
    try:
        xgb_model = joblib.load(TABULAR_MODEL_PATH)
        print(f"Model type: {type(xgb_model)}")
        if hasattr(xgb_model, 'n_features_in_'):
            print(f"Features in: {xgb_model.n_features_in_}")
        if hasattr(xgb_model, 'feature_names_in_'):
            print(f"Feature names: {xgb_model.feature_names_in_}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    check_features()
