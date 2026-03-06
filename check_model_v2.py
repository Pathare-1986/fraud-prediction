import joblib
import pickle
from pathlib import Path

MODEL_PATH = Path(r"c:\Users\patha\OneDrive\Desktop\project1\ml_traning\Model-Final-\src\artifacts\models\tabular_best_model.pkl")

def check():
    try:
        model = joblib.load(MODEL_PATH)
        print(f"Model type: {type(model)}")
        if hasattr(model, 'steps'):
            print(f"Steps: {[s[0] for s in model.steps]}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    check()
