import torch
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

# Add ML src to path
ml_src = str(Path(r"c:\Users\patha\OneDrive\Desktop\project1\ml_traning\Model-Final-\src").resolve())
if ml_src not in sys.path:
    sys.path.append(ml_src)

from biai_fraud.preprocessing.pipeline import FraudPreprocessor

def test_prep():
    print("--- TESTING PREPROCESSOR ---")
    try:
        prep = FraudPreprocessor()
        # Create a sample row
        data = {
            "Month": ["Jan"],
            "WeekOfMonth": [1],
            "DayOfWeek": ["Monday"],
            "Make": ["Honda"],
            "AccidentArea": ["Urban"],
            "DayOfWeekClaimed": ["Tuesday"],
            "MonthClaimed": ["Jan"],
            "WeekOfMonthClaimed": [2],
            "Sex": ["Male"],
            "MaritalStatus": ["Single"],
            "Age": [30],
            "Fault": ["Policy Holder"],
            "PolicyType": ["Sedan - All Perils"],
            "VehicleCategory": ["Sedan"],
            "VehiclePrice": ["20000 to 29000"],
            "FraudFound_P": [0],
            "PolicyNumber": [1],
            "RepNumber": [1],
            "Deductible": [500],
            "DriverRating": [1],
            "Days_Policy_Accident": ["more than 30"],
            "Days_Policy_Claim": ["more than 30"],
            "PastNumberOfClaims": ["none"],
            "AgeOfVehicle": ["3 years"],
            "AgeOfPolicyHolder": ["31 to 35"],
            "PoliceReportFiled": ["No"],
            "WitnessPresent": ["No"],
            "AgentType": ["External"],
            "NumberOfSuppliments": ["none"],
            "AddressChange_Claim": ["no change"],
            "NumberOfCars": ["1"],
            "Year": [2024],
            "BasePolicy": ["All Perils"]
        }
        df = pd.DataFrame(data)
        
        # Test if preprocess exists
        if hasattr(prep, 'preprocess'):
            print("Calling preprocess...")
            X_proc = prep.preprocess(df)
        else:
            print("Calling transform (after fit)...")
            # We must fit it first because it's new
            prep.fit(df)
            X_proc = prep.transform(df)
        
        print(f"Success! Shape: {X_proc.shape}")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"FAILED: {e}")

if __name__ == "__main__":
    test_prep()
