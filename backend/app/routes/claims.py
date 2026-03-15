from fastapi import APIRouter, HTTPException, Depends, UploadFile, File, Form
from typing import List, Optional
import json
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
import pickle
import joblib
from datetime import datetime
from app.database import db
from app.routes.auth import get_current_user
from app.models.claim import ClaimCreate
from bson import ObjectId
import uuid
import os
import os
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

# Paths to models
ML_DIR = Path("..") / "ml_traning" / "Model-Final-" / "artifacts"
TABULAR_MODEL_PATH = ML_DIR / "models" / "xgb_model.pkl"
VISION_MODEL_PATH = ML_DIR / "best_model.pth"
FUSION_MODEL_PATH = ML_DIR / "fusion_model.pkl"
DATASET_PATH = Path("..") / "ml_traning" / "Model-Final-" / "tabular_dataset.csv"

# Global model variables
prep = None
xgb_model = None
vision_model = None
fusion_model = None

def load_models():
    global xgb_model, vision_model, fusion_model, prep
    
    # Add ML src to sys.path for FraudPreprocessor
    import sys
    ml_src = str(Path("..").resolve() / "ml_traning" / "Model-Final-" / "src")
    if ml_src not in sys.path:
        sys.path.append(ml_src)
    
    try:
        from biai_fraud.preprocessing.pipeline import FraudPreprocessor
        if prep is None:
            logger.info("Initializing and fitting preprocessor...")
            prep = FraudPreprocessor()
            if DATASET_PATH.exists():
                df_train = pd.read_csv(DATASET_PATH)
                # Apply the same filter as in train.py
                df_clean = df_train[df_train['Age'] != 0].reset_index(drop=True)
                prep.fit(df_clean)
                logger.info("Preprocessor fitted successfully.")
            else:
                logger.warning(f"Dataset for fitting preprocessor not found at {DATASET_PATH}. Preprocessor will not be fitted.")

        if xgb_model is None:
            logger.info(f"Loading tabular model from {TABULAR_MODEL_PATH}")
            xgb_model = joblib.load(TABULAR_MODEL_PATH)

        if vision_model is None:
            logger.info(f"Loading vision model from {VISION_MODEL_PATH}")
            try:
                # Try loading as TorchScript first
                vision_model = torch.jit.load(str(VISION_MODEL_PATH), map_location=torch.device('cpu'))
                logger.info("Vision model loaded as TorchScript.")
            except Exception as e:
                logger.warning(f"Failed to load as TorchScript ({e}). Trying custom class...")
                try:
                    from biai_fraud.vision.model import ResNet18FraudDetector
                    vision_model = ResNet18FraudDetector(num_classes=1, pretrained=False)
                    state_dict = torch.load(VISION_MODEL_PATH, map_location=torch.device('cpu'))
                    if isinstance(state_dict, dict) and 'state_dict' in state_dict:
                        state_dict = state_dict['state_dict']
                    vision_model.load_state_dict(state_dict)
                    logger.info("Vision model loaded via ResNet18FraudDetector.")
                except Exception as e2:
                    logger.error(f"Failed to load vision model: {e2}")
                    raise e2
            vision_model.eval()

        if fusion_model is None:
            logger.info(f"Loading fusion model from {FUSION_MODEL_PATH}")
            fusion_model = joblib.load(FUSION_MODEL_PATH)
            
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to load models: {e}")

# Call load_models at least once
# In a real app, this should be in the startup event
# load_models()

# Helper for mapping numeric inputs to model categories
def map_temporal_features(data: dict):
    # 1. Handle Age vs AgeOfPolicyHolder mapping
    age_val = data.get("Age")
    if isinstance(age_val, str):
        # If Age contains a range, it's actually the AgeOfPolicyHolder group
        if " to " in age_val or "over" in age_val.lower():
            data["AgeOfPolicyHolder"] = age_val
            # Map to numeric representative
            if " to " in age_val:
                try:
                    parts = age_val.split(" to ")
                    data["Age"] = (int(parts[0]) + int(parts[1])) // 2
                except:
                    data["Age"] = 35
            else:
                data["Age"] = 70 # over 65
        else:
            try:
                data["Age"] = int(age_val)
            except:
                data["Age"] = 35
    elif age_val is None:
        data["Age"] = 35
    
    # Ensure AgeOfPolicyHolder is set if missing
    if "AgeOfPolicyHolder" not in data or not data["AgeOfPolicyHolder"]:
        age_num = data.get("Age", 35)
        if age_num < 18: data["AgeOfPolicyHolder"] = "16 to 17"
        elif age_num <= 20: data["AgeOfPolicyHolder"] = "18 to 20"
        elif age_num <= 25: data["AgeOfPolicyHolder"] = "21 to 25"
        elif age_num <= 30: data["AgeOfPolicyHolder"] = "26 to 30"
        elif age_num <= 35: data["AgeOfPolicyHolder"] = "31 to 35"
        elif age_num <= 40: data["AgeOfPolicyHolder"] = "36 to 40"
        elif age_num <= 50: data["AgeOfPolicyHolder"] = "41 to 50"
        elif age_num <= 65: data["AgeOfPolicyHolder"] = "51 to 65"
        else: data["AgeOfPolicyHolder"] = "over 65"

    # 2. Days_Policy_Accident mapping
    days = data.get("Days_Policy_Accident", 30)
    try:
        days_int = int(days)
        if days_int == 0: val = "none"
        elif 1 <= days_int <= 7: val = "1 to 7"
        elif 8 <= days_int <= 15: val = "8 to 15"
        elif 16 <= days_int <= 30: val = "15 to 30"
        else: val = "more than 30"
    except (ValueError, TypeError):
        val = str(days)
    data["Days_Policy_Accident"] = val

    # 3. PastNumberOfClaims mapping
    claims = data.get("PastNumberOfClaims", 0)
    try:
        claims_int = int(claims)
        if claims_int == 0: val = "none"
        elif claims_int == 1: val = "1"
        elif 2 <= claims_int <= 4: val = "2 to 4"
        else: val = "more than 4"
    except (ValueError, TypeError):
        val = str(claims)
    data["PastNumberOfClaims"] = val
    
    # 4. Mandatory fields for the schema
    if "FraudFound_P" not in data: data["FraudFound_P"] = 0
    if "PolicyNumber" not in data: data["PolicyNumber"] = 0
    if "RepNumber" not in data: data["RepNumber"] = 1
    
    return data

@router.post("/predict")
async def predict(
    claim_data: str = Form(...),
    image: Optional[UploadFile] = File(None),
    current_user: dict = Depends(get_current_user)
):
    load_models()
    
    try:
        data = json.loads(claim_data)
        
        # 1. Tabular Prediction
        processed_data = map_temporal_features(data.copy())
        # Convert to DataFrame for model
        df = pd.DataFrame([processed_data])
        
        # We might need the FraudPreprocessor
        # For now, let's mock some scores if we can't easily import the complex pipeline
        # BUT the user wants the REAL models.
        
        if prep is None:
            raise HTTPException(status_code=500, detail="Preprocessor not initialized. Check server logs for details.")

        # transform
        X_proc = prep.transform(df)
        
        # XGBoost prediction
        if xgb_model is None:
            raise HTTPException(status_code=500, detail="XGBoost model not loaded. Check server logs for details.")
            
        tabular_prob = xgb_model.predict_proba(X_proc)[0][1]
        
        # 2. Vision Prediction
        image_prob = 0.5 # default
        document_url = None
        
        if image:
            # Save the image to the local uploads folder
            ext = image.filename.split(".")[-1] if "." in image.filename else "jpg"
            unique_filename = f"{uuid.uuid4().hex}.{ext}"
            filepath = os.path.join("uploads", unique_filename)
            contents = await image.read()
            with open(filepath, "wb") as f:
                f.write(contents)
            document_url = f"http://localhost:8000/uploads/{unique_filename}"
            
            if vision_model is None:
                logger.warning("Vision model not loaded, skipping image analysis. Defaulting image_prob to 0.5.")
            else:
                img = Image.open(io.BytesIO(contents)).convert('RGB')
                
                # Use the global transform defined earlier in the file (if it exists)
                # Looking at earlier snippets, it seemed to exist but let's define it locally or use it
                preprocess = transforms.Compose([
                    transforms.Resize(256),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
                img_t = preprocess(img).unsqueeze(0)
                
                with torch.no_grad():
                    vision_out = vision_model(img_t)
                    if vision_out.shape[1] == 1:
                        image_prob = torch.sigmoid(vision_out).item()
                    else:
                        image_prob = torch.softmax(vision_out, dim=1)[0][1].item()

        # 3. Fusion Prediction
        fusion_input = np.array([[tabular_prob, image_prob]])
        hybrid_prob = fusion_model.predict_proba(fusion_input)[0][1]
        
        risk_level = "High" if hybrid_prob > 0.6 else ("Moderate" if hybrid_prob > 0.3 else "Low")
        prediction = 1 if hybrid_prob > 0.5 else 0
        
        # Determine policy number (from data or generate)
        pol_num = data.get("PolicyNumber") or f"POL-{np.random.randint(100000, 999999)}"

        # Safely convert claim amount to float; handle None or invalid values
        _amt = data.get("claim_amount", 0)
        try:
            claim_amount_val = float(_amt) if _amt is not None else 0.0
        except Exception:
            claim_amount_val = 0.0

        return {
            "prediction": prediction,
            "risk_level": risk_level,
            "tabular_score": float(tabular_prob),
            "image_score": float(image_prob),
            "hybrid_score": float(hybrid_prob),
            "policy_number": pol_num,
            "claim_type": data.get("PolicyType", "General"),
            "claim_amount": claim_amount_val,
            "document_url": document_url,
            "raw_data": data # Send back so frontend can submit it
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/save")
async def save_claim(data: dict, current_user: dict = Depends(get_current_user)):
    try:
        from app.utils.blockchain import generate_claim_hash, store_hash_on_blockchain
        
        # Prepare document with normalized fields for dashboard
        claim_doc = {
            **data.get("raw_data", {}),
            "user_email": current_user.get("sub"),
            "status": "Pending",
            "tabular_score": data.get("tabular_score"),
            "image_score": data.get("image_score"),
            "hybrid_score": data.get("hybrid_score"),
            "risk_level": data.get("risk_level"),
            "prediction": data.get("prediction"),
            "policy_number": data.get("policy_number"),
            "claim_type": data.get("claim_type"),
            "claim_amount": data.get("claim_amount"),
            "document_url": data.get("document_url"),
            "createdAt": datetime.utcnow()
        }
        
        claim_id = str(ObjectId())
        claim_doc["_id"] = ObjectId(claim_id)
        
        # 1. Generate hash
        claim_hash = generate_claim_hash(claim_doc)
        
        # 2. Store on blockchain
        tx_id = store_hash_on_blockchain(claim_id, claim_hash)
        
        # 3. Save to MongoDB
        claim_doc["blockchain_hash"] = claim_hash
        claim_doc["blockchain_tx_id"] = tx_id
        claim_doc["is_verified"] = True
        
        result = await db["claims"].insert_one(claim_doc)
        return {"message": "Claim saved securely", "id": str(result.inserted_id), "tx_id": tx_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save claim: {str(e)}")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/user/dashboard-data")
async def get_user_claims(current_user: dict = Depends(get_current_user)):
    user_email = current_user.get("sub")
    cursor = db["claims"].find({"user_email": user_email}).sort("createdAt", -1)
    claims = await cursor.to_list(length=100)
    
    # Format for frontend
    for c in claims:
        try:
            c["id"] = str(c["_id"])
            c["_id"] = str(c["_id"])
            
            # Resilient Date Handling
            ca = c.get("createdAt")
            if ca and hasattr(ca, "isoformat"):
                c["created_at"] = ca.isoformat()
                c["date"] = ca.strftime("%Y-%m-%d")
            else:
                c["created_at"] = str(ca) if ca else datetime.utcnow().isoformat()
                c["date"] = "Recent"

            # Normalize fields for dashboard
            pol_num = c.get("policy_number") or c.get("PolicyNumber") or "POL-UNKNOWN"
            if str(pol_num) == "0":
                pol_num = f'POL-{str(c["_id"])[-6:].upper()}'
            c["policy_number"] = pol_num
            c["claim_type"] = c.get("claim_type") or c.get("PolicyType") or "General"
            
            # Resilient Numeric Conversion
            amt = c.get("claim_amount") or c.get("Deductible") or 0
            try:
                c["claim_amount"] = float(amt)
            except:
                c["claim_amount"] = 0.0
                
            c["status"] = c.get("status", "Pending")
            c["risk_level"] = c.get("risk_level", "Low")
            c["hybrid_score"] = float(c.get("hybrid_score", 0)) if c.get("hybrid_score") else 0.0
        except Exception as e:
            print(f"Error mapping claim {c.get('_id')}: {e}")
            c["created_at"] = datetime.utcnow().isoformat()
            c["status"] = "Error"
    
    # Get user profile info (basic)
    return {
        "claims": claims,
        "profile": {"email": user_email}
    }

@router.get("/admin/claims")
async def get_all_claims(current_user: dict = Depends(get_current_user)):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    
    # We'll use aggregation to join with users collection if possible,
    # or just fetch all and map. Manual map is safer for now.
    cursor = db["claims"].find().sort("createdAt", -1)
    claims = await cursor.to_list(length=200)
    
    # Fetch all users to map emails to names
    user_cursor = db["users"].find({}, {"email": 1, "full_name": 1})
    users = await user_cursor.to_list(length=1000)
    user_map = {u["email"]: u for u in users}
    
    for c in claims:
        try:
            c["id"] = str(c["_id"])
            c["_id"] = str(c["_id"])
            
            # Resilient Date Handling
            ca = c.get("createdAt")
            if ca and hasattr(ca, "isoformat"):
                c["created_at"] = ca.isoformat()
                c["date"] = ca.strftime("%Y-%m-%d")
            else:
                c["created_at"] = str(ca) if ca else datetime.utcnow().isoformat()
                c["date"] = "Recent"

            # Normalize fields for dashboard
            pol_num = c.get("policy_number") or c.get("PolicyNumber") or "POL-UNKNOWN"
            if str(pol_num) == "0":
                pol_num = f'POL-{str(c["_id"])[-6:].upper()}'
            c["policy_number"] = pol_num
            c["claim_type"] = c.get("claim_type") or c.get("PolicyType") or "General"
            
            # Resilient Numeric Conversion
            amt = c.get("claim_amount") or c.get("Deductible") or 0
            try:
                c["claim_amount"] = float(amt)
            except:
                c["claim_amount"] = 0.0
                
            c["status"] = c.get("status", "Pending")
            c["risk_level"] = c.get("risk_level", "Low")
            c["hybrid_score"] = float(c.get("hybrid_score", 0)) if c.get("hybrid_score") else 0.0
            
            email = c.get("user_email")
        except Exception as e:
            print(f"Error mapping claim {c.get('_id')}: {e}")
            c["created_at"] = datetime.utcnow().isoformat()
            c["status"] = "Error"
            email = c.get("user_email")
        if email:
            u_info = user_map.get(email, {})
            c["profiles"] = {
                "full_name": u_info.get("full_name", email.split("@")[0]),
                "email": email
            }
        else:
            c["profiles"] = {"full_name": "Unknown", "email": "Unknown"}
            
    return claims

@router.post("/admin/update-claim/{claim_id}")
async def update_claim_status(claim_id: str, data: dict, current_user: dict = Depends(get_current_user)):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    
    status = data.get("status")
    await db["claims"].update_one(
        {"_id": ObjectId(claim_id)},
        {"$set": {"status": status}}
    )
    return {"message": "Claim status updated"}

@router.get("/admin/verify-claim/{claim_id}")
async def verify_claim(claim_id: str, current_user: dict = Depends(get_current_user)):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    
    from app.utils.blockchain import verify_claim_tampering
    
    try:
        claim_record = await db["claims"].find_one({"_id": ObjectId(claim_id)})
        if not claim_record:
            raise HTTPException(status_code=404, detail="Claim not found")
        
        is_valid = verify_claim_tampering(claim_id, claim_record)
        
        return {
            "claim_id": claim_id,
            "tamper_status": "Intact" if is_valid else "Tampered",
            "is_valid": is_valid
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

