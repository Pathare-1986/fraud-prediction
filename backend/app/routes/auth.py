from fastapi import APIRouter, HTTPException, Depends
from fastapi.security import OAuth2PasswordBearer
from datetime import datetime
from app.models.user import UserCreate
from app.database import db
from app.core import security, config
from app.utils.response import success_response

router = APIRouter()

# OAuth2 scheme for extracting token from requests
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/login")

# ---------------------------
# Helper: Get current user from token
# ---------------------------
async def get_current_user(token: str = Depends(oauth2_scheme)):
    try:
        payload = security.decode_access_token(token)  # decode JWT token
        return payload  # contains "sub" (email/admin) and "role"
    except:
        raise HTTPException(status_code=401, detail="Invalid token")

# ---------------------------
# Register new user (not admin)
# ---------------------------
@router.post("/register")
async def register(user: UserCreate):
    if user.email == config.settings.ADMIN_USERNAME:
        raise HTTPException(status_code=400, detail="Cannot register as admin.")
    
    existing = await db["users"].find_one({"email": user.email})
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered.")

    hashed_pw = await security.hash_password(user.password)
    user_doc = {
        "email": user.email,
        "password": hashed_pw,
        "role": "user",
        "createdAt": datetime.utcnow(),
    }
    await db["users"].insert_one(user_doc)
    return success_response("User registered successfully.")

# ---------------------------
# Login (Admin or User)
# ---------------------------
@router.post("/login")
async def login(data: dict):
    username = data.get("username")
    password = data.get("password")

    if not username or not password:
        raise HTTPException(status_code=400, detail="Username and password required.")

    # ----- Admin login -----
    if username == config.settings.ADMIN_USERNAME:
        if password != config.settings.ADMIN_PASSWORD:
            raise HTTPException(status_code=401, detail="Invalid credentials.")
        token = security.create_access_token({
            "sub": config.settings.ADMIN_USERNAME,
            "role": "admin"
        })
        return {"access_token": token, "token_type": "bearer", "role": "admin"}

    # ----- User login -----
    user = await db["users"].find_one({"email": username})
    if not user or not await security.verify_password(password, user["password"]):
        raise HTTPException(status_code=401, detail="Invalid credentials.")

    token = security.create_access_token({
        "sub": user["email"],
        "role": "user"
    })
    return {"access_token": token, "token_type": "bearer", "role": "user"}

# ---------------------------
# Get current logged-in user info
# ---------------------------
@router.get("/me")
async def me(current_user: dict = Depends(get_current_user)):
    # Admin
    if current_user.get("role") == "admin":
        return {
            "email": config.settings.ADMIN_USERNAME,
            "role": "admin"
        }

    # Normal user
    user = await db["users"].find_one({"email": current_user.get("sub")})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    return {
        "email": user["email"],
        "full_name": user.get("full_name", user["email"].split("@")[0]),
        "role": "user"
    }
