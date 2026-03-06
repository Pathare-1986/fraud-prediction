from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes import auth, claims

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",  # Vite default
        "http://localhost:8080",  # other dev
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router, prefix="/api/auth", tags=["auth"])
app.include_router(claims.router, tags=["claims"])

@app.on_event("startup")
async def startup_event():
    claims.load_models()
