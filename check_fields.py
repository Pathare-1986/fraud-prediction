from motor.motor_asyncio import AsyncIOMotorClient
import asyncio

async def check_fields():
    client = AsyncIOMotorClient("mongodb://localhost:27017/auth_db")
    db = client.get_default_database()
    claims = await db["claims"].find().to_list(length=10)
    for c in claims:
        print("--- CLAIM ---")
        for key in ["policy_number", "PolicyNumber", "claim_type", "PolicyType", "claim_amount", "Deductible", "createdAt", "created_at", "user_email"]:
            print(f"{key}: {c.get(key)}")

if __name__ == "__main__":
    asyncio.run(check_fields())
