from motor.motor_asyncio import AsyncIOMotorClient
import asyncio
from datetime import datetime

async def migrate_claims():
    client = AsyncIOMotorClient("mongodb://localhost:27017/auth_db")
    db = client.get_default_database()
    claims = await db["claims"].find().to_list(length=1000)
    print(f"Migrating {len(claims)} claims...")
    for c in claims:
        update = {}
        if not c.get("policy_number"):
            update["policy_number"] = c.get("PolicyNumber") or "POL-MISSING"
        if not c.get("claim_type"):
            update["claim_type"] = c.get("PolicyType") or "General"
        if not c.get("claim_amount"):
            # Deductible is often a string like '500'
            amt = c.get("Deductible") or 0
            try:
                update["claim_amount"] = float(amt)
            except:
                update["claim_amount"] = 0.0
        if not c.get("createdAt"):
            update["createdAt"] = datetime.utcnow()
        if not c.get("created_at"):
            ca = c.get("createdAt") or datetime.utcnow()
            update["created_at"] = ca.isoformat() if hasattr(ca, "isoformat") else str(ca)
        
        if update:
            print(f"Updating claim {c['_id']} with {update}")
            await db["claims"].update_one({"_id": c["_id"]}, {"$set": update})

if __name__ == "__main__":
    asyncio.run(migrate_claims())
