from motor.motor_asyncio import AsyncIOMotorClient
import asyncio
import json
from datetime import datetime

class DateTimeEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)

async def dump_claims():
    client = AsyncIOMotorClient("mongodb://localhost:27017/auth_db")
    db = client.get_default_database()
    claims = await db["claims"].find().to_list(length=10)
    print(f"DEBUG_CLAIMS_COUNT: {len(claims)}")
    for i, c in enumerate(claims):
        # Convert ObjectId to str for printing
        c["_id"] = str(c["_id"])
        print(f"CLAIM_{i}: {json.dumps(c, indent=2, cls=DateTimeEncoder)}")

if __name__ == "__main__":
    asyncio.run(dump_claims())
