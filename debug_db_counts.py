from motor.motor_asyncio import AsyncIOMotorClient
import asyncio

async def check_db():
    client = AsyncIOMotorClient("mongodb://localhost:27017")
    db = client["auth_db"]
    for coll_name in ["claims", "users"]:
        count = await db[coll_name].count_documents({})
        print(f"COLL_{coll_name}_COUNT:{count}")

if __name__ == "__main__":
    asyncio.run(check_db())
