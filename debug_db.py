from motor.motor_asyncio import AsyncIOMotorClient
import asyncio

async def check_db():
    client = AsyncIOMotorClient("mongodb://localhost:27017")
    db = client["auth_db"]
    
    collections = await db.list_collection_names()
    print(f"Collections: {collections}")
    
    for coll_name in ["claims", "users"]:
        if coll_name in collections:
            count = await db[coll_name].count_documents({})
            print(f"Total {coll_name}: {count}")
            async for doc in db[coll_name].find().limit(2):
                print(f"{coll_name} sample: {doc}")

if __name__ == "__main__":
    asyncio.run(check_db())
