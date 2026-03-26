"""
Async MongoDB connection via Motor.
Provides a shared database instance for the application.
"""

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from app.config import settings

# Module-level references — initialized on startup, closed on shutdown
_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | None = None


async def connect_db() -> None:
    """Initialize the Motor client and select the database. Called on app startup."""
    global _client, _db
    _client = AsyncIOMotorClient(settings.mongodb_uri)
    _db = _client[settings.mongodb_db_name]
    # Verify connectivity
    await _client.admin.command("ping")
    print(f"[DB] Connected to MongoDB: {settings.mongodb_db_name}")


async def close_db() -> None:
    """Close the Motor client gracefully. Called on app shutdown."""
    global _client, _db
    if _client:
        _client.close()
        _client = None
        _db = None
        print("[DB] MongoDB connection closed.")


def get_db() -> AsyncIOMotorDatabase:
    """Get the current database instance. Raises if not connected."""
    if _db is None:
        raise RuntimeError("Database not initialized. Call connect_db() first.")
    return _db
