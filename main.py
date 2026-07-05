"""
FastAPI application entry point for the FluentDocs Agent.
Handles long-running tasks like code entity extraction and documentation scanning.
"""

import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.db.motor_client import connect_db, close_db
from routers.scan import router as scan_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown lifecycle — connect and close MongoDB."""
    await connect_db()
    yield
    await close_db()


app = FastAPI(
    title="FluentDocs Agent",
    description="Code entity extraction and documentation analysis engine.",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS — allow the Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_url],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(scan_router, prefix="/scan", tags=["Scan"])


@app.get("/health")
async def health_check():
    """Simple health check endpoint."""
    return {"status": "ok", "service": "fluentdocs-agent"}


if __name__ == "__main__":
     uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.env == "development",
        # timeout_graceful_shutdown=5,  # seconds   
    )
