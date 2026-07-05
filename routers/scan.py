"""
Scan router — exposes endpoints for triggering and executing code entity scans via Upstash QStash.
POST /scan/execute — webhook target called by QStash to execute the scan
"""

import asyncio
from app.db.motor_client import get_db
from app.scanner.orchestrator import _update_scan_status
import json
from fastapi import APIRouter, Request, Header, HTTPException, status
from pydantic import BaseModel
from app.scanner.orchestrator import run_scan
from app.config import settings
from qstash import Receiver
from qstash.errors import SignatureError
from fastapi import BackgroundTasks
import base64
import json

router = APIRouter()


class TargetConfigPayload(BaseModel):
    docsRepoFullName: str
    watchedPaths: list[str] = [""]
    docsRepoId: str


class MappingPayload(BaseModel):
    """Single code repo mapping which may point to multiple docs repos."""
    codeRepoFullName: str
    repositoryId: str  # codeRepoId
    excludedPaths: list[str] = []
    targetConfigs: list[TargetConfigPayload]


class FirstScanRequest(BaseModel):
    """Request body for QStash scan execution payload."""
    installationId: int
    projectId: str
    mappings: list[MappingPayload]


receiver = Receiver(
    current_signing_key=settings.qstash_current_signing_key,
    next_signing_key=settings.qstash_next_signing_key,
)

# TODO: For production use a more scalable approach like Celery
SCAN_SEMAPHORE = asyncio.Semaphore(2)  # mirrors your old parallelism: 2 

async def run_scan_guarded(installation_id, project_id, mappings):
    async with SCAN_SEMAPHORE:
        await run_scan(installation_id, project_id, mappings)
        
@router.post("/execute")
async def execute_scan(
    request: Request,
    background_tasks: BackgroundTasks,
    upstash_signature: str | None = Header(None, alias="Upstash-Signature")
):
    """
    QStash webhook endpoint to execute a scan.
    Verifies the request signature and executes the scan synchronously (but non-blocking to the loop).
    Returns 200 OK only when done, allowing QStash to control concurrency.
    """
    body_bytes = await request.body()

    # Verify signature if signature is present or if we are not in development env
    if settings.env != "development" or upstash_signature:
        if not upstash_signature:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing Upstash-Signature header"
            )
        try:
            receiver.verify(
                body=body_bytes.decode("utf-8"),
                signature=upstash_signature,
                url=settings.scan_execute_url,  # the exact public URL this endpoint is reachable at
            )
        except SignatureError as e:
            print(f"[QStash] Signature verification failed: {e}")
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid Upstash-Signature")


    # Parse and validate request payload
    try:
        body_json = json.loads(body_bytes.decode('utf-8'))
        payload = FirstScanRequest(**body_json)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid payload: {e}"
        )

    if not payload.mappings:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No repository mappings provided."
        )

    mappings_data = [m.model_dump() for m in payload.mappings]

    background_tasks.add_task(
        run_scan_guarded,
        installation_id=payload.installationId,
        project_id=payload.projectId,
        mappings=mappings_data,
    )

    return {"message": "Scan accepted"}

@router.post("/failure-callback")
async def scan_failure_callback(request: Request):
    body = await request.json()

    source_body_b64 = body.get("sourceBody", "")
    try:
        decoded = base64.b64decode(source_body_b64).decode("utf-8") if source_body_b64 else "{}"
        original = json.loads(decoded)
    except Exception as e:
        print(f"[QStash] Failed to decode/parse sourceBody: {e}")
        original = {}

    project_id = original.get("projectId")
    if project_id:
        await _update_scan_status(
            get_db(), project_id, "error", 100, "error",
            error="QStash delivery failed after retries."
        )
    return {"ok": True}
