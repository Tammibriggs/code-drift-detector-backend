"""
Scan router — exposes endpoints for triggering and monitoring code entity scans.
POST /scan/first-scan  — starts a background scan job
GET  /scan/stream/{job_id} — SSE endpoint for real-time progress updates
"""

import asyncio
import json
from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from app.scanner.orchestrator import create_scan_job, run_scan, scan_jobs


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
    """Request body for POST /scan/first-scan."""
    installationId: int
    projectId: str
    mappings: list[MappingPayload]


@router.post("/first-scan")
async def first_scan(body: FirstScanRequest, background_tasks: BackgroundTasks):
    """
    Start a background code entity extraction scan.
    Returns a job ID immediately — use SSE stream to monitor progress.
    """
    if not body.mappings:
        raise HTTPException(status_code=400, detail="No repository mappings provided.")

    # Create the job
    job_id = create_scan_job()

    # Convert Pydantic models to dicts for the background task
    mappings_data = [m.model_dump() for m in body.mappings]

    # Launch the scan in the background
    background_tasks.add_task(
        run_scan,
        job_id=job_id,
        installation_id=body.installationId,
        project_id=body.projectId,
        mappings=mappings_data,
    )

    return {"jobId": job_id}


@router.get("/stream/{job_id}")
async def scan_stream(job_id: str):
    """
    SSE endpoint — streams scan progress events to the frontend.
    The client connects via EventSource and receives real-time updates
    until the scan completes or errors.
    """
    if job_id not in scan_jobs:
        raise HTTPException(status_code=404, detail="Scan job not found.")

    async def event_generator():
        """Yields SSE events until the scan job completes or errors."""
        last_status = None
        last_progress = None

        while True:
            job = scan_jobs.get(job_id)
            if not job:
                # Job was cleaned up
                yield f"data: {json.dumps({'status': 'error', 'error': 'Job not found'})}\n\n"
                break

            # Only send an event when something changes
            if job["status"] != last_status or job["progress"] != last_progress:
                last_status = job["status"]
                last_progress = job["progress"]

                event_data = {
                    "status": job["status"],
                    "progress": job["progress"],
                }

                # Include results or error in the final event
                if job["status"] == "complete":
                    event_data["results"] = job["results"]
                    yield f"data: {json.dumps(event_data)}\n\n"
                    break
                elif job["status"] == "error":
                    event_data["error"] = job["error"]
                    yield f"data: {json.dumps(event_data)}\n\n"
                    break

                yield f"data: {json.dumps(event_data)}\n\n"

            # Poll interval — check for updates every 500ms
            await asyncio.sleep(0.5)

        # Clean up the job after streaming is done
        scan_jobs.pop(job_id, None)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable Nginx buffering if behind proxy
        },
    )
