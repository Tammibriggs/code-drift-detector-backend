"""
Scan Orchestrator — coordinates code entity extraction across repositories.
Fetches repo files via PyGithub, runs extractors, and upserts CodeEntities into MongoDB.
"""

import asyncio
import uuid
from datetime import datetime, timezone
from typing import Any
from bson import ObjectId
from app.db.motor_client import get_db
from app.github.client import get_github_client, get_repo_files
from app.extraction.typescript_extractor import TypeScriptExtractor
from app.extraction.python_extractor import PythonExtractor
from app.extraction.go_extractor import GoExtractor
from app.extraction.java_extractor import JavaExtractor
from app.extraction.ruby_extractor import RubyExtractor
from app.extraction.cli_extractor import CLIExtractor


# All available extractors — add more in later phases
EXTRACTORS = [
    TypeScriptExtractor(),
    PythonExtractor(),
    GoExtractor(),
    JavaExtractor(),
    RubyExtractor(),
    # CLIExtractor(),  # Runs after language extractors to detect CLI frameworks
]

# In-memory scan job storage (for SSE progress reporting)
# In production, this would be Redis or a DB-backed queue
scan_jobs: dict[str, dict[str, Any]] = {}


def create_scan_job() -> str:
    """Create a new scan job and return its ID."""
    job_id = str(uuid.uuid4())
    scan_jobs[job_id] = {
        "status": "queued",
        "progress": 0,
        "results": None,
        "error": None,
    }
    return job_id


async def run_scan(
    job_id: str,
    installation_id: int,
    project_id: str,
    mappings: list[dict],
) -> None:
    """
    Execute the full code entity extraction scan for all repo mappings.

    This runs as a background task. Progress is reported via scan_jobs dict,
    which the SSE endpoint reads from.

    Args:
        job_id: Unique scan job identifier.
        installation_id: GitHub App installation ID.
        project_id: MongoDB Project ID.
        mappings: List of { codeRepoFullName, docsRepoFullName, watchedPaths, repositoryId }.
    """
    job = scan_jobs[job_id]
    db = get_db()

    try:
        job["status"] = "indexing_code"
        job["progress"] = 5

        # Authenticate with GitHub
        github_client = get_github_client(installation_id)
        total_entities = 0
        total_mappings = len(mappings)

        for idx, mapping in enumerate(mappings):
            repo_full_name = mapping["codeRepoFullName"]
            repository_id = mapping["repositoryId"]

            # Calculate progress per mapping (5% to 80% is the indexing range)
            base_progress = 5 + int((idx / total_mappings) * 75)
            job["progress"] = base_progress

            # Fetch ALL files from the repo root — no watchedPaths filtering.
            # watchedPaths are only used later for webhook event filtering,
            # not for the initial scan.
            try:
                all_files = await asyncio.to_thread(
                    get_repo_files,
                    github_client,
                    repo_full_name,
                    path="",  # Start from repo root
                )
            except Exception as e:
                print(f"[Scan] Error fetching files from {repo_full_name}: {e}")
                continue

            # Run extractors on each file
            entities_for_repo = []
            for file_info in all_files:
                file_path = file_info["path"]
                content = file_info["content_bytes"]

                for extractor in EXTRACTORS:
                    if extractor.can_handle(file_path):
                        try:
                            for entity in extractor.extract(file_path, content):
                                entities_for_repo.append({
                                    **entity,
                                    "repositoryId": ObjectId(repository_id),
                                    "projectId": ObjectId(project_id),
                                    "lastIndexedAt": datetime.now(timezone.utc),
                                })
                        except Exception as e:
                            print(f"[Scan] Error extracting from {file_path}: {e}")
                            continue
                        # Don't break — allow CLI extractor to also process the file

            # Upsert entities into MongoDB
            if entities_for_repo:
                # Delete old entities for this repo first (full re-index)
                await db.codeentities.delete_many({
                    "repositoryId": ObjectId(repository_id),
                    "projectId": ObjectId(project_id),
                })

                # Insert all new entities
                await db.codeentities.insert_many(entities_for_repo)
                total_entities += len(entities_for_repo)

            print(f"[Scan] Indexed {len(entities_for_repo)} entities from {repo_full_name}")

        # Mark complete
        job["status"] = "complete"
        job["progress"] = 100
        job["results"] = {
            "totalEntities": total_entities,
            "mappingsProcessed": total_mappings,
        }

        print(f"[Scan] Job {job_id} complete. Total entities indexed: {total_entities}")

    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        print(f"[Scan] Job {job_id} failed: {e}")
