"""
Scan Orchestrator — coordinates the full first-scan pipeline.
Phases:
  1. Code Entity Indexing — extracts entities from source repos via Tree-sitter
  2. Doc Page Fetching — fetches and upserts documentation markdown files
  3. Doc Reference Extraction — extracts code-like terms from each doc page
  4. Reconciliation — resolves doc refs against code entities using the filter pipeline
  5. DocReference Upsert — writes resolved links, drifts, and stale flags to MongoDB
  6. Health Score — computes coverage, freshness, drift penalties; writes to Project
"""

from app.reconciliation.entity_indices import build_entity_indices
from app.doc_extraction.post_processing import reverse_no_package_type_labels
from app.constants import CODE_EXTENSIONS
from app.constants import DOC_EXTENSIONS
from app.doc_extraction.builtin_filter import filter_builtin_references
import asyncio
import hashlib
import re
import uuid
from collections import Counter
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
from app.scanner.package_resolver import build_package_map, get_package_uri
from app.doc_extraction.extractor import extract_doc_references
from app.reconciliation.resolver import resolve_doc_references
from app.doc_extraction.post_processing import resolve_cross_page_variables, resolve_inline_package_uris, refine_context_references, extract_page_languages, prune_ungrounded_references, build_cid_to_context_entities, resolve_single_activation_parameters, resolve_parameter_parents_with_llm, prune_unresolved_param_refs_from_immediate
from app.extraction.post_processing import process_aliases_and_reexports
from pymongo import UpdateOne
from app.constants import LANGUAGE_MAPPING
from rich import print



# All available extractors
EXTRACTORS = [
    TypeScriptExtractor(),
    PythonExtractor(),
    GoExtractor(),
    JavaExtractor(),
    RubyExtractor(),
    # CLIExtractor(),
]


# Heading pattern to extract title from markdown
HEADING_RE = re.compile(r"^#{1,2}\s+(.+)$", re.MULTILINE)


async def _update_scan_status(
    db,
    project_id: str,
    status: str,
    progress: int,
    phase: str | None = None,
    error: str | None = None,
) -> None:
    """Helper to update a project's initialScanStatus in MongoDB."""
    try:
        update_fields = {
            "initialScanStatus.status": status,
            "initialScanStatus.progress": progress,
            "initialScanStatus.updatedAt": datetime.now(timezone.utc),
        }
        if phase is not None:
            update_fields["initialScanStatus.phase"] = phase
        if error is not None:
            update_fields["initialScanStatus.error"] = error
            
        if status == "running" and progress == 5:
            update_fields["initialScanStatus.startedAt"] = datetime.now(timezone.utc)
        elif status == "complete":
            update_fields["initialScanStatus.completedAt"] = datetime.now(timezone.utc)

        await db.projects.update_one(
            {"_id": ObjectId(project_id)},
            {"$set": update_fields}
        )
    except Exception as e:
        print(f"[Scan] Failed to update scan status in DB for project {project_id}: {e}")


def _extract_title(content: str) -> str:
    """Extract the first heading from markdown content as the page title."""
    match = HEADING_RE.search(content)
    return match.group(1).strip() if match else ""


def _extract_headings(content: str) -> list[str]:
    """Extract all headings from markdown content."""
    return [m.group(1).strip() for m in HEADING_RE.finditer(content)]


def _content_hash(content: str) -> str:
    """Compute an MD5 hash of the content for change detection."""
    return hashlib.md5(content.encode("utf-8")).hexdigest()


def _detect_languages(file_paths: list[str]) -> set[str]:
    """
    Detect all languages present in a code repo based on file extensions.
    Returns a set of language strings for scoped stdlib filtering.
    """
    languages = set()
    for fp in file_paths:
        if "." in fp:
            ext = fp.rsplit(".", 1)[-1].lower()
            lang = LANGUAGE_MAPPING.get(ext)
            if lang:
                languages.add(lang)

    return languages

async def _claim_scan(db, project_id: str) -> bool:
    """Atomically transition into 'running'. Returns False if another
    execution already holds the claim."""
    result = await db.projects.update_one(
        {
            "_id": ObjectId(project_id),
            "initialScanStatus.status": {"$ne": "running"},
        },
        {
            "$set": {
                "initialScanStatus.status": "running",
                "initialScanStatus.progress": 5,
                "initialScanStatus.phase": "indexing_code",
                "initialScanStatus.startedAt": datetime.now(timezone.utc),
            }
        },
    )
    return result.modified_count == 1

async def run_scan(
    installation_id: int,
    project_id: str,
    mappings: list[dict],
) -> None:
    """
    Runs the full first-scan pipeline for a project's repository mappings.

    Progress is reported directly to MongoDB Project document.

    Args:
        installation_id: GitHub App installation ID.
        project_id: MongoDB Project ID.
        mappings: List of dicts from MappingPayload.model_dump().
    """
    db = get_db()

    if not await _claim_scan(db, project_id):
        print(f"[Scan] Project {project_id} already running — skipping duplicate execution.")
        return  # idempotent no-op; execute_scan still returns 200 to QStash

    try:
        # ============================================================
        # PHASE 1: Code Entity Indexing (progress 5% – 50%)
        # ============================================================
        await _update_scan_status(db, project_id, "running", 5, "indexing_code")

        github_client = get_github_client(installation_id)
        total_entities = 0
        total_mappings = len(mappings)
        all_code_file_paths: list[str] = []
        max_files=50

        for idx, mapping in enumerate(mappings):
            repo_full_name = mapping["codeRepoFullName"]
            repository_id = mapping["repositoryId"]

            # Progress: 5% – 50% across all mappings
            base_progress = 5 + int((idx / total_mappings) * 45)
            await _update_scan_status(db, project_id, "running", base_progress, "indexing_code")

            # ---- Skip GitHub fetch entirely if this repo is already indexed ----
            existing_entity_count = await db.codeentities.count_documents(
                {
                    "repositoryId": ObjectId(repository_id),
                    "projectId": ObjectId(project_id),
                },
                limit=1,
            )
            if existing_entity_count > 0:
                print(f"[Scan] Skipping {repo_full_name}: entities already indexed in DB, skipping GitHub fetch")

                # Pull file paths from existing entities so language detection still works
                existing_paths = await db.codeentities.distinct(
                    "filePath",
                    {
                        "repositoryId": ObjectId(repository_id),
                        "projectId": ObjectId(project_id),
                    },
                )
                all_code_file_paths.extend(p for p in existing_paths if p)

                repo_entity_count = await db.codeentities.count_documents(
                    {
                        "repositoryId": ObjectId(repository_id),
                        "projectId": ObjectId(project_id),
                    }
                )
                total_entities += repo_entity_count
                continue

            # Fetch ALL files from the repo root
            try:
                all_files = await asyncio.to_thread(
                    get_repo_files,
                    github_client,
                    repo_full_name,
                    path="",
                    extensions=CODE_EXTENSIONS
                )
            except Exception as e:
                print(f"[Scan] Error fetching files from {repo_full_name}: {e}")
                continue

            all_code_file_paths.extend(f["path"] for f in all_files)
            
            # Resolve packages from manifests in this repo
            package_map = build_package_map(all_files)

            # Run extractors on each file, collecting entities and alias records separately
            entities_for_repo: list[dict] = []
            aliases_for_repo: list[dict] = []
            now = datetime.now(timezone.utc)

            for file_info in all_files:
                file_path = file_info["path"]
                content = file_info["content_bytes"]
                
                ext = file_path.rsplit(".", 1)[-1].lower() if "." in file_path else ""
                file_lang = LANGUAGE_MAPPING.get(ext, "unknown")

                for extractor in EXTRACTORS:
                    if extractor.can_handle(file_path):
                        try:
                            for record in extractor.extract(file_path, content):
                                record["language"] = file_lang
                                
                                # Assign packageURI if not generated by extractor (like Java)
                                if "packageURI" not in record or not record["packageURI"]:
                                    record["packageURI"] = get_package_uri(file_path, package_map)
                                    
                                if record.get("type") == "alias":
                                    # Alias record — collect for post-processing
                                    aliases_for_repo.append(record)
                                else:
                                    # Regular entity
                                    entities_for_repo.append({
                                        **record,
                                        "repositoryId": ObjectId(repository_id),
                                        "projectId": ObjectId(project_id),
                                        "lastIndexedAt": now,
                                    })
                        except Exception as e:
                            print(f"[Scan] Error extracting from {file_path}: {e}")
                            continue

            # ---- Unified Alias + ReExport Post-Processing ----
            # Delegate to the shared module which resolves alias chains,
            # populates reExportedFrom[], and propagates it to class/type members.
            if aliases_for_repo and entities_for_repo:
                entities_for_repo = process_aliases_and_reexports(
                    aliases_for_repo, entities_for_repo, package_map
                )

            # Upsert entities into MongoDB (full re-index)
            if entities_for_repo:
                await db.codeentities.delete_many({
                    "repositoryId": ObjectId(repository_id),
                    "projectId": ObjectId(project_id),
                })
                await db.codeentities.insert_many(entities_for_repo)
                total_entities += len(entities_for_repo)

            print(f"[Scan] Indexed {len(entities_for_repo)} entities ({len(aliases_for_repo)} aliases resolved) from {repo_full_name}")

        # Fetch all code entities for this project from MongoDB early so we can use them in filtering
        entities_cursor = db.codeentities.find({"projectId": ObjectId(project_id)})
        all_entities = await entities_cursor.to_list(length=None)

        # Convert ObjectIds to strings for the resolver and filter
        for e in all_entities:
            e["_id"] = str(e["_id"])

        # Build all entity-derived indices once — shared across every step that needs them.
        # This avoids rebuilding CandidateFinder, name/alias maps, and hierarchy indices
        # separately inside reverse_no_package_type_labels, the parameter resolution steps,
        # and the main reconciliation resolver.
        entity_indices = build_entity_indices(all_entities)
        
        # ============================================================
        # PHASE 2: Doc Page Fetching & Upsert (progress 50% – 65%)
        # ============================================================
        await _update_scan_status(db, project_id, "running", 50, "extracting_docs")

        all_doc_pages = []  # (page_id, text_content, docs_repo_id)
        processed_repo_ids = set()

        for mapping in mappings:
            target_configs = mapping.get("targetConfigs", [])

            for tc in target_configs:
                docs_repo_name = tc.get("docsRepoFullName")
                docs_repo_id = tc.get("docsRepoId")

                if not docs_repo_name or not docs_repo_id:
                    continue

                if docs_repo_id in processed_repo_ids:
                    print(f"[Scan] Skipping {docs_repo_name}: already processed in this run")
                    continue

                processed_repo_ids.add(docs_repo_id)

                # ---- Skip GitHub fetch entirely if this docs repo is already indexed ----
                existing_docpages_cursor = db.docpages.find(
                    {"docsRepoId": ObjectId(docs_repo_id)}
                )
                existing_docpages = await existing_docpages_cursor.to_list(length=None)

                have_enough = bool(existing_docpages) and (
                    max_files is None or len(existing_docpages) >= max_files
                )

                if have_enough:
                    print(f"[Scan] Skipping {docs_repo_name}: {len(existing_docpages)} doc pages already in DB, skipping GitHub fetch")

                    for dp in existing_docpages:
                        all_doc_pages.append({
                            "pageId": str(dp["_id"]),
                            "textContent": dp.get("textContent", ""),
                            "docsRepoId": docs_repo_id,
                            "path": dp.get("path"),
                        })
                    continue

                # Fetch documentation files
                try:
                    docs_files = await asyncio.to_thread(
                        get_repo_files,
                        github_client,
                        docs_repo_name,
                        path="src/oss/langchain",
                        extensions=DOC_EXTENSIONS,
                        max_files=max_files,
                    )
                except Exception as e:
                    print(f"[Scan] Error fetching docs from {docs_repo_name}: {e}")
                    continue

                # Filter to markdown files only
                md_files = docs_files

                for md_file in md_files:
                    text_content = md_file["content_bytes"].decode("utf-8", errors="replace")
                    content_hash = _content_hash(text_content)
                    title = _extract_title(text_content)
                    headings = _extract_headings(text_content)

                    # Upsert the DocPage (update if path+repo match, insert if new)
                    result = await db.docpages.find_one_and_update(
                        {
                            "docsRepoId": ObjectId(docs_repo_id),
                            "path": md_file["path"],
                        },
                        {
                            "$set": {
                                "projectId": ObjectId(project_id),
                                "docsRepoId": ObjectId(docs_repo_id),
                                "path": md_file["path"],
                                "title": title,
                                "contentHash": content_hash,
                                "textContent": text_content,
                                "headings": headings,
                                "lastSyncedAt": datetime.now(timezone.utc),
                            },
                            "$setOnInsert": {
                                "createdAt": datetime.now(timezone.utc),
                            },
                        },
                        upsert=True,
                        return_document=True,
                    )

                    all_doc_pages.append({
                        "pageId": str(result["_id"]),
                        "textContent": text_content,
                        "docsRepoId": docs_repo_id,
                        "path": md_file["path"],
                    })

                print(f"[Scan] Upserted {len(md_files)} doc pages from {docs_repo_name}")

        await _update_scan_status(db, project_id, "running", 65, "extracting_docs")

        # ============================================================
        # PHASE 3: Doc Reference Extraction (progress 65% – 75%)
        # ============================================================
        await _update_scan_status(db, project_id, "running", 65, "extracting_references")

        all_doc_refs = []
        
        for page_info in all_doc_pages:
            page_id = page_info["pageId"]
            text_content = page_info["textContent"]

            # Extract code-like terms from the markdown content
            refs = list(extract_doc_references(text_content))

            # Attach page and project IDs to each ref
            for ref in refs:
                ref["docPageId"] = page_id
                ref["projectId"] = project_id

            all_doc_refs.extend(refs)

        print(f"[Scan] Extracted {len(all_doc_refs)} doc references from {len(all_doc_pages)} pages")
        await _update_scan_status(db, project_id, "running", 75, "extracting_references")

        # ============================================================
        # Cross-page Variable Resolution Pass
        # ============================================================
        resolve_cross_page_variables(all_doc_refs)

        # ============================================================
        # Extract Page Languages and Update DB
        # ============================================================
        page_languages_map = extract_page_languages(all_doc_refs)
        if page_languages_map:
            bulk_ops = [
                UpdateOne(
                    {"_id": ObjectId(page_id)},
                    {"$set": {"codeBlockLanguages": languages}}
                )
                for page_id, languages in page_languages_map.items()
            ]
            await db.docpages.bulk_write(bulk_ops)
            print(f"[Scan] Updated {len(page_languages_map)} pages with code block languages.")

        # ============================================================ 
        # Built-in Filter Pass
        # ============================================================
        all_doc_refs = filter_builtin_references(all_doc_refs)

        # ============================================================
        # Inline Package URI Enrichment Pass
        # ============================================================
        resolve_inline_package_uris(all_doc_refs)

        # ====================================================================
        # Reverse Function Parameters Type-like Refs without Package
        # ====================================================================
        reverse_no_package_type_labels(all_doc_refs, all_entities, entity_indices=entity_indices)

        # ============================================================
        # External Package Filter Pass
        # ============================================================
        all_doc_refs = prune_ungrounded_references(all_doc_refs, all_entities)

        # ============================================================
        # Context Refinement Pass
        # ============================================================
        refine_context_references(all_doc_refs)


        # Build the context-entity index after context refinement, since refine_context_references
        # finalises the doc_refs that the index is keyed on (packageURIs, rawText, etc.).
        doc_refs_by_id = {ref["_id"]: ref for ref in all_doc_refs if "_id" in ref}
        cid_to_context_entities = build_cid_to_context_entities(doc_refs_by_id, entity_indices)

        # ============================================================
        # Heuristic single-activation parameter resolution
        # (No LLM, no page threshold — resolves unambiguous cases first)
        # ============================================================
        heuristic_resolved, pre_resolved_ids = resolve_single_activation_parameters(
            all_doc_refs, entity_indices, cid_to_context_entities
        )
        if heuristic_resolved > 0:
            print(f"[Scan] Heuristically resolved {heuristic_resolved} single-activation parameter(s).")

        # ============================================================
        # Resolving local parameter parents with LLM
        # ============================================================
        # await resolve_parameter_parents_with_llm(
        #         all_doc_refs, all_entities,
        #         entity_indices=entity_indices,
        #         cid_to_context_entities=cid_to_context_entities,
        #         pre_resolved_param_ids=pre_resolved_ids,
        #     )

        prune_unresolved_param_refs_from_immediate(all_doc_refs)

        # ============================================================
        # PHASE 4: Reconciliation (progress 75% – 90%)
        # ============================================================
        await _update_scan_status(db, project_id, "running", 75, "reconciling")

        # Run the full reconciliation pipeline
        resolved_links = await resolve_doc_references(
            all_doc_refs,
            all_entities,
            entity_indices=entity_indices,
            cid_to_context_entities=cid_to_context_entities,
        )

        print(f"[Scan] Reconciliation complete: {sum(1 for r in resolved_links if r.resolved_entity_ids)} / {len(resolved_links)} resolved")
        await _update_scan_status(db, project_id, "running", 90, "reconciling")

        # ============================================================
        # PHASE 5: DocReference Upsert (progress 90% – 95%)
        # ============================================================
        await _update_scan_status(db, project_id, "running", 90, "upserting_references")

        # Delete old auto-extracted doc references for this project
        await db.docreferences.delete_many({
            "projectId": ObjectId(project_id),
            "creationMethod": "auto_extracted",
        })

        # Build DocReference documents for MongoDB insertion
        doc_ref_docs = []
        for i, link in enumerate(resolved_links):
            if i >= len(all_doc_refs):
                break

            original_ref = doc_refs_by_id[link.doc_ref_id]

            doc_ref_docs.append({
                "_id": original_ref["_id"],
                "docPageId": ObjectId(original_ref["docPageId"]),
                "projectId": ObjectId(project_id),
                "rawText": link.doc_ref_raw_text,
                "extractionSource": original_ref.get("extractionSource", "inline_code"),
                "sectionHeading": original_ref.get("sectionHeading"),
                "lineStart": original_ref.get("lineStart"),
                "lineEnd": original_ref.get("lineEnd"),
                "charStart": original_ref.get("charStart"),
                "charEnd": original_ref.get("charEnd"),
                "nameCharEnd": original_ref.get("nameCharEnd"),
                "probableKind": original_ref.get("probableKind"),
                "codeBlockLanguage": original_ref.get("codeBlockLanguage"),
                "codeBlockTags": original_ref.get("codeBlockTags") or [],
                "parent": original_ref.get('parent'),  
                "rootParentId": original_ref.get('rootParentId'),  
                "context": original_ref.get("context", {"immediate": [], "local": [], "global": []}),
                "variableName": original_ref.get("variableName"),
                "firstSegment": original_ref.get("firstSegment"),
                "packageURIs": original_ref.get("packageURIs"),
                "isDestructured": original_ref.get("isDestructured", False),
                "isVariableResolved": original_ref.get('isVariableResolved', False),
                "extractionIndex": original_ref.get("extractionIndex", 0),
                "typeAnnotation": original_ref.get("typeAnnotation"),
                "callbackParamScope": original_ref.get("callbackParamScope"),
                "functionParamScope": original_ref.get("functionParamScope"),
                "resolvedEntityIds": [ObjectId(eid) for eid in link.resolved_entity_ids],
                "isStale": link.is_stale,
                "drifts": link.drifts,
                "creationMethod": "auto_extracted",
                "linkageReason": link.linkage_reason,
                "lastResolvedAt": datetime.now(timezone.utc),
                "createdAt": datetime.now(timezone.utc),
                "updatedAt": datetime.now(timezone.utc),
            })

        if doc_ref_docs:
            await db.docreferences.insert_many(doc_ref_docs)

        print(f"[Scan] Upserted {len(doc_ref_docs)} doc references")
        await _update_scan_status(db, project_id, "running", 95, "upserting_references")

        # ============================================================
        # Complete — send final results via SSE
        # ============================================================
        
        # Set onboardingCompletedAt if not set
        await db.projects.update_one(
            {"_id": ObjectId(project_id), "onboardingCompletedAt": None},
            {"$set": {"onboardingCompletedAt": datetime.now(timezone.utc)}}
        )

        print(f"[Scan] Job complete. Entities: {total_entities}, DocRefs: {len(all_doc_refs)}")
        await _update_scan_status(db, project_id, "complete", 100, "done")


    except Exception as e:
        await _update_scan_status(db, project_id, "error", 100, "error", error=str(e))
        print(f"[Scan] Job failed: {e}")
