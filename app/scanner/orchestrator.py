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
from app.reconciliation.coverage_analyzer import analyze_coverage
from app.reconciliation.health_score import compute_health_score
from app.doc_extraction.post_processing import resolve_cross_page_variables, resolve_inline_package_uris, refine_context_references, extract_page_languages, filter_external_package_references
from pymongo import UpdateOne
from app.constants import LANGUAGE_MAPPING


# All available extractors
EXTRACTORS = [
    TypeScriptExtractor(),
    PythonExtractor(),
    GoExtractor(),
    JavaExtractor(),
    RubyExtractor(),
    # CLIExtractor(),
]

# File extensions considered as documentation files
DOC_EXTENSIONS = (".md", ".mdx")

# Heading pattern to extract title from markdown
HEADING_RE = re.compile(r"^#{1,2}\s+(.+)$", re.MULTILINE)

# In-memory scan job storage (for SSE progress reporting)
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


def _resolve_source_module(specifier: str, language: str | None) -> str:
    """
    Resolve a raw module specifier string to a package URI.

    - JS/TS: bare specifiers may contain sub-paths that need stripping.
      e.g. "@langchain/core/messages" -> "@langchain/core"
           "langchain/utils"           -> "langchain"
    - Go/Python/Ruby: specifier IS the package URI already — return as-is.
      e.g. "example.com/internal/core" -> unchanged
           "langchain_core.messages"   -> unchanged
    """
    if language in ("typescript", "javascript"):
        # Scoped packages: @scope/name/sub -> @scope/name
        if specifier.startswith("@"):
            parts = specifier.split("/")
            return "/".join(parts[:2]) if len(parts) > 2 else specifier
        # Plain packages: name/sub -> name
        if "/" in specifier and not specifier.startswith("."):
            return specifier.split("/")[0]
    return specifier


async def run_scan(
    job_id: str,
    installation_id: int,
    project_id: str,
    mappings: list[dict],
) -> None:
    """
    Execute the full first-scan pipeline for all repo mappings.

    Runs as a background task. Progress is reported via scan_jobs dict,
    which the SSE endpoint reads from.

    Args:
        job_id: Unique scan job identifier.
        installation_id: GitHub App installation ID.
        project_id: MongoDB Project ID.
        mappings: List of dicts from MappingPayload.model_dump().
    """
    job = scan_jobs[job_id]
    db = get_db()

    try:
        # ============================================================
        # PHASE 1: Code Entity Indexing (progress 5% – 50%)
        # ============================================================
        job["status"] = "indexing_code"
        job["progress"] = 5

        github_client = get_github_client(installation_id)
        total_entities = 0
        total_mappings = len(mappings)
        all_code_file_paths: list[str] = []

        for idx, mapping in enumerate(mappings):
            repo_full_name = mapping["codeRepoFullName"]
            repository_id = mapping["repositoryId"]

            # Progress: 5% – 50% across all mappings
            base_progress = 5 + int((idx / total_mappings) * 45)
            job["progress"] = base_progress

            # Fetch ALL files from the repo root
            try:
                all_files = await asyncio.to_thread(
                    get_repo_files,
                    github_client,
                    repo_full_name,
                    path="",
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
            # Resolve alias chains transitively (entities.aliases[]) and
            # populate reExportedFrom[] for cross-package re-export tracking.
            if aliases_for_repo and entities_for_repo:
                def _is_package_uri_match(ent_pkg: str | None, ref_pkg: str | None) -> bool:
                    if not ent_pkg or not ref_pkg:
                        return False
                    def get_segments(pkg: str) -> list[str]:
                        p = pkg.lower()
                        for char in ('/', '.'):
                            p = p.replace(char, ' ')
                        return [s for s in p.split() if s]
                    ent_segs = get_segments(ent_pkg)
                    ref_segs = get_segments(ref_pkg)
                    if not ent_segs or not ref_segs:
                        return False
                    if len(ent_segs) <= len(ref_segs):
                        if ref_segs[:len(ent_segs)] == ent_segs:
                            return True
                    if len(ref_segs) <= len(ent_segs):
                        if ent_segs[:len(ent_segs)] == ref_segs:
                            return True
                    return False

                # Build (name, language) -> list of entities for fast lookup
                entity_by_name_lang: dict[tuple[str, str], list[dict]] = {}
                for ent in entities_for_repo:
                    lang = ent.get("language")
                    entity_by_name_lang.setdefault((ent["name"], lang), []).append(ent)

                # Build alias graph: (alias_name, packageURI, language) -> originalName
                alias_graph: dict[tuple[str, str, str], str] = {}
                for alias in aliases_for_repo:
                    lang = alias.get("language")
                    pkg = get_package_uri(alias.get("filePath", ""), package_map) or ""
                    alias_graph[(alias["name"], pkg, lang)] = alias["originalName"]

                # Process each alias record
                for alias in aliases_for_repo:
                    lang = alias.get("language")
                    alias_name = alias["name"]
                    original_name = alias["originalName"]
                    source_module = alias.get("sourceModule")  # None for local aliases

                    # --- Part 1: Alias merge (alias_name -> entity.aliases[]) ---
                    # Skip wildcard re-exports (name="*") — they have no alias to register
                    if alias_name != original_name and alias_name != "*":
                        alias_pkg = get_package_uri(alias.get("filePath", ""), package_map) or ""
                        # Chain-resolve originalName to the real defining entity within the same package
                        current = original_name
                        for _ in range(10):
                            has_entity = any(_is_package_uri_match(ent.get("packageURI"), alias_pkg) for ent in entity_by_name_lang.get((current, lang), []))
                            if (current, alias_pkg, lang) in alias_graph and not has_entity:
                                current = alias_graph[(current, alias_pkg, lang)]
                            else:
                                break
                        target = None
                        for ent in entity_by_name_lang.get((current, lang), []):
                            if _is_package_uri_match(ent.get("packageURI"), alias_pkg):
                                target = ent
                                break
                        if target and target.get("type") in ("class", "function"):
                            if alias_name not in target.get("aliases", []):
                                target.setdefault("aliases", []).append(alias_name)

                    # --- Part 2: ReExport merge (sourceModule -> entity.reExportedFrom[]) ---
                    if source_module:
                        # Determine the package URI of the file doing the re-exporting
                        re_exporting_pkg = get_package_uri(alias.get("filePath", ""), package_map)
                        if not re_exporting_pkg:
                            continue

                        # Resolve the raw module specifier to a canonical package URI
                        src_pkg = _resolve_source_module(source_module, lang)
                        
                        # If relative/local import, package remains the same
                        target_pkg = re_exporting_pkg if src_pkg.startswith(".") else src_pkg

                        if alias_name == "*":
                            # Wildcard re-export: annotate ALL entities from the source package
                            for ent in entities_for_repo:
                                if ent.get("language") == lang and _is_package_uri_match(ent.get("packageURI"), target_pkg):
                                    if re_exporting_pkg != ent.get("packageURI"):
                                        if re_exporting_pkg not in ent.get("reExportedFrom", []):
                                            ent.setdefault("reExportedFrom", []).append(re_exporting_pkg)
                        else:
                            # Named re-export: find entity by originalName (its canonical name) in target_pkg
                            target = None
                            for ent in entity_by_name_lang.get((original_name, lang), []):
                                if _is_package_uri_match(ent.get("packageURI"), target_pkg):
                                    target = ent
                                    break
                            if target and re_exporting_pkg != target.get("packageURI"):
                                if re_exporting_pkg not in target.get("reExportedFrom", []):
                                    target.setdefault("reExportedFrom", []).append(re_exporting_pkg)
                                # If renamed during re-export, register as alias on the target entity
                                if alias_name != original_name:
                                    if alias_name not in target.get("aliases", []):
                                        target.setdefault("aliases", []).append(alias_name)

            # Upsert entities into MongoDB (full re-index)
            if entities_for_repo:
                await db.codeentities.delete_many({
                    "repositoryId": ObjectId(repository_id),
                    "projectId": ObjectId(project_id),
                })
                await db.codeentities.insert_many(entities_for_repo)
                total_entities += len(entities_for_repo)

            print(f"[Scan] Indexed {len(entities_for_repo)} entities ({len(aliases_for_repo)} aliases resolved) from {repo_full_name}")

        # Detect all languages present across the code repos
        detected_languages = _detect_languages(all_code_file_paths)

        # ============================================================
        # PHASE 2: Doc Page Fetching & Upsert (progress 50% – 65%)
        # ============================================================
        job["status"] = "extracting_docs"
        job["progress"] = 50

        all_doc_pages = []  # (page_id, text_content, docs_repo_id)

        for mapping in mappings:
            target_configs = mapping.get("targetConfigs", [])

            for tc in target_configs:
                docs_repo_name = tc.get("docsRepoFullName")
                docs_repo_id = tc.get("docsRepoId")

                if not docs_repo_name or not docs_repo_id:
                    continue

                # Fetch documentation files
                try:
                    docs_files = await asyncio.to_thread(
                        get_repo_files,
                        github_client,
                        docs_repo_name,
                        path="",
                    )
                except Exception as e:
                    print(f"[Scan] Error fetching docs from {docs_repo_name}: {e}")
                    continue

                # Filter to markdown files only
                md_files = [
                    f for f in docs_files
                    if f["path"].endswith(DOC_EXTENSIONS)
                ]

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

        job["progress"] = 65

        # ============================================================
        # PHASE 3: Doc Reference Extraction (progress 65% – 75%)
        # ============================================================
        job["progress"] = 65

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
        job["progress"] = 75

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

        # Fetch all code entities for this project from MongoDB early so we can use them in filtering
        entities_cursor = db.codeentities.find({"projectId": ObjectId(project_id)})
        all_entities = await entities_cursor.to_list(length=None)

        # Convert ObjectIds to strings for the resolver and filter
        for e in all_entities:
            e["_id"] = str(e["_id"])

        # ============================================================ 
        # Built-in Filter Pass
        # ============================================================
        all_doc_refs = filter_builtin_references(all_doc_refs)

        # ============================================================
        # Inline Package URI Enrichment Pass
        # ============================================================
        resolve_inline_package_uris(all_doc_refs)

        # ============================================================
        # External Package Filter Pass
        # ============================================================
        all_doc_refs = filter_external_package_references(all_doc_refs, all_entities)

        # ============================================================
        # Context Refinement Pass
        # ============================================================
        refine_context_references(all_doc_refs)

        # ============================================================
        # PHASE 4: Reconciliation (progress 75% – 90%)
        # ============================================================
        job["status"] = "reconciling"
        job["progress"] = 75

        # Run the full reconciliation pipeline
        resolved_links = await resolve_doc_references(
            all_doc_refs,
            all_entities,
            languages=detected_languages,
            use_llm_fallback=True,
        )

        print(f"[Scan] Reconciliation complete: {sum(1 for r in resolved_links if r.resolved_entity_ids)} / {len(resolved_links)} resolved")
        job["progress"] = 90

        # ============================================================
        # PHASE 5: DocReference Upsert (progress 90% – 95%)
        # ============================================================
        job["progress"] = 90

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

            original_ref = all_doc_refs[i]
            doc_ref_docs.append({
                "docPageId": ObjectId(original_ref["docPageId"]),
                "projectId": ObjectId(project_id),
                "rawText": link.doc_ref_raw_text,
                "extractionSource": original_ref.get("extractionSource", "inline_code"),
                "sectionHeading": original_ref.get("sectionHeading"),
                "lineStart": original_ref.get("lineStart"),
                "lineEnd": original_ref.get("lineEnd"),
                "probableKind": original_ref.get("probableKind"),
                "codeBlockLanguage": original_ref.get("codeBlockLanguage"),
                "codeBlockTags": original_ref.get("codeBlockTags") or [],
                "parent": None,  # Parent linking handled at query time
                "context": original_ref.get("context", {"immediate": [], "local": [], "global": []}),
                "variableName": original_ref.get("variableName"),
                "firstSegment": original_ref.get("firstSegment"),
                "packageURI": original_ref.get("packageURI"),
                "isDestructured": original_ref.get("isDestructured", False),
                "isVariableResolved": original_ref.get('isVariableResolved', False),
                "extractionIndex": original_ref.get("extractionIndex", 0),
                "surroundingText": original_ref.get("surroundingText"),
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
        job["progress"] = 95

        # ============================================================
        # PHASE 6: Coverage & Health Score (progress 95% – 100%)
        # ============================================================
        job["progress"] = 95

        # Run coverage analysis
        coverage_report = analyze_coverage(resolved_links, all_doc_refs, all_entities)

        # Count drifts across all resolved links
        total_drifts = sum(len(link.drifts) for link in resolved_links)

        # Compute orphan pages (doc pages with zero resolved references)
        pages_with_refs = set()
        for i, link in enumerate(resolved_links):
            if link.resolved_entity_ids and i < len(all_doc_refs):
                pages_with_refs.add(all_doc_refs[i].get("docPageId"))
        orphan_page_count = len(all_doc_pages) - len(pages_with_refs)

        # Compute health score
        health_result = compute_health_score(
            coverage_report,
            drift_count=total_drifts,
            orphan_page_count=max(0, orphan_page_count),
        )

        # Write health score to Project document
        await db.projects.update_one(
            {"_id": ObjectId(project_id)},
            {
                "$set": {
                    "healthScore": {
                        "score": health_result.score,
                        "grade": health_result.grade,
                        "coveragePercent": health_result.coverage_percent,
                        "staleCount": health_result.stale_count,
                        "driftCount": health_result.drift_count,
                        "lastComputedAt": datetime.now(timezone.utc),
                    },
                },
            },
        )

        print(f"[Scan] Health Score: {health_result.score} ({health_result.grade}) — Coverage: {health_result.coverage_percent}%")

        # ============================================================
        # Complete — send final results via SSE
        # ============================================================
        job["status"] = "complete"
        job["progress"] = 100
        job["results"] = {
            "totalEntities": total_entities,
            "totalDocPages": len(all_doc_pages),
            "totalDocRefs": len(all_doc_refs),
            "resolvedCount": coverage_report.resolved_count,
            "staleCount": coverage_report.obsolete_count,
            "driftCount": total_drifts,
            "coveragePercent": coverage_report.coverage_percent,
            "healthScore": health_result.score,
            "healthGrade": health_result.grade,
            "mappingsProcessed": total_mappings,
        }

        print(f"[Scan] Job {job_id} complete. Entities: {total_entities}, DocRefs: {len(all_doc_refs)}, Score: {health_result.score}")

    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        print(f"[Scan] Job {job_id} failed: {e}")

