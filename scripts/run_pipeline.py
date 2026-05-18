import os
import json
import asyncio
import sys
import argparse
import time
from pathlib import Path
from typing import List, Dict, Any
from collections import Counter


# Add project root to sys.path to allow running from scripts/ directory
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.extraction.typescript_extractor import TypeScriptExtractor
from app.extraction.python_extractor import PythonExtractor
from app.extraction.go_extractor import GoExtractor
from app.extraction.java_extractor import JavaExtractor
from app.extraction.ruby_extractor import RubyExtractor
from app.doc_extraction.extractor import extract_doc_references
from app.reconciliation.resolver import resolve_doc_references, ResolvedLink
from app.scanner.package_resolver import build_package_map, get_package_uri
from app.constants import LANGUAGE_MAPPING
from app.doc_extraction.post_processing import refine_context_references
from app.doc_extraction.post_processing import resolve_cross_page_variables
from app.doc_extraction.post_processing import resolve_inline_package_uris
from app.doc_extraction.post_processing import extract_page_languages

EXTRACTORS = [
    TypeScriptExtractor(),
    PythonExtractor(),
    # GoExtractor(),
    # JavaExtractor(),
    # RubyExtractor(),
]

def extract_code_entities(src_path: Path) -> List[Dict[str, Any]]:
    """Extract code entities from the source directory."""
    all_entities = []
    files_to_scan = []
    
    if src_path.is_file():
        files_to_scan.append((src_path, src_path.name))
    else:
        for dirpath, dirnames, filenames in os.walk(src_path):
            dirnames[:] = [d for d in dirnames if not d.startswith('.') and d != 'node_modules']
            for filename in filenames:
                file_path = Path(dirpath) / filename
                rel_path = file_path.relative_to(src_path).as_posix()
                files_to_scan.append((file_path, rel_path))

    # Pre-build package map from relevant manifests
    all_files_for_map = []
    for file_path, rel_path in files_to_scan:
        if file_path.name in ("package.json", "go.mod", "pyproject.toml", "__init__.py") or file_path.name.endswith(".gemspec"):
            try:
                all_files_for_map.append({"path": rel_path, "content_bytes": file_path.read_bytes()})
            except Exception:
                pass
    package_map = build_package_map(all_files_for_map)

    for file_path, rel_path in files_to_scan:
        matched_extractor = next((e for e in EXTRACTORS if e.can_handle(rel_path)), None)
        if not matched_extractor:
            continue
            
        try:
            content = file_path.read_bytes()
            
            ext = file_path.suffix.lower().strip('.')
            file_lang = LANGUAGE_MAPPING.get(ext, "unknown")
            
            records = list(matched_extractor.extract(rel_path, content))
            for record in records:
                record["language"] = file_lang
                if "packageURI" not in record or not record["packageURI"]:
                    record["packageURI"] = get_package_uri(rel_path, package_map)
            if records:
                all_entities.extend(records)
        except Exception as e:
            print(f"Error extracting from {rel_path}: {e}")

    # ---- Alias Post-Processing ----
    # Separate alias records from real entities
    alias_records = [r for r in all_entities if r.get("type") == "alias"]
    entities = [r for r in all_entities if r.get("type") != "alias"]

    if alias_records and entities:
        # Build a (name, language) -> entity index
        entity_by_name_lang: Dict[tuple[str, str], Dict] = {}
        for ent in entities:
            lang = ent.get("language")
            entity_by_name_lang[(ent["name"], lang)] = ent

        # Build alias graph
        alias_graph: Dict[tuple[str, str], str] = {}
        for a in alias_records:
            lang = a.get("language")
            alias_graph[(a["name"], lang)] = a["originalName"]

        # Resolve each alias chain and merge
        for alias in alias_records:
            lang = alias.get("language")
            current = alias["originalName"]
            for _ in range(10):
                if (current, lang) in alias_graph and (current, lang) not in entity_by_name_lang:
                    current = alias_graph[(current, lang)]
                else:
                    break
            target = entity_by_name_lang.get((current, lang))
            if target and target.get("type") in ("class", "function"):
                alias_name = alias["name"]
                if alias_name not in target.get("aliases", []):
                    target.setdefault("aliases", []).append(alias_name)

    print(f"  Resolved {len(alias_records)} aliases across {len(entities)} entities")

    # Ensure all entities have an _id for the resolver
    for i, e in enumerate(entities):
        if '_id' not in e:
            e['_id'] = f"entity_{i}"
            
    return entities

def extract_doc_refs(docs_path: Path) -> List[Dict[str, Any]]:
    """Extract documentation references from Markdown files."""
    all_refs = []
    files_to_scan = []
    
    if docs_path.is_file():
        if docs_path.suffix.lower() in ('.md', '.mdx'):
            files_to_scan.append(docs_path)
    else:
        for dirpath, dirnames, filenames in os.walk(docs_path):
            for filename in filenames:
                if filename.lower().endswith(('.md', '.mdx')):
                    files_to_scan.append(Path(dirpath) / filename)

    for file_path in files_to_scan:
        try:
            content = file_path.read_text(encoding='utf-8')
            refs = list(extract_doc_references(content))
            for ref in refs:
                # Add file path to reference for traceability
                ref['filePath'] = file_path.as_posix()
                all_refs.append(ref)
        except Exception as e:
            print(f"Error extracting from {file_path}: {e}")
            
    return all_refs

async def main():
    parser = argparse.ArgumentParser(description="Consolidated Extraction and Resolution Pipeline")
    parser.add_argument("--src", default="/home/tammibriggs/Downloads/langchain-sdks", help="Path to source code directory")
    parser.add_argument("--docs", default="/home/tammibriggs/Downloads/langchain-docs/src/oss/langchain", help="Path to documentation directory or file")
    parser.add_argument("--output", default="resolution_results.json", help="Output JSON file for results")
    parser.add_argument("--report", default="pipeline_report.txt", help="Output report file")
    parser.add_argument("--language", help="Override primary language for stdlib filtering")
    
    args = parser.parse_args()
    
    src_path = Path(args.src)
    docs_path = Path(args.docs)
    
    start_time = time.time()
    
    print(f"--- Starting Pipeline ---")
    print(f"Step 1: Extracting code entities from {src_path}...")
    entities = extract_code_entities(src_path)
    print(f"Extracted {len(entities)} code entities.")
    
    # Attempt to auto-detect languages
    languages: set[str] = set()
    if args.language:
        languages.add(args.language)
    elif entities:
        lang_map = {'.ts': 'typescript', '.tsx': 'typescript', '.js': 'javascript', '.jsx': 'javascript', '.py': 'python', '.go': 'go', '.rb': 'ruby', '.java': 'java'}
        for e in entities:
            ext = Path(e['filePath']).suffix.lower()
            lang = lang_map.get(ext)
            if lang:
                languages.add(lang)

    print(f"\nStep 2: Extracting doc references from {docs_path}...")
    doc_refs = extract_doc_refs(docs_path)
    print(f"Extracted {len(doc_refs)} doc references.")
    
    if not doc_refs:
        print("No doc references found. Exiting.")
        return

    # ============================================================
    # Step 3: Cross-page Variable Resolution Pass
    # ============================================================
    print("\nStep 3: Performing cross-page variable resolution...")
    
    resolved_count = resolve_cross_page_variables(doc_refs)

    if resolved_count > 0:
        print(f"  Resolved {resolved_count} cross-page variables.")

    # ============================================================
    # Step 3.5: Context Refinement
    # ============================================================
    print("\nStep 3.5: Refining context references...")
    refine_context_references(doc_refs)
    print("  Context spheres deduplicated and normalized.")

    # ============================================================
    # Step 3.6: Extract Page Languages
    # ============================================================
    print("\nStep 3.6: Extracting page languages...")
    page_langs = extract_page_languages(doc_refs)
    print(f"  Extracted languages for {len(page_langs)} pages.")

    # ============================================================
    # Step 3.7: Inline Package URI Enrichment
    # ============================================================
    print("\nStep 3.7: Resolving inline code package URIs...")
    inline_enriched = resolve_inline_package_uris(doc_refs)
    if inline_enriched > 0:
        print(f"  Enriched {inline_enriched} inline references with packageURIs.")

    print(f"\nStep 4: Resolving references...")
    results = await resolve_doc_references(doc_refs, entities, languages=languages, use_llm_fallback=False)
    
    # Save detailed JSON results
    # We need to convert ResolvedLink dataclasses to dicts for JSON
    output_data = []
    for i, r in enumerate(results):
        # Find the original doc reference for linking (use index to handle duplicate rawText)
        orig_ref = doc_refs[i].copy()
        
        # Remove large fields to save space as requested
        if "context" in orig_ref:
            del orig_ref["context"]
        if "surroundingText" in orig_ref:
            del orig_ref["surroundingText"]
        if "_id" in orig_ref:
            del orig_ref["_id"]
            
        # Find the resolved entity's file path from the entities list
        entity_file_paths = []
        if r.resolved_entity_ids:
            for eid in r.resolved_entity_ids:
                path = next((e['filePath'] for e in entities if e['_id'] == eid), None)
                entity_file_paths.append(path)
                
        resolutions = []
        if r.resolved_entity_ids:
            for n, p, f, m, t, pu, ls, le in zip(r.resolved_entity_names, r.resolved_entity_parents, entity_file_paths, r.match_types, r.resolved_entity_types, r.resolved_entity_package_uris, r.resolved_entity_line_starts, r.resolved_entity_line_ends):
                resolutions.append({
                    "entity_name": n,
                    "entity_parent": p,
                    "entity_file_path": f,
                    "match_type": m,
                    "entity_type": t,
                    "packageURI": pu,
                    "lineStart": ls,
                    "lineEnd": le,
                })
            
        item = {
            "doc_ref": orig_ref,
            "activated_filter": r.activated_filter,
            "resolutions": resolutions,
            "reason": r.linkage_reason,
            "drifts": r.drifts
        }
        output_data.append(item)
        
    # Save extracted entities and doc refs separately for GT building
    with open("extracted_entities.json", "w") as f:
        json.dump(entities, f, indent=2)
        
    # Map IDs to rawText for better readability in the saved JSON
    id_to_text = {ref["_id"]: ref["rawText"] for ref in doc_refs}
    
    # Prepare clean doc refs (no context/surroundingText) for extraction save
    clean_doc_refs = []
    for ref in doc_refs:
        c_ref = ref.copy()
        if "context" in c_ref:
            # We want to keep the context but convert IDs to text
            ctx = c_ref["context"].copy()
            for key in ["immediate", "local", "global"]:
                if key in ctx:
                    ctx[key] = list(dict.fromkeys([id_to_text.get(tid, tid) for tid in ctx[key]]))
            c_ref["context"] = ctx
            
        if "parent" in c_ref and c_ref["parent"]:
            c_ref["parent"] = id_to_text.get(c_ref["parent"], c_ref["parent"])
            
        if "surroundingText" in c_ref: del c_ref["surroundingText"]
        if "context" in c_ref: del c_ref["context"]
        if "extractionIndex" in c_ref: del c_ref['extractionIndex']
        # if "_id" in c_ref:
        #     del c_ref["_id"]

        clean_doc_refs.append(c_ref)
        
    with open("extracted_doc_refs.json", "w") as f:
        json.dump(clean_doc_refs, f, indent=2)
        
    with open(f"{args.output}", "w") as f:
        json.dump(output_data, f, indent=2)
        
    # Generate human-readable report
    resolved = [r for r in results if r.resolved_entity_ids]
    unresolved = [r for r in results if not r.resolved_entity_ids]
    
    total = len(doc_refs)
    res_count = len(resolved)
    pct = (res_count / total * 100) if total > 0 else 0
    
    execution_time = time.time() - start_time
    
    with open(f"{args.report}", "w") as f:
        f.write("=== FluentDocs Pipeline Report ===\n")
        f.write(f"Source: {args.src}\n")
        f.write(f"Docs: {args.docs}\n")
        f.write(f"Execution Time: {execution_time / 60:.2f} minutes\n")
        f.write(f"Detected Languages: {', '.join(sorted(languages)) if languages else 'None'}\n\n")
        
        f.write(f"Total Terms:      {total}\n")
        f.write(f"Resolved Terms:   {res_count} ({pct:.1f}%)\n")
        f.write(f"Unresolved Terms: {len(unresolved)}\n\n")
        
        f.write("--- Resolved Terms ---\n")
        for i, r in enumerate(results):
            if r.resolved_entity_ids:
                names = []
                for p, n in zip(r.resolved_entity_parents, r.resolved_entity_names):
                    parent = f"{p}." if p else ""
                    names.append(f"{parent}{n}")
                names_str = " | ".join(names)
                f.write(f"{i+1}. ✓ \"{r.doc_ref_raw_text}\" → {names_str}\n")
                # f.write(f"   Reason: {r.linkage_reason}\n")
                # if r.drifts:
                #     f.write(f"   ⚠ Drifts: {json.dumps(r.drifts)}\n")
                    
        f.write("\n--- Unresolved Terms ---\n")
        for i, r in enumerate(results):
            if not r.resolved_entity_ids:
                f.write(f"{i+1}. ✗ \"{r.doc_ref_raw_text}\"\n")
                # f.write(f"   Reason: {r.linkage_reason}\n")

    print(f"\n--- Pipeline Complete ---")
    print(f"Results saved to {args.output}")
    print(f"Detailed report saved to {args.report}")

if __name__ == "__main__":
    asyncio.run(main())
