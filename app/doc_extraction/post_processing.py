from typing import List, Dict, Any
from collections import Counter
from app.doc_extraction.extractor import _get_framework

def refine_context_references(doc_refs: List[Dict[str, Any]]):
    """
    Deduplicates and normalizes context references (immediate, local, global) 
    for each doc reference based on (name, packageURI).
    
    Normalization: Strips callable arguments (e.g., "useStream({ ... })" -> "useStream").
    Deduplication: Keeps only unique (name, packageURI) pairs across all spheres.
    Hierarchy: Respects the hierarchy (Immediate > Local > Global).
    
    If a reference has a rootParentId, the packageURI is fetched from the root reference.
    """
    refs_by_id = {ref["_id"]: ref for ref in doc_refs}
    
    for ref in doc_refs:
        ctx = ref.get("context", {})
        if not ctx:
            continue
            
        seen_keys = set() # Set of (normalized_name, packageURI)
        new_ctx = {
            "immediate": [],
            "local": [],
            "global": []
        }
        
        for sphere_key in ["immediate", "local", "global"]:
            sphere_ids = ctx.get(sphere_key, [])
            for cid in sphere_ids:
                context_ref = refs_by_id.get(cid)
                if not context_ref:
                    continue
                
                raw_text = context_ref.get("rawText")
                if not raw_text:
                    continue
                
                # Normalize name: "useStream({ ... })" -> "useStream"
                name = raw_text.split('(')[0].strip()
                if not name:
                    continue
                
                # Determine packageURI
                package_uri = context_ref.get("packageURI")
                if not package_uri and context_ref.get("rootParentId"):
                    root_id = context_ref.get("rootParentId")
                    root_ref = refs_by_id.get(root_id)
                    if root_ref:
                        package_uri = root_ref.get("packageURI")
                
                # Deduplicate by (name, packageURI)
                dedupe_key = (name, package_uri)
                if dedupe_key not in seen_keys:
                    seen_keys.add(dedupe_key)
                    new_ctx[sphere_key].append(cid)
       
        
        # Update the original context with deduplicated IDs
        ref["context"] = new_ctx


def resolve_cross_page_variables(doc_refs: List[Dict[str, Any]]) -> int:
    """
    Cross-page Variable Resolution Pass
    Runs after all doc refs are collected across all pages.
    Finds unresolved firstSegment refs that have no matching
    variableName assignment on their own page, then searches globally
    for the most popular variableName match to resolve them.
    Includes Framework-Aware Candidate Scoring.
    """
    # Build a global index: variableName -> list of candidate refs that define it
    global_var_index: Dict[str, List[Dict[str, Any]]] = {}
    for ref in doc_refs:
        var_str = ref.get("variableName") or ""
        if not var_str:
            continue
        varnames = [v.strip() for v in var_str.split(",") if v.strip()]
        for vn in varnames:
            if vn not in global_var_index:
                global_var_index[vn] = []
            global_var_index[vn].append(ref)

    # Build per-page index: file_path/docPageId -> set of variableNames defined on that page
    page_var_index: Dict[str, set[str]] = {}
    for ref in doc_refs:
        # handle both script and orchestrator cases (filePath vs docPageId)
        page_id = str(ref.get("filePath") or ref.get("docPageId") or "")
        var_str = ref.get("variableName") or ""
        if not var_str:
            continue
        if page_id not in page_var_index:
            page_var_index[page_id] = set()
        for vn in (v.strip() for v in var_str.split(",") if v.strip()):
            page_var_index[page_id].add(vn)

    resolved_count = 0
    for ref in doc_refs:
        # Only consider unknown/lowercase first segments in chains
        if ref.get("probableKind") != "unknown":
            continue
        if ref.get("parent") is not None:
            continue
        first_seg = ref.get("firstSegment") or ref.get("rawText")
        if not first_seg or not first_seg[0].islower():
            continue

        # Check if this firstSegment is already resolved on the same page
        page_id = str(ref.get("filePath") or ref.get("docPageId") or "")
        if first_seg in (page_var_index.get(page_id) or set()):
            continue  # Already resolved locally by extractor

        ref_lang = ref.get("codeBlockLanguage")
        r_fw = _get_framework(ref.get("codeBlockTags"))
        r_source = ref.get("extractionSource")

        # Search globally for variableName match
        candidates_global = global_var_index.get(first_seg, [])
        if not candidates_global:
            continue

        # Filter by language
        if ref_lang:
            filtered_cands = []
            for cand in candidates_global:
                cand_lang = cand.get("codeBlockLanguage")
                if cand_lang and cand_lang != ref_lang:
                    continue
                filtered_cands.append(cand)
            candidates_global = filtered_cands
            
        if not candidates_global:
            continue

        # Apply Framework-Aware Scoring logic
        best_cands = []
        best_score = -1
        
        for cand in candidates_global:
            cand_fw = _get_framework(cand.get("codeBlockTags"))
            
            # Scoring logic
            score = 0
            if r_fw and cand_fw:
                if r_fw == cand_fw:
                    score = 3 # Exact framework match
                else:
                    continue # Conflict: different frameworks
            elif r_fw and not cand_fw:
                score = 2 # Specific usage matches generic assignment
            elif not r_fw and cand_fw:
                # Generic usage matches specific assignment
                score = 1
            else:
                score = 2 # Both generic

            if score > best_score:
                best_score = score
                best_cands = [cand]
            elif score == best_score:
                best_cands.append(cand)
                
        if not best_cands:
            continue

        # Pick the most popular among best_cands
        pop_counter: Counter[tuple] = Counter()
        for cand in best_cands:
            key = (cand.get("rawText", ""), bool(cand.get("isDestructured")))
            pop_counter[key] += 1

        (popular_raw, is_destructured), _ = pop_counter.most_common(1)[0]
        # Find the actual ref object for that popular match
        popular_ref = next(
            (c for c in best_cands
             if c.get("rawText") == popular_raw
             and bool(c.get("isDestructured")) == is_destructured),
            None
        )
        if not popular_ref:
            continue

        resolved_parent = None
        if is_destructured:
            # Destructured: don't change rawText, only update parent
            resolved_parent = popular_ref["_id"]
        else:
            # Non-destructured: update rawText and parent
            ref["rawText"] = popular_raw
            ref["probableKind"] = popular_ref.get("probableKind", ref["probableKind"])
            resolved_parent = popular_ref["parent"]

        if resolved_parent:
            ref["parent"] = resolved_parent
            ref['context']['immediate'].append(resolved_parent)

        # Handle packageURI inheritance rules
        cand_fw = _get_framework(popular_ref.get("codeBlockTags"))
        if r_source == "code_block" and not r_fw and cand_fw:
            # Generic code block matching specific assignment -> NO packageURI
            pass
        elif ref.get("extractionSource") == "code_block":
            ref["packageURI"] = popular_ref.get("packageURI")
            
        resolved_count += 1
        
    return resolved_count
