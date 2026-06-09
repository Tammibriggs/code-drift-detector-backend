from typing import List, Dict, Any, Optional
from collections import Counter
from app.doc_extraction.extractor import _get_framework
from app.doc_extraction.builtin_filter import is_builtin_reference


def refine_context_references(doc_refs: List[Dict[str, Any]]):
    """
    Deduplicates and normalizes context references (immediate, local, global) 
    for each doc reference based on (name, packageURIs).
    
    Normalization: Strips callable arguments (e.g., "useStream({ ... })" -> "useStream").
    Deduplication: Keeps only unique (name, first_packageURI) pairs across all spheres.
    Hierarchy: Respects the hierarchy (Immediate > Local > Global).
    
    If a reference has a rootParentId, the packageURIs are fetched from the root reference.
    """
    refs_by_id = {ref["_id"]: ref for ref in doc_refs}
    
    for ref in doc_refs:
        ctx = ref.get("context", {})
        if not ctx:
            continue

        # Rule 1: Refs that already carry their own packageURIs are root
        # references and can be resolved directly — no context is needed.
        if ref.get("packageURIs"):
            ref["context"] = {"immediate": [], "local": [], "global": []}
            continue

        # Rule 2: Chain members whose root parent has packageURIs only need
        # the immediate parent link to be resolved — discard local and global
        # to avoid introducing unrelated context noise.
        if ref.get("firstSegment") and ref.get("rootParentId"):
            root_ref = refs_by_id.get(ref["rootParentId"])
            if root_ref and root_ref.get("packageURIs"):
                ref["context"]["local"] = []
                ref["context"]["global"] = []

                # Remove IDs with no corresponding references (removed built-in references nested in a code chain)
                ref["context"]["immediate"] = [cid for cid in ref["context"]["immediate"] if refs_by_id.get(cid)] 
                continue  # Immediate is already set correctly; skip dedup

        ref_raw = ref.get("rawText") or ""
        ref_name = ref_raw.split('(')[0].strip()

        seen_keys = set() # Set of (normalized_name, first_packageURI)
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

                # # Exclude built-in references from context spheres.
                # # Built-ins are removed from the main ref list during extraction,
                # # but can still end up in context via cross-page variable resolution
                # # if a built-in was resolved as a parent on a different page.
                if is_builtin_reference(context_ref):
                    continue

                raw_text = context_ref.get("rawText")
                if not raw_text:
                    continue
                
                # Normalize name: "useStream({ ... })" -> "useStream"
                name = raw_text.split('(')[0].strip()
                if not name:
                    continue
                
                # Exclude context references with the same name as the reference itself to avoid self-reference noise.
                if ref_name and name == ref_name:
                    continue

                # Determine first packageURI for dedup key (use first element of list)
                package_uris = context_ref.get("packageURIs") or []
                
                if not package_uris and context_ref.get("rootParentId"):
                    root_id = context_ref.get("rootParentId")
                    root_ref = refs_by_id.get(root_id)
                    if root_ref:
                        package_uris = root_ref.get("packageURIs") or []
                
                # first_uri = package_uris[0] if package_uris else None
                pkg_uris = tuple(sorted(package_uris or []))
             
                # Deduplicate by (name, first_packageURI)
                dedupe_key = (name, pkg_uris)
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

        # Handle packageURIs inheritance rules
        cand_fw = _get_framework(popular_ref.get("codeBlockTags"))
        if r_source == "code_block" and not r_fw and cand_fw:
            # Generic code block matching specific assignment -> NO packageURIs
            pass
        elif ref.get("extractionSource") == "code_block":
            ref["packageURIs"] = popular_ref.get("packageURIs", [])
            
        resolved_count += 1
        
    return resolved_count


def extract_page_languages(doc_refs: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """
    Extracts all unique code block languages found on each page and attaches them
    to every reference from that page.
    
    Returns:
        A dictionary mapping page_id -> list of languages found on that page.
    """
    # Group languages by page
    page_languages: Dict[str, set[str]] = {}
    
    for ref in doc_refs:
        page_id = str(ref.get("docPageId") or ref.get("filePath") or "")
        if not page_id:
            continue
            
        if page_id not in page_languages:
            page_languages[page_id] = set()
            
        lang = ref.get("codeBlockLanguage")
        if lang:
            page_languages[page_id].add(lang)
    # Attach the languages to the references
    page_languages_lists: Dict[str, List[str]] = {k: list(v) for k, v in page_languages.items()}
    
    for ref in doc_refs:
        page_id = str(ref.get("docPageId") or ref.get("filePath") or "")
        if page_id and page_id in page_languages_lists:
            ref["pageLanguages"] = page_languages_lists[page_id]
            
    return page_languages_lists



def resolve_inline_package_uris(doc_refs: List[Dict[str, Any]]) -> int:
    """
    Inline Package URI Resolution Pass.

    For each inline_code reference (and specific code_block refs) with no packageURIs,
    this first searches the exact same page for any reference that shares the same base name
    and has a non-empty packageURIs list.
    
    If no URIs are found on the same page, it falls back to a global cross-page search,
    but strictly filters out matches whose language does not appear on the target page.

    All unique package URIs found from the matched refs are collected and
    assigned to the target ref.

    Uses a cache keyed by (page_id, base_name, language) to avoid rescanning
    the full doc_refs list for the same name more than once per page context.

    Returns:
        Number of inline refs that were enriched with at least one packageURI.
    """
    # Cache: (page_id, base_name, language) -> frozenset of packageURIs found on that page.
    # A sentinel value of None means "already looked up, nothing found".
    uri_cache: Dict[tuple, Optional[frozenset]] = {}

    # Pre-index all refs by (page_id, base_name) for O(1) lookup instead of repeated scans.
    # (page_id, base_name) -> list of refs that have non-empty packageURIs
    page_name_to_uri_refs: Dict[tuple, List[Dict[str, Any]]] = {}
    # Also index by base_name globally for cross-page fallback
    name_to_uri_refs: Dict[str, List[Dict[str, Any]]] = {}
    
    for ref in doc_refs:
        uris = ref.get("packageURIs") or []
        if not uris:
            continue
        # Normalize base name (strip call args and dot-chain to get the leaf name)
        raw = ref.get("rawText", "")
        base = raw.split("(")[0].strip()
        if not base:
            continue
            
        # Global index
        if base not in name_to_uri_refs:
            name_to_uri_refs[base] = []
        name_to_uri_refs[base].append(ref)
        
        # Same-page index
        page_id = str(ref.get("docPageId") or ref.get("filePath") or "")
        key = (page_id, base)
        if key not in page_name_to_uri_refs:
            page_name_to_uri_refs[key] = []
        page_name_to_uri_refs[key].append(ref)

    enriched_count = 0

    for ref in doc_refs:
        # Enrich inline_code refs, specific code_block refs (type_like, or standalone callables),
        # and same-segment code_block refs (where firstSegment equals rawText).
        source = ref.get("extractionSource")
        kind = ref.get("probableKind")
        first_seg = ref.get("firstSegment")
        raw = ref.get("rawText", "")
        
        is_inline = (source == "inline_code")
        is_type_like_code_block = (source == "code_block" and kind == "type_like")
        is_standalone_callable_code_block = (source == "code_block" and kind == "callable" and not first_seg)
        is_same_seg_code_block = (source == "code_block" and first_seg and first_seg == raw)
        
        if not (is_inline or is_type_like_code_block or is_standalone_callable_code_block or is_same_seg_code_block):
            continue
        if ref.get("packageURIs"):
            continue

        base = raw.split("(")[0].strip()
        if not base:
            continue

        # Determine if we should allow global cross-page fallback search.
        # Highly generic single-segment code block references (e.g. 'z') should only resolve 
        # to imports/references on the same page to avoid global variable name collisions.
        allow_fallback = not is_same_seg_code_block

        # Check cache first (cache_key must include allow_fallback to avoid cache pollution
        # between restricted same-page lookups and fallback-allowed global lookups).
        page_id = str(ref.get("docPageId") or ref.get("filePath") or "")
        lang = ref.get("codeBlockLanguage")
        page_langs = ref.get("pageLanguages") or []
        cache_key = (page_id, base, lang, allow_fallback)

        if cache_key in uri_cache:
            cached = uri_cache[cache_key]
            if cached:
                ref["packageURIs"] = list(cached)
                enriched_count += 1
            continue

        # Look up matching refs on the exact same page
        matching_refs = page_name_to_uri_refs.get((page_id, base), [])

        # Collect all unique URIs from matching refs
        all_uris: set[str] = set()
        for match_ref in matching_refs:
            # If the target ref has a language, only inherit from refs with the same language
            if lang:
                match_lang = match_ref.get("codeBlockLanguage")
                if not match_lang or match_lang.lower() != lang.lower():
                    continue

            for uri in (match_ref.get("packageURIs") or []):
                if uri:
                    all_uris.add(uri)
                    
        # FALLBACK: If no URIs found on the same page, try cross-page if fallback is allowed.
        if not all_uris and allow_fallback:
            cross_page_refs = name_to_uri_refs.get(base, [])
            for match_ref in cross_page_refs:
                match_lang = match_ref.get("codeBlockLanguage")
                
                # If target ref has a strict language constraint, enforce it
                if lang:
                    if not match_lang or match_lang.lower() != lang.lower():
                        continue
                # If target ref has no language (e.g. inline_code) but its page has languages,
                # restrict to matching references whose language is present on the page.
                elif page_langs and match_lang:
                    if match_lang.lower() not in (l.lower() for l in page_langs):
                        continue

                for uri in (match_ref.get("packageURIs") or []):
                    if uri:
                        all_uris.add(uri)

        if all_uris:
            frozen = frozenset(all_uris)
            uri_cache[cache_key] = frozen
            ref["packageURIs"] = list(frozen)
            enriched_count += 1
        else:
            uri_cache[cache_key] = None

    return enriched_count


def filter_external_package_references(doc_refs: List[Dict[str, Any]], entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Eliminates all doc references whose packageURIs or rootParent's packageURIs
    are not among the code entities' package URIs.
    
    If a reference (and its root parent) does not specify any packageURIs, it is kept.
    Otherwise, at least one of the specified packageURIs must match a packageURI
    found in the code entities.
    """
    project_package_uris = set({e.get("packageURI") for e in entities if e.get("packageURI")})
    
    if not project_package_uris:
        # If the project itself has no package URIs, we don't filter out references based on package URIs
        return doc_refs

    # Map refs by ID to look up root parents
    refs_by_id = {ref["_id"]: ref for ref in doc_refs if "_id" in ref}
    
    def get_segments(pkg: str) -> List[str]:
        p = pkg.lower().replace("@", "")
        for char in ('/', '.'):
            p = p.replace(char, ' ')
        return [s for s in p.split() if s]

    def matches_project_package(pkg_uri: str) -> bool:
        if not pkg_uri:
            return False
        ref_segs = get_segments(pkg_uri)
        if not ref_segs:
            return False
        for proj_pkg in project_package_uris:
            proj_segs = get_segments(proj_pkg)
            if not proj_segs:
                continue
            min_len = min(len(ref_segs), len(proj_segs))
            if ref_segs[:min_len] == proj_segs[:min_len]:
                return True
        return False

    keep_refs = []
    eliminated_ids = set()

    for ref in doc_refs:
        # Get direct package URIs
        pkg_uris = ref.get("packageURIs") or []
        
        # If empty, fall back to root parent's package URIs
        if not pkg_uris and ref.get("rootParentId"):
            root_parent = refs_by_id.get(ref["rootParentId"])
            if root_parent:
                pkg_uris = root_parent.get("packageURIs") or []
        
        # If still empty, we keep it (neutral/unconstrained)
        if not pkg_uris:
            keep_refs.append(ref)
            continue
            
        # Check if any package URI matches
        has_match = False
        for uri in pkg_uris:
            if matches_project_package(uri):
                has_match = True
                break
                
        if has_match:
            keep_refs.append(ref)
        else:
            eliminated_ids.add(ref["_id"])

    # Clean up eliminated IDs from context spheres of the remaining refs
    if eliminated_ids:
        for ref in keep_refs:
            ctx = ref.get("context", {})
            for key in ["immediate", "local", "global"]:
                if key in ctx:
                    ctx[key] = [cid for cid in ctx[key] if cid not in eliminated_ids]
                    
    return keep_refs

