from typing import OrderedDict
from app.constants import CUSTOM_FRAMEWORK_EXTENSIONS
import tree_sitter_languages
from app.reconciliation.candidate_finder import CandidateFinder
from app.reconciliation.filters.context import find_activating_context_ids
from app.reconciliation.entity_indices import EntityIndices, build_entity_indices, build_cid_to_context_entities
from typing import List, Dict, Any, Optional
from collections import Counter
from app.doc_extraction.extractor import _get_framework
from app.doc_extraction.builtin_filter import is_builtin_reference
from app.reconciliation.filters.llm_fallback import llm_resolve_parameter_parents_batch_async
from app.doc_extraction.extractor import FENCED_BLOCK_RE
from app.constants import SUPPORTED_LANGUAGES
import os
import logging
from collections import defaultdict
from rich import print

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

    def page_key(ref: Dict[str, Any]) -> Any:
        return ref.get("docPageId") or ref.get("filePath")

    code_block_child_context: dict[tuple, list] = {}
    for ref in doc_refs:
        parent_id = ref.get("parent")
        if ref.get("parent") and ref.get("rawText") and refs_by_id.get(parent_id):
            name = ref["rawText"].split("(")[0].strip().lower()
            code_block_child_context.setdefault((name, page_key(ref)), []).append(parent_id)
    
    for ref in doc_refs:
        ctx = ref.get("context", {})
        if not ctx:
            continue
        ref_raw = ref.get("rawText") or ""
        ref_name = ref_raw.split('(')[0].strip()

        if (ref.get("extractionSource") == "inline_code" 
            and ref.get("probableKind") in ("unknown", "callable") 
            and not ref.get('parent')
            and not ref.get("packageURIs")
            ):
                ref_accumulated_context = list(set(code_block_child_context.get((ref_name.lower(), page_key(ref)), [])))
                target_idx = ref.get('extractionIndex', 0)
                id_to_index = {id: refs_by_id.get(id).get("extractionIndex") for id in ref_accumulated_context if refs_by_id.get(id)}
                ref_accumulated_context.sort(key=lambda tid: abs(id_to_index[tid] - target_idx))
                ctx["immediate"] = ref_accumulated_context
                ctx["local"] = []
                ctx["global"] = []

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

        # Rule 3: If the reference has a callback parameter scope, discard local and global
        # context to avoid incorrect context filter resolution with unrelated entities on the page.
        root_parent = refs_by_id.get(ref.get("rootParentId")) if ref.get("rootParentId") else None
        has_cb_param_scope = (
            (
                ref.get("callbackParamScope")
                and ref.get('probableKind') != "type_like"
            )
            or (
                root_parent
                and root_parent.get("callbackParamScope")
                and root_parent.get('probableKind') != "type_like"
            )
        )
        if has_cb_param_scope:
            # Filter local and global contexts to only preserve references that are type-like (e.g., classes, interfaces, etc.)
            ctx["local"] = [
                cid for cid in ctx.get("local", [])
                if refs_by_id.get(cid) and refs_by_id[cid].get("probableKind") == "type_like"
            ]
            ctx["global"] = [
                cid for cid in ctx.get("global", [])
                if refs_by_id.get(cid) and refs_by_id[cid].get("probableKind") == "type_like"
            ]

        # Rule 4: Restrict context for inline references with no parent and no packageURIs,
        # or code block references whose parent is a first segment unknown variable in a code block.
        # For these references, we only retain:
        # - type_like references
        # - callables with packageURIs
        # - code chain references that are the last segment in the chain and where their rootParent has packageURIs
        is_pruning_target = False
        if (
            ref.get("extractionSource") == "inline_code"
            and not ref.get("parent")
            and not ref.get("packageURIs")
        ):
            is_pruning_target = True
        elif ref.get("extractionSource") == "code_block" and ref.get("rawText") == ref.get("firstSegment") and ref.get("probableKind") == "unknown" :
            is_pruning_target = True
        elif ref.get("extractionSource") == "code_block" and ref.get("parent"):
            parent_ref = refs_by_id.get(ref.get("parent"))
            if parent_ref:
                is_parent_match = (
                    parent_ref.get("rawText") == parent_ref.get("firstSegment")
                    and parent_ref.get("probableKind") == "unknown"
                    and parent_ref.get("extractionSource") == "code_block"
                )
                if is_parent_match:
                    is_pruning_target = True

        if is_pruning_target:
            def _should_retain(cid: str) -> bool:
                c_ref = refs_by_id.get(cid)
                if not c_ref:
                    return False
                kind = c_ref.get("probableKind")
                # if kind == "type_like":
                #     return True
                if (kind == "callable" or kind == "type_like") and c_ref.get("packageURIs"):
                    return True
                if c_ref.get("rootParentId"):
                    c_root_parent = refs_by_id.get(c_ref.get("rootParentId")) if c_ref.get("rootParentId") else None
                    has_callback_param_scope = (
                        (
                            c_ref.get("callbackParamScope")
                        )
                        or (
                            c_root_parent
                            and c_root_parent.get("callbackParamScope")
                        )
                    )

                    return not has_callback_param_scope
                return False

            ctx["local"] = [cid for cid in ctx.get("local", []) if _should_retain(cid)]
            ctx["global"] = [cid for cid in ctx.get("global", []) if _should_retain(cid)]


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
        if ref.get('extractionSource') == 'code_block':
            continue
        # Only consider unknown/lowercase first segments in chains
        if ref.get("probableKind") != "unknown":
            continue
        if ref.get("parent") is not None:
            continue
        first_seg = ref.get("firstSegment")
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
            ref['isVariableResolved'] = True  

        if resolved_parent:
            ref["parent"] = resolved_parent
            if ref.get('probableKind') == 'unknown':
                    ref["probableKind"] = 'property'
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
            
        # Compile languages ONLY from actual code blocks, excluding container-based
        # language enrichments on inline references, to prevent pageLanguages from
        # being polluted by inline references.
        lang = ref.get("codeBlockLanguage")
        if lang and ref.get("extractionSource") == "code_block":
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
        
        is_inline = (source == "inline_code" and not ref.get("parent"))
        is_type_like_code_block = (source == "code_block" and kind == "type_like")
        is_standalone_callable_code_block = (source == "code_block" and kind == "callable" and not ref.get("parent")) 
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
        target_tags = ref.get("codeBlockTags") or []
        target_tag = target_tags[0].lower() if target_tags and set(target_tags) & CUSTOM_FRAMEWORK_EXTENSIONS else None

        cache_key = (
            page_id,
            base,
            target_tag,
            lang,
            allow_fallback,
        )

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
       
        # PASS 1: match by first code block tag
        if target_tag:
            for match_ref in matching_refs:
                # if base == 'useStream' and ref.get('lineStart') == 379:
                #     print(match_ref)
                uris = match_ref.get("packageURIs") or []
                if not uris:
                    continue
                

                match_tags = match_ref.get("codeBlockTags") or []
                match_tag = match_tags[0].lower() if match_tags else None

                if match_tag != target_tag:
                    continue

                all_uris.update(uri for uri in uris if uri)

        # PASS 2: if nothing found, match by language
        if not all_uris:
            for match_ref in matching_refs:
                uris = match_ref.get("packageURIs") or []
                if not uris:
                    continue

                if lang:
                    match_lang = match_ref.get("codeBlockLanguage")
                    if not match_lang or match_lang.lower() != lang.lower():
                        continue

                all_uris.update(uri for uri in uris if uri)
                    
        # FALLBACK: If no URIs found on the same page, try cross-page if fallback is allowed.
        if not all_uris and allow_fallback:
            cross_page_refs = name_to_uri_refs.get(base, [])
            for match_ref in cross_page_refs:
                match_lang = match_ref.get("codeBlockLanguage")
                
                if not match_ref.get("packageURIs"):
                    continue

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

def reverse_no_package_type_labels(
    doc_refs: List[Dict[str, Any]],
    entities: list[dict],
    entity_indices: EntityIndices | None = None,
):
    # Reuse a shared CandidateFinder when provided; build one locally as fallback
    finder = entity_indices.finder if entity_indices is not None else CandidateFinder(entities)

    for ref in doc_refs:
        raw_text = ref.get("rawText", "")
        probable_kind = ref.get("probableKind")
        extraction_source = ref.get('extractionSource')
        code_block_language = ref.get("codeBlockLanguage")
        page_languages = ref.get("pageLanguages") or []
        package_uris = ref.get("packageURIs") or []
        
        if (
                ref.get("firstSegment")
                and probable_kind == "type_like"
                and (ref.get('functionParamScope') or ref.get('callbackParamScope'))
                and extraction_source == "code_block"
            ):
            if not ref.get('packageURIs'):
                candidates = finder.find_candidates(
                    raw_text, 
                    extraction_source,
                    code_block_language=code_block_language, 
                    package_uris=package_uris,
                    page_languages=page_languages,
                    line_start=ref.get("lineStart", 0),
                    probable_kind=probable_kind,
                )

                if len(candidates) > 1:
                    ref['typeAnnotation'] = raw_text 
                    ref['rawText'] = ref.get("firstSegment")
                    ref['probableKind'] = 'unknown'
    
    return doc_refs

def prune_unsubstantiated_inline_references(doc_refs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Prunes inline-code references (extractionSource == "inline_code") that
    cannot be grounded to anything real. A reference is eliminated only if
    ALL of the following hold:
      - probableKind is "unknown" — not already identified as a real
        function/class/type/member.
      - It carries no packageURIs of its own, nor does its root parent.
        Package-URI assignment runs uniformly across code_block and
        inline_code sources, so a real function/class/type would already
        have one regardless of where it was mentioned.
      - Its name doesn't match the name of any child reference extracted
        from an actual code block on the SAME PAGE. A real member
        would already have shown up as someone's child in a code block
        on that page.

    Matching for the third condition is case-insensitive and has no
    ordering requirement — the code-block occurrence can appear before or
    after the inline mention on the page, it only needs to exist.

    Pruning is scoped per-page: a reference's eligibility for elimination,
    and the cascade to its descendants, only considers other references
    that share its page key (docPageId, falling back to filePath). This
    also bounds context-sphere scrubbing to ids actually eliminated on
    that same page.

    Elimination cascades to descendants via rootParentId, and pruned IDs
    are scrubbed from the context spheres of all remaining references —
    same pattern as prune_ungrounded_references.
    """

    def page_key(ref: Dict[str, Any]) -> Any:
        return ref.get("docPageId") or ref.get("filePath")

    # Group refs by page, preserving original relative order within each page.
    pages: OrderedDict[Any, list] = OrderedDict()
    for ref in doc_refs:
        pages.setdefault(page_key(ref), []).append(ref)

    final_keep_refs: list[dict] = []

    for _, page_refs in pages.items():
        refs_by_id = {ref["_id"]: ref for ref in page_refs if "_id" in ref}

        # Names of every child reference extracted from a real code block,
        # on this page only. Lowercased for case-insensitive matching.
        code_block_child_names: set[str] = {
            ref["rawText"].split("(")[0].strip().lower()
            for ref in page_refs
            if ref.get("parent")
            and refs_by_id.get(ref.get("parent"))
            and refs_by_id.get(ref.get("parent")).get('probableKind') != 'unknown'
            # and ref.get("extractionSf ref.get("pareource") == "code_block"
            and ref.get("rawText")
        }

        eliminated_ids: set[str] = set()
        keep_refs: list[dict] = []

        for ref in page_refs:
            if ref.get("extractionSource") != "inline_code" or ref.get("probableKind") != "unknown":
                keep_refs.append(ref)
                continue

            pkg_uris = ref.get("packageURIs") or []
            if not pkg_uris and ref.get("rootParentId"):
                root_parent = refs_by_id.get(ref["rootParentId"])
                if root_parent:
                    pkg_uris = root_parent.get("packageURIs") or []

            if pkg_uris:
                keep_refs.append(ref)
                continue

            name = (ref.get("rawText").split("(")[0].strip() or "").lower()
            if name and name in code_block_child_names:
                keep_refs.append(ref)
                continue

            eliminated_ids.add(ref["_id"])

        # Cascade to descendants within this page. rootParentId is the
        # ultimate root of the chain, so this catches a pruned subtree in
        # one pass regardless of depth.
        page_final_keep: list[dict] = []
        for ref in keep_refs:
            root_parent_id = ref.get("rootParentId")
            if root_parent_id and root_parent_id in eliminated_ids:
                eliminated_ids.add(ref["_id"])
            else:
                page_final_keep.append(ref)

        if eliminated_ids:
            for ref in page_final_keep:
                ctx = ref.get("context", {})
                for key in ("immediate", "local", "global"):
                    if key in ctx:
                        ctx[key] = [cid for cid in ctx[key] if cid not in eliminated_ids]

        final_keep_refs.extend(page_final_keep)

    return final_keep_refs

def prune_ungrounded_references(doc_refs: List[Dict[str, Any]], entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Prunes doc references that can't be grounded to the project being documented:
      - References whose packageURIs (or root parent's packageURIs) don't match
        any of the project's own code entities — i.e. external/unrelated packages.
      - Bare, unresolved callable references with no package at all.
      - Callback parameter references whose enclosing call was itself pruned
        for one of the above reasons.

    If a reference (and its root parent) specifies no packageURIs at all, it is
    kept by default — absence of a package isn't on its own evidence of being
    external, just unresolved.

    Elimination cascades to descendants via rootParentId, and pruned IDs are
    scrubbed from the context spheres of all remaining references.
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
        functions_without_pkg =  (ref.get('probableKind') == 'callable' 
                    and ref.get('extractionSource') == 'code_block' 
                    and not ref.get('firstSegment') and not pkg_uris)
        
        # If empty, fall back to root parent's package URIs
        if not pkg_uris and ref.get("rootParentId"):
            root_parent = refs_by_id.get(ref["rootParentId"])
            if root_parent:
                pkg_uris = root_parent.get("packageURIs") or []
        
        # If still empty, we keep it (neutral/unconstrained)
        if not pkg_uris:
            if functions_without_pkg:
                eliminated_ids.add(ref["_id"])
            else:
                keep_refs.append(ref)
                continue

        # if not pkg_uris:
        #     if ref.get('probableKind') == 'type_like' or functions_without_pkg:
        #         eliminated_ids.add(ref["_id"])
        #     else:
        #         keep_refs.append(ref)
        #         continue
            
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

    # Collect external package function references that were eliminated
    # matching them by page/file path, name, and code block tags.
    eliminated_external_funcs = set()
    for r in doc_refs:
        if r.get("_id") in eliminated_ids:
            r_name = r.get("rawText", "").split("(")[0].strip()
            if r_name:
                r_page = r.get("docPageId") or r.get("filePath")
                r_tags = tuple(r.get("codeBlockTags") or [])
                eliminated_external_funcs.add((r_page, r_name, r_tags))

    # Identify callback parameter references whose enclosing callName matches
    # an eliminated external package function reference on the same page/code block.
    callback_eliminated_ids = set()
    for ref in keep_refs:
        cb_scope = ref.get("callbackParamScope")
        if cb_scope:
            call_name = cb_scope.get("callName")
            if call_name:
                ref_page = ref.get("docPageId") or ref.get("filePath")
                ref_tags = tuple(ref.get("codeBlockTags") or [])
                if (ref_page, call_name, ref_tags) in eliminated_external_funcs:
                    callback_eliminated_ids.add(ref["_id"])

    # Add callback eliminated IDs to eliminated_ids so they and their children are filtered
    eliminated_ids.update(callback_eliminated_ids)

    # Remove children of eliminated IDs (references whose rootParentId is in eliminated_ids)
    # to maintain consistency in reference chains.
    final_keep_refs = []
    for ref in keep_refs:
        if ref.get("_id") in callback_eliminated_ids:
            continue
        root_parent_id = ref.get("rootParentId")
        if root_parent_id and root_parent_id in eliminated_ids:
            eliminated_ids.add(ref["_id"])
        else:
            final_keep_refs.append(ref)

    # Clean up eliminated IDs from context spheres of the remaining refs
    if eliminated_ids:
        for ref in final_keep_refs:
            ctx = ref.get("context", {})
            for key in ["immediate", "local", "global"]:
                if key in ctx:
                    ctx[key] = [cid for cid in ctx[key] if cid not in eliminated_ids]
                    
    return final_keep_refs

def get_source_line(content: str, line_num: int | None, max_len: int = 200) -> str | None:
    """Return the raw source text of a 1-indexed line number, stripped and
    capped in case of unusually long lines (minified code, long JSX)."""
    if not line_num or line_num < 1:
        return None
    lines = content.splitlines()
    if line_num > len(lines):
        return None
    line = lines[line_num - 1].strip()
    return line if len(line) <= max_len else line[:max_len] + "…"


def build_resolution_chain(cand_ref: dict, refs_by_id: dict) -> str:
    """Walk the parent chain from this candidate up to its root,
    returning a readable 'root → ... → candidate' string.
    Guards against cycles in the parent graph."""
    chain_parts = []
    visited: set[str] = set()
    current = cand_ref
    while current is not None:
        cid = current.get("_id")
        if cid in visited:
            break  # cycle guard
        visited.add(cid)
        chain_parts.append(current.get("rawText", "?"))
        parent_id = current.get("parent")
        current = refs_by_id.get(parent_id) if parent_id else None
    return " → ".join(reversed(chain_parts))


def get_usage_properties(target_id: str, children_by_parent_id: dict, max_props: int = 10) -> list[str]:
    """Distinct property names accessed directly on this target,
    first-seen order, capped to avoid prompt bloat."""
    seen = set()
    props = []
    for child in children_by_parent_id.get(target_id, []):
        name = child.get("rawText")
        if not name or name in seen:
            continue
        seen.add(name)
        props.append(name)
        if len(props) >= max_props:
            break
    return props
    
def _apply_resolved_mapping(
    resolved_mapping: dict[str, int],
    unique_candidates: list[dict],
    refs_by_id: dict[str, dict],
    children_by_parent_id: dict[str, list],
    page_refs: list[dict],
    pre_resolved_param_ids: set[str] | None = None,
) -> int:
    """Apply a param_id → candidate_index mapping to repoint children.
    
    For each resolved parameter, every child reference is redirected directly
    to the resolved candidate (collapsing param -> child into candidate -> child),
    stale param IDs are swapped out of immediate contexts, and rootParentId is
    propagated to all descendants.
    
    If pre_resolved_param_ids is provided, param_ids in that set are skipped
    (they were already resolved by an earlier heuristic step).
    
    Returns the count of parameters whose children were successfully repointed.
    """
    # Build immediate-context leak index for this page:
    # inline_code/unknown/no-packageURIs refs whose "immediate" context still
    # references a target parameter ID. These need the stale ID swapped out.
    immediate_leak_refs_by_param_id: dict[str, list] = defaultdict(list)
    for ref in page_refs:
        if (
            ref.get("extractionSource") == "inline_code"
            and ref.get("probableKind") == "unknown"
            and not ref.get("packageURIs")
        ):
            for cid in ref.get("context", {}).get("immediate", []):
                immediate_leak_refs_by_param_id[cid].append(ref)

    # Build a children index for O(1) descendant lookup during propagation
    children_map: dict[str, list] = defaultdict(list)
    for ref in page_refs:
        if ref.get("parent"):
            children_map[ref["parent"]].append(ref)

    resolved_count = 0
    for param_id, cand_idx in resolved_mapping.items():
        # Skip params already handled by the heuristic step
        if pre_resolved_param_ids and param_id in pre_resolved_param_ids:
            continue

        if cand_idx < 0 or cand_idx >= len(unique_candidates):
            continue
        candidate = unique_candidates[cand_idx]
        cand_ref = refs_by_id.get(candidate["_id"])
        if not cand_ref:
            continue

        # Swap/remove stale param_id from any leaked "immediate" contexts on this page
        for leak_ref in immediate_leak_refs_by_param_id.get(param_id, []):
            immediate_ids = leak_ref["context"]["immediate"]
            if cand_ref["_id"] in immediate_ids:
                immediate_ids[:] = [cid for cid in immediate_ids if cid != param_id]
            else:
                immediate_ids[:] = [
                    cand_ref["_id"] if cid == param_id else cid
                    for cid in immediate_ids
                ]

        children_of_param = children_by_parent_id.get(param_id, [])
        if not children_of_param:
            continue

        new_root_parent_id = cand_ref.get("rootParentId") or cand_ref["_id"]

        for child_ref in children_of_param:
            # Re-point this child directly to the candidate, skipping the parameter
            # entirely (no duplicate candidate->param->child path)
            child_ref["parent"] = cand_ref["_id"]
            child_ref['context']['immediate'] = [cand_ref["_id"]]
            child_ref['context']['local'] = []
            child_ref['context']['global'] = []
            child_ref["rootParentId"] = new_root_parent_id

            # Propagate updated rootParentId to this child's own descendants.
            # visited guards against cycles in the parent graph.
            visited: set[str] = set()
            to_update = [child_ref["_id"]]
            while to_update:
                curr_id = to_update.pop()
                if curr_id in visited:
                    continue
                visited.add(curr_id)
                for descendant in children_map[curr_id]:
                    descendant["rootParentId"] = new_root_parent_id
                    to_update.append(descendant["_id"])

        resolved_count += 1

    return resolved_count


def resolve_single_activation_parameters(
    doc_refs: List[Dict[str, Any]],
    entity_indices: EntityIndices,
    cid_to_context_entities: dict[str, list[dict]],
) -> tuple[int, set[str]]:
    """Heuristic step: resolve target parameters with an unambiguous activating context.
    
    Unlike resolve_parameter_parents_with_llm, this step:
    - Requires no LLM call — uses the context filter activation directly
    - Has no page-level threshold (processes all pages regardless of child count)
    - Resolves targets in two unambiguous cases:
        1. Exactly one activating context ID (single-activation)
        2. Multiple activating context IDs that all produce the same candidate set
           (all-agree case — multiple contexts converge on the same answer)
      In both cases the target is resolved to the first activating context ID.
    
    Returns:
        (resolved_count, pre_resolved_param_ids) where pre_resolved_param_ids is
        the set of param_ids that were resolved here, so the LLM step can include
        them as signal without re-applying their mapping.
    """
    logger = logging.getLogger(__name__)

    # Map all references by ID and group by page
    refs_by_id = {ref["_id"]: ref for ref in doc_refs if "_id" in ref}
    children_by_parent_id: dict[str, list] = defaultdict(list)
    for ref in doc_refs:
        if ref.get("parent"):
            children_by_parent_id[ref["parent"]].append(ref)

    refs_by_page: dict[str, list] = {}
    for ref in doc_refs:
        # Support both run_pipeline (filePath) and orchestrator (docPageId) contexts
        path = ref.get("filePath") or str(ref.get("docPageId") or "")
        if path:
            refs_by_page.setdefault(path, []).append(ref)

    # Target condition: child whose parent is an unknown local parameter/variable
    def is_target_child(ref: dict) -> bool:
        parent_id = ref.get("parent")
        if not parent_id:
            return False
        p_ref = refs_by_id.get(parent_id)
        root_parent = refs_by_id.get(ref.get("rootParentId"))
        has_callback_param_scope = (
            ref.get("callbackParamScope")
            or (root_parent and root_parent.get("callbackParamScope"))
        )
        return (
            p_ref is not None
            and p_ref.get("rawText") == p_ref.get("firstSegment")
            and p_ref.get("probableKind") == "unknown"
            and p_ref.get("extractionSource") == "code_block"
        ) and not has_callback_param_scope

    total_resolved = 0
    pre_resolved_param_ids: set[str] = set()

    for file_path, page_refs in refs_by_page.items():
        matching_children = [r for r in page_refs if is_target_child(r)]
        if not matching_children:
            continue

        target_param_ids = [r["parent"] for r in matching_children]
        target_params = [refs_by_id[pid] for pid in target_param_ids if pid in refs_by_id]
        if not target_params:
            continue

        # --- Pre-computation pass ---
        # Compute activating context data for every target param on this page upfront.
        # This lets Case 3 aggregate sibling data without a second scan.
        # activating_data[param_id] = (union_activating, candidates_by_activating_cid)
        activating_data: dict[str, tuple[set[str], dict[str, frozenset]]] = {}
        for tp in target_params:
            param_id = tp["_id"]
            direct_children = [r for r in matching_children if r.get("parent") == param_id]

            cands_by_cid: dict[str, frozenset] = {}
            union_act: set[str] = set()
            for child in direct_children:
                child_candidates = entity_indices.finder.find_candidates(
                    child["rawText"],
                    child.get("extractionSource", ""),
                    code_block_language=child.get("codeBlockLanguage"),
                    package_uris=child.get("packageURIs") or [],
                    page_languages=child.get("pageLanguages") or [],
                    line_start=child.get("lineStart", 0),
                    probable_kind=child.get("probableKind"),
                    ref_parent=refs_by_id.get(child.get("parent")),
                )
                if not child_candidates:
                    continue
                # activating maps cid -> frozenset of entity_ids matched by the context filter
                activating = find_activating_context_ids(
                    child_candidates,
                    child,
                    refs_by_id,
                    entity_indices.all_entities_map,
                    cid_to_context_entities=cid_to_context_entities,
                    class_to_descendants=entity_indices.class_to_descendants,
                )
                for cid, matched_ids in activating.items():
                    existing = cands_by_cid.get(cid)
                    cands_by_cid[cid] = existing | matched_ids if existing is not None else matched_ids
                union_act |= activating.keys()

            activating_data[param_id] = (union_act, cands_by_cid)

        def _is_sibling_param(ref: dict, tp: dict) -> bool:
            """Return True if ref is another usage of the same parameter as tp
            in the same function body — using the same matching logic as the
            propagation block below."""
            if not ref.get("functionParamScope") or not tp.get("functionParamScope"):
                return False
            ref_id = ref.get("_id")
            param_id = tp.get("_id")
            if ref_id == param_id:
                return False
            return (
                ref.get("codeBlockTags") == tp.get("codeBlockTags")
                and ref.get("rawText") == tp.get("rawText")
                and ref.get("functionParamScope", {}).get("functionName")
                    == tp.get("functionParamScope", {}).get("functionName")
            ) or (
                ref.get("typeAnnotation") == tp.get("typeAnnotation")
            )

        # --- Resolution pass ---
        for tp in target_params:
            param_id = tp["_id"]
            if param_id in pre_resolved_param_ids:
                continue

            union_activating, candidates_by_activating_cid = activating_data.get(
                param_id, (set(), {})
            )

            activating_cid: str | None = None

            # Case 1: exactly one activating context ID — unambiguously resolved.
            if len(union_activating) == 1:
                activating_cid = next(iter(union_activating))

            # Case 2: multiple activating IDs but all produce the same candidate set.
            elif union_activating:
                candidate_sets = list(candidates_by_activating_cid.values())
                if len(set(candidate_sets)) == 1:
                    activating_cid = next(iter(union_activating))
                    logger.debug(
                        f"Heuristic (Case 2): {len(union_activating)} activating contexts "
                        f"all agree on the same candidates for param "
                        f"'{tp.get('rawText')}' on {file_path}"
                    )

            # Case 3: find the activating context IDs that appear across ALL sibling
            # usages of the same parameter in the same function body (intersection).
            # A CID that activates in every usage is the most reliable signal.
            # After intersecting, apply the same single-or-agree logic:
            #   • 1 CID in intersection → resolve to it
            #   • multiple → check if they all produce the same candidate set
            if activating_cid is None:
                sibling_params = [
                    ref for ref in target_params if _is_sibling_param(ref, tp)
                ]
                if sibling_params:
                    all_activating_sets: list[set[str]] = [union_activating]
                    for sib in sibling_params:
                        sib_union, _ = activating_data.get(sib["_id"], (set(), {}))
                        all_activating_sets.append(sib_union)

                    # Vote by rawText, not by raw CID string. Each usage (set) casts at
                    # most one vote per distinct rawText, so a set with duplicate CIDs
                    # sharing the same rawText doesn't inflate the count.
                    text_votes: Counter[str] = Counter()
                    text_to_cids: dict[str, set[str]] = {}

                    for cid_set in all_activating_sets:
                        texts_in_this_set = set()
                        for ref_id in cid_set:
                            ref = refs_by_id.get(ref_id)
                            if not ref:
                                continue
                            raw_text = ref.get("rawText").split("(")[0].strip()
                            if raw_text is None:
                                continue
                            text_to_cids.setdefault(raw_text, set()).add(ref_id)
                            texts_in_this_set.add(raw_text)
                        text_votes.update(texts_in_this_set)

                    # print(text_to_cids, text_votes)

                    if text_votes:
                        max_votes = max(text_votes.values())
                        top_texts = [t for t, v in text_votes.items() if v == max_votes]

                        if len(top_texts) == 1:
                            # Clear winner by popularity — any CID mapping to this rawText is fine
                            winning_text = top_texts[0]
                            winning_cids = text_to_cids[winning_text]
                            activating_cid = next(iter(winning_cids))
                            logger.debug(
                                f"Heuristic (Case 3 – majority): resolved param "
                                f"'{tp.get('rawText')}' via rawText '{winning_text}' "
                                f"({max_votes}/{len(all_activating_sets)} usages, "
                                f"{len(winning_cids)} CID(s)) on {file_path}"
                            )
                        else:
                            # Tie at the top — check whether all tied rawTexts resolve to
                            # the same candidate set anyway.
                            tied_cand_sets = []
                            for text in top_texts:
                                for cid in text_to_cids[text]:
                                    for source in [candidates_by_activating_cid] + [
                                        activating_data.get(sib["_id"], (set(), {}))[1]
                                        for sib in sibling_params
                                    ]:
                                        if cid in source:
                                            tied_cand_sets.append(source[cid])
                            if tied_cand_sets and len(set(tied_cand_sets)) == 1:
                                # All tied options agree — pick any representative CID
                                activating_cid = next(iter(text_to_cids[top_texts[0]]))
                                logger.debug(
                                    f"Heuristic (Case 3 – tie/agree): {len(top_texts)} tied "
                                    f"rawTexts all agree on candidates for param "
                                    f"'{tp.get('rawText')}' on {file_path}"
                                )

            if activating_cid is None:
                continue

            # Validate the activating context ID is a proper candidate ref
            cand_ref = refs_by_id.get(activating_cid)
            if not cand_ref or cand_ref.get("rootParentId") is None:
                continue

            # Build a minimal unique_candidates list + resolved_mapping for apply step
            unique_candidates = [{
                "_id": cand_ref["_id"],
                "rawText": cand_ref.get("rawText"),
            }]

            resolved_mapping = {param_id: 0}  # Only one candidate at index 0

            # Also resolve all sibling usages of the parameter in the same function
            # body to the same candidate (propagation step).
            for ref in target_params:
                ref_id = ref.get('_id')
                if ref.get("functionParamScope") and tp.get("functionParamScope"):
                    if (ref_id != param_id
                        and ref.get("codeBlockTags") == tp.get("codeBlockTags") 
                        and (ref.get('rawText') == tp.get('rawText') 
                            and ref.get("functionParamScope").get("functionName") == tp.get("functionParamScope").get("functionName")
                            )
                            or (ref.get("typeAnnotation") == tp.get("typeAnnotation")
                            )
                    ):
                        if ref_id in pre_resolved_param_ids:
                            continue

                        pre_resolved_param_ids.add(ref_id)
                        resolved_mapping.setdefault(ref_id, 0)

            resolved = _apply_resolved_mapping(
                resolved_mapping,
                unique_candidates,
                refs_by_id,
                children_by_parent_id,
                page_refs,
            )

            if resolved:
                pre_resolved_param_ids.add(param_id)
                total_resolved += resolved
                logger.debug(
                    f"Heuristic: resolved param '{tp.get('rawText')}' "
                    f"→ '{cand_ref.get('rawText')}' on {file_path}"
                )

    if total_resolved:
        logger.info(f"Heuristic single-activation resolution: resolved {total_resolved} parameter(s)")

    return total_resolved, pre_resolved_param_ids


async def resolve_parameter_parents_with_llm(doc_refs: List[Dict[str, Any]], entities: List[Dict[str, Any]], entity_indices: EntityIndices | None = None, cid_to_context_entities: dict[str, list[dict]] | None = None, pre_resolved_param_ids: set[str] | None = None) -> int:
    """
        Scans doc_refs, identifies target pages with >= 10 references whose parent
        is an unknown local parameter/variable, and batches those references
        to LLM to find their true parent references (e.g. history).
        Updates parent links and propagates rootParentId values to all descendants.
    """
    logger = logging.getLogger(__name__)
    matching_children_threshold = 7

    # Use shared pre-built indices when provided; build locally as fallback so
    # the function still works when called standalone (e.g. directly in tests).
    if entity_indices is None:
        entity_indices = build_entity_indices(entities)

    # 1. Map all references by ID for quick access
    refs_by_id = {ref["_id"]: ref for ref in doc_refs if "_id" in ref}

    # All children of each parent (one parameter can have many children,
    # e.g. msg.id, msg.text, msg.attachments — all must be redirected later,
    # not just the last one as in the old single-value dict)
    children_by_parent_id: dict[str, list] = defaultdict(list)
    for ref in doc_refs:
        if ref.get("parent"):
            children_by_parent_id[ref["parent"]].append(ref)

    # 2. Group references by page (filePath in run_pipeline, docPageId in orchestrator)
    refs_by_page = {}
    for ref in doc_refs:
        # Support both run_pipeline (filePath) and orchestrator (docPageId) contexts
        path = ref.get("filePath") or str(ref.get("docPageId") or "")
        if path:
            refs_by_page.setdefault(path, []).append(ref)

    total_resolved = 0

    # Build (or reuse) the cid_to_context_entities index.
    # We don't mutate it here so no need to copy.
    if cid_to_context_entities is None:
        cid_to_context_entities = build_cid_to_context_entities(refs_by_id, entity_indices)

    # Convenience aliases for the shared indices
    _finder = entity_indices.finder
    all_entities_map = entity_indices.all_entities_map
    _class_to_descendants = entity_indices.class_to_descendants

    # Single normalization helper used everywhere for language comparison
    def normalize_lang(lang: str) -> str:
        lang = lang.lower().strip()
        if lang in {"ts", "tsx", "typescript", "js", "jsx", "javascript", "vue", "svelte", "angular"}:
            return "typescript"
        if lang in {"py", "python"}:
            return "python"
        return lang

    # 3. Define target condition helper
    def is_target_child(ref):
        parent_id = ref.get("parent")
        if not parent_id:
            return False

        p_ref = refs_by_id.get(parent_id)
        root_parent = refs_by_id.get(ref.get("rootParentId"))
        has_callback_param_scope = (
            (
                ref.get("callbackParamScope")
            )
            or (
                root_parent
                and root_parent.get("callbackParamScope")
            )
        )
        
        return (
            p_ref is not None
            and p_ref.get("rawText") == p_ref.get("firstSegment")
            and p_ref.get("probableKind") == "unknown"
            and p_ref.get("extractionSource") == "code_block"
        ) and not has_callback_param_scope

    # Language matching helper — now delegates to normalize_lang
    def is_lang_match(ref_lang: str, block_tags: list[str]) -> bool:
        if not ref_lang:
            return False
        norm_ref = normalize_lang(ref_lang)
        return any(normalize_lang(t) == norm_ref for t in block_tags)

    # 4. Iterate over pages
    for file_path, page_refs in refs_by_page.items():
        # Find references matching target condition on this page
        matching_children = [r for r in page_refs if is_target_child(r)]
        if not matching_children:
            continue

        # Group distinct parent (parameter) references that we need to resolve
        target_param_ids = {r["parent"] for r in matching_children}
        target_params = [refs_by_id[pid] for pid in target_param_ids if pid in refs_by_id]

        # We only run the LLM step if the page has 10 or more target children matching the condition
        if len(matching_children) < matching_children_threshold:
            continue
        
        if not target_params:
            continue

        # Target language(s) of the target parameters (e.g. typescript/python)
        target_languages = {tp.get("codeBlockLanguage") for tp in target_params if tp.get("codeBlockLanguage")}
        if not target_languages:
            # Fallback to page languages if not specified
            for tp in target_params:
                if tp.get("pageLanguages"):
                    target_languages.update(tp.get("pageLanguages"))

        # Skip rather than silently defaulting — unknown language risks matching the wrong blocks
        if not target_languages:
            logger.warning(f"Could not determine target language for {file_path}, skipping")
            continue

        # 5. Extract and format code blocks matching target language(s) from original markdown file
        if not os.path.exists(file_path):
            continue

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        code_blocks = []
        for match in FENCED_BLOCK_RE.finditer(content):
            lang_line = match.group(1) or ""
            tokens = [t.lower() for t in lang_line.split()]
            if not tokens or not any(t in SUPPORTED_LANGUAGES for t in tokens):
                continue

            # Check if this code block matches any of our target parameter languages
            block_lang_matched = any(is_lang_match(tl, tokens) for tl in target_languages)
            if not block_lang_matched:
                continue

            code_body = match.group(2)
            full_match_text = match.group(0)

            # Line number calculation
            block_start_line = content[:match.start()].count("\n") + 1

            # Opening fence is the first line of the full match (e.g. "```python")
            opening_fence_line = full_match_text.split("\n", 1)[0]

            # Closing fence is the last line of the full match (e.g. "```").
            # Computed from the match itself rather than assumed, so this
            # works regardless of fence length/character (``` vs ~~~~ etc.)
            last_newline_idx = full_match_text.rfind("\n")
            if last_newline_idx == -1:
                closing_fence_line = full_match_text
                closing_fence_offset = match.start()
            else:
                closing_fence_line = full_match_text[last_newline_idx + 1:]
                closing_fence_offset = match.start() + last_newline_idx + 1
            closing_fence_line_num = content[:closing_fence_offset].count("\n") + 1

            # Format each line with original line number prefix, including
            # the opening/closing fences so the LLM sees the full block
            numbered_lines = [f"{block_start_line}: {opening_fence_line}"]
            for idx, line in enumerate(code_body.splitlines()):
                orig_line_num = block_start_line + 1 + idx
                numbered_lines.append(f"{orig_line_num}: {line}")
            numbered_lines.append(f"{closing_fence_line_num}: {closing_fence_line}")

            code_blocks.append("\n".join(numbered_lines))

        if not code_blocks:
            continue

        # 5.5. Pre-screen candidate pool via context filter activation on direct children.
        # For each target parameter, find its direct children (e.g. msg.id, msg.text)
        # and run each child through find_activating_context_ids using only the local
        # and global context spheres. Only context IDs that activate a match (direct,
        # ancestor, or descendant) are retained as candidates for that target parameter.
        # Targets where no context IDs activate are excluded from the LLM call entirely.
        activating_ids_by_param: dict[str, set[str]] = {}
        # context_candidates = {}

        for tp in target_params:
            param_id = tp["_id"]
            # Direct children of this target parameter
            direct_children = [r for r in matching_children if r.get("parent") == param_id]

            union_activating: set[str] = set()
            for child in direct_children:
                # Get code entity candidates for this child ref via the shared finder
                child_candidates = _finder.find_candidates(
                    child["rawText"],
                    child.get("extractionSource", ""),
                    code_block_language=child.get("codeBlockLanguage"),
                    package_uris=child.get("packageURIs") or [],
                    page_languages=child.get("pageLanguages") or [],
                    line_start=child.get("lineStart", 0),
                    probable_kind=child.get("probableKind"),
                    ref_parent=refs_by_id.get(child.get("parent")),
                )
                if not child_candidates:
                    continue

                # activating maps cid -> frozenset of entity_ids matched by the context filter
                activating = find_activating_context_ids(
                    child_candidates,
                    child,
                    refs_by_id,
                    all_entities_map,
                    cid_to_context_entities=cid_to_context_entities,
                    class_to_descendants=_class_to_descendants,
                )
                union_activating |= activating.keys()

            activating_ids_by_param[param_id] = union_activating

        # 6. Build the candidate pool from each target's own context,
        # restricted to only the context IDs that activated the context filter
        # during pre-screening (step 5.5). This shrinks the pool significantly
        # before it reaches the LLM. Targets with no activating IDs are skipped.
        per_target_context_ids: list[list[str]] = []
        pool_ids_seen: set[str] = set()
        unique_candidates: list[dict] = []

        for tp in target_params:
            ctx = tp.get("context") or {}
            raw_ids = list(ctx.get("local") or []) + list(ctx.get("global") or [])

            # Restrict to activating context IDs only — no fallback if set is empty
            activating_set = activating_ids_by_param.get(tp["_id"], set())
            if not activating_set:
                # No context IDs activated for this target — skip it entirely
                per_target_context_ids.append([])
                continue
            raw_ids = [cid for cid in raw_ids if cid in activating_set]

            valid_ids_for_target = []
            for cid in raw_ids:
                cand_ref = refs_by_id.get(cid)
                if not cand_ref or cand_ref.get("rootParentId") is None:
                    continue
                valid_ids_for_target.append(cid)

                if cid in pool_ids_seen:
                    continue
                pool_ids_seen.add(cid)

                root_parent = refs_by_id.get(cand_ref.get("rootParentId"))
                root_has_package_uris = bool(root_parent.get("packageURIs")) if root_parent else False
                cand_lang = cand_ref.get("codeBlockLanguage")

                unique_candidates.append({
                    "_id": cand_ref["_id"],
                    "rawText": cand_ref["rawText"],
                    "parent": refs_by_id.get(cand_ref.get("parent"), {}).get('rawText'),
                    "lineStart": cand_ref["lineStart"],
                    "probableKind": cand_ref["probableKind"],
                    "root_has_package_uris": root_has_package_uris,
                    "language": normalize_lang(cand_lang) if cand_lang else None,
                    "sourceLine": get_source_line(content, cand_ref.get("lineStart")),    # added
                    "sourceChain": build_resolution_chain(cand_ref, refs_by_id),          # added
                })

            per_target_context_ids.append(valid_ids_for_target)

        if not unique_candidates:
            continue

        cand_id_to_idx = {c["_id"]: i for i, c in enumerate(unique_candidates)}

        # 7. Build per-target valid indices from each target's own context
        # ids (already filtered above), looked up in the shared pool.
        # Targets with no valid candidates at all skip the LLM call
        # entirely and stay unresolved (-1) — no point spending a slot on
        # an enum that can only ever be "-1" anyway.
        targets_for_llm = []
        forced_unresolved_count = 0
        for tp, ctx_ids in zip(target_params, per_target_context_ids):
            valid_indices = sorted({cand_id_to_idx[cid] for cid in ctx_ids if cid in cand_id_to_idx})
            if not valid_indices:
                forced_unresolved_count += 1
                continue
            targets_for_llm.append({
                "_id": tp["_id"],
                "rawText": tp["rawText"],
                "lineStart": tp["lineStart"],
                "valid_indices": valid_indices,
                "typeAnnotation": tp.get("typeAnnotation"),
                "functionName": (tp.get("functionParamScope") or {}).get("functionName"),
                "usageProperties": get_usage_properties(tp["_id"], children_by_parent_id),  # added
            })

        if forced_unresolved_count:
            logger.info(
                f"{forced_unresolved_count} target(s) on {file_path} have no valid "
                f"context candidates; leaving unresolved without an LLM call"
            )

        if not targets_for_llm:
            continue


        logger.info(f"Invoking batch LLM parent resolution for {len(targets_for_llm)} targets in {file_path}")
        
        # logged_targets_for_llm = targets_for_llm.copy()
        # for target in logged_targets_for_llm:
        #     target.setdefault('candidates', [(unique_candidates[index].get('_id'), unique_candidates[index].get('rawText')) for index in target.get('valid_indices', [])])
        #     target.setdefault('valid_indices', )
        # print(file_path, logged_targets_for_llm)
        # continue 

        try:
            resolved_mapping = await llm_resolve_parameter_parents_batch_async(
                code_blocks, unique_candidates, targets_for_llm
            )
        except Exception:
            logger.exception(f"LLM call failed for {file_path}, skipping")
            continue

        logger.info(f"LLM returned mapping: {resolved_mapping}")

        # 8. Apply mapping: repoint children to the resolved candidate,
        # swap stale param IDs out of immediate contexts, and propagate
        # rootParentId to all descendants. Pre-resolved params are skipped
        # (they were already handled by resolve_single_activation_parameters).
        total_resolved += _apply_resolved_mapping(
            resolved_mapping,
            unique_candidates,
            refs_by_id,
            children_by_parent_id,
            page_refs,
            pre_resolved_param_ids=pre_resolved_param_ids,
        )

    return total_resolved

def prune_unresolved_param_refs_from_immediate(doc_refs: List[Dict[str, Any]]) -> None:
    """
    Safety net for cases where the LLM parent-resolution step did not resolve
    every target parameter (e.g. forced_unresolved targets, or an LLM call
    that failed/returned a partial mapping).

    For inline_code/unknown/no-packageURIs references — the same population
    whose "immediate" context is populated from code_block_child_context in
    refine_context_references — strips any id from "immediate" that still
    points to an unresolved parameter reference (probableKind == "unknown"),
    or that no longer resolves to any reference at all. This prevents stale
    parameter placeholders from lingering in immediate context once parent
    resolution is done.
    """
    refs_by_id = {ref["_id"]: ref for ref in doc_refs if "_id" in ref}

    for ref in doc_refs:
        if not (
            ref.get("extractionSource") == "inline_code"
            and ref.get("probableKind") == "unknown"
            and not ref.get("packageURIs")
        ):
            continue

        ctx = ref.get("context")
        if not ctx:
            continue

        immediate_ids = ctx.get("immediate")
        if not immediate_ids:
            continue

        ctx["immediate"] = [
            cid for cid in immediate_ids
            if (cand_ref := refs_by_id.get(cid)) is not None
            and cand_ref.get("probableKind") != "unknown"
        ]