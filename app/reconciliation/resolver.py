"""
Reconciliation Resolver — Pipeline Orchestrator.
Runs the reconciliation pipeline on each DocReference to find its matching CodeEntity.
Then runs post-reconciliation drift detection on resolved links.

Pipeline: Candidates → Context → Abstract → [LLM Fallback] → Strict → Drift Detection

Note: Built-in/stdlib reference filtering is handled earlier in the doc extraction
step (app.doc_extraction.builtin_filter) so those terms never reach this pipeline.
"""

from dataclasses import dataclass
from app.reconciliation.candidate_finder import CandidateFinder, Candidate
from app.reconciliation.entity_indices import (
    EntityIndices,
    build_entity_indices,
    build_cid_to_context_entities,
    is_language_match as _is_language_match,
    is_package_match as _is_package_match,
)
from app.reconciliation.filters.context import filter_by_context
from app.reconciliation.filters.abstract import filter_by_abstract
from app.reconciliation.filters.llm_fallback import llm_disambiguate_async, llm_check_stdlib_async
from app.reconciliation.filters.strict import filter_strict
from app.reconciliation.drift_detector import detect_drifts
from rich import print 


@dataclass
class ResolvedLink:
    """Result of resolving a single doc reference."""
    doc_ref_id:str
    doc_ref_raw_text: str       # Original text from the doc
    resolved_entity_ids: list[str]  # Matched CodeEntity ObjectIds
    resolved_entity_names: list[str]  # Names of the matched entities
    resolved_entity_parents: list[str | None]  # Parents of the matched entities
    resolved_entity_types: list[str]  # Types of the matched entities (e.g. "class", "function")
    resolved_entity_package_uris: list[str | None] # Package URIs of the matched entities
    resolved_associated_type: list[str]
    resolved_entity_line_starts: list[int | None]
    resolved_entity_line_ends: list[int | None]
    match_types: list[str]             # "exact", "fuzzy", or "none"
    activated_filter: str | None # Exact context filter activated (if any)
    linkage_reason: str         # Human-readable explanation of why this link was made
    drifts: list[dict]          # Detected drifts (post-reconciliation)
    is_stale: bool              # Whether the reference is stale (no match found)
    is_llm_stdlib: bool = False # Track missed stdlibs caught by the LLM

# _is_language_match and _is_package_match are imported from entity_indices
# and re-aliased with the underscore-prefixed names for internal use.


async def resolve_doc_references(
    doc_refs: list[dict],
    entities: list[dict],
    entity_indices: EntityIndices | None = None,
    cid_to_context_entities: dict[str, list[dict]] | None = None,
) -> list[ResolvedLink]:
    """
    Run the reconciliation pipeline on a set of doc references.

    Pipeline order:
    1. Candidate Finder (Aho-Corasick + Levenshtein)
    2. Filter 1: Context (qualifier + section/page disambiguation)
    3. LLM Fallback (optional — when 2+ candidates remain after filter 1)
    4. Filter 2: Strict (final confidence scoring)
    5. Drift Detection (post-reconciliation)

    Built-in/stdlib references are filtered out during doc extraction
    (see app.doc_extraction.builtin_filter) before this pipeline runs.

    Args:
        doc_refs: list of DocRefDict objects from the doc extractor
        entities: list of CodeEntity dicts from MongoDB (for the target repo)
        languages: unused — kept for API compatibility during transition
        use_llm_fallback: whether to use LLM for disambiguation (default True)

    Returns:
        list of ResolvedLink results, one per doc reference
    """
    # Use shared pre-built indices when provided; fall back to building locally
    # so the function still works when called standalone (e.g. in tests).
    if entity_indices is None:
        entity_indices = build_entity_indices(entities)

    finder = entity_indices.finder
    all_entities_map = entity_indices.all_entities_map
    class_to_descendants = entity_indices.class_to_descendants
    count = 0

    # Map all doc refs by ID for context property lookups
    doc_refs_by_id = {ref.get("_id"): ref for ref in doc_refs if ref.get("_id")}

    # Build (or reuse) the context-ref-ID → code entities index.
    # The resolver mutates this dict during its main loop (adding candidatePackages
    # to matched entities). To avoid corrupting the caller's shared copy we work on
    # a shallow copy — the mutation is additive (setdefault on entity dicts that are
    # shared objects anyway) so a shallow copy is sufficient.
    if cid_to_context_entities is None:
        cid_to_context_entities = build_cid_to_context_entities(doc_refs_by_id, entity_indices)
    else:
        # Shallow-copy so resolver mutations don't affect the caller's version
        cid_to_context_entities = dict(cid_to_context_entities)
    # ====================================================================
    # Main Reconciliation Loop
    # Now run the full filter pipeline on ALL doc refs.
    # Child refs (e.g. "ability") now have enriched context.immediate from Phase 1,
    # so the context filter can properly resolve them via the injected entity.
    # ====================================================================
    results: list[ResolvedLink] = []

    def compute_depths(doc_refs, refs_by_id):
        """Chain-depth (hops from root) for every ref. Iterative, memoized
        across calls, and cycle-safe — mirrors the visited-set pattern used
        elsewhere for descendant propagation."""
        depth_by_id: dict[str, int] = {}

        for ref in doc_refs:
            rid = ref.get("_id")
            if not rid or rid in depth_by_id:
                continue

            path = []
            current_id = rid
            while (
                current_id is not None
                and current_id not in depth_by_id
                and current_id not in path
            ):
                path.append(current_id)
                current_ref = refs_by_id.get(current_id)
                parent_id = current_ref.get("parent") if current_ref else None
                current_id = parent_id if parent_id in refs_by_id else None

            # current_id is now either:
            #   None             -> path[-1] has no parent, it's a true root
            #   in depth_by_id   -> path[-1]'s parent already has a known depth
            #   in path (cycle)  -> break the cycle, treat path[-1] as depth 0
            if current_id is not None and current_id in depth_by_id:
                base = depth_by_id[current_id] + 1
            else:
                base = 0

            for offset, node_id in enumerate(reversed(path)):
                depth_by_id[node_id] = base + offset

        return depth_by_id

    def page_id(ref):
        return str(ref.get("filePath") or ref.get("docPageId") or "")
   
    def sort_refs(refs):
        depth_by_id = compute_depths(refs, doc_refs_by_id)

        def page_id(ref):
            return str(ref.get("filePath") or ref.get("docPageId") or "")

        def sort_key(ref):
            has_package_uris = bool(ref.get("packageURIs"))
            probable_kind = ref.get("probableKind", "")
            root_parent_id = ref.get("rootParentId") or ref.get("parent")
            extraction_index = ref.get("extractionIndex", float("inf"))

            if has_package_uris:
                group = 0
            elif probable_kind == "type_like" and not has_package_uris:
                group = 1
            elif root_parent_id:
                root_parent = doc_refs_by_id.get(root_parent_id)
                group = 2 if root_parent and root_parent.get("packageURIs") else 3
            else:
                group = 3

            depth = depth_by_id.get(ref.get("_id"), 0)
            return (page_id(ref), group, depth, extraction_index)

        return sorted(refs, key=sort_key)

    for ref in sort_refs(doc_refs):
        ref_id = ref.get('_id')
        raw_text = ref.get("rawText", "")
        probable_kind = ref.get("probableKind")
        extraction_source = ref.get('extractionSource')
        surrounding = ref.get("surroundingText")
        section = ref.get("sectionHeading")
        first_segment = ref.get("firstSegment")
        code_block_language = ref.get("codeBlockLanguage")
        page_languages = ref.get("pageLanguages") or []
        ref_parent=doc_refs_by_id.get(ref.get("parent"))
        # pageURIs is now a list; pass the whole list for filtering
        package_uris = ref.get("packageURIs") or []

        context_activated = None
        has_parent = bool(ref.get("parent")) or (bool(ref.get("firstSegment")) and ref.get('probableKind') == 'unknown')

        # if ref.get("isVariableResolved", False):
        #     results.append(_make_unresolved(ref_id, raw_text, "Its a variable resovled refrerence"))
        #     continue

        root_parent = doc_refs_by_id.get(ref.get("rootParentId"))

        has_callback_param_scope = (
            (
                ref.get("callbackParamScope")
                and probable_kind != "type_like"
            )
            or (
                root_parent
                and root_parent.get("callbackParamScope")
                and root_parent.get('probableKind') != "type_like"
            )
        )

        is_firstsegment_unknown = (
            (
                raw_text == ref.get("firstSegment")
                and probable_kind == "unknown"
                and extraction_source == "code_block"
            ) 
            or  (
                root_parent 
                and root_parent.get("rawText") == root_parent.get("firstSegment")
                and root_parent.get("probableKind") == "unknown"
                and root_parent.get("extractionSource") == "code_block"
            )
        )

        if is_firstsegment_unknown or has_callback_param_scope or probable_kind == 'type_like' and not package_uris:
            # if ref.get('rawText') == 'messages' and ref.get('lineStart') == 186:
            #     print(candidates)
            results.append(
                _make_unresolved(ref_id, raw_text, "Mostly parameters")
            )
            continue

        # --- Step 1: Find candidates ---
        candidates = finder.find_candidates(
            raw_text, 
            extraction_source,
            code_block_language=code_block_language, 
            package_uris=package_uris,
            page_languages=page_languages,
            line_start=ref.get("lineStart", 0),
            probable_kind=probable_kind,
            ref_parent=ref_parent
        )

        # if ref.get('rawText') == 'beforeAgent' and ref.get('lineStart') == 51:
        #     print(candidates)

        if not candidates:
            results.append(_make_unresolved(ref_id, raw_text, "No matching candidates found"))
            continue

        # --- Step 2: Filter 1 — Context ---
        candidates, context_activated = filter_by_context(
            candidates, ref, doc_refs_by_id, all_entities_map,
            cid_to_context_entities=cid_to_context_entities,
            class_to_descendants=class_to_descendants,
            has_parent=has_parent
        )
        
        # if ref.get('rawText') == 'add_conditional_edges' and ref.get('lineStart') == 665:
        #     print(candidates, context_activated)
    
        # if ref.get('rawText').split("(")[0].strip() == 'set' and ref.get('lineStart') == 182:
        #     print(candidates)

        # --- Step 3: Filter 2 — Abstract ---
        # When the context filter leaves multiple candidates that are all
        # overrides of the same member across subclasses, keep only the
        # version declared on the most-abstract (topmost ancestor) class.
        # Standalone function candidates are never removed by this filter.
        if len(candidates) > 1 and not context_activated:
            candidates, abstract_activated = filter_by_abstract(
                candidates,
                probable_kind=probable_kind,
                class_to_descendants=class_to_descendants,
            )

        # if ref.get('rawText').split("(")[0].strip() == 'compile' and ref.get('lineStart') == 713:
        #     print(candidates, context_activated)
            
        winners = filter_strict(candidates, context_activated, has_parent=has_parent, ref=ref)

        # if ref.get('rawText') == 'tool_call_id' and ref.get('lineStart') == 11:
        #     print(winners)

        candidate_packages = [w.package_uri for w in winners]
        resolved_ref_assoc_types = []
        for c in winners:
            resolved_ref_assoc_types.extend(c.associated_type)
        
        resolved_ref_assoc_types = set(resolved_ref_assoc_types)
        initial_ref_assoc_type_entities = cid_to_context_entities[ref.get('_id', [])]
        final_entities = [e for e in initial_ref_assoc_type_entities if e.get('name') in resolved_ref_assoc_types]
        
        for e in final_entities:
            e.setdefault('candidatePackages', candidate_packages)
        # if raw_text.split("(")[0].strip() == 'compile' and ref.get('lineStart') == 729:
        #     print(raw_text, winners, resolved_ref_assoc_types, '\n', cid_to_context_entities[ref.get('_id')], '\n', final_entities)
            # count += 1
        cid_to_context_entities[ref.get('_id')] = final_entities


        if winners:
            # Build the resolved link
            linkage_parts = [f"matched '{w.name}' ({w.match_type} match)" for w in winners]
            linkage_reason = ", ".join(linkage_parts)

            # --- Step 7: Drift Detection (post-reconciliation) ---
            drifts = []
            for w in winners:
                drifts.extend(detect_drifts(raw_text, w, probable_kind))

            resolved = ResolvedLink(
                doc_ref_id=ref.get('_id'),
                doc_ref_raw_text=raw_text,
                resolved_entity_ids=[w.entity_id for w in winners],
                resolved_entity_names=[w.name for w in winners],
                resolved_entity_parents=[w.parent_name for w in winners],
                resolved_entity_types=[w.entity_type for w in winners],
                resolved_entity_package_uris=[w.package_uri for w in winners],
                resolved_associated_type=[w.associated_type for w in winners],
                resolved_entity_line_starts=[w.line_start for w in winners],
                resolved_entity_line_ends=[w.line_end for w in winners],
                match_types=[w.match_type for w in winners],
                activated_filter=context_activated,
                linkage_reason=linkage_reason,
                drifts=drifts,
                is_stale=False,
            )
            results.append(resolved)

        else:
            resolved = _make_unresolved(ref_id, 
                raw_text, f"Rejected: {len(candidates)} candidates but none met confidence threshold"
            )
            results.append(resolved)

    # results.sort(key=lambda ref: (page_id(ref), ref.get("extractionIndex", 0)))
    return results


def _make_unresolved(ref_id:str, raw_text: str, reason: str, is_llm_stdlib: bool = False) -> ResolvedLink:
    """Create an unresolved link result."""
    return ResolvedLink(
        doc_ref_id=ref_id,
        doc_ref_raw_text=raw_text,
        resolved_entity_ids=[],
        resolved_entity_names=[],
        resolved_entity_parents=[],
        resolved_entity_types=[],
        resolved_entity_package_uris=[],
        resolved_associated_type=[],
        resolved_entity_line_starts=[],
        resolved_entity_line_ends=[],
        match_types=[],
        activated_filter=None,
        linkage_reason=reason,
        drifts=[],
        is_stale=True,
        is_llm_stdlib=is_llm_stdlib
    )
