"""
Reconciliation Resolver — Pipeline Orchestrator.
Runs the reconciliation pipeline on each DocReference to find its matching CodeEntity.
Then runs post-reconciliation drift detection on resolved links.

Pipeline: Candidates → Context → [LLM Fallback] → Strict → Drift Detection

Note: Built-in/stdlib reference filtering is handled earlier in the doc extraction
step (app.doc_extraction.builtin_filter) so those terms never reach this pipeline.
"""

from dataclasses import dataclass
from app.reconciliation.candidate_finder import CandidateFinder, Candidate
from app.reconciliation.filters.context import filter_by_context
from app.reconciliation.filters.llm_fallback import llm_disambiguate_async, llm_check_stdlib_async
from app.reconciliation.filters.strict import filter_strict
from app.reconciliation.drift_detector import detect_drifts


@dataclass
class ResolvedLink:
    """Result of resolving a single doc reference."""
    doc_ref_raw_text: str       # Original text from the doc
    resolved_entity_ids: list[str]  # Matched CodeEntity ObjectIds
    resolved_entity_names: list[str]  # Names of the matched entities
    resolved_entity_parents: list[str | None]  # Parents of the matched entities
    resolved_entity_types: list[str]  # Types of the matched entities (e.g. "class", "function")
    resolved_entity_package_uris: list[str | None] # Package URIs of the matched entities
    resolved_entity_line_starts: list[int | None]
    resolved_entity_line_ends: list[int | None]
    match_types: list[str]             # "exact", "fuzzy", or "none"
    activated_filter: str | None # Exact context filter activated (if any)
    linkage_reason: str         # Human-readable explanation of why this link was made
    drifts: list[dict]          # Detected drifts (post-reconciliation)
    is_stale: bool              # Whether the reference is stale (no match found)
    is_llm_stdlib: bool = False # Track missed stdlibs caught by the LLM


async def resolve_doc_references(
    doc_refs: list[dict],
    entities: list[dict],
    languages: set[str] | None = None,
    use_llm_fallback: bool = True,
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
    # Build the candidate finder (Aho-Corasick automaton + fuzzy index)
    finder = CandidateFinder(entities)

    # Build entity lookup for hierarchy checks
    all_entities_map = {str(e["_id"]): e for e in entities}

    # Map all doc refs by ID for context property lookups
    doc_refs_by_id = {ref.get("_id"): ref for ref in doc_refs if ref.get("_id")}

    # ------------------------------------------------------------------
    # Pre-computation: build indices used by filter_by_context so that
    # the O(N×M) entity scan inside the filter runs only once total
    # rather than once per (target-ref × context-sphere × context-id).
    # ------------------------------------------------------------------

    # Index: canonical entity name → list of entities with that name.
    # Used to resolve a context ref's rawText to its matching entities in O(1).
    name_to_entities: dict[str, list[dict]] = {}
    for entity in entities:
        ename = entity.get("name", "")
        if ename:
            name_to_entities.setdefault(ename, []).append(entity)

    # Index: alias name → list of entities that carry that alias.
    # Needed because a context ref may use the re-exported/aliased name
    # rather than the entity's canonical name (e.g. FooBar for class Foo).
    alias_to_entities: dict[str, list[dict]] = {}
    for entity in entities:
        for alias in entity.get("aliases", []):
            if alias:
                alias_to_entities.setdefault(alias, []).append(entity)

    # Index: ancestor class name → list of descendant class names.
    # Replaces the O(M) scan inside the descendant hierarchy check.
    class_to_descendants: dict[str, list[str]] = {}
    for entity in entities:
        if entity.get("type") == "class":
            for ancestor in entity.get("inheritanceChain", []):
                class_to_descendants.setdefault(ancestor, []).append(entity.get("name", ""))

    # Index: context ref ID → pre-filtered list of matching code entities.
    # For each unique doc-ref ID that could appear in a context sphere we
    # resolve it to its entities *once*, filtering by packageURIs as needed.
    # The per-ref loop then does a trivial list-extend instead of a full scan.
    cid_to_context_entities: dict[str, list[dict]] = {}
    for cid, ctx_ref in doc_refs_by_id.items():
        raw_text = ctx_ref.get("rawText", "")
        name = raw_text.split("(")[0].strip()
        if not name:
            cid_to_context_entities[cid] = []
            continue
        ref_pkg_uris = ctx_ref.get("packageURIs") or []
        # Match entities where the context ref name equals the canonical entity
        # name OR appears in the entity's alias list (e.g. a re-exported class
        # imported in the docs under a different name like FooBar for Foo).
        # Use a dict keyed by entity _id to deduplicate across both lookups.
        by_id: dict[str, dict] = {
            str(e["_id"]): e for e in name_to_entities.get(name, [])
        }
        for e in alias_to_entities.get(name, []):
            by_id.setdefault(str(e["_id"]), e)
        matched = list(by_id.values())
        if ref_pkg_uris:
            # Filter to entities whose primary or re-exported package matches
            # at least one of the context ref's packageURIs.
            matched = [
                e for e in matched
                if (
                    e.get("packageURI") and any(e["packageURI"] in uri for uri in ref_pkg_uris)
                ) or any(
                    pkg and any(pkg in uri for uri in ref_pkg_uris)
                    for pkg in e.get("reExportedFrom", [])
                )
            ]
        cid_to_context_entities[cid] = matched

    # ====================================================================
    # Main Reconciliation Loop
    # Now run the full filter pipeline on ALL doc refs.
    # Child refs (e.g. "ability") now have enriched context.immediate from Phase 1,
    # so the context filter can properly resolve them via the injected entity.
    # ====================================================================
    results: list[ResolvedLink] = []

    for ref in doc_refs:
        raw_text = ref.get("rawText", "")
        probable_kind = ref.get("probableKind")
        surrounding = ref.get("surroundingText")
        section = ref.get("sectionHeading")
        first_segment = ref.get("firstSegment")
        code_block_language = ref.get("codeBlockLanguage")
        page_languages = ref.get("pageLanguages") or []
        # pageURIs is now a list; pass the whole list for filtering
        package_uris = ref.get("packageURIs") or []
        if not package_uris and ref.get("rootParentId"):
            root_parent = doc_refs_by_id.get(ref["rootParentId"])
            if root_parent:
                package_uris = root_parent.get("packageURIs") or []

        if ref.get("isVariableResolved", False):
            results.append(_make_unresolved(raw_text, "Its a variable resovled refrerence"))
            continue

        # --- Step 1: Find candidates ---
        candidates = finder.find_candidates(
            raw_text, 
            code_block_language=code_block_language, 
            package_uris=package_uris,
            page_languages=page_languages
        )

        if not candidates:
            results.append(_make_unresolved(raw_text, "No matching candidates found"))
            continue

        context_activated = None
        # --- Step 2: Filter 1 — Context ---
        candidates, context_activated = filter_by_context(
            candidates, ref, doc_refs_by_id, all_entities_map,
            cid_to_context_entities=cid_to_context_entities,
            class_to_descendants=class_to_descendants,
        )

        # # --- Step 5: LLM Fallback ---
        # # Only invoked when multiple candidates remain and filters couldn't decide
        # llm_winner = None
        # if use_llm_fallback and len(candidates) >= 2:
        #     # First check if it's a standard library reference that escaped Filter 1
        #     is_stdlib = await llm_check_stdlib_async(raw_text, surrounding, languages)
        #     if is_stdlib:
        #         results.append(_make_unresolved(
        #             raw_text, "Filtered: stdlib/external reference (LLM)", is_llm_stdlib=True
        #         ))
        #         continue
                
        #     # If not stdlib, ask the LLM to disambiguate the remaining candidates
        #     llm_winner = await llm_disambiguate_async(raw_text, surrounding, candidates)

         # --- Step 6: Filter 4 — Strict (final decision) ---
        # if llm_winner:
        #     winners = [llm_winner]
        # else:
        has_parent = bool(ref.get("parent")) or (bool(ref.get("firstSegment")) and ref.get('probableKind') == 'unknown')
        winners = filter_strict(candidates, context_activated, has_parent=has_parent)

        if winners:
            # Build the resolved link
            linkage_parts = [f"matched '{w.name}' ({w.match_type} match)" for w in winners]
            linkage_reason = ", ".join(linkage_parts)

            # --- Step 7: Drift Detection (post-reconciliation) ---
            drifts = []
            for w in winners:
                drifts.extend(detect_drifts(raw_text, w, probable_kind))

            resolved = ResolvedLink(
                doc_ref_raw_text=raw_text,
                resolved_entity_ids=[w.entity_id for w in winners],
                resolved_entity_names=[w.name for w in winners],
                resolved_entity_parents=[w.parent_name for w in winners],
                resolved_entity_types=[w.entity_type for w in winners],
                resolved_entity_package_uris=[w.package_uri for w in winners],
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
            resolved = _make_unresolved(
                raw_text, f"Rejected: {len(candidates)} candidates but none met confidence threshold"
            )
            results.append(resolved)

    return results




def _make_unresolved(raw_text: str, reason: str, is_llm_stdlib: bool = False) -> ResolvedLink:
    """Create an unresolved link result."""
    return ResolvedLink(
        doc_ref_raw_text=raw_text,
        resolved_entity_ids=[],
        resolved_entity_names=[],
        resolved_entity_parents=[],
        resolved_entity_types=[],
        resolved_entity_package_uris=[],
        resolved_entity_line_starts=[],
        resolved_entity_line_ends=[],
        match_types=[],
        activated_filter=None,
        linkage_reason=reason,
        drifts=[],
        is_stale=True,
        is_llm_stdlib=is_llm_stdlib
    )
