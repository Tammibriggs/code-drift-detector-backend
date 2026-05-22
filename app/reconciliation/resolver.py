"""
Reconciliation Resolver — Pipeline Orchestrator.
Runs the 4-filter + LLM fallback pipeline on each DocReference to find its matching CodeEntity.
Then runs post-reconciliation drift detection on resolved links.

Pipeline: Candidates → External Ref → Context → Abstract Type → [LLM Fallback] → Strict → Drift Detection
"""

from dataclasses import dataclass
from app.reconciliation.candidate_finder import CandidateFinder, Candidate
from app.reconciliation.filters.external_ref import filter_external_references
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
    Run the full reconciliation pipeline on a set of doc references.

    Pipeline order:
    1. Candidate Finder (Aho-Corasick + Levenshtein)
    2. Filter 1: External Reference (stdlib elimination)
    3. Filter 2: Context (qualifier + section/page disambiguation)
    5. LLM Fallback (optional — when 2+ candidates remain after filters 1-3)
    6. Filter 4: Strict (final confidence scoring)
    7. Drift Detection (post-reconciliation)

    Args:
        doc_refs: list of DocRefDict objects from the doc extractor
        entities: list of CodeEntity dicts from MongoDB (for the target repo)
        languages: set of languages present in the code repos (for scoped stdlib filtering)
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
        # pageURIs is now a list; pass the whole list for filtering
        package_uris = ref.get("packageURIs") or []
        page_languages = ref.get("pageLanguages") or []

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

        # --- Step 2: Filter 1 — External Reference ---
        filtered = filter_external_references(
            candidates, raw_text, probable_kind, surrounding, languages, first_segment
        )

        if filtered is None:
            # Term is a stdlib reference (caught by regex/list), skip it
            results.append(_make_unresolved(
                raw_text, "Filtered: stdlib/external reference"
            ))
            continue

        candidates = filtered

        # --- Step 3: Filter 2 — Context ---
        candidates, context_activated = filter_by_context(
            candidates, ref, doc_refs_by_id, all_entities_map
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
