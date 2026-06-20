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

def _is_language_match(code_block_language: str, page_languages: list[str], entity_lang: str) -> bool:
    if code_block_language:
        return entity_lang.lower() == code_block_language.lower()
    if page_languages:
        return entity_lang.lower() in (l.lower() for l in page_languages)
    return True

def _is_package_match(ref_pkg_uris, entity_package: str | None, re_exported_from: list[str] | None = None) -> bool:
    # If no packageURIs on the ref, allow any entity
    if not ref_pkg_uris:
        return True
    # Match if the entity's primary packageURI is a substring of any ref packageURI
    if entity_package and any(entity_package in uri for uri in ref_pkg_uris):
        return True
    # Also match if any reExportedFrom entry is a substring of any ref packageURI.
    # This allows e.g. `from "langchain"` to match an entity defined in `@langchain/core`
    # that was re-exported by the `langchain` package.
    if re_exported_from:
        if any(pkg and any(pkg in uri for uri in ref_pkg_uris) for pkg in re_exported_from):
            return True
    return False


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
    count = 0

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
        code_block_language = ctx_ref.get("codeBlockLanguage", "")
        page_languages = ctx_ref.get("pageLanguages") or []

        # Match entities where the context ref name equals the canonical entity
        # name OR appears in the entity's alias list (e.g. a re-exported class
        # imported in the docs under a different name like FooBar for Foo).
        # Use a dict keyed by entity _id to deduplicate across both lookups.
        by_id: dict[str, dict] = {
            str(e["_id"]): e for e in name_to_entities.get(name, [])
        }
        for e in alias_to_entities.get(name, []):
            by_id.setdefault(str(e["_id"]), e)
        entities = list(by_id.values())
        matched = []
        for entity in entities:
            if not _is_language_match(code_block_language, page_languages, entity.get("language", "")) or not _is_package_match(ref_pkg_uris, 
                entity.get("packageURI"), entity.get("reExportedFrom")
            ):
                continue
            matched.append(entity)

        # if name == 'compile' and ctx_ref.get('lineStart') == 670 and code_block_language == 'python':
        #     print("compile:", cid, matched)
        #     count += 1

        # For non-type-like entities (like functions/methods) that don't have inheritance,
        # lookup their associated types in name_to_entities and alias_to_entities, and use
        # them in place of the matched non-type-like entities. This allows the hierarchy filter
        # to correctly trace parent classes and descendants for those return types.
        final_matched: dict[str, dict] = {}
        for e in matched:
            etype = e.get("type")
            if etype in ("class", "interface", "type", "enum"):
                # It's already a type-like entity; keep it
                final_matched[str(e["_id"])] = e
            else:
                # Resolve return/entity_packageassociated types for functions and methods
                for assoc_name in e.get("associatedType", []):
                    if not assoc_name:
                        continue
                    # Find all entities for the associated type
                    assoc_entities: dict[str, dict] = {}
                    for ae in name_to_entities.get(assoc_name, []):
                        assoc_entities[str(ae["_id"])] = ae
                    for ae in alias_to_entities.get(assoc_name, []):
                        assoc_entities.setdefault(str(ae["_id"]), ae)

                    package_assoc_entities: dict[str, dict] = {ae_id: ae for ae_id, ae in assoc_entities.items() if _is_package_match(ref_pkg_uris, 
                        ae.get("packageURI"), ae.get("reExportedFrom")
                    )}

                    assoc_entities = package_assoc_entities if package_assoc_entities else assoc_entities

                    # if name == 'compile' and ctx_ref.get('lineStart') == 670 and code_block_language == 'python':
                    #     print("Here:", assoc_name, "Package:", ref_pkg_uris, assoc_entities,)
                    #     count += 1

                    for ae_id, ae in assoc_entities.items():
                        # Only keep type-like entities (classes, interfaces, types, enums)
                        if ae.get("type") in ("class", "interface", "type", "enum") and _is_language_match(code_block_language, page_languages, ae.get("language", "")):
                            # if name == 'compile' and ctx_ref.get('lineStart') == 670 and code_block_language == 'python':
                            #     print("Here:", ae)
                            #     count += 1
                            final_matched[ae_id] = ae 
                           
                            
        cid_to_context_entities[cid] = list(final_matched.values())
        # if name == 'compile' and ctx_ref.get('lineStart') == 670 and code_block_language == 'python':
        #     print(name, cid, final_matched)
        #     count += 1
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
            # or 
            # (
            #     ref.get("firstSegment")
            #     and probable_kind == "type_like"
            #     and ref.get('functionParamScope')
            #     and extraction_source == "code_block"
            # ) 
            or  (
                root_parent 
                and root_parent.get("rawText") == root_parent.get("firstSegment")
                and root_parent.get("probableKind") == "unknown"
                and root_parent.get("extractionSource") == "code_block"
            )
        )

        if is_firstsegment_unknown or has_callback_param_scope or probable_kind == 'type_like' and not package_uris:
            if ref.get('rawText') == 'messages' and ref.get('lineStart') == 186:
                print(candidates)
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

        # if ref.get('rawText') == 'messages' and ref.get('lineStart') == 186:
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
        
        # if ref.get('rawText') == 'beforeAgent' and ref.get('lineStart') == 51:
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

        # if ref.get('rawText') == 'beforeAgent' and ref.get('lineStart') == 51:
        #     print(candidates)
            
        winners = filter_strict(candidates, context_activated, has_parent=has_parent, ref=ref)

        candidate_packages = [w.package_uri for w in winners]
        resolved_ref_assoc_types = []
        for c in winners:
            resolved_ref_assoc_types.extend(c.associated_type)
        
        resolved_ref_assoc_types = set(resolved_ref_assoc_types)
        initial_ref_assoc_type_entities = cid_to_context_entities[ref.get('_id', [])]
        final_entities = [e for e in initial_ref_assoc_type_entities if e.get('name') in resolved_ref_assoc_types]
        
        for e in final_entities:
            e.setdefault('candidatePackages', candidate_packages)
        if raw_text.split("(")[0].strip() == 'compile' and ref.get('lineStart') == 729:
            print(raw_text, winners, resolved_ref_assoc_types, '\n', cid_to_context_entities[ref.get('_id')], '\n', final_entities)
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
