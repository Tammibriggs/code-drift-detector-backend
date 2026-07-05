"""
Shared entity index building for the reconciliation pipeline.

All entity-derived indices (CandidateFinder, entity name/alias maps,
class hierarchy, and context-entity mappings) are built once per pipeline
run and threaded through every step that needs them — post-processing,
parameter resolution, and the main reconciliation resolver.

Building once avoids the O(N) construction cost being paid separately in
resolve_parameter_parents_with_llm, reverse_no_package_type_labels, and
resolve_doc_references.

Language/package matching utilities live here too, since they are needed
during index construction and by every consumer.
"""

from dataclasses import dataclass
from app.reconciliation.candidate_finder import CandidateFinder


# ---------------------------------------------------------------------------
# Matching utilities (previously duplicated in resolver.py and post_processing.py)
# ---------------------------------------------------------------------------

def is_language_match(code_block_language: str, page_languages: list[str], entity_lang: str) -> bool:
    """Return True if the entity language matches the reference's language context."""
    if code_block_language:
        return entity_lang.lower() == code_block_language.lower()
    if page_languages:
        return entity_lang.lower() in (lang.lower() for lang in page_languages)
    return True


def is_package_match(
    ref_pkg_uris: list[str],
    entity_package: str | None,
    re_exported_from: list[str] | None = None,
) -> bool:
    """Return True if the entity's package matches any of the reference's package URIs.
    
    If no packageURIs are on the ref, any entity is allowed (permissive default).
    Matches if the entity's primary packageURI is a substring of any ref packageURI,
    or if any reExportedFrom entry is a substring of any ref packageURI.
    """
    if not ref_pkg_uris:
        return True
    if entity_package and any(entity_package in uri for uri in ref_pkg_uris):
        return True
    if re_exported_from:
        if any(pkg and any(pkg in uri for uri in ref_pkg_uris) for pkg in re_exported_from):
            return True
    return False


# ---------------------------------------------------------------------------
# EntityIndices dataclass
# ---------------------------------------------------------------------------

@dataclass
class EntityIndices:
    """Pre-computed indices over code entities for fast lookups.
    
    Built once per pipeline run via build_entity_indices() and shared across
    post-processing, parameter resolution, and reconciliation steps.
    """

    # Aho-Corasick automaton + fuzzy index for candidate lookup
    finder: CandidateFinder

    # entity _id (str) → entity dict
    all_entities_map: dict[str, dict]

    # canonical entity name → list of entities with that name
    name_to_entities: dict[str, list[dict]]

    # alias name → list of entities that carry that alias
    alias_to_entities: dict[str, list[dict]]

    # ancestor class name → list of descendant class names
    # Built from inheritanceChain on class entities — replaces O(M) scans
    # inside the descendant hierarchy filter.
    class_to_descendants: dict[str, list[str]]


# ---------------------------------------------------------------------------
# Builder functions
# ---------------------------------------------------------------------------

def build_entity_indices(entities: list[dict]) -> EntityIndices:
    """Build all entity-derived indices in a single O(N) pass over entities.
    
    Should be called once per pipeline run, after code-entity extraction and
    alias/re-export post-processing are complete.
    """
    finder = CandidateFinder(entities)
    all_entities_map: dict[str, dict] = {str(e["_id"]): e for e in entities}

    # canonical name → entities
    name_to_entities: dict[str, list[dict]] = {}
    for entity in entities:
        name = entity.get("name", "")
        if name:
            name_to_entities.setdefault(name, []).append(entity)

    # alias → entities (handles re-exported names like FooBar as alias of Foo)
    alias_to_entities: dict[str, list[dict]] = {}
    for entity in entities:
        for alias in entity.get("aliases", []):
            if alias:
                alias_to_entities.setdefault(alias, []).append(entity)

    # ancestor class → descendant class names
    class_to_descendants: dict[str, list[str]] = {}
    for entity in entities:
        if entity.get("type") == "class":
            for ancestor in entity.get("inheritanceChain", []):
                class_to_descendants.setdefault(ancestor, []).append(entity.get("name", ""))

    return EntityIndices(
        finder=finder,
        all_entities_map=all_entities_map,
        name_to_entities=name_to_entities,
        alias_to_entities=alias_to_entities,
        class_to_descendants=class_to_descendants,
    )


def build_cid_to_context_entities(
    doc_refs_by_id: dict[str, dict],
    indices: EntityIndices,
) -> dict[str, list[dict]]:
    """Build context-ref-ID → pre-filtered matching code entities index.
    
    For each doc-ref ID that may appear in a context sphere, resolves it to
    the list of code entities it matches — filtering by packageURIs, language,
    and associated-type resolution — so that filter_by_context / find_activating_context_ids
    can do a trivial O(1) lookup instead of an O(N) entity scan per call.
    
    This function consolidates the previously duplicated ~60-line block that
    lived separately in resolver.py (L138-L215) and post_processing.py (L981-L1021).
    
    IMPORTANT: The resolver mutates entries in this dict during its main loop
    (adding 'candidatePackages' to matched entities). Callers that share this
    dict with the resolver should pass a shallow copy:
        resolver_cid_map = dict(cid_to_context_entities)
    The shallow copy is safe because the mutation is only additive (setdefault)
    and the post-processing steps finish before the resolver runs.
    """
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

        # Deduplicate by entity _id across canonical name + alias lookups
        by_id: dict[str, dict] = {
            str(e["_id"]): e for e in indices.name_to_entities.get(name, [])
        }
        for e in indices.alias_to_entities.get(name, []):
            by_id.setdefault(str(e["_id"]), e)

        # Filter by language and package
        matched = [
            e for e in by_id.values()
            if is_language_match(code_block_language, page_languages, e.get("language", ""))
            and is_package_match(ref_pkg_uris, e.get("packageURI"), e.get("reExportedFrom"))
        ]

        # For non-type-like entities (functions/methods), resolve their associated types
        # so the hierarchy filter can trace parent classes and descendants for them.
        final_matched: dict[str, dict] = {}
        for e in matched:
            etype = e.get("type")
            if etype in ("class", "interface", "type", "enum"):
                # Already a type-like entity — keep directly
                final_matched[str(e["_id"])] = e
            else:
                # Resolve associated types for functions/methods
                for assoc_name in e.get("associatedType", []) or []:
                    if not assoc_name:
                        continue
                    # Gather all entities for the associated type (name + alias)
                    assoc_by_id: dict[str, dict] = {
                        str(ae["_id"]): ae
                        for ae in indices.name_to_entities.get(assoc_name, [])
                    }
                    for ae in indices.alias_to_entities.get(assoc_name, []):
                        assoc_by_id.setdefault(str(ae["_id"]), ae)

                    # Prefer package-matched associated entities when available
                    pkg_filtered = {
                        ae_id: ae for ae_id, ae in assoc_by_id.items()
                        if is_package_match(ref_pkg_uris, ae.get("packageURI"), ae.get("reExportedFrom"))
                    }
                    assoc_by_id = pkg_filtered if pkg_filtered else assoc_by_id

                    for ae_id, ae in assoc_by_id.items():
                        if ae.get("type") in ("class", "interface", "type", "enum") and is_language_match(
                            code_block_language, page_languages, ae.get("language", "")
                        ):
                            final_matched[ae_id] = ae

        cid_to_context_entities[cid] = list(final_matched.values())

    return cid_to_context_entities
