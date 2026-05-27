"""
Filter 2: Context Filter.
Uses surrounding doc context to disambiguate candidates when multiple entities share a name.
Implements RecoDoc CodeEntity inheritance parameters restricting checks to class-based definitions.
"""

import re
from app.reconciliation.candidate_finder import Candidate


def _compute_name_similarity(code_term: str, parent_name: str) -> float:
    """Fallback: Compute similarity between a variable name and a class name."""
    if not code_term or not parent_name: return 0.0
    var_lower = code_term.lower()
    class_lower = parent_name.lower()

    if var_lower in class_lower or class_lower in var_lower: return 0.9
    class_words = re.findall(r"[A-Z][a-z0-9]*|[a-z][a-z0-9]*", parent_name)
    class_words_lower = [w.lower() for w in class_words]
    if var_lower in class_words_lower: return 0.7
    return 0.0


def filter_by_context(
    candidates: list[Candidate],
    ref: dict,
    doc_refs_by_id: dict,
    all_entities_map: dict,
    cid_to_context_entities: dict | None = None,
    class_to_descendants: dict | None = None,
) -> tuple[list[Candidate], str | None]:
    """
    Filter 2: Context Filter for Accessors and Callables.
    Evaluates escalating spheres of context (Immediate -> Local -> Global). 
    For each sphere, executes an interleaved short-circuit check matching CodeEntities:
    1. Context Filter (Strict exactly matching class parentName)
    2. Hierarchy Filter (Ancestors: candidate matches ancestor class parentName)
    3. Hierarchy Filter (Descendants: candidate matches descendant class parentName)
    """
    probable_kind = ref.get("probableKind")
    

    if len(candidates) <= 1:
        return candidates, None


    # [PHASE 2] Skip context filter for variable instantiations (parent is null, variableName exists)
    if ref.get("parent") is None and ref.get("variableName"):
        return candidates, None

    # Resolve parent ID to raw text (parent is a UUID, not a name)
    parent_id = ref.get("parent")
    term_parent = ""
    if parent_id:
        parent_ref = doc_refs_by_id.get(parent_id)
        if parent_ref:
            raw_parent = parent_ref.get("rawText", "")
            # Base name only to handle callables (e.g. client.auth() -> auth)
            term_parent = raw_parent.split('(')[0].strip()
    
    if probable_kind not in ("accessor", "property", "callable", "unknown"):
        return candidates, None

    ctx = ref.get("context", {})
    imm_ids = set(ctx.get("immediate", []))
    loc_ids = set(ctx.get("local", [])) - imm_ids
    glob_ids = set(ctx.get("global", [])) - imm_ids - loc_ids

    # We evaluate context spheres in order of proximity, fully interleaved
    context_spheres = [
        imm_ids,
        loc_ids,
        glob_ids
    ]

    for c_ids in context_spheres:
        if not c_ids: continue

        # Resolve context IDs to their matching code entities.
        # When the pre-computed index is available (normal path) this is a
        # trivial O(N) list-extend — all entity filtering was done once in
        # resolver.py before the main loop.  The fallback O(N×M) scan is
        # kept so the function still works if called without the index.
        context_entities = []
        if cid_to_context_entities is not None:
            for cid in c_ids:
                context_entities.extend(cid_to_context_entities.get(cid, []))
        else:
            # Fallback: original O(N×M) scan (used when index is not provided)
            for cid in c_ids:
                context_ref = doc_refs_by_id.get(cid)
                if not context_ref:
                    continue
                raw_text = context_ref.get("rawText")
                if not raw_text:
                    continue
                name = raw_text.split("(")[0].strip()
                ref_package_uris = context_ref.get("packageURIs") or []
                for entity in all_entities_map.values():
                    # Include entity if its canonical name matches the context ref name
                    # OR the context ref name appears in the entity's alias list
                    # (handles re-exported names, e.g. FooBar as alias of class Foo).
                    if (
                        entity.get("name") != name
                        and name not in entity.get("aliases", [])
                    ):
                        continue
                    if ref_package_uris:
                        entity_package = entity.get("packageURI")
                        re_exported_from = entity.get("reExportedFrom", [])
                        primary_match = entity_package and any(entity_package in uri for uri in ref_package_uris)
                        reexport_match = any(pkg and any(pkg in uri for uri in ref_package_uris) for pkg in re_exported_from)
                        if not primary_match and not reexport_match:
                            continue
                    context_entities.append(entity)
        
        # 1. Context Filter (Matches Context Class directly)
        for entity in context_entities:
            associated_type = entity.get("associatedType")
            if not associated_type: continue
            matched = [c for c in candidates if c.parent_name == associated_type]
            if matched: return matched, "context_direct"

        # 2. Context Hierarchy Filter (Ancestors of the Class)
        for entity in context_entities:
            for ancestor in entity.get("inheritanceChain", []):
                matched = [c for c in candidates if c.parent_name == ancestor]
                if matched: return matched, "context_ancestor"

        # 3. Context Hierarchy Filter (Descendants of the Class).
        # Uses the pre-computed class_to_descendants index (O(1)) instead of
        # scanning all entities (O(M)) for every context entity.
        for entity in context_entities:
            associated_type = entity.get("associatedType")
            if not associated_type:
                continue
            if class_to_descendants is not None:
                descendants = class_to_descendants.get(associated_type, [])
            else:
                # Fallback: original O(M) scan
                descendants = [
                    e.get("name") for e in all_entities_map.values()
                    if e.get("type") == "class" and associated_type in e.get("inheritanceChain", [])
                ]
            for desc_name in descendants:
                matched = [c for c in candidates if c.parent_name == desc_name]
                if matched:
                    return matched, "context_descendant"

    # 4. Fallback: Context Name Similarity
    # Handles two cases the exact context filters (1-3) can't resolve:
    # a) Nested accessor fields in code chains (e.g. client.auth.invoke() — matches
    #    "auth" to parent class "AuthClient" via substring similarity or accessor signature)
    # b) Misspelled/ambiguous class names in docs (e.g. Ketchen.list() vs Kitchen.list())
    # ranked = []
    # max_score = 0.0

    # # Pre-compute: build a set of class names that an accessor named `term_parent`
    # # provides access to (via its signature field).
    # # Multiple classes can have same-named accessor fields pointing to different classes.
    # # e.g. accessor "auth" on SupabaseClient has associatedType "AuthClient"
    # #      → candidates whose parent_name == "AuthClient" get score 1.0
    # accessor_target_classes: set[str] = set()
    # if term_parent:
    #     for e in all_entities_map.values():
    #         if e.get("type") == "accessor" and e.get("name") == term_parent:
    #             # Use associatedType (class name) instead of raw signature
    #             assoc = e.get("associatedType")
    #             if assoc:
    #                 accessor_target_classes.add(assoc)

    # for c in candidates:
    #     if not c.parent_name: continue

    #     # Type-based resolution: the accessor named term_parent points to c's parent class
    #     # e.g. term_parent="auth", c.parent_name="AuthClient" → accessor "auth" has sig "AuthClient"
    #     if c.parent_name in accessor_target_classes:
    #         score = 1.0
    #     else:
    #         # Compute similarity against the parent class name
    #         score = _compute_name_similarity(term_parent, c.parent_name)

    #     # Also compute similarity against the parent's aliases (e.g. "auth" matches alias "AuthClient")
    #     # Scope by filePath first to avoid cross-language ambiguity, then fall back to name-only
    #     parent_entity = next(
    #         (e for e in all_entities_map.values()
    #          if e.get("name") == c.parent_name and e.get("type") == "class"
    #          and e.get("filePath") == c.file_path),
    #         None
    #     )
    #     if not parent_entity:
    #         # Fallback: match by name only (cross-file parent)
    #         parent_entity = next(
    #             (e for e in all_entities_map.values()
    #              if e.get("name") == c.parent_name and e.get("type") == "class"),
    #             None
    #         )
    #     if parent_entity:
    #         for alias in parent_entity.get("aliases", []):
    #             alias_score = _compute_name_similarity(term_parent, alias)
    #             score = max(score, alias_score)

    #     if score > 0:
    #         ranked.append((score, c))
    #         max_score = max(max_score, score)

    # if probable_kind == "callable":
    #     if max_score > 0:
    #         return [c for score, c in ranked if score == max_score], "context_similarity"
    #     else:
    #         # Elimination rule: zero matching parentNames across potential candidates.
    #         # We assume it's a global function (which has no parent_name).
    #         global_funcs = [c for c in candidates if not c.parent_name]
    #         if global_funcs: return global_funcs, "context_similarity"
    #         return [], "context_similarity" # eliminate all entirely
    # # Eliminate candidates with a score less than the computed max_score        
    # elif probable_kind == "accessor":
    #     if max_score > 0:
    #         return [c for score, c in ranked if score == max_score], "context_similarity"

    return candidates, None
