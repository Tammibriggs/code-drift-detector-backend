"""
Filter 2: Context Filter.
Uses surrounding doc context to disambiguate candidates when multiple entities share a name.
Implements RecoDoc CodeEntity inheritance parameters restricting checks to class-based definitions.
"""

from bson import dbref
from typing import Dict
import re
from app.reconciliation.candidate_finder import Candidate
from rich import print 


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
    has_parent: bool = False,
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

    if len(candidates) <= 1 and not has_parent and not ref.get('context', {}).get('immediate'):
        return candidates, None

    if probable_kind not in ("accessor", "property", "callable", "unknown"):
        return candidates, None

    if ref.get("packageURIs"):
        return candidates, None

    ctx = ref.get("context", {})
    imm_ids = ctx.get("immediate", [])
    loc_ids = ctx.get("local", [])
    glob_ids = ctx.get("global", [])

    # We evaluate context spheres in order of proximity, fully interleaved
    context_spheres = [
        imm_ids,
        loc_ids,
        glob_ids
    ]

    # if ref.get('rawText').split("(")[0].strip() == 'values' and ref.get('lineStart') == 416:
    #     print(ref)
        
    count = 0
    # if count < 1 and ref.get('rawText').split("(")[0].strip() in 'compile' and ref.get('lineStart') == 689:
    #         print(ref)
    #         count += 1

    target_package_length: int | None = None

    for c_ids in context_spheres:
        if not c_ids: continue

        # Resolve context IDs to their matching code entities.
        # When the pre-computed index is available (normal path) this is a
        # trivial O(N) list-extend — all entity filtering was done once in
        # resolver.py before the main loop.  The fallback O(N×M) scan is
        # kept so the function still works if called without the index.
        context_entities: dict[str, list] = {}

        if cid_to_context_entities is not None:
            for cid in c_ids:
                context_entities.setdefault(cid, []).extend(cid_to_context_entities.get(cid, []))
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
                    context_entities.setdefault(cid, []).append(entity)

        # if count < 1 and ref.get('rawText').split("(")[0].strip() == 'values' and ref.get('lineStart') == 416:
        #     print(context_entities)
        #     count += 1

        matched = []
        direct_filter = False
        ancestor_filter = False
        # 1. Context Filter (Matches Context Class directly)
        for cid, entities in context_entities.items():
            if direct_filter:
                break # Proceed to the ancestor filter
            for entity in entities:
                associated_types = entity.get("associatedType")
                if not target_package_length:
                    similar_entity_packages = [e.get('packageURI') for e in entities if e.get('name') == entity.get('name')]
                # if ref.get('rawText').split("(")[0].strip() == 'compile' and ref.get('lineStart') == 713:
                #     ctx_ref_name = doc_refs_by_id[cid].get('rawText').split("(")[0]
                #     print(entity, similar_entity_packages, (cid, ctx_ref_name))
                #     count += 1
                for assoc_type in associated_types:
                    new_matched = [
                        c for c in candidates
                        if c.parent_name == assoc_type and c.package_uri in similar_entity_packages
                        or (probable_kind == 'unknown' and ref.get('extractionSource') == 'inline_code' and c.entity_type == 'function') # [might overfit, prevent filtering out functions]
                    ]

                    # if ref.get('rawText') == 'tool_call_id' and ref.get('lineStart') == 11:
                    #     print(new_matched)

                    if target_package_length and matched:
                        new_matched = [
                            nm for nm in new_matched
                            if nm.package_uri not in [m.package_uri for m in matched]
                        ]
                    
                    matched.extend(new_matched)

                    matched_without_func = [m for m in matched if m.entity_type != 'function']
                    
                    if matched_without_func:
                        direct_filter = True
                        target_package_length = len(set(similar_entity_packages))
                        context_ref_packages_length = len(doc_refs_by_id.get(cid).get('packageURIs'))
                        if target_package_length < context_ref_packages_length and len(set(matched)) < target_package_length:
                            # if ref.get('rawText').split("(")[0].strip() == 'tool_call_id' and ref.get('lineStart') == 11:
                            #     print("new:", set(matched))
                            break

                        # if ref.get('rawText').split("(")[0].strip() in ('tool_call_id') and ref.get('lineStart') == 11:
                        #         ctx_ref_name = doc_refs_by_id[cid].get('rawText').split("(")[0]
                        #         # print(doc_refs_by_id[cid])
                        #         print("new:", entities, set(matched), similar_entity_packages, (cid, ctx_ref_name))
                        context_entity_package_match = [m for m in matched if entity.get('candidatePackages') and m.package_uri in entity.get('candidatePackages')] # [might overfit]
                        matched = context_entity_package_match if len(context_entity_package_match) else matched
                        # if ref.get('rawText').split("(")[0].strip() in ('tool_call_id') and ref.get('lineStart') == 11:
                        #         ctx_ref_name = doc_refs_by_id[cid].get('rawText').split("(")[0]
                        #         print("new:", entities, set(matched), similar_entity_packages, (cid, ctx_ref_name))
                        return list(set(matched)),  "context_direct"

        # if ref.get('rawText').split("(")[0].strip() == 'toolCalls' and ref.get('lineStart') == 27 and ref.get('filePath') == '/home/tammibriggs/Desktop/Code/Python/fluentdocs-agent/test/docs/langchain/frontend/tool-calling.mdx':
        #                 print(matched)
        # 2. Context Hierarchy Filter (Ancestors of the Class)
        for cid, entities in context_entities.items():
            if ancestor_filter:
                return list(set(matched)), "context_ancestor"
            for entity in entities:
                for ancestor in entity.get("inheritanceChain", []):
                    # if ref.get('rawText').split("(")[0].strip() in 'invoke' and ref.get('lineStart') == 578:
                    #         print("Ancestor:", cid, ancestor, entities)

                    if matched and entity.get('name') in [m.name for m in matched]:
                        continue

                    new_matched = [c for c in candidates if c.parent_name == ancestor]
                   
                    if new_matched: 
                        matched.extend(new_matched)
                        # if ref.get('rawText').split("(")[0].strip() == 'value' and ref.get('lineStart') == 172:
                        #     ctx_ref_name = doc_refs_by_id[cid].get('rawText').split("(")[0]
                        #     print("Messages:", entity, matched, (cid, ctx_ref_name))
                        ancestor_filter = True
                        context_entity_package_match = [m for m in matched if entity.get('candidatePackages') and m.package_uri in entity.get('candidatePackages')] # [might overfit]
                        matched = context_entity_package_match if len(context_entity_package_match) else matched
                        target_package_length = len(similar_entity_packages)
                        if len(set(matched)) < target_package_length:
                            break
                        
                        return list(set(matched)), "context_ancestor"

        # 3. Context Hierarchy Filter (Descendants of the Class).
        # Uses the pre-computed class_to_descendants index (O(1)) instead of
        # scanning all entities (O(M)) for every context entity.
        for cid, entities in context_entities.items():
            for entity in entities:
                associated_types = entity.get("associatedType")
                if not associated_types or not isinstance(associated_types, list):
                    continue
                for assoc_type in associated_types:
                    if class_to_descendants is not None:
                        descendants = class_to_descendants.get(assoc_type, [])

                    else:
                        # Fallback: original O(M) scan
                        descendants = [
                            e.get("name") for e in all_entities_map.values()
                            if e.get("type") == "class" and assoc_type in e.get("inheritanceChain", [])
                        ]
                    for desc_name in descendants:
                        matched.extend([c for c in candidates if c.parent_name == desc_name])
                        if matched:
                            # if ref.get('rawText').split("(")[0].strip() == 'tool_calls' and ref.get('lineStart') == 154:
                            #     ctx_ref_name = doc_refs_by_id[cid].get('rawText').split("(")[0]
                            #     print("new:", entities, set(matched), (cid, ctx_ref_name))
                            context_entity_package_match = [m for m in matched if entity.get('candidatePackages') and m.package_uri in entity.get('candidatePackages')] # [might overfit]
                            matched = context_entity_package_match if len(context_entity_package_match) else matched
                            return list(set(matched)), "context_descendant"


    return candidates, None


def find_activating_context_ids(
    candidates: list[Candidate],
    ref: dict,
    doc_refs_by_id: dict,
    all_entities_map: dict,
    cid_to_context_entities: dict | None = None,
    class_to_descendants: dict | None = None,
) -> dict[str, frozenset[str]]:
    """
    Identifies which context IDs from a ref's local and global context spheres
    would activate the context filter (produce a match for at least one candidate).

    Unlike filter_by_context, this function does NOT short-circuit on the first
    match — it scans ALL local and global context IDs and returns a dict mapping
    each activating CID to the frozenset of entity_ids that the context filter
    matched for that CID (mirroring filter_by_context's matched list), via any
    of the three stages:
      1. Direct match  (candidate parent_name == entity's associatedType)
      2. Ancestor match (candidate parent_name in entity's inheritanceChain)
      3. Descendant match (candidate parent_name is a known subclass of associatedType)

    Only local and global spheres are checked; immediate is intentionally excluded.
    Used to pre-screen the LLM candidate pool for target parameter resolution.
    Callers can use .keys() to get the set of activating CIDs, and compare the
    frozenset values to detect when all contexts agree on the same candidates.
    """
    if not candidates:
        return {}

    probable_kind = ref.get("probableKind")
    if probable_kind not in ("accessor", "property", "callable", "unknown"):
        return {}

    ctx = ref.get("context", {})
    # Only local and global — immediate is excluded by design
    all_cids = list(ctx.get("local") or []) + list(ctx.get("global") or [])

    # Maps each activating CID -> frozenset of entity_ids matched by the context filter
    activating: dict[str, frozenset[str]] = {}

    for cid in all_cids:
        if cid in activating:
            continue  # Already confirmed — skip redundant work

        # Resolve this context ID to its matching code entities
        context_entities_for_cid: list = []
        if cid_to_context_entities is not None:
            context_entities_for_cid = cid_to_context_entities.get(cid, [])
        else:
            # Fallback O(N) scan when the pre-built index is unavailable
            context_ref = doc_refs_by_id.get(cid)
            if not context_ref:
                continue
            raw_text = context_ref.get("rawText", "")
            name = raw_text.split("(")[0].strip()
            if not name:
                continue
            ref_pkg_uris = context_ref.get("packageURIs") or []
            for entity in all_entities_map.values():
                if (
                    entity.get("name") != name
                    and name not in entity.get("aliases", [])
                ):
                    continue
                if ref_pkg_uris:
                    entity_package = entity.get("packageURI")
                    re_exported_from = entity.get("reExportedFrom", [])
                    primary_match = entity_package and any(entity_package in uri for uri in ref_pkg_uris)
                    reexport_match = any(pkg and any(pkg in uri for uri in ref_pkg_uris) for pkg in re_exported_from)
                    if not primary_match and not reexport_match:
                        continue
                context_entities_for_cid.append(entity)

        if not context_entities_for_cid:
            continue

        # The candidates matched by the context filter for this CID (mirrors filter_by_context's
        # matched list). Populated by whichever stage first produces a match.
        cid_matched: list[Candidate] = []

        # --- Stage 1: Direct match (candidate parent_name == entity's associatedType) ---
        for entity in context_entities_for_cid:
            associated_types = entity.get("associatedType") or []
            for assoc_type in associated_types:
                matched = [
                    c for c in candidates
                    if c.parent_name == assoc_type
                    or (
                        probable_kind == "unknown"
                        and ref.get("extractionSource") == "inline_code"
                        and c.entity_type == "function"
                    )
                ]
                # Only count non-function matches as a true direct activation
                if any(m.entity_type != "function" for m in matched):
                    cid_matched = matched
                    # if ref.get('rawText').split("(")[0].strip() == 'tasks' and ref.get('lineStart') == 462:
                    #     print(doc_refs_by_id.get(cid).get('rawText'), matched)
                    break
            if cid_matched:
                break

        if cid_matched:
            activating[cid] = frozenset(c.entity_id for c in cid_matched)
            continue

        # --- Stage 2: Ancestor match (candidate parent_name in inheritanceChain) ---
        for entity in context_entities_for_cid:
            for ancestor in entity.get("inheritanceChain", []):
                matched = [c for c in candidates if c.parent_name == ancestor]
                if matched:
                    cid_matched = matched
                    break
            if cid_matched:
                break

        if cid_matched:
            activating[cid] = frozenset(c.entity_id for c in cid_matched)
            continue

        # --- Stage 3: Descendant match (candidate parent_name is a subclass of associatedType) ---
        for entity in context_entities_for_cid:
            associated_types = entity.get("associatedType") or []
            if not associated_types or not isinstance(associated_types, list):
                continue
            for assoc_type in associated_types:
                if class_to_descendants is not None:
                    descendants = class_to_descendants.get(assoc_type, [])
                else:
                    descendants = [
                        e.get("name") for e in all_entities_map.values()
                        if e.get("type") == "class" and assoc_type in e.get("inheritanceChain", [])
                    ]
                matched = [c for c in candidates if c.parent_name in descendants and c.parent_name]
                if matched:
                    cid_matched = matched
                    break
            if cid_matched:
                break

        if cid_matched:
            activating[cid] = frozenset(c.entity_id for c in cid_matched)

    return activating
