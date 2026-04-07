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
    all_entities_map: dict
) -> tuple[list[Candidate], bool]:
    """
    Filter 2: Context Filter for Accessors and Callables.
    Evaluates escalating spheres of context (Immediate -> Local -> Global). 
    For each sphere, executes an interleaved short-circuit check matching CodeEntities:
    1. Context Filter (Strict exactly matching class parentName)
    2. Hierarchy Filter (Ancestors: candidate matches ancestor class parentName)
    3. Hierarchy Filter (Descendants: candidate matches descendant class parentName)
    """
    if len(candidates) <= 1:
        return candidates, False

    probable_kind = ref.get("probableKind")
    term_parent = ref.get("parent", "")
    
    if probable_kind not in ("accessor", "callable", "unknown"):
        return candidates, False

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

        # Resolve context IDs to their actual CodeEntity documents natively
        context_class_entities = []
        for cid in c_ids:
            context_ref = doc_refs_by_id.get(cid)
            if not context_ref: continue
            name = context_ref.get("rawText")
            if not name: continue
            
            # Find entities in all_entities_map mapping to this name natively
            for entity in all_entities_map.values():
                if entity.get("name") == name and entity.get("type") == "class":
                    context_class_entities.append(entity)
        
        # 1. Context Filter (Matches Context Class directly)
        for entity in context_class_entities:
            class_name = entity.get("name")
            matched = [c for c in candidates if c.parent_name == class_name]
            if matched: return matched, True

        # 2. Context Hierarchy Filter (Ancestors of the Class)
        for entity in context_class_entities:
            for ancestor in entity.get("inheritanceChain", []):
                matched = [c for c in candidates if c.parent_name == ancestor]
                if matched: return matched, True

        # 3. Context Hierarchy Filter (Descendants of the Class)
        for entity in context_class_entities:
            class_name = entity.get("name")
            
            # Find all classes that inherit from our context class
            descendants = []
            for e in all_entities_map.values():
                if e.get("type") == "class" and class_name in e.get("inheritanceChain", []):
                    descendants.append(e.get("name"))
            
            for desc_name in descendants:
                matched = [c for c in candidates if c.parent_name == desc_name]
                if matched: return matched, True

    # 4. Fallback: Context Name Similarity for sub-accessors and language ambigious static members e.g ketchen.list() vs Kitchen.list()
    ranked = []
    max_score = 0.0
    for c in candidates:
        if not c.parent_name: continue
        score = _compute_name_similarity(term_parent, c.parent_name)
        if score > 0:
            ranked.append((score, c))
            max_score = max(max_score, score)

    if probable_kind == "callable":
        if max_score > 0:
            return [c for score, c in ranked if score == max_score], True
        else:
            # Elimination rule: zero matching parentNames across potential candidates.
            # We assume it's a global function (which has no parent_name).
            global_funcs = [c for c in candidates if not c.parent_name]
            if global_funcs: return global_funcs, True
            return [], True # eliminate all entirely
    # Eliminate candidates with a score less than the computed max_score        
    elif probable_kind == "accessor":
        if max_score > 0:
            return [c for score, c in ranked if score == max_score], True

    return candidates, False
