"""
Filter 3: Abstract Type Filter.
When multiple candidates remain and they share an inheritance relationship,
prefer the most concrete type that directly declares the member.
Only traces up the inheritance chain if no concrete match declares the member.
"""

from app.reconciliation.candidate_finder import Candidate


def filter_by_abstract_type(
    candidates: list[Candidate],
    all_entities: dict[str, dict] | None = None,
) -> list[Candidate]:
    """
    Filter 3: Abstract Type Filter.

    Ranks candidates by inheritance depth when multiple remain:
    - Prefer the most concrete type (the one at the bottom of the hierarchy)
    - If a parent class declares a method, and a child class also has it,
      prefer the child class's version

    Args:
        candidates: remaining candidates after context filtering
        all_entities: optional map of entity_id → entity dict for hierarchy lookups

    Returns:
        Filtered list of candidates (may be unchanged if no hierarchy info)
    """
    if len(candidates) <= 1:
        return candidates

    # Separate candidates by entity type
    type_candidates = [c for c in candidates if c.entity_type in ("class", "interface", "type")]
    member_candidates = [c for c in candidates if c.entity_type in ("method", "function", "accessor")]

    # --- For type/class candidates, prefer the most concrete type ---
    if type_candidates and not member_candidates:
        return _rank_by_concreteness(type_candidates)

    # --- For member candidates (methods), prefer the declaring type ---
    if member_candidates:
        return _rank_member_candidates(member_candidates, all_entities)

    return candidates


def _rank_by_concreteness(candidates: list[Candidate]) -> list[Candidate]:
    """
    Rank type/class candidates by concreteness.
    A type that inherits from another candidate is more concrete.
    """
    # Build a set of all candidate parent names for quick lookup
    candidate_names = {c.name for c in candidates}

    # A candidate is "abstract" if other candidates inherit from it
    concrete = []
    abstract = []

    for c in candidates:
        # Check if any other candidate lists this one in its inheritance chain
        is_parent = any(
            c.name in other.inheritance_chain
            for other in candidates
            if other is not c
        )
        if is_parent:
            abstract.append(c)
        else:
            concrete.append(c)

    # Prefer concrete types over abstract ones
    if concrete:
        return concrete

    return candidates


def _rank_member_candidates(
    candidates: list[Candidate],
    all_entities: dict[str, dict] | None,
) -> list[Candidate]:
    """
    Rank method/function candidates.
    If multiple methods with the same name exist across a hierarchy,
    prefer the one on the most concrete parent type.
    """
    if not all_entities:
        return candidates

    # Group candidates by their parent name
    parents = {c.parent_name for c in candidates if c.parent_name}
    if len(parents) <= 1:
        return candidates  # All on the same parent, no ranking needed

    # Check inheritance relationships between parent types
    # Build a map of parent_name → inheritance_chain
    parent_chains: dict[str, list[str]] = {}
    for c in candidates:
        if c.parent_name:
            parent_chains[c.parent_name] = c.inheritance_chain

    # Score each candidate: lower = more concrete
    scored: list[tuple[float, Candidate]] = []
    for c in candidates:
        score = _compute_hierarchy_depth(c.parent_name, parents, parent_chains)
        scored.append((score, c))

    scored.sort(key=lambda x: x[0])

    # Return candidates with the best (lowest) score
    best_score = scored[0][0]
    return [c for score, c in scored if score == best_score]


def _compute_hierarchy_depth(
    parent_name: str | None,
    all_parents: set[str],
    parent_chains: dict[str, list[str]],
) -> float:
    """
    Compute a depth score for a parent type.
    Lower = more concrete (preferred).
    Types that ARE inherited by other candidates score higher (more abstract).
    """
    if not parent_name:
        return 0.5  # No parent info, neutral score

    # Check if this parent is in any other candidate's inheritance chain
    is_ancestor = False
    for other_parent, chain in parent_chains.items():
        if other_parent != parent_name and parent_name in chain:
            is_ancestor = True
            break

    if is_ancestor:
        return 1.0  # Abstract parent, deprioritize

    # Check if this parent inherits from any other candidate's parent
    chain = parent_chains.get(parent_name, [])
    inherits_from_candidate = any(p in all_parents for p in chain)

    if inherits_from_candidate:
        return 0.0  # Concrete child, prioritize

    return 0.5  # No relationship found, neutral
