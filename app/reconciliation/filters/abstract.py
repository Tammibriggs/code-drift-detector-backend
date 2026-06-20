"""
Filter 3: Abstract Filter.

When multiple candidates share the same member name but belong to different
classes in the same inheritance hierarchy (e.g. AgentMiddleware.before_model,
SummarizationMiddleware.before_model, ModelCallLimitMiddleware.before_model),
docs typically reference the *abstract* base definition rather than a specific
subclass override.

This filter identifies which candidate parent classes are themselves ancestors
of other candidate parent classes (using the pre-computed class_to_descendants
index), and retains only the candidates from those topmost ancestor classes.
Standalone function candidates (entity_type == "function", parent_name is None)
are always preserved because they are not part of any class hierarchy.

Only runs for probable_kind in ("accessor", "property", "callable", "unknown").
"""

from app.reconciliation.candidate_finder import Candidate


def filter_by_abstract(
    candidates: list[Candidate],
    probable_kind: str | None,
    class_to_descendants: dict[str, list[str]] | None,
) -> tuple[list[Candidate], bool]:
    """
    Filter 3: Abstract Filter.

    Retains the most-abstract ancestor's version of a member when multiple
    sibling subclass overrides are present in the candidate set.

    Args:
        candidates:            Remaining candidates after the context filter.
        probable_kind:         Probable kind of the doc reference (e.g. "callable").
        class_to_descendants:  Pre-built index mapping class name → list of
                               descendant class names (built in resolver.py).

    Returns:
        (filtered_candidates, was_activated)
        was_activated is True when the filter narrowed the candidate list.
    """
    # Only applies to member-access reference kinds
    if probable_kind not in ("accessor", "property", "callable", "unknown"):
        return candidates, False

    # Only meaningful when there are multiple candidates to disambiguate
    if len(candidates) <= 1:
        return candidates, False

    # Requires the descendants index to perform hierarchy checks
    if not class_to_descendants:
        return candidates, False

    # Separate candidates into bound members (have a parent class) and
    # standalone functions (no parent — not part of a class hierarchy).
    bound = [c for c in candidates if c.parent_name and c.entity_type != "function"]
    functions = [c for c in candidates if c.entity_type == "function"]

    # Nothing to narrow if there are no bound candidates or only one parent class
    if not bound:
        return candidates, False

    # Collect the unique set of parent class names across all bound candidates
    candidate_parents: set[str] = {c.parent_name for c in bound}

    if len(candidate_parents) <= 1:
        # All bound candidates share the same parent — nothing to abstract-filter
        return candidates, False

    # For each parent class P, check whether it is an ancestor of any OTHER
    # parent class Q in the candidate set.  If so, P is more abstract than Q.
    # We use the pre-built class_to_descendants index for an O(1) per-pair
    # lookup instead of scanning all entities.
    abstract_parents: set[str] = set()
    for parent in candidate_parents:
        # Get all known descendants of this parent class
        descendants = set(class_to_descendants.get(parent, []))
        # If any other candidate parent is a descendant of this parent,
        # then this parent is the more abstract one
        if descendants & candidate_parents - {parent}:
            # abstract_parents -= (descendants & abstract_parents)
            abstract_parents.add(parent)

    if not abstract_parents:
        # No clear hierarchy among the candidate parents — leave unchanged
        return candidates, False

    # Retain candidates whose parent is one of the abstract classes found,
    # and always keep standalone function candidates
    filtered = [c for c in bound if c.parent_name in abstract_parents] + functions

    if len(filtered) < len(candidates):
        return filtered, True

    return candidates, False
