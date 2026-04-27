"""
Filter 4: Strict Filter.
Final decision maker — picks the best candidate or rejects all.
"""

from app.reconciliation.candidate_finder import Candidate


def filter_strict(
    candidates: list[Candidate],
    context_activated: bool = False,
    has_parent: bool = False,
) -> list[Candidate]:
    """
    Filter 4: Strict Filter.

    Makes the final linking decision.
    If no candidates, returns an empty list.

    Rule 1 (Qualified Refs): If the reference has a parent (e.g. client.list())
    but the context filter was not activated (meaning no context class matched),
    we reject all candidates to avoid false positive cross-class matches.

    Args:
        candidates: remaining candidates after all previous filters
        context_activated: whether a context filter matched
        has_parent: whether the documentation reference has a parentID

    Returns:
        Chosen Candidate list
    """
    if not candidates:
        return []

    # If the reference is qualified but context-based disambiguation failed,
    # we don't trust the name-only candidates.
    if has_parent and not context_activated:
        return []

    return candidates
