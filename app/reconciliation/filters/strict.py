"""
Filter 4: Strict Filter.
Final decision maker — picks the best candidate or rejects all.
"""

from app.reconciliation.candidate_finder import Candidate


def filter_strict(
    candidates: list[Candidate],
    context_activated: bool = False,
) -> list[Candidate] | None:
    """
    Filter 4: Strict Filter.

    Makes the final linking decision.
    If no candidates, returns None.
    If one candidate, returns it.
    If more than one candidate, returns the first one if a context filter was activated,
    otherwise returns None.

    Args:
        candidates: remaining candidates after all previous filters
        context_activated: whether context filter matched

    Returns:
        Chosen Candidate list or None
    """
    if not candidates:
        return None

    # if len(candidates) == 1:
    #     return candidates[0]

    # # If more than one candidate left, only use the first one if we had context activation
    # if context_activated:
    #     return candidates[0]

    return candidates
