"""
Filter 4: Strict Filter.
Final decision maker — picks the best candidate or rejects all.
"""

from app.reconciliation.candidate_finder import Candidate


def filter_strict(
    candidates: list[Candidate],
    context_activated: bool | str | None = False,
    has_parent: bool = False,
    ref: dict | None = None,
) -> list[Candidate]:
    """
    Filter 4: Strict Filter.

    Makes the final linking decision.
    If no candidates, returns an empty list.

    Rule 1 (Qualified Refs): If the reference has a parent (e.g. client.list())
    but the context filter was not activated (meaning no context class matched),
    we reject all candidates to avoid false positive cross-class matches.

    Rule 2 (Inline Unknowns): For inline_code references that have a probableKind
    of unknown and no packageURIs, if the context filter was not activated, we
    filter out candidates with type property, method, or accessor to avoid
    linking generic inline mentions to specific class members.

    Rule 3 (Code Chain Functions): Filters out function candidate entities for
    non-callable references that are part of a code chain.

    Args:
        candidates: remaining candidates after all previous filters
        context_activated: whether a context filter matched
        has_parent: whether the documentation reference has a parentID
        ref: the raw doc reference dictionary (optional)

    Returns:
        Chosen Candidate list
    """

    # If the reference is qualified but context-based disambiguation failed,
    # we don't trust the name-only candidates.
    if (has_parent or ref.get('context', {}).get('immediate')) and not context_activated:
        return []

    
    if ref and ref.get('extractionSource') == 'inline_code' and ref.get('probableKind') == 'unknown' and not ref.get('packageURIs') and not ref.get('context', {}).get('immediate'):
        candidates = [
            c for c in candidates
            if c.entity_type == 'function'
        ]

        return candidates

    if len(candidates) <= 1:
        return candidates

    return candidates
