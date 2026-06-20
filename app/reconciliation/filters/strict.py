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
    if has_parent and not context_activated:
        return []

    # Rule 2 (Inline Unknowns check)
    # if ref and not context_activated:
    #     is_inline_unknown_no_pkg = (
    #         ref.get("extractionSource") == "inline_code"
    #         and ref.get("probableKind") == "unknown"
    #         and not ref.get('firstSegment')
    #         and not ref.get("packageURIs")
    #     )
    #     if is_inline_unknown_no_pkg:
    #         # Filter out all candidates with entity_type of property, method and accessor
    #         candidates = [
    #             c for c in candidates 
    #             if c.entity_type not in ("property", "method", "accessor")
    #         ]

    # Rule 3 (Code Chain Functions check)
    # If a reference is part of a code chain (has firstSegment) and is not classified
    # as callable, we filter out function candidate entities since functions shouldn't
    # be linked from non-callable member chain references.
    if ref and ref.get("firstSegment") == ref.get('rawText') and ref.get("probableKind") != "callable" and ref.get("extractionSource") == "inline_code":
        candidates = [
            c for c in candidates
            if c.entity_type != "function"
        ]
    
    if ref and not ref.get('pageLanguages') and not ref.get('firstSegment'):
        candidates = [
            c for c in candidates
            if c.entity_type not in ('accessor', 'property', 'method')
        ]
    
    if ref and ref.get('extractionSource') == 'inline_code' and ref.get('probableKind') == 'unknown' and not ref.get('packageURIs') and not ref.get('pageLanguages'):
        candidates = [
            c for c in candidates
            if c.entity_type not in ('function') 
        ]

    if len(candidates) <= 1:
        return candidates

    return candidates
