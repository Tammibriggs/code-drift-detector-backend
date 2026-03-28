"""
Filter 4: Strict Filter.
Final decision maker — picks the best candidate or rejects all.
Applies confidence scoring based on match type, kind agreement, and context signals.
"""

from app.reconciliation.candidate_finder import Candidate


# Minimum confidence score to accept a candidate
CONFIDENCE_THRESHOLD = 0.4


def filter_strict(
    candidates: list[Candidate],
    raw_text: str,
    probable_kind: str | None,
    match_type_preference: str = "exact",
) -> Candidate | None:
    """
    Filter 4: Strict Filter.

    Makes the final linking decision by scoring remaining candidates.
    Returns the best candidate if its confidence is above threshold, else None.

    Scoring factors:
    - Match type: exact > fuzzy (penalizes edit distance)
    - Kind agreement: if probableKind matches entity type
    - Parent specificity: entities with parentName score higher for qualified refs
    - Signature completeness: entities with signatures score slightly higher

    Args:
        candidates: remaining candidates after all previous filters
        raw_text: the original doc reference text
        probable_kind: the broad classification from the classifier
        match_type_preference: "exact" or "fuzzy"

    Returns:
        Best Candidate if confidence ≥ threshold, else None
    """
    if not candidates:
        return None

    # If only one candidate, check minimum viability
    if len(candidates) == 1:
        score = _score_candidate(candidates[0], raw_text, probable_kind)
        if score >= CONFIDENCE_THRESHOLD:
            return candidates[0]
        return None

    # Score all candidates
    scored = [
        (_score_candidate(c, raw_text, probable_kind), c)
        for c in candidates
    ]
    scored.sort(key=lambda x: x[0], reverse=True)

    best_score, best_candidate = scored[0]

    # Check if the best candidate is significantly better than the second
    if len(scored) >= 2:
        second_score = scored[1][0]
        # If best is not clearly better, reject (ambiguous)
        if best_score - second_score < 0.1:
            return None

    if best_score >= CONFIDENCE_THRESHOLD:
        return best_candidate

    return None


def _score_candidate(
    candidate: Candidate,
    raw_text: str,
    probable_kind: str | None,
) -> float:
    """
    Score a candidate on a 0.0-1.0 scale.
    Higher = more confident this is the correct link.
    """
    score = 0.0

    # --- Match type bonus ---
    if candidate.match_type == "exact":
        score += 0.4
    else:
        # Fuzzy match: penalize by edit distance
        score += max(0.0, 0.3 - (candidate.edit_distance * 0.1))

    # --- Kind agreement bonus ---
    if probable_kind:
        kind_score = _kind_agreement(candidate, probable_kind)
        score += kind_score * 0.3

    # --- Qualifier bonus ---
    # If the raw text has a qualifier and the candidate's parent matches
    if "." in raw_text:
        parts = raw_text.split(".")
        if len(parts) >= 2:
            qualifier = parts[-2].strip("()")
            if candidate.parent_name and candidate.parent_name == qualifier:
                score += 0.2
            elif candidate.parent_name:
                score += 0.1  # Has a parent, just doesn't match exactly

    # --- Signature completeness bonus ---
    if candidate.signature and len(candidate.signature) > len(candidate.name):
        score += 0.1

    return min(1.0, score)


def _kind_agreement(candidate: Candidate, probable_kind: str) -> float:
    """
    Check how well the candidate's entity type agrees with the probableKind.
    Returns 0.0 to 1.0.
    """
    entity_type = candidate.entity_type

    if probable_kind == "callable":
        # Callable could be function or method — both are good matches
        if entity_type in ("function", "method"):
            return 1.0
        if entity_type == "class":
            return 0.5  # Could be a constructor call
        return 0.2

    elif probable_kind == "type_like":
        # Type-like should match class, interface, type, enum
        if entity_type in ("class", "interface", "type", "enum"):
            return 1.0
        return 0.2

    elif probable_kind == "accessor":
        # Accessor should match accessor or method
        if entity_type == "accessor":
            return 1.0
        if entity_type == "method":
            return 0.5  # Property getter
        return 0.2

    elif probable_kind == "endpoint":
        # Endpoints currently don't match code entities
        return 0.1

    elif probable_kind == "cli_command":
        # CLI commands currently don't match code entities
        return 0.1

    # "unknown" — neutral
    return 0.5
