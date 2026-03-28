"""
Post-Reconciliation Drift Detector.
Analyzes resolved links for documentation drift by comparing
doc reference text against the linked CodeEntity's actual signature.
Runs AFTER the filter pipeline has established the correct link.

Drift Types:
- parameter_count:  Doc and code have different numbers of parameters
- parameter_type:   A parameter's type differs between doc and code
- typo:             Levenshtein distance > 0 between doc term and entity name
- case_error:       Case-insensitive match but case-sensitive mismatch
- hierarchy:        Doc references a method on a type that doesn't declare it
- signature:        Full signature comparison differs (return type, etc.)
"""

import re
from app.reconciliation.candidate_finder import Candidate


def detect_drifts(
    raw_text: str,
    candidate: Candidate,
    probable_kind: str | None,
) -> list[dict]:
    """
    Detect all documentation drifts between a doc reference and its resolved entity.

    Args:
        raw_text: the original doc reference text (e.g., "getUserSettings(id, name)")
        candidate: the resolved Candidate entity
        probable_kind: broad classification of the doc term

    Returns:
        List of drift dicts: { type: str, detail: str }
    """
    drifts = []

    # --- 1. Typo detection ---
    typo = _detect_typo(raw_text, candidate)
    if typo:
        drifts.append(typo)

    # --- 2. Case error detection ---
    case_err = _detect_case_error(raw_text, candidate)
    if case_err:
        drifts.append(case_err)

    # --- 3. Parameter count drift ---
    param_count = _detect_parameter_count_drift(raw_text, candidate)
    if param_count:
        drifts.append(param_count)

    # --- 4. Parameter type drift ---
    param_types = _detect_parameter_type_drift(raw_text, candidate)
    drifts.extend(param_types)

    # --- 5. Hierarchy drift ---
    hierarchy = _detect_hierarchy_drift(raw_text, candidate)
    if hierarchy:
        drifts.append(hierarchy)

    # --- 6. Signature drift ---
    sig_drift = _detect_signature_drift(raw_text, candidate)
    if sig_drift:
        drifts.append(sig_drift)

    return drifts


def _extract_doc_name(raw_text: str) -> str:
    """Extract the base name from a doc reference for comparison."""
    text = raw_text.strip()
    # Strip parentheses and content
    paren_idx = text.find("(")
    if paren_idx != -1:
        text = text[:paren_idx].strip()
    # Take last segment after dots
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text.strip()


def _extract_doc_params(raw_text: str) -> list[str] | None:
    """
    Extract parameter names from a doc reference call expression.
    Returns None if no parentheses found (not a callable reference).
    Returns empty list if empty parentheses: term()
    """
    match = re.search(r"\(([^)]*)\)", raw_text)
    if match is None:
        return None

    params_str = match.group(1).strip()
    if not params_str:
        return []

    # Split on commas and clean up
    params = []
    for p in params_str.split(","):
        p = p.strip()
        if p:
            # Extract just the name (strip type annotations like "name: string")
            parts = p.split(":")
            name = parts[0].strip().lstrip("?").lstrip(".")
            if name:
                params.append(name)

    return params


def _extract_doc_qualifier(raw_text: str) -> str | None:
    """Extract the qualifier (parent type) from a qualified reference."""
    text = raw_text.strip()
    paren_idx = text.find("(")
    if paren_idx != -1:
        text = text[:paren_idx].strip()
    parts = text.split(".")
    if len(parts) >= 2:
        return parts[-2]
    return None


def _detect_typo(raw_text: str, candidate: Candidate) -> dict | None:
    """Detect typographical errors between doc term and entity name."""
    doc_name = _extract_doc_name(raw_text)
    entity_name = candidate.name

    if doc_name == entity_name:
        return None

    # Only flag as typo if it's a fuzzy match (exact match with different name = something else)
    if candidate.match_type != "fuzzy":
        return None

    return {
        "type": "typo",
        "detail": f"Doc says '{doc_name}' but code has '{entity_name}' (edit distance: {candidate.edit_distance})",
    }


def _detect_case_error(raw_text: str, candidate: Candidate) -> dict | None:
    """Detect case mismatches (same letters, different casing)."""
    doc_name = _extract_doc_name(raw_text)
    entity_name = candidate.name

    if doc_name == entity_name:
        return None

    # Case-insensitive match but case-sensitive mismatch
    if doc_name.lower() == entity_name.lower():
        return {
            "type": "case_error",
            "detail": f"Doc says '{doc_name}' but code uses '{entity_name}' (case mismatch)",
        }

    return None


def _detect_parameter_count_drift(raw_text: str, candidate: Candidate) -> dict | None:
    """Detect when doc and code have different numbers of parameters."""
    doc_params = _extract_doc_params(raw_text)
    if doc_params is None:
        return None  # Not a callable reference

    code_params = candidate.parameters
    if not code_params:
        # Entity has no parameters — if doc shows some, that's a drift
        if doc_params:
            return {
                "type": "parameter_count",
                "detail": f"Doc shows {len(doc_params)} params ({', '.join(doc_params)}) but code has none",
            }
        return None

    # Count required (non-optional) code params
    required_code_params = [p for p in code_params if not p.get("isOptional", False)]
    total_code_params = len(code_params)

    doc_count = len(doc_params)

    # Allow doc to show between required_count and total_count
    if doc_count < len(required_code_params) or doc_count > total_code_params:
        code_names = [p["name"] for p in code_params]
        return {
            "type": "parameter_count",
            "detail": (
                f"Doc shows {doc_count} params ({', '.join(doc_params)}) "
                f"but code has {total_code_params} ({', '.join(code_names)}, "
                f"{len(required_code_params)} required)"
            ),
        }

    return None


def _detect_parameter_type_drift(raw_text: str, candidate: Candidate) -> list[dict]:
    """Detect when parameter types differ between doc and code."""
    drifts = []

    # Extract typed params from doc: e.g., "foo(name: string, id: number)"
    match = re.search(r"\(([^)]*)\)", raw_text)
    if match is None:
        return drifts

    params_str = match.group(1).strip()
    if not params_str:
        return drifts

    code_params = candidate.parameters
    if not code_params:
        return drifts

    # Parse doc params with types
    doc_typed_params = []
    for p in params_str.split(","):
        p = p.strip()
        if ":" in p:
            parts = p.split(":", 1)
            name = parts[0].strip().lstrip("?").lstrip(".")
            type_str = parts[1].strip()
            doc_typed_params.append((name, type_str))

    if not doc_typed_params:
        return drifts  # No typed params in doc, can't compare

    # Compare doc params against code params by position or name
    for doc_name, doc_type in doc_typed_params:
        # Find matching code param by name
        matching_code_param = None
        for cp in code_params:
            if cp["name"] == doc_name or cp["name"].lstrip("*").lstrip("&") == doc_name:
                matching_code_param = cp
                break

        if not matching_code_param or not matching_code_param.get("type"):
            continue

        code_type = matching_code_param["type"]

        # Normalize types for comparison (strip generics, nullability)
        norm_doc = _normalize_type(doc_type)
        norm_code = _normalize_type(code_type)

        if norm_doc != norm_code:
            drifts.append({
                "type": "parameter_type",
                "detail": f"Param '{doc_name}': doc type '{doc_type}' vs code type '{code_type}'",
            })

    return drifts


def _detect_hierarchy_drift(raw_text: str, candidate: Candidate) -> dict | None:
    """
    Detect when doc references a method on a type that doesn't directly declare it.
    E.g., doc says "Collection.add()" but the method is actually on "List".
    """
    doc_qualifier = _extract_doc_qualifier(raw_text)
    if not doc_qualifier:
        return None

    if not candidate.parent_name:
        return None

    # If qualifier matches parent name, no drift
    if doc_qualifier == candidate.parent_name:
        return None

    # Case-insensitive match is not hierarchy drift
    if doc_qualifier.lower() == candidate.parent_name.lower():
        return None

    # Check if the qualifier is in the inheritance chain
    if doc_qualifier in candidate.inheritance_chain:
        return {
            "type": "hierarchy",
            "detail": (
                f"Doc references '{doc_qualifier}.{candidate.name}' "
                f"but method is declared on '{candidate.parent_name}' "
                f"('{doc_qualifier}' is an ancestor)"
            ),
        }

    # Qualifier doesn't match and isn't an ancestor — could be a more general drift
    return {
        "type": "hierarchy",
        "detail": (
            f"Doc references '{doc_qualifier}.{candidate.name}' "
            f"but method is on '{candidate.parent_name}'"
        ),
    }


def _detect_signature_drift(raw_text: str, candidate: Candidate) -> dict | None:
    """
    Detect signature-level drift by comparing return types when visible in the doc.
    E.g., doc says "foo(): string" but code says "foo(): Promise<string>"
    """
    # Check if the doc text includes a return type annotation
    # Pattern: term(...): ReturnType  or  term(...) -> ReturnType
    return_match = re.search(r"\)\s*(?::|->)\s*(\S+)", raw_text)
    if not return_match:
        return None

    doc_return_type = return_match.group(1).strip()

    # Check if the code signature has a different return type
    sig = candidate.signature
    sig_return_match = re.search(r"\)\s*(?::|->)\s*(.+)$", sig)
    if not sig_return_match:
        return None

    code_return_type = sig_return_match.group(1).strip()

    # Normalize and compare
    if _normalize_type(doc_return_type) != _normalize_type(code_return_type):
        return {
            "type": "signature",
            "detail": f"Return type: doc says '{doc_return_type}' but code has '{code_return_type}'",
        }

    return None


def _normalize_type(type_str: str) -> str:
    """
    Normalize a type string for comparison.
    Strips generics, nullability markers, whitespace.
    """
    t = type_str.strip()
    # Remove generic parameters: Map<String, Int> → Map
    t = re.sub(r"<[^>]*>", "", t)
    # Remove nullability: string? → string, String | null → String
    t = t.rstrip("?")
    t = re.sub(r"\s*\|\s*null\b", "", t)
    t = re.sub(r"\s*\|\s*undefined\b", "", t)
    # Remove whitespace
    t = t.strip()
    return t.lower()
