"""
Coverage Analyzer.
Post-reconciliation module that identifies:
1. Obsolete documentation terms — doc references that couldn't be linked to any code entity
   (potentially referencing removed endpoints, deprecated features, or renamed APIs)
2. Undocumented entities — code entities with zero doc references pointing to them
   (missing documentation coverage)

This runs AFTER the full reconciliation pipeline has completed.
"""

from dataclasses import dataclass, field
from app.reconciliation.resolver import ResolvedLink


@dataclass
class ObsoleteDocTerm:
    """A doc reference that couldn't be linked to any code entity."""
    raw_text: str               # The unmatched term text
    extraction_source: str      # Where it was extracted from (inline_code, code_block, etc.)
    section_heading: str | None  # Section where it appears
    line_start: int             # Line number in the doc file
    probable_kind: str | None   # Classified kind (callable, type_like, etc.)
    rejection_reason: str       # Why it couldn't be linked
    severity: str               # "high", "medium", "low" — how likely this is a real problem


@dataclass
class UndocumentedEntity:
    """A code entity with no documentation references."""
    entity_id: str              # MongoDB ObjectId
    name: str                   # Entity name
    entity_type: str            # function, method, class, etc.
    parent_name: str | None     # Parent class/module
    file_path: str              # Source file
    signature: str              # Full signature
    severity: str               # "high", "medium", "low"


@dataclass
class CoverageReport:
    """Full coverage analysis result."""
    total_doc_refs: int         # Total doc references extracted
    resolved_count: int         # Successfully linked
    obsolete_count: int         # Potentially obsolete doc terms
    total_entities: int         # Total code entities in the repo
    documented_count: int       # Entities with ≥1 doc reference
    undocumented_count: int     # Entities with 0 doc references
    coverage_percent: float     # documented / total * 100
    obsolete_terms: list[ObsoleteDocTerm]
    undocumented_entities: list[UndocumentedEntity]


def analyze_coverage(
    resolved_links: list[ResolvedLink],
    doc_refs: list[dict],
    entities: list[dict],
) -> CoverageReport:
    """
    Analyze documentation coverage after reconciliation.

    Args:
        resolved_links: results from resolve_doc_references()
        doc_refs: original DocRefDict list from doc extraction
        entities: all CodeEntity dicts from the repository

    Returns:
        CoverageReport with obsolete terms and undocumented entities
    """
    # --- 1. Find obsolete doc terms (unresolved references) ---
    obsolete_terms = _find_obsolete_terms(resolved_links, doc_refs)

    # --- 2. Find undocumented entities (no doc refs point to them) ---
    documented_ids = set()
    for link in resolved_links:
        if link.resolved_entity_ids:
            documented_ids.update(link.resolved_entity_ids)
            
    undocumented = _find_undocumented_entities(entities, documented_ids)

    # --- 3. Compute coverage metrics ---
    total_entities = len(entities)
    documented_count = len(documented_ids)
    undocumented_count = total_entities - documented_count
    coverage_pct = (documented_count / total_entities * 100) if total_entities > 0 else 0.0

    resolved_count = sum(1 for l in resolved_links if l.resolved_entity_ids)

    return CoverageReport(
        total_doc_refs=len(doc_refs),
        resolved_count=resolved_count,
        obsolete_count=len(obsolete_terms),
        total_entities=total_entities,
        documented_count=documented_count,
        undocumented_count=undocumented_count,
        coverage_percent=round(coverage_pct, 1),
        obsolete_terms=obsolete_terms,
        undocumented_entities=undocumented,
    )


def _find_obsolete_terms(
    resolved_links: list[ResolvedLink],
    doc_refs: list[dict],
) -> list[ObsoleteDocTerm]:
    """
    Identify doc references that are potentially obsolete.
    These are unresolved terms that look like real code references
    (not noise, not stdlib, not CLI commands).
    """
    obsolete = []

    # Build a lookup for the original doc ref data
    ref_lookup: dict[str, dict] = {}
    for ref in doc_refs:
        key = f"{ref['rawText']}:{ref['lineStart']}"
        ref_lookup[key] = ref

    for link in resolved_links:
        if link.resolved_entity_ids:
            continue  # Successfully resolved, not obsolete

        # Find the original doc ref
        raw = link.doc_ref_raw_text
        # Try to find by rawText (imprecise, but works for most cases)
        original_ref = None
        for ref in doc_refs:
            if ref["rawText"] == raw:
                original_ref = ref
                break

        if not original_ref:
            continue

        probable_kind = original_ref.get("probableKind")
        extraction_source = original_ref.get("extractionSource", "unknown")

        # Skip terms that are unlikely to be real code references
        if probable_kind in ("cli_command", "endpoint"):
            continue  # CLI commands and endpoints are expected to be unresolved

        # Determine severity based on the probable kind and rejection reason
        severity = _assess_obsolete_severity(
            raw, probable_kind, extraction_source, link.linkage_reason
        )

        # Skip low-confidence terms that are likely just noise
        if severity == "ignore":
            continue

        obsolete.append(ObsoleteDocTerm(
            raw_text=raw,
            extraction_source=extraction_source,
            section_heading=original_ref.get("sectionHeading"),
            line_start=original_ref.get("lineStart", 0),
            probable_kind=probable_kind,
            rejection_reason=link.linkage_reason,
            severity=severity,
        ))

    return obsolete


def _assess_obsolete_severity(
    raw_text: str,
    probable_kind: str | None,
    extraction_source: str,
    rejection_reason: str,
) -> str:
    """
    Assess how likely an unresolved term represents a real documentation problem.

    Returns: "high", "medium", "low", or "ignore"
    """
    # If it was filtered as stdlib, it's not a real problem
    if "stdlib" in rejection_reason or "external" in rejection_reason:
        return "ignore"

    # Check if the term's root namespace is a well-known stdlib/runtime name
    # This catches terms like console.log, process.env that had zero candidates
    # and therefore never went through the external ref filter
    from app.reconciliation.filters.external_ref import ALL_STDLIB_NAMES
    clean = raw_text.strip()
    paren_idx = clean.find("(")
    if paren_idx != -1:
        clean = clean[:paren_idx].strip()
    if "." in clean:
        root = clean.split(".")[0]
        if root in ALL_STDLIB_NAMES:
            return "ignore"

    # Callable terms that weren't found are likely renamed/removed APIs
    if probable_kind == "callable":
        return "high"

    # Type references that weren't found are likely renamed/removed types
    if probable_kind == "type_like":
        return "high"

    # Accessor terms are medium — could be a sub-resource that was restructured
    if probable_kind == "accessor":
        return "medium"

    # Inline code references are medium — could be anything
    if extraction_source == "inline_code":
        return "medium"

    # Code block terms are lower — fragments may not perfectly match
    if extraction_source == "code_block":
        return "low"

    return "low"


def _find_undocumented_entities(
    entities: list[dict],
    documented_ids: set[str],
) -> list[UndocumentedEntity]:
    """
    Find code entities that have no documentation references.
    Prioritizes public API surface entities (non-supporting types).
    """
    undocumented = []

    for entity in entities:
        eid = str(entity.get("_id", ""))
        if eid in documented_ids:
            continue  # Already documented

        name = entity.get("name", "")
        entity_type = entity.get("type", "")
        is_supporting = entity.get("isSupportingType", False)
        is_exported = entity.get("isExported", True)

        # Skip non-exported entities
        if not is_exported:
            continue

        # Determine severity based on entity type
        severity = _assess_undocumented_severity(entity_type, is_supporting)

        undocumented.append(UndocumentedEntity(
            entity_id=eid,
            name=name,
            entity_type=entity_type,
            parent_name=entity.get("parentName"),
            file_path=entity.get("filePath", ""),
            signature=entity.get("signature", ""),
            severity=severity,
        ))

    # Sort by severity (high first), then by name
    severity_order = {"high": 0, "medium": 1, "low": 2}
    undocumented.sort(key=lambda e: (severity_order.get(e.severity, 3), e.name))

    return undocumented


def _assess_undocumented_severity(entity_type: str, is_supporting: bool) -> str:
    """
    Assess how critical it is that an entity is undocumented.

    Returns: "high", "medium", or "low"
    """
    # Supporting types (interfaces, type aliases) are lower priority
    if is_supporting:
        return "low"

    # Classes and top-level functions are highest priority
    if entity_type in ("class", "function"):
        return "high"

    # Methods on classes are medium priority
    if entity_type == "method":
        return "medium"

    # Accessors are medium — they represent sub-resource access
    if entity_type == "accessor":
        return "medium"

    # Enums, interfaces, types are lower priority
    if entity_type in ("enum", "interface", "type"):
        return "low"

    return "low"
