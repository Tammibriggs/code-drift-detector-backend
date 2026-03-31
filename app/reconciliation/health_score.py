"""
Documentation Health Score Computer.
Consumes the output of coverage_analyzer and drift_detector to produce
a single composite documentation health score on a 0-100 scale.
"""

from dataclasses import dataclass
from app.reconciliation.coverage_analyzer import CoverageReport


@dataclass
class HealthScoreResult:
    """Composite documentation health score."""
    score: int              # 0-100 overall score
    grade: str              # Letter grade: A, B, C, D, F
    coverage_percent: float # % of code entities with ≥1 doc reference
    stale_count: int        # Number of stale/obsolete doc references
    drift_count: int        # Number of detected documentation drifts
    orphan_count: int       # Number of doc pages with zero resolved links
    breakdown: dict         # Detailed score components for transparency


def compute_health_score(
    coverage_report: CoverageReport,
    drift_count: int = 0,
    orphan_page_count: int = 0,
) -> HealthScoreResult:
    """
    Compute a composite documentation health score.

    Formula:
      coverage_score  = (entities_with_≥1_ref / total_entities) * 100
      freshness_score = max(0, 100 - (stale_count * 5))
      orphan_penalty  = orphan_pages * 2
      drift_penalty   = drift_count * 3

      health = round((coverage * 0.5) + (freshness * 0.4)) - orphan_penalty - drift_penalty
      health = clamp(0, 100)

    Args:
        coverage_report: Output from analyze_coverage()
        drift_count: Number of documentation drifts detected
        orphan_page_count: Number of doc pages with zero code references

    Returns:
        HealthScoreResult with score, grade, and breakdown
    """
    # Component scores
    coverage_score = coverage_report.coverage_percent
    stale_count = coverage_report.obsolete_count
    freshness_score = max(0, 100 - (stale_count * 5))
    orphan_penalty = orphan_page_count * 2
    drift_penalty = drift_count * 3

    # Composite calculation
    raw_score = round((coverage_score * 0.5) + (freshness_score * 0.4))
    raw_score -= orphan_penalty
    raw_score -= drift_penalty
    final_score = max(0, min(100, raw_score))

    # Letter grade assignment
    grade = _score_to_grade(final_score)

    return HealthScoreResult(
        score=final_score,
        grade=grade,
        coverage_percent=coverage_report.coverage_percent,
        stale_count=stale_count,
        drift_count=drift_count,
        orphan_count=orphan_page_count,
        breakdown={
            "coverage_score": round(coverage_score, 1),
            "freshness_score": round(freshness_score, 1),
            "orphan_penalty": orphan_penalty,
            "drift_penalty": drift_penalty,
            "raw_score": raw_score,
        },
    )


def _score_to_grade(score: int) -> str:
    """Convert a numeric score (0-100) to a letter grade."""
    if score >= 90:
        return "A"
    elif score >= 75:
        return "B"
    elif score >= 60:
        return "C"
    elif score >= 40:
        return "D"
    else:
        return "F"
