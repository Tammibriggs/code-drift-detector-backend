"""
Shared internal entity filters for all extractors.

Provides a unified set of checks to determine whether a code entity
should be considered "internal" (and therefore skipped during extraction).
These checks cover common SDK conventions across all languages.
"""

import re

# ── Name-level signals ───────────────────────────────────────────────
# Leading underscore (Python, JS/TS convention)
_UNDERSCORE_PREFIX = re.compile(r"^_+")

# Suffixes commonly used for internal implementation classes/functions
_INTERNAL_SUFFIXES = ("Internal", "Impl", "Private", "Helper", "Mixin")

# Prefixes that signal internal usage
_INTERNAL_PREFIXES = ("__",)  # double underscore (Python dunder-like, TS branded)

# ── File/path-level signals ──────────────────────────────────────────
# Directories that contain internal-only code (beyond test/build dirs)
INTERNAL_PATH_PATTERNS = [
    "internal/",
    "_internal/",
    "_shims/",
    "/private/",
]

# ── JSDoc / docstring annotation signals ─────────────────────────────
_INTERNAL_ANNOTATIONS = ("@internal", "@private", "@hidden")


def is_internal_name(name: str, *, language: str = "generic") -> bool:
    """
    Check if an identifier name signals internal usage via naming conventions.

    This covers:
    - Leading underscores (_helper, __init__)
    - Internal/Impl/Private/Helper suffixes (UserServiceInternal, AuthImpl)

    Args:
        name: The identifier name to check.
        language: The source language. Go is excluded from underscore checks
                  because Go uses capitalization, not underscores.
    """
    # Go uses capitalization for export control, not underscores
    if language == "go":
        return _has_internal_suffix(name)

    # Leading underscore
    if name.startswith("_"):
        return True

    # Internal suffixes
    return _has_internal_suffix(name)


def _has_internal_suffix(name: str) -> bool:
    """Check if a name ends with a known internal suffix."""
    for suffix in _INTERNAL_SUFFIXES:
        if name.endswith(suffix) and name != suffix:
            return True
    return False


def is_internal_path(file_path: str) -> bool:
    """
    Check if a file lives in a directory that conventionally holds internal code.
    This is checked AFTER the standard skip patterns (node_modules, dist, etc.).
    """
    return any(pattern in file_path for pattern in INTERNAL_PATH_PATTERNS)


def has_internal_annotation(text: str) -> bool:
    """
    Check if a comment/docstring contains annotations that mark
    the entity as internal (@internal, @private, @hidden).
    """
    return any(tag in text for tag in _INTERNAL_ANNOTATIONS)
