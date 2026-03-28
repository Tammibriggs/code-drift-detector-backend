"""
Classifier for documentation reference terms.
Assigns a broad `probableKind` to extracted code-like terms based on syntax.
The classification is a coarse hint — context filters refine it during reconciliation.
"""

import re


# Common patterns for endpoint detection
ENDPOINT_PATTERN = re.compile(
    r"^(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s+/",
    re.IGNORECASE,
)
# Path-like patterns (e.g., /api/v1/users, /users/:id)
PATH_PATTERN = re.compile(r"^/[a-zA-Z0-9_/:.\-{}]+$")

# CLI command patterns (e.g., --flag, -f, $ command)
CLI_FLAG_PATTERN = re.compile(r"^--?[a-zA-Z]")
CLI_COMMAND_PATTERN = re.compile(r"^\$\s+\w+")


def classify_term(raw_text: str) -> str:
    """
    Classify an extracted documentation term into a broad category.

    Categories:
    - "callable"    — has parentheses (could be function OR method)
    - "type_like"   — PascalCase without parentheses (class, interface, enum)
    - "accessor"    — Parent.term without parentheses (sub-resource access)
    - "endpoint"    — HTTP method + path or path-like pattern
    - "cli_command" — CLI flags or shell commands
    - "unknown"     — cannot be classified syntactically

    Returns the probableKind string.
    """
    text = raw_text.strip()

    if not text:
        return "unknown"

    # Check for endpoint patterns first (most specific)
    if ENDPOINT_PATTERN.match(text):
        return "endpoint"
    if PATH_PATTERN.match(text) and "/" in text:
        return "endpoint"

    # Check for CLI patterns
    if CLI_FLAG_PATTERN.match(text):
        return "cli_command"
    if CLI_COMMAND_PATTERN.match(text):
        return "cli_command"

    # Check for callable (has parentheses)
    # Handles: term(), term(a, b), Parent.term(), Parent.term(args)
    if "(" in text and ")" in text:
        return "callable"

    # Check for accessor (dot-separated, no parens)
    # Handles: client.users, API.KitchenSink
    if "." in text and "(" not in text:
        return "accessor"

    # Check for type_like (PascalCase, no parens, no dots)
    # Must start with uppercase and contain at least one lowercase
    if text[0].isupper() and any(c.islower() for c in text):
        return "type_like"

    # Check for SCREAMING_SNAKE_CASE constants — treat as type_like
    if text.isupper() and "_" in text:
        return "type_like"

    return "unknown"
