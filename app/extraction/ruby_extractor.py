"""
Ruby code entity extractor using Tree-sitter.
Extracts classes, modules, public methods, and constants from Ruby source.
"""

from typing import Iterator
from tree_sitter_languages import get_parser
from app.extraction.base_extractor import BaseExtractor, CodeEntityDict
from app.extraction.internal_filters import is_internal_name, is_internal_path


# Directories/patterns to skip
SKIP_PATTERNS = [
    "spec/", "test/", "tests/", "_spec.rb", "_test.rb",
    "vendor/", "tmp/", "log/", "db/migrate/",
]

# Ruby metaprogramming hooks and lifecycle callbacks — not user-facing API surface
METAPROGRAMMING_HOOKS = {
    "method_missing", "respond_to_missing?", "initialize",
    "included", "extended", "inherited",
    "method_added", "method_removed", "method_undefined",
    "const_missing", "append_features", "prepend_features",
}


class RubyExtractor(BaseExtractor):
    """Extracts code entities from Ruby source files using Tree-sitter."""

    def __init__(self):
        self._parser = get_parser("ruby")

    def can_handle(self, file_path: str) -> bool:
        """Check if this file is a Ruby file and not in a skipped directory."""
        if not file_path.endswith(".rb"):
            return False
        if any(pattern in file_path for pattern in SKIP_PATTERNS):
            return False
        if is_internal_path(file_path):
            return False
        return True

    def _get_node_text(self, node, source_bytes: bytes) -> str:
        """Extract the text content of a Tree-sitter node."""
        return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    def _is_private_section(self, node, source_bytes: bytes) -> bool:
        """
        Check if we've passed a `private` or `protected` keyword
        by looking at preceding siblings in the class body.
        """
        prev = node.prev_named_sibling
        while prev:
            if prev.type == "identifier":
                text = self._get_node_text(prev, source_bytes)
                if text in ("private", "protected"):
                    return True
                elif text == "public":
                    return False
            elif prev.type == "call" and prev.children:
                first_child = prev.children[0]
                if first_child.type == "identifier":
                    text = self._get_node_text(first_child, source_bytes)
                    if text in ("private", "protected"):
                        return True
                    elif text == "public":
                        return False
            prev = prev.prev_named_sibling
        return False

    def _extract_method_params(self, node, source_bytes: bytes) -> str:
        """Extract method parameters as a string."""
        params_node = node.child_by_field_name("parameters")
        if params_node:
            return self._clean_signature(self._get_node_text(params_node, source_bytes))
        return ""

    def _extract_methods(
        self, body_node, parent_name: str, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """Extract public methods from a class or module body."""
        if not body_node:
            return

        for child in body_node.children:
            if child.type == "method":
                name_node = child.child_by_field_name("name")
                if not name_node:
                    continue
                method_name = self._get_node_text(name_node, source_bytes)

                # Skip metaprogramming hooks (method_missing, initialize, etc.)
                if method_name in METAPROGRAMMING_HOOKS:
                    continue

                # Skip private/internal methods
                if is_internal_name(method_name, language="ruby"):
                    continue
                if self._is_private_section(child, source_bytes):
                    continue

                params = self._extract_method_params(child, source_bytes)
                sig = f"{method_name}{params}" if params else method_name

                yield {
                    "name": method_name,
                    "type": "method",
                    "filePath": file_path,
                    "lineStart": child.start_point[0] + 1,
                    "lineEnd": child.end_point[0] + 1,
                    "signature": sig,
                    "parentName": parent_name,
                    "isExported": True,
                    "isSupportingType": False,
                }

            elif child.type == "singleton_method":
                # def self.method_name — class-level methods
                name_node = child.child_by_field_name("name")
                if not name_node:
                    continue
                method_name = self._get_node_text(name_node, source_bytes)

                # Skip metaprogramming hooks
                if method_name in METAPROGRAMMING_HOOKS:
                    continue

                if is_internal_name(method_name, language="ruby"):
                    continue

                params = self._extract_method_params(child, source_bytes)
                sig = f"self.{method_name}{params}" if params else f"self.{method_name}"

                yield {
                    "name": method_name,
                    "type": "method",
                    "filePath": file_path,
                    "lineStart": child.start_point[0] + 1,
                    "lineEnd": child.end_point[0] + 1,
                    "signature": sig,
                    "parentName": parent_name,
                    "isExported": True,
                    "isSupportingType": False,
                }

    def extract(self, file_path: str, source_bytes: bytes) -> Iterator[CodeEntityDict]:
        """Parse a Ruby file and yield all public code entities."""
        tree = self._parser.parse(source_bytes)
        root = tree.root_node

        yield from self._extract_from_body(root, file_path, source_bytes, parent_name=None)

    def _extract_from_body(
        self, node, file_path: str, source_bytes: bytes, parent_name: str | None
    ) -> Iterator[CodeEntityDict]:
        """Recursively extract entities from a node's children."""

        for child in node.children:

            if child.type == "class":
                name_node = child.child_by_field_name("name")
                if not name_node:
                    continue
                class_name = self._get_node_text(name_node, source_bytes)

                # Build fully qualified name if nested
                fq_name = f"{parent_name}::{class_name}" if parent_name else class_name

                yield {
                    "name": class_name,
                    "type": "class",
                    "filePath": file_path,
                    "lineStart": child.start_point[0] + 1,
                    "lineEnd": child.end_point[0] + 1,
                    "signature": fq_name,
                    "parentName": parent_name,
                    "isExported": True,
                    "isSupportingType": False,
                }

                # Extract methods from class body
                body = child.child_by_field_name("body")
                if body:
                    yield from self._extract_methods(body, fq_name, file_path, source_bytes)
                    # Recurse for nested classes/modules
                    yield from self._extract_from_body(body, file_path, source_bytes, fq_name)

            elif child.type == "module":
                name_node = child.child_by_field_name("name")
                if not name_node:
                    continue
                mod_name = self._get_node_text(name_node, source_bytes)

                fq_name = f"{parent_name}::{mod_name}" if parent_name else mod_name

                yield {
                    "name": mod_name,
                    "type": "class",  # Ruby modules act as namespaces/mixins
                    "filePath": file_path,
                    "lineStart": child.start_point[0] + 1,
                    "lineEnd": child.end_point[0] + 1,
                    "signature": fq_name,
                    "parentName": parent_name,
                    "isExported": True,
                    "isSupportingType": False,
                }

                # Extract methods and recurse
                body = child.child_by_field_name("body")
                if body:
                    yield from self._extract_methods(body, fq_name, file_path, source_bytes)
                    yield from self._extract_from_body(body, file_path, source_bytes, fq_name)

            elif child.type == "assignment":
                # CONSTANT = "value" — Ruby constants start with uppercase
                left = child.child_by_field_name("left")
                if left and left.type == "constant":
                    const_name = self._get_node_text(left, source_bytes)
                    yield {
                        "name": const_name,
                        "type": "constant",
                        "filePath": file_path,
                        "lineStart": child.start_point[0] + 1,
                        "lineEnd": child.end_point[0] + 1,
                        "signature": const_name,
                        "parentName": parent_name,
                        "isExported": True,
                        "isSupportingType": False,
                    }

            elif child.type == "method" and parent_name is None:
                # Top-level method (like a module function)
                name_node = child.child_by_field_name("name")
                if not name_node:
                    continue
                method_name = self._get_node_text(name_node, source_bytes)

                if is_internal_name(method_name, language="ruby"):
                    continue

                params = self._extract_method_params(child, source_bytes)
                sig = f"{method_name}{params}" if params else method_name

                yield {
                    "name": method_name,
                    "type": "function",
                    "filePath": file_path,
                    "lineStart": child.start_point[0] + 1,
                    "lineEnd": child.end_point[0] + 1,
                    "signature": sig,
                    "parentName": None,
                    "isExported": True,
                    "isSupportingType": False,
                }
