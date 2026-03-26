"""
Java code entity extractor using Tree-sitter.
Extracts public classes, interfaces, methods, enums, and constants.
"""

from typing import Iterator
from tree_sitter_languages import get_parser
from app.extraction.base_extractor import BaseExtractor, CodeEntityDict
from app.extraction.internal_filters import is_internal_name, is_internal_path, has_internal_annotation


# Directories/patterns to skip
SKIP_PATTERNS = [
    "test/", "tests/", "Test.java", "Tests.java",
    "build/", "target/", ".gradle/", "generated/",
    "src/test/", "examples/",
]


class JavaExtractor(BaseExtractor):
    """Extracts code entities from Java source files using Tree-sitter."""

    def __init__(self):
        self._parser = get_parser("java")

    def can_handle(self, file_path: str) -> bool:
        """Check if this file is a Java file and not in a skipped directory."""
        if not file_path.endswith(".java"):
            return False
        if any(pattern in file_path for pattern in SKIP_PATTERNS):
            return False
        if is_internal_path(file_path):
            return False
        return True

    def _get_node_text(self, node, source_bytes: bytes) -> str:
        """Extract the text content of a Tree-sitter node."""
        return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    def _has_internal_javadoc(self, node, source_bytes: bytes) -> bool:
        """
        Check if a declaration has a preceding Javadoc comment containing
        @internal, @private, @hidden, or @hide (Android convention).
        """
        prev = node.prev_named_sibling
        if prev and prev.type in ("block_comment", "line_comment"):
            comment_text = self._get_node_text(prev, source_bytes)
            if has_internal_annotation(comment_text) or "@hide" in comment_text:
                return True
        return False

    def _is_public(self, node, source_bytes: bytes) -> bool:
        """Check if a declaration has the 'public' modifier."""
        for child in node.children:
            if child.type == "modifiers":
                mod_text = self._get_node_text(child, source_bytes)
                return "public" in mod_text
        return False

    def _is_private_or_protected(self, node, source_bytes: bytes) -> bool:
        """Check if a declaration has private or protected modifiers."""
        for child in node.children:
            if child.type == "modifiers":
                mod_text = self._get_node_text(child, source_bytes)
                return "private" in mod_text or "protected" in mod_text
        return False

    def _extract_method_signature(self, node, source_bytes: bytes) -> str:
        """Build a readable method signature including name, params, and return type."""
        name = ""
        params = ""
        return_type = ""

        name_node = node.child_by_field_name("name")
        if name_node:
            name = self._get_node_text(name_node, source_bytes)

        params_node = node.child_by_field_name("parameters")
        if params_node:
            params = self._get_node_text(params_node, source_bytes)

        type_node = node.child_by_field_name("type")
        if type_node:
            return_type = self._get_node_text(type_node, source_bytes) + " "

        return self._clean_signature(f"{return_type}{name}{params}")

    def _extract_class_members(
        self, class_node, class_name: str, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """Extract public methods, and constants from a class body."""
        body = node = class_node.child_by_field_name("body")
        if not body:
            return

        for member in body.children:

            if member.type == "method_declaration":
                # public ReturnType methodName(params) { ... }
                if self._is_private_or_protected(member, source_bytes):
                    continue

                name_node = member.child_by_field_name("name")
                if not name_node:
                    continue
                method_name = self._get_node_text(name_node, source_bytes)

                # Skip internal method names (e.g., _helper, processInternal)
                if is_internal_name(method_name, language="java"):
                    continue

                # Skip methods with @internal/@hide Javadoc
                if self._has_internal_javadoc(member, source_bytes):
                    continue

                yield {
                    "name": method_name,
                    "type": "method",
                    "filePath": file_path,
                    "lineStart": member.start_point[0] + 1,
                    "lineEnd": member.end_point[0] + 1,
                    "signature": self._extract_method_signature(member, source_bytes),
                    "parentName": class_name,
                    "isExported": True,
                    "isSupportingType": False,
                }

            elif member.type == "field_declaration":
                # public static final String CONSTANT = "value"
                if not self._is_public(member, source_bytes):
                    continue

                mod_text = ""
                for child in member.children:
                    if child.type == "modifiers":
                        mod_text = self._get_node_text(child, source_bytes)
                        break

                # Only extract public static final fields (constants)
                if "static" in mod_text and "final" in mod_text:
                    for child in member.children:
                        if child.type == "variable_declarator":
                            name_node = child.child_by_field_name("name")
                            if name_node:
                                const_name = self._get_node_text(name_node, source_bytes)
                                yield {
                                    "name": const_name,
                                    "type": "constant",
                                    "filePath": file_path,
                                    "lineStart": member.start_point[0] + 1,
                                    "lineEnd": member.end_point[0] + 1,
                                    "signature": const_name,
                                    "parentName": class_name,
                                    "isExported": True,
                                    "isSupportingType": False,
                                }

    def extract(self, file_path: str, source_bytes: bytes) -> Iterator[CodeEntityDict]:
        """Parse a Java file and yield all public code entities."""
        tree = self._parser.parse(source_bytes)
        root = tree.root_node

        # Walk through program children to find top-level declarations
        for child in root.children:
            yield from self._extract_declaration(child, file_path, source_bytes)

    def _extract_declaration(
        self, node, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """Extract entities from a class, interface, or enum declaration."""

        if node.type == "class_declaration":
            if not self._is_public(node, source_bytes):
                return

            name_node = node.child_by_field_name("name")
            if not name_node:
                return
            name = self._get_node_text(name_node, source_bytes)

            # Skip internal class names (e.g., UserServiceInternal)
            if is_internal_name(name, language="java"):
                return

            # Skip classes with @internal/@hide Javadoc
            if self._has_internal_javadoc(node, source_bytes):
                return

            yield {
                "name": name,
                "type": "class",
                "filePath": file_path,
                "lineStart": node.start_point[0] + 1,
                "lineEnd": node.end_point[0] + 1,
                "signature": name,
                "parentName": None,
                "isExported": True,
                "isSupportingType": False,
            }

            # Extract public methods from the class
            yield from self._extract_class_members(node, name, file_path, source_bytes)

        elif node.type == "interface_declaration":
            if not self._is_public(node, source_bytes):
                return

            name_node = node.child_by_field_name("name")
            if not name_node:
                return
            name = self._get_node_text(name_node, source_bytes)

            # Skip internal interface names
            if is_internal_name(name, language="java"):
                return

            # Skip interfaces with @internal/@hide Javadoc
            if self._has_internal_javadoc(node, source_bytes):
                return

            yield {
                "name": name,
                "type": "interface",
                "filePath": file_path,
                "lineStart": node.start_point[0] + 1,
                "lineEnd": node.end_point[0] + 1,
                "signature": name,
                "parentName": None,
                "isExported": True,
                "isSupportingType": True,
            }

            # Extract interface method signatures
            body = node.child_by_field_name("body")
            if body:
                for member in body.children:
                    if member.type == "method_declaration":
                        m_name_node = member.child_by_field_name("name")
                        if m_name_node:
                            m_name = self._get_node_text(m_name_node, source_bytes)
                            yield {
                                "name": m_name,
                                "type": "method",
                                "filePath": file_path,
                                "lineStart": member.start_point[0] + 1,
                                "lineEnd": member.end_point[0] + 1,
                                "signature": self._extract_method_signature(member, source_bytes),
                                "parentName": name,
                                "isExported": True,
                                "isSupportingType": True,
                            }

        elif node.type == "enum_declaration":
            if not self._is_public(node, source_bytes):
                return

            name_node = node.child_by_field_name("name")
            if not name_node:
                return
            name = self._get_node_text(name_node, source_bytes)

            # Skip internal enum names
            if is_internal_name(name, language="java"):
                return

            # Skip enums with @internal/@hide Javadoc
            if self._has_internal_javadoc(node, source_bytes):
                return

            yield {
                "name": name,
                "type": "enum",
                "filePath": file_path,
                "lineStart": node.start_point[0] + 1,
                "lineEnd": node.end_point[0] + 1,
                "signature": name,
                "parentName": None,
                "isExported": True,
                "isSupportingType": True,
            }
