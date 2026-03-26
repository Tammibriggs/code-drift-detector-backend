"""
TypeScript/JavaScript code entity extractor using Tree-sitter.
Extracts exported functions, classes, methods, interfaces, types, enums, and constants.
"""

from typing import Iterator
from tree_sitter_languages import get_parser, get_language
from app.extraction.base_extractor import BaseExtractor, CodeEntityDict
from app.extraction.internal_filters import is_internal_name, is_internal_path, has_internal_annotation


# File extensions this extractor handles
TS_EXTENSIONS = {".ts", ".tsx", ".js", ".jsx", ".mjs"}

# Directories/patterns to skip
SKIP_PATTERNS = [
    "node_modules/", "dist/", ".next/", "build/", "coverage/",
    "__tests__/", "__mocks__/", ".test.", ".spec.", ".stories.",
]

# Supporting type entity types — stored in index but not flagged as "undocumented"
SUPPORTING_TYPES = {"interface", "type", "enum"}


class TypeScriptExtractor(BaseExtractor):
    """Extracts code entities from TypeScript and JavaScript files using Tree-sitter."""

    def __init__(self):
        self._parser = get_parser("typescript")
        self._tsx_parser = get_parser("tsx")
        self._language = get_language("typescript")
        self._tsx_language = get_language("tsx")

    def can_handle(self, file_path: str) -> bool:
        """Check if this file is a TS/JS file and not in a skipped directory."""
        if not any(file_path.endswith(ext) for ext in TS_EXTENSIONS):
            return False
        if any(pattern in file_path for pattern in SKIP_PATTERNS):
            return False
        # Check shared internal path patterns (e.g., _shims/, internal/)
        if is_internal_path(file_path):
            return False
        return True

    def _get_parser_and_language(self, file_path: str):
        """Return the correct parser for TSX vs TS files."""
        if file_path.endswith(".tsx") or file_path.endswith(".jsx"):
            return self._tsx_parser, self._tsx_language
        return self._parser, self._language

    def _get_node_text(self, node, source_bytes: bytes) -> str:
        """Extract the text content of a Tree-sitter node."""
        return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    def _has_internal_jsdoc(self, node, source_bytes: bytes) -> bool:
        """
        Check if the node (or its parent export_statement) has a preceding
        JSDoc comment containing @internal, @private, or @hidden.
        """
        # Check the export_statement parent if this is inside one
        target = node
        if node.parent and node.parent.type == "export_statement":
            target = node.parent

        # Walk backward through siblings to find the preceding comment
        prev = target.prev_named_sibling

        if prev and prev.type == "comment":
            comment_text = self._get_node_text(prev, source_bytes)
            if has_internal_annotation(comment_text):
                return True
        return False

    def _extract_signature(self, node, source_bytes: bytes, name_override: str = None) -> str:
        """
        Build a human-readable signature from a function/method node.
        Includes parameters and return type if available.
        """
        name = name_override or ""
        params = ""
        return_type = ""

        for child in node.children:
            if not name_override and child.type in ("identifier", "property_identifier"):
                name = self._get_node_text(child, source_bytes)
            elif child.type == "formal_parameters":
                params = self._get_node_text(child, source_bytes)
            elif child.type == "type_annotation":
                return_type = self._get_node_text(child, source_bytes)

        sig = f"{name}{params}"
        if return_type:
            sig += f"{return_type}"
        return self._clean_signature(sig)

    def _extract_class_methods(
        self, class_node, class_name: str, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """Extract public methods from a class body."""
        body = None
        for child in class_node.children:
            if child.type == "class_body":
                body = child
                break

        if not body:
            return

        for member in body.children:
            # Skip non-method nodes (braces, properties, field definitions)
            if member.type != "method_definition":
                continue

            # Skip constructors
            name_node = member.child_by_field_name("name")
            if not name_node:
                continue
            method_name = self._get_node_text(name_node, source_bytes)
            if method_name == "constructor":
                continue

            # Skip computed property names (e.g., [Symbol.asyncIterator], [Symbol.iterator])
            # These are runtime protocol implementations, not user-facing API methods
            if method_name.startswith("["):
                continue

            # Skip private/protected methods (TS accessibility modifiers)
            is_private = False
            for child in member.children:
                if child.type in ("private", "protected", "accessibility_modifier"):
                    modifier_text = self._get_node_text(child, source_bytes)
                    if modifier_text in ("private", "protected"):
                        is_private = True
                        break
            if is_private:
                continue

            # Skip methods with @internal/@private/@hidden JSDoc
            if self._has_internal_jsdoc(member, source_bytes):
                continue

            # Skip methods with internal naming conventions
            if is_internal_name(method_name, language="typescript"):
                continue

            yield {
                "name": method_name,
                "type": "method",
                "filePath": file_path,
                "lineStart": member.start_point[0] + 1,
                "lineEnd": member.end_point[0] + 1,
                "signature": self._extract_signature(member, source_bytes),
                "parentName": class_name,
                "isExported": True,  # Parent class is exported
                "isSupportingType": False,
            }

    def extract(self, file_path: str, source_bytes: bytes) -> Iterator[CodeEntityDict]:
        """Parse a TS/JS file and yield all exported code entities."""
        parser, language = self._get_parser_and_language(file_path)
        tree = parser.parse(source_bytes)
        root = tree.root_node

        for child in root.children:
            # We only care about export_statement nodes at the top level
            if child.type != "export_statement":
                continue

            # Walk the export's children to find the actual declaration
            for decl in child.children:
                entity = None
                
                if decl.type == "function_declaration":
                    # export function foo() { ... }
                    name_node = decl.child_by_field_name("name")

                    if not name_node:
                        continue

                    name = self._get_node_text(name_node, source_bytes)

                    # Skip internal names and JSDoc annotations
                    if self._has_internal_jsdoc(decl, source_bytes):
                        continue
                    if is_internal_name(name, language="typescript"):
                        continue

                    entity = {
                        "name": name,
                        "type": "function",
                        "filePath": file_path,
                        "lineStart": decl.start_point[0] + 1,
                        "lineEnd": decl.end_point[0] + 1,
                        "signature": self._extract_signature(decl, source_bytes),
                        "parentName": None,
                        "isExported": True,
                        "isSupportingType": False,
                    }

                elif decl.type == "lexical_declaration":
                    # export const foo = () => { ... }  OR  export const MAX_RETRIES = 5
                    for var_decl in decl.children:
                        if var_decl.type != "variable_declarator":
                            continue
                        name_node = var_decl.child_by_field_name("name")
                        value_node = var_decl.child_by_field_name("value")

                        if not name_node:
                            continue
                        name = self._get_node_text(name_node, source_bytes)

                        # Skip internal names and JSDoc annotations
                        if self._has_internal_jsdoc(decl, source_bytes):
                            continue
                        if is_internal_name(name, language="typescript"):
                            continue

                        # Determine if it's a function (arrow/function expr) or a constant
                        is_function = value_node and value_node.type in (
                            "arrow_function", "function", "function_expression"
                        )

                        if is_function:
                            # Build signature from the arrow function / function expression
                            sig = self._extract_signature(value_node, source_bytes, name_override=name)

                            entity = {
                                "name": name,
                                "type": "function",
                                "filePath": file_path,
                                "lineStart": var_decl.start_point[0] + 1,
                                "lineEnd": var_decl.end_point[0] + 1,
                                "signature": sig,
                                "parentName": None,
                                "isExported": True,
                                "isSupportingType": False,
                            }
                        else:
                            # Exported constant (non-function)
                            entity = {
                                "name": name,
                                "type": "constant",
                                "filePath": file_path,
                                "lineStart": var_decl.start_point[0] + 1,
                                "lineEnd": var_decl.end_point[0] + 1,
                                "signature": name,
                                "parentName": None,
                                "isExported": True,
                                "isSupportingType": False,
                            }

                        if entity:
                            yield entity
                            entity = None  # Reset to avoid double-yield below
                    continue  # Already yielded inside the loop

                elif decl.type == "class_declaration":
                    # export class Foo { ... }
                    name_node = decl.child_by_field_name("name")
                    if not name_node:
                        continue
                    name = self._get_node_text(name_node, source_bytes)

                    # Skip internal classes
                    if self._has_internal_jsdoc(decl, source_bytes):
                        continue
                    if is_internal_name(name, language="typescript"):
                        continue

                    entity = {
                        "name": name,
                        "type": "class",
                        "filePath": file_path,
                        "lineStart": decl.start_point[0] + 1,
                        "lineEnd": decl.end_point[0] + 1,
                        "signature": name,
                        "parentName": None,
                        "isExported": True,
                        "isSupportingType": False,
                    }
                    yield entity
                    entity = None  # Avoid double yield

                    # Extract public methods from the class
                    yield from self._extract_class_methods(decl, name, file_path, source_bytes)
                    continue

                elif decl.type == "interface_declaration":
                    # export interface Foo { ... }
                    name_node = decl.child_by_field_name("name")
                    if not name_node:
                        continue
                    name = self._get_node_text(name_node, source_bytes)

                    if self._has_internal_jsdoc(decl, source_bytes):
                        continue
                    if is_internal_name(name, language="typescript"):
                        continue

                    entity = {
                        "name": name,
                        "type": "interface",
                        "filePath": file_path,
                        "lineStart": decl.start_point[0] + 1,
                        "lineEnd": decl.end_point[0] + 1,
                        "signature": name,
                        "parentName": None,
                        "isExported": True,
                        "isSupportingType": True,
                    }

                elif decl.type == "type_alias_declaration":
                    # export type Foo = { ... }
                    name_node = decl.child_by_field_name("name")
                    if not name_node:
                        continue
                    name = self._get_node_text(name_node, source_bytes)

                    if self._has_internal_jsdoc(decl, source_bytes):
                        continue
                    if is_internal_name(name, language="typescript"):
                        continue

                    entity = {
                        "name": name,
                        "type": "type",
                        "filePath": file_path,
                        "lineStart": decl.start_point[0] + 1,
                        "lineEnd": decl.end_point[0] + 1,
                        "signature": name,
                        "parentName": None,
                        "isExported": True,
                        "isSupportingType": True,
                    }

                elif decl.type == "enum_declaration":
                    # export enum Foo { ... }
                    name_node = decl.child_by_field_name("name")
                    if not name_node:
                        continue
                    name = self._get_node_text(name_node, source_bytes)

                    if self._has_internal_jsdoc(decl, source_bytes):
                        continue
                    if is_internal_name(name, language="typescript"):
                        continue

                    entity = {
                        "name": name,
                        "type": "enum",
                        "filePath": file_path,
                        "lineStart": decl.start_point[0] + 1,
                        "lineEnd": decl.end_point[0] + 1,
                        "signature": name,
                        "parentName": None,
                        "isExported": True,
                        "isSupportingType": True,
                    }

                # Yield the entity if we created one (and didn't yield it already)
                if entity:
                    yield entity
