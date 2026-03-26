"""
Go code entity extractor using Tree-sitter.
Extracts exported functions, structs, interfaces, methods, and constants.
Go export rule: any identifier starting with an uppercase letter is public.
"""

from typing import Iterator
from tree_sitter_languages import get_parser
from app.extraction.base_extractor import BaseExtractor, CodeEntityDict
from app.extraction.internal_filters import is_internal_name, is_internal_path


# Directories/patterns to skip
SKIP_PATTERNS = [
    "vendor/", "testdata/", "_test.go", "internal/",
    "mock_", "mocks/", "examples/",
]


class GoExtractor(BaseExtractor):
    """Extracts code entities from Go source files using Tree-sitter."""

    def __init__(self):
        self._parser = get_parser("go")

    def can_handle(self, file_path: str) -> bool:
        """Check if this file is a Go file and not in a skipped directory."""
        if not file_path.endswith(".go"):
            return False
        if any(pattern in file_path for pattern in SKIP_PATTERNS):
            return False
        # Check shared internal path patterns (e.g., internal/)
        if is_internal_path(file_path):
            return False
        return True

    def _get_node_text(self, node, source_bytes: bytes) -> str:
        """Extract the text content of a Tree-sitter node."""
        return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    def _is_exported(self, name: str) -> bool:
        """In Go, an identifier is exported if it starts with uppercase AND not internal."""
        if len(name) == 0 or not name[0].isupper():
            return False
        # Also exclude names with internal suffixes (e.g., UserServiceInternal)
        return not is_internal_name(name, language="go")

    def _extract_func_signature(self, node, source_bytes: bytes) -> str:
        """Build a readable function signature including parameters and return type."""
        name = ""
        params = ""
        result = ""

        name_node = node.child_by_field_name("name")
        if name_node:
            name = self._get_node_text(name_node, source_bytes)

        params_node = node.child_by_field_name("parameters")
        if params_node:
            params = self._get_node_text(params_node, source_bytes)

        result_node = node.child_by_field_name("result")
        if result_node:
            result = " " + self._get_node_text(result_node, source_bytes)

        return self._clean_signature(f"{name}{params}{result}")

    def _extract_method_receiver(self, node, source_bytes: bytes) -> str | None:
        """Extract the receiver type name from a method declaration."""
        receiver_node = node.child_by_field_name("receiver")
        if not receiver_node:
            return None

        # The receiver is a parameter_list like (r *Router)
        # We need to find the type_identifier inside it
        text = self._get_node_text(receiver_node, source_bytes)
        # Strip pointer stars and parens to get the type name
        clean = text.strip("()").split()
        if len(clean) >= 2:
            type_name = clean[-1].lstrip("*")
            return type_name
        elif len(clean) == 1:
            return clean[0].lstrip("*")
        return None

    def extract(self, file_path: str, source_bytes: bytes) -> Iterator[CodeEntityDict]:
        """Parse a Go file and yield all exported code entities."""
        tree = self._parser.parse(source_bytes)
        root = tree.root_node

        for child in root.children:

            if child.type == "function_declaration":
                # func FuncName(params) returnType { ... }
                name_node = child.child_by_field_name("name")
                if not name_node:
                    continue
                name = self._get_node_text(name_node, source_bytes)

                if not self._is_exported(name):
                    continue

                yield {
                    "name": name,
                    "type": "function",
                    "filePath": file_path,
                    "lineStart": child.start_point[0] + 1,
                    "lineEnd": child.end_point[0] + 1,
                    "signature": self._extract_func_signature(child, source_bytes),
                    "parentName": None,
                    "isExported": True,
                    "isSupportingType": False,
                }

            elif child.type == "method_declaration":
                # func (r *Router) MethodName(params) returnType { ... }
                name_node = child.child_by_field_name("name")
                if not name_node:
                    continue
                name = self._get_node_text(name_node, source_bytes)

                if not self._is_exported(name):
                    continue

                receiver_type = self._extract_method_receiver(child, source_bytes)

                yield {
                    "name": name,
                    "type": "method",
                    "filePath": file_path,
                    "lineStart": child.start_point[0] + 1,
                    "lineEnd": child.end_point[0] + 1,
                    "signature": self._extract_func_signature(child, source_bytes),
                    "parentName": receiver_type,
                    "isExported": True,
                    "isSupportingType": False,
                }

            elif child.type == "type_declaration":
                # type MyStruct struct { ... }  or  type MyInterface interface { ... }
                for spec in child.children:
                    if spec.type != "type_spec":
                        continue

                    name_node = spec.child_by_field_name("name")
                    if not name_node:
                        continue
                    name = self._get_node_text(name_node, source_bytes)

                    if not self._is_exported(name):
                        continue

                    type_node = spec.child_by_field_name("type")
                    if not type_node:
                        continue

                    if type_node.type == "struct_type":
                        yield {
                            "name": name,
                            "type": "class",  # Go structs are conceptually classes
                            "filePath": file_path,
                            "lineStart": spec.start_point[0] + 1,
                            "lineEnd": spec.end_point[0] + 1,
                            "signature": name,
                            "parentName": None,
                            "isExported": True,
                            "isSupportingType": False,
                        }
                    elif type_node.type == "interface_type":
                        yield {
                            "name": name,
                            "type": "interface",
                            "filePath": file_path,
                            "lineStart": spec.start_point[0] + 1,
                            "lineEnd": spec.end_point[0] + 1,
                            "signature": name,
                            "parentName": None,
                            "isExported": True,
                            "isSupportingType": True,
                        }
                    else:
                        # Type alias (e.g., type UserID string)
                        yield {
                            "name": name,
                            "type": "type",
                            "filePath": file_path,
                            "lineStart": spec.start_point[0] + 1,
                            "lineEnd": spec.end_point[0] + 1,
                            "signature": f"{name} = {self._get_node_text(type_node, source_bytes)}",
                            "parentName": None,
                            "isExported": True,
                            "isSupportingType": True,
                        }

            elif child.type in ("const_declaration", "var_declaration"):
                # const/var blocks: const ( FOO = 1; BAR = 2 )
                for spec in child.children:
                    if spec.type not in ("const_spec", "var_spec"):
                        continue

                    name_node = spec.child_by_field_name("name")
                    if not name_node:
                        # Check for identifier_list (multiple names in one spec)
                        for sub in spec.children:
                            if sub.type == "identifier":
                                name = self._get_node_text(sub, source_bytes)
                                if self._is_exported(name):
                                    yield {
                                        "name": name,
                                        "type": "constant" if child.type == "const_declaration" else "variable",
                                        "filePath": file_path,
                                        "lineStart": sub.start_point[0] + 1,
                                        "lineEnd": spec.end_point[0] + 1,
                                        "signature": name,
                                        "parentName": None,
                                        "isExported": True,
                                        "isSupportingType": False,
                                    }
                        continue

                    name = self._get_node_text(name_node, source_bytes)
                    if not self._is_exported(name):
                        continue

                    yield {
                        "name": name,
                        "type": "constant" if child.type == "const_declaration" else "variable",
                        "filePath": file_path,
                        "lineStart": spec.start_point[0] + 1,
                        "lineEnd": spec.end_point[0] + 1,
                        "signature": name,
                        "parentName": None,
                        "isExported": True,
                        "isSupportingType": False,
                    }
