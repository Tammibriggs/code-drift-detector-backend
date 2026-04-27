"""
Go code entity extractor using Tree-sitter.
Extracts exported functions, structs, interfaces, methods, parameters,
struct embedding (inheritance), and sub-resource accessor fields.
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
        return not is_internal_name(name, language="go")

    def _extract_return_type(self, node, source_bytes: bytes) -> str | None:
        """Extract the return type from a function/method node if available."""
        result_node = node.child_by_field_name("result")
        if result_node:
            return self._get_node_text(result_node, source_bytes).strip()
        return None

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

    def _extract_parameters(self, node, source_bytes: bytes) -> list[dict]:
        """
        Extract ordered parameter list from a function/method declaration.
        Go parameters: func Foo(a int, b string, c ...int)
        Returns a list of { name, type, defaultValue, isOptional } dicts.
        """
        params_node = node.child_by_field_name("parameters")
        if not params_node:
            return []

        parameters = []
        for param in params_node.children:
            if param.type != "parameter_declaration":
                continue

            # Go parameters have name(s) and a type
            param_names = []
            param_type = None
            is_variadic = False

            for child in param.children:
                if child.type == "identifier":
                    param_names.append(self._get_node_text(child, source_bytes))
                elif child.type == "variadic_parameter_declaration":
                    # ...int style (variadic)
                    is_variadic = True
                    for sub in child.children:
                        if sub.type == "identifier":
                            param_names.append(self._get_node_text(sub, source_bytes))
                        else:
                            param_type = self._get_node_text(sub, source_bytes)
                else:
                    # Type node (could be pointer_type, slice_type, type_identifier, etc.)
                    param_type = self._get_node_text(child, source_bytes)

            type_str = param_type.lstrip("*") if param_type else None
            for pname in param_names:
                parameters.append({
                    "name": f"...{pname}" if is_variadic else pname,
                    "type": type_str,
                    "defaultValue": None,  # Go has no default parameters
                    "isOptional": is_variadic,
                })

        return parameters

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

    def _extract_struct_embedding(self, type_node, source_bytes: bytes) -> list[str]:
        """
        Extract embedded types from a struct definition (Go's form of inheritance).
        struct { Base; io.Reader; *Logger } → ["Base", "io.Reader", "Logger"]
        """
        heritage = []
        # Find the field_declaration_list (struct body)
        for child in type_node.children:
            if child.type == "field_declaration_list":
                for field in child.children:
                    if field.type == "field_declaration":
                        # An embedded field has a type but NO explicit name
                        has_name = False
                        type_text = None
                        for sub in field.children:
                            if sub.type == "field_identifier":
                                has_name = True
                                break
                            elif sub.type in (
                                "type_identifier", "qualified_type",
                                "pointer_type",
                            ):
                                type_text = self._get_node_text(sub, source_bytes)

                        if not has_name and type_text:
                            # Strip pointer star
                            heritage.append(type_text.lstrip("*"))
        return heritage

    def _extract_struct_accessors(
        self, type_node, struct_name: str, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """
        Extract sub-resource accessor fields from a struct definition.
        Fields whose type is another exported struct (PascalCase named field type).
        E.g.: Users *UsersService  →  accessor
        """
        for child in type_node.children:
            if child.type == "field_declaration_list":
                for field in child.children:
                    if field.type != "field_declaration":
                        continue

                    field_name = None
                    field_type = None

                    for sub in field.children:
                        if sub.type == "field_identifier":
                            field_name = self._get_node_text(sub, source_bytes)
                        elif sub.type in (
                            "type_identifier", "pointer_type",
                            "qualified_type",
                        ):
                            field_type = self._get_node_text(sub, source_bytes)

                    if not field_name or not field_type:
                        continue

                    # Must be exported (PascalCase)
                    if not self._is_exported(field_name):
                        continue

                    # Strip pointer for checking
                    base_type = field_type.lstrip("*")

                    # Only consider fields whose type is also PascalCase (another struct)
                    type_base = base_type.split(".")[-1] if "." in base_type else base_type
                    if not type_base or not type_base[0].isupper():
                        continue

                    # Skip primitive-like types
                    if type_base in ("string", "int", "bool", "float64", "error",
                                     "byte", "rune", "int64", "int32", "uint"):
                        continue

                    yield {
                        "name": field_name,
                        "type": "accessor",
                        "filePath": file_path,
                        "lineStart": field.start_point[0] + 1,
                        "lineEnd": field.end_point[0] + 1,
                        "signature": type_base,
                        "parentName": struct_name,
                        "isExported": True,
                        "isSupportingType": False,
                        "parameters": [],
                        "inheritanceChain": [],
                        "associatedType": type_base,
                    }

    def extract(self, file_path: str, source_bytes: bytes) -> Iterator[CodeEntityDict]:
        """
        Parse a Go file and yield exported code entities and alias records.
        Detects type aliases (type Y = X where X is a type_identifier).
        """
        tree = self._parser.parse(source_bytes)
        root = tree.root_node

        # Alias records to yield at the end
        alias_records: list[dict] = []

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
                    "parameters": self._extract_parameters(child, source_bytes),
                    "inheritanceChain": [],
                    "aliases": [],
                    "associatedType": self._extract_return_type(child, source_bytes),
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
                    "parameters": self._extract_parameters(child, source_bytes),
                    "inheritanceChain": [],
                    "aliases": [],
                    "associatedType": self._extract_return_type(child, source_bytes),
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
                        # Extract embedded types (Go's inheritance via embedding)
                        heritage = self._extract_struct_embedding(type_node, source_bytes)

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
                            "parameters": [],
                            "inheritanceChain": heritage,
                            "aliases": [],
                            "associatedType": name,
                        }

                        # Extract sub-resource accessor fields from the struct
                        for acc in self._extract_struct_accessors(
                            type_node, name, file_path, source_bytes
                        ):
                            acc["aliases"] = []
                            yield acc

                    elif type_node.type == "interface_type":
                        # Interfaces can embed other interfaces
                        embedded = []
                        for iface_child in type_node.children:
                            if iface_child.type == "type_identifier":
                                embedded.append(self._get_node_text(iface_child, source_bytes))
                            elif iface_child.type == "qualified_type":
                                embedded.append(self._get_node_text(iface_child, source_bytes))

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
                            "parameters": [],
                            "inheritanceChain": embedded,
                            "aliases": [],
                            "associatedType": name,
                        }
                    else:
                        # Type alias (e.g., type UserID string)
                        original_type = self._get_node_text(type_node, source_bytes)
                        yield {
                            "name": name,
                            "type": "type",
                            "filePath": file_path,
                            "lineStart": spec.start_point[0] + 1,
                            "lineEnd": spec.end_point[0] + 1,
                            "signature": f"{name} = {original_type}",
                            "parentName": None,
                            "isExported": True,
                            "isSupportingType": True,
                            "parameters": [],
                            "inheritanceChain": [],
                            "aliases": [],
                            "associatedType": name,
                        }
                        # Emit alias record if RHS is a type_identifier (type Y = X)
                        if type_node.type == "type_identifier" and name != original_type:
                            alias_records.append({
                                "type": "alias",
                                "name": name,
                                "originalName": original_type,
                                "filePath": file_path,
                            })

            # Note: const/var declarations are no longer extracted (removed "constant" type)

        # Yield all alias records at the end
        yield from alias_records
