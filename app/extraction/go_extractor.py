"""
Go code entity extractor using Tree-sitter.
Extracts exported functions, structs, interfaces, methods, parameters,
struct embedding (inheritance), and sub-resource accessor fields.
Go export rule: any identifier starting with an uppercase letter is public.
"""

from typing import Iterator
from tree_sitter_languages import get_parser
from app.extraction.base_extractor import BaseExtractor, CodeEntityDict, extract_associated_types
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
                        # Accessor points directly to this clean PascalCase struct name
                        "associatedType": [type_base],
                    }

    def _extract_struct_fields(
        self, type_node, struct_name: str, file_path: str, source_bytes: bytes,
        skip_names: set[str] | None = None
    ) -> Iterator[CodeEntityDict]:
        """
        Extract exported named fields from a struct definition as 'property' entities.
        Skips fields already yielded as accessors (via skip_names) and embedded types.
        """
        _skip = skip_names or set()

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
                            "qualified_type", "slice_type",
                            "map_type", "array_type",
                            "interface_type", "function_type",
                            "channel_type",
                        ):
                            field_type = self._get_node_text(sub, source_bytes)

                    # Must have explicit name (skip embedded types)
                    if not field_name:
                        continue

                    # Skip already-yielded accessors
                    if field_name in _skip:
                        continue

                    # Must be exported (PascalCase)
                    if not self._is_exported(field_name):
                        continue

                    # Build associatedType: strip pointer/slice/map syntax
                    assoc_type = None
                    if field_type:
                        base = field_type.lstrip("*").lstrip("[]").strip()
                        if "." in base:
                            base = base.split(".")[-1]
                        # Only set associatedType for named types (not primitives)
                        _GO_PRIMITIVES = {
                            "string", "int", "bool", "float64", "float32",
                            "error", "byte", "rune", "int64", "int32",
                            "int16", "int8", "uint", "uint64", "uint32",
                            "uint16", "uint8", "uintptr", "complex64",
                            "complex128", "any", "interface{}",
                        }
                        if base and base not in _GO_PRIMITIVES and base[0].isupper():
                            assoc_type = base

                    sig = f"{field_name} {field_type}" if field_type else field_name

                    yield {
                        "name": field_name,
                        "type": "property",
                        "filePath": file_path,
                        "lineStart": field.start_point[0] + 1,
                        "lineEnd": field.end_point[0] + 1,
                        "signature": self._clean_signature(sig),
                        "parentName": struct_name,
                        "isExported": True,
                        "isSupportingType": False,
                        "parameters": [],
                        "inheritanceChain": [],
                        "aliases": [],
                        # Extract named types from the raw field type string
                        "associatedType": extract_associated_types(field_type),
                    }

    def _collect_import_map(self, root, source_bytes: bytes) -> dict[str, str]:
        """
        Build a map of local package alias -> full import path from the file's import declarations.
        Used to resolve qualified types like `core.User` to their full import path
        `example.com/internal/core` when detecting re-export patterns.

        Examples:
            import "example.com/internal/core"           -> {"core": "example.com/internal/core"}
            import auth "example.com/project/auth"       -> {"auth": "example.com/project/auth"}
            import . "example.com/utils"                 -> skipped (dot imports not trackable)
            import _ "example.com/side_effect"           -> skipped (side-effect only)
        """
        import_map: dict[str, str] = {}
        for child in root.children:
            if child.type != "import_declaration":
                continue
            for spec in child.children:
                if spec.type != "import_spec":
                    continue
                # Extract the import path string (always present)
                path_node = spec.child_by_field_name("path")
                if not path_node:
                    continue
                import_path = self._get_node_text(path_node, source_bytes).strip('"')

                # Extract optional local alias
                name_node = spec.child_by_field_name("name")
                if name_node:
                    local_alias = self._get_node_text(name_node, source_bytes)
                    # Skip dot imports (.) and blank imports (_)
                    if local_alias in (".", "_"):
                        continue
                    import_map[local_alias] = import_path
                else:
                    # Default alias: last segment of the import path
                    default_alias = import_path.rstrip("/").split("/")[-1]
                    import_map[default_alias] = import_path
        return import_map

    def extract(self, file_path: str, source_bytes: bytes) -> Iterator[CodeEntityDict]:
        """
        Parse a Go file and yield exported code entities and alias records.
        Detects type aliases (type Y = X) including cross-package aliases via qualified_type.
        Also detects var/const re-exports (var F = pkg.F, const C = pkg.C).
        """
        tree = self._parser.parse(source_bytes)
        root = tree.root_node

        # Alias records to yield at the end
        alias_records: list[dict] = []

        # Build import map for resolving package qualifiers in re-export patterns
        # e.g. `core` -> `example.com/internal/core`
        import_map = self._collect_import_map(root, source_bytes)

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
                    "isOverloaded": False,  # Go does not support overloading
                    "parameters": self._extract_parameters(child, source_bytes),
                    "inheritanceChain": [],
                    "aliases": [],
                    # Extract named types from the raw return type string
                    "associatedType": extract_associated_types(self._extract_return_type(child, source_bytes)),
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
                    "isOverloaded": False,  # Go does not support overloading
                    "parameters": self._extract_parameters(child, source_bytes),
                    "inheritanceChain": [],
                    "aliases": [],
                    # Extract named types from the raw return type string
                    "associatedType": extract_associated_types(self._extract_return_type(child, source_bytes)),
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
                            # Self-referential: the struct's own name is its associated type
                            "associatedType": [name],
                        }

                        # Extract sub-resource accessor fields and collect names
                        accessor_names: set[str] = set()
                        for acc in self._extract_struct_accessors(
                            type_node, name, file_path, source_bytes
                        ):
                            acc["aliases"] = []
                            accessor_names.add(acc["name"])
                            yield acc

                        # Extract remaining exported fields as properties
                        for field in self._extract_struct_fields(
                            type_node, name, file_path, source_bytes, skip_names=accessor_names
                        ):
                            field["aliases"] = []
                            yield field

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
                            # Self-referential: the interface's own name is its associated type
                            "associatedType": [name],
                        }

                        # Extract method signatures from the interface body
                        for iface_child in type_node.children:
                            if iface_child.type == "method_spec":
                                m_name_node = iface_child.child_by_field_name("name")
                                if not m_name_node:
                                    continue
                                m_name = self._get_node_text(m_name_node, source_bytes)
                                if not self._is_exported(m_name):
                                    continue
                                yield {
                                    "name": m_name,
                                    "type": "method",
                                    "filePath": file_path,
                                    "lineStart": iface_child.start_point[0] + 1,
                                    "lineEnd": iface_child.end_point[0] + 1,
                                    "signature": self._extract_func_signature(iface_child, source_bytes),
                                    "parentName": name,
                                    "isExported": True,
                                    "isSupportingType": True,
                                    "parameters": self._extract_parameters(iface_child, source_bytes),
                                    "inheritanceChain": [],
                                    "aliases": [],
                                    # Extract named types from the raw return type string
                                    "associatedType": extract_associated_types(self._extract_return_type(iface_child, source_bytes)),
                                }
                    else:
                        # Type alias (e.g., `type UserID string` or `type User = pkg.User`)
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
                            # Self-referential: the type alias' own name is its associated type
                            "associatedType": [name],
                        }

                        if type_node.type == "type_identifier" and name != original_type:
                            # Same-package type alias: type Y = X
                            alias_records.append({
                                "type": "alias",
                                "name": name,
                                "originalName": original_type,
                                "filePath": file_path,
                            })
                        elif type_node.type == "qualified_type":
                            # Cross-package type alias: type User = core.User
                            # Resolve `core` to its full import path via import_map
                            pkg_qualifier = None
                            type_name = None
                            for qt_child in type_node.children:
                                if qt_child.type == "package_identifier":
                                    pkg_qualifier = self._get_node_text(qt_child, source_bytes)
                                elif qt_child.type == "type_identifier":
                                    type_name = self._get_node_text(qt_child, source_bytes)
                            if pkg_qualifier and type_name:
                                source_module = import_map.get(pkg_qualifier)
                                rec: dict = {
                                    "type": "alias",
                                    "name": name,
                                    "originalName": type_name,
                                    "filePath": file_path,
                                }
                                # Attach sourceModule only when the import path could be resolved
                                if source_module:
                                    rec["sourceModule"] = source_module
                                alias_records.append(rec)

            elif child.type in ("var_declaration", "const_declaration"):
                # Detect: var NewClient = auth.NewClient  or  const MaxRetries = internal.MaxRetries
                # These are re-export patterns where an exported symbol from another package
                # is exposed directly under the same (or a new) name.
                for spec in child.children:
                    if spec.type not in ("var_spec", "const_spec"):
                        continue
                    name_node = spec.child_by_field_name("name")
                    value_node = spec.child_by_field_name("value")
                    if not name_node or not value_node:
                        continue
                    var_name = self._get_node_text(name_node, source_bytes)
                    # Only exported names (uppercase first letter)
                    if not self._is_exported(var_name):
                        continue
                    # RHS must be a selector_expression: pkg.Symbol
                    if value_node.type != "selector_expression":
                        continue
                    operand = value_node.child_by_field_name("operand")
                    field = value_node.child_by_field_name("field")
                    if not operand or not field:
                        continue
                    pkg_qualifier = self._get_node_text(operand, source_bytes)
                    symbol_name = self._get_node_text(field, source_bytes)
                    source_module = import_map.get(pkg_qualifier)
                    rec2: dict = {
                        "type": "alias",
                        "name": var_name,
                        "originalName": symbol_name,
                        "filePath": file_path,
                    }
                    # Attach sourceModule only when the import path could be resolved
                    if source_module:
                        rec2["sourceModule"] = source_module
                    alias_records.append(rec2)

            # Note: const/var value declarations (not re-exports) are not extracted

        # Yield all alias records at the end
        yield from alias_records
