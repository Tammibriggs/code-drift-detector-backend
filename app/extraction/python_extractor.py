"""
Python code entity extractor using Tree-sitter.
Extracts public functions, classes, methods, type definitions,
parameters, class inheritance, and sub-resource accessor fields.
"""

from typing import Iterator
from tree_sitter_languages import get_parser
from app.extraction.base_extractor import BaseExtractor, CodeEntityDict, extract_associated_types
from app.extraction.internal_filters import is_internal_name, is_internal_path, has_internal_annotation
import re

LANGUAGE = 'python'

# File extensions this extractor handles
PY_EXTENSIONS = {".py"}

# Directories/patterns to skip
SKIP_PATTERNS = [
    "__pycache__/", ".venv/", "venv/", "env/", "dist/", "build/",
    "test_", "_test.py", "tests/", "conftest.py", "setup.py",
    ".egg-info/", "migrations/",
]


class PythonExtractor(BaseExtractor):
    """Extracts code entities from Python files using Tree-sitter."""

    def __init__(self):
        self._parser = get_parser("python")

    def can_handle(self, file_path: str) -> bool:
        """Check if this file is a Python file and not in a skipped directory."""
        if not any(file_path.endswith(ext) for ext in PY_EXTENSIONS):
            return False
        if any(pattern in file_path for pattern in SKIP_PATTERNS):
            return False
        # Check shared internal path patterns (e.g., _internal/, internal/)
        if is_internal_path(file_path):
            return False
        return True

    def _get_node_text(self, node, source_bytes: bytes) -> str:
        """Extract the text content of a Tree-sitter node."""
        return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    def _is_public_name(self, name: str) -> bool:
        """Check if a Python identifier is public (no underscore prefix, no internal suffix)."""
        return not is_internal_name(name, language="python")

    def _has_internal_docstring(self, node, source_bytes: bytes) -> bool:
        """
        Check if a function/class has a docstring containing @internal or @private.
        Python docstrings are the first statement inside the function body.
        """
        body = node.child_by_field_name("body")
        if not body or not body.children:
            return False

        first_stmt = body.children[0]
        # Python docstrings are expression_statement containing a string
        if first_stmt.type == "expression_statement":
            for child in first_stmt.children:
                if child.type == "string":
                    text = self._get_node_text(child, source_bytes)
                    if has_internal_annotation(text):
                        return True
        return False

    def _extract_return_type(self, node, source_bytes: bytes) -> str | None:
        """Extract the return type from a function/method definition if available."""
        return_node = node.child_by_field_name("return_type")
        if return_node:
            return self._get_node_text(return_node, source_bytes).strip()
        return None
    
    def _resolve_self_return_type(self, type_text: str | None, class_name: str) -> str | None:
        """
        Replace bare 'Self' references in a return type annotation with the
        enclosing class name, so `-> Self` resolves to the actual class instead
        of a literal "Self" token. Handles nested forms too, e.g. `Optional[Self]`.
        """
        if not type_text:
            return type_text
        return re.sub(r'\bSelf\b', class_name, type_text)

    def _extract_function_signature(self, node, source_bytes: bytes) -> str:
        """Build a readable function signature including parameters and return type."""
        name = ""
        params = ""
        return_type = ""

        name_node = node.child_by_field_name("name")
        if name_node:
            name = self._get_node_text(name_node, source_bytes)

        params_node = node.child_by_field_name("parameters")
        if params_node:
            params = self._get_node_text(params_node, source_bytes)

        return_node = node.child_by_field_name("return_type")
        if return_node:
            return_type = f" -> {self._get_node_text(return_node, source_bytes)}"

        return self._clean_signature(f"{name}{params}{return_type}")

    def _extract_parameters(self, node, source_bytes: bytes) -> list[dict]:
        """
        Extract ordered parameter list from a function/method definition.
        Skips 'self' and 'cls' parameters.
        Returns a list of { name, type, defaultValue, isOptional } dicts.
        """
        params_node = node.child_by_field_name("parameters")
        if not params_node:
            return []

        parameters = []
        for param in params_node.children:
            # Skip parentheses, commas, and separators
            if param.type not in (
                "identifier", "typed_parameter", "default_parameter",
                "typed_default_parameter", "list_splat_pattern",
                "dictionary_splat_pattern",
            ):
                continue

            param_info = {
                "name": "",
                "type": None,
                "defaultValue": None,
                "isOptional": False,
            }

            if param.type == "identifier":
                # Plain parameter: def foo(x, y)
                name = self._get_node_text(param, source_bytes)
                if name in ("self", "cls"):
                    continue
                param_info["name"] = name

            elif param.type == "typed_parameter":
                # Typed parameter: def foo(x: int, y: str)
                for child in param.children:
                    if child.type == "identifier":
                        name = self._get_node_text(child, source_bytes)
                        if name in ("self", "cls"):
                            break
                        param_info["name"] = name
                    elif child.type == "type":
                        param_info["type"] = self._get_node_text(child, source_bytes)
                if not param_info["name"]:
                    continue

            elif param.type == "default_parameter":
                # Default parameter: def foo(x=5)
                name_node = param.child_by_field_name("name")
                value_node = param.child_by_field_name("value")
                if name_node:
                    name = self._get_node_text(name_node, source_bytes)
                    if name in ("self", "cls"):
                        continue
                    param_info["name"] = name
                if value_node:
                    param_info["defaultValue"] = self._get_node_text(value_node, source_bytes)
                param_info["isOptional"] = True

            elif param.type == "typed_default_parameter":
                # Typed default: def foo(x: int = 5)
                for child in param.children:
                    if child.type == "identifier":
                        name = self._get_node_text(child, source_bytes)
                        if name in ("self", "cls"):
                            break
                        param_info["name"] = name
                    elif child.type == "type":
                        param_info["type"] = self._get_node_text(child, source_bytes)
                # Find default value (last child that's not identifier/type/colon/equal)
                for child in reversed(param.children):
                    if child.type not in ("identifier", "type", ":", "="):
                        param_info["defaultValue"] = self._get_node_text(child, source_bytes)
                        break
                param_info["isOptional"] = True
                if not param_info["name"]:
                    continue

            elif param.type == "list_splat_pattern":
                # *args parameter
                for child in param.children:
                    if child.type == "identifier":
                        param_info["name"] = f"*{self._get_node_text(child, source_bytes)}"
                param_info["isOptional"] = True

            elif param.type == "dictionary_splat_pattern":
                # **kwargs parameter
                for child in param.children:
                    if child.type == "identifier":
                        param_info["name"] = f"**{self._get_node_text(child, source_bytes)}"
                param_info["isOptional"] = True

            if param_info["name"]:
                parameters.append(param_info)

        return parameters

    def _extract_class_heritage(self, class_node, source_bytes: bytes) -> list[str]:
        superclass_node = class_node.child_by_field_name("superclasses")
        if not superclass_node:
            return []

        heritage = []
        for child in superclass_node.children:
            node = child

            # Unwrap generic subscripts: Pregel[StateT, ...] → Pregel
            if node.type == "subscript":
                value_node = node.child_by_field_name("value")
                if value_node:
                    node = value_node
                else:
                    continue

            if node.type in ("identifier", "attribute"):
                name = self._get_node_text(node, source_bytes)
                if name not in ("object", "ABC", "metaclass", "Generic"):
                    heritage.append(name)

        return heritage

    def _extract_class_accessors(
        self, class_node, class_name: str, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """
        Extract sub-resource accessor fields from a class body.
        Handles three patterns:
          Pattern A: auth: AuthClient (class-level type annotation, no value)
          Pattern B: self.auth = create_auth() in __init__ where 'auth' has
                     a class-level type hint (e.g. auth: AuthClient)
          Pattern C: self.auth = AuthClient() or non-PascalCase call with no hint —
                     tries to resolve return class from same-class method, else
                     falls back to call text as signature
        Uses seen_field_names to prevent duplicate accessor entries per field.
        """
        body = class_node.child_by_field_name("body")
        if not body:
            return

        # Track extracted field names to prevent duplicates
        seen_field_names: set[str] = set()

        # Pass 1: Collect class-level type annotations (e.g. auth: AuthClient)
        # These are either annotated_assignment nodes or expression_statement nodes
        class_type_hints: dict[str, str] = {}  # field_name -> annotated type name
        for child in body.children:
            # Annotated assignment: auth: AuthClient  or  auth: AuthClient = ...
            if child.type == "expression_statement":
                for expr in child.children:
                    if expr.type == "assignment":
                        # Could be auth: AuthClient = ...  (typed assignment)
                        left = expr.child_by_field_name("left")
                        type_node = None
                        for c in expr.children:
                            if c.type == "type":
                                type_node = c
                                break
                        if left and type_node:
                            left_text = self._get_node_text(left, source_bytes)
                            if not left_text.startswith("_"):
                                type_text = self._get_node_text(type_node, source_bytes).lstrip(": ").strip()
                                base = type_text.split("[")[0].strip()
                                if base and base[0].isupper():
                                    class_type_hints[left_text] = base

            elif child.type == "annotated_assignment":
                # auth: AuthClient  or  auth: AuthClient = value
                name_node = child.child_by_field_name("left")
                type_node = child.child_by_field_name("annotation")
                if name_node and type_node:
                    field_name = self._get_node_text(name_node, source_bytes)
                    if not field_name.startswith("_"):
                        type_text = self._get_node_text(type_node, source_bytes).lstrip(": ").strip()
                        base = type_text.split("[")[0].strip()
                        if base and base[0].isupper():
                            class_type_hints[field_name] = base

        # Pattern A: yield accessors from type annotations that have no assignment
        # (pure declaration like `auth: AuthClient;`)
        for field_name, type_name in class_type_hints.items():
            if field_name not in seen_field_names:
                seen_field_names.add(field_name)
                yield {
                    "name": field_name,
                    "type": "accessor",
                    "filePath": file_path,
                    "lineStart": 0,  # Will be refined in Pass 2 if assignment found
                    "lineEnd": 0,
                    "signature": type_name,
                    "parentName": class_name,
                    "isExported": True,
                    "isSupportingType": False,
                    "parameters": [],
                    "inheritanceChain": [],
                    # Accessor points directly to this clean class name
                    "associatedType": extract_associated_types(type_name, LANGUAGE),
                }

        # Pass 2: Find the __init__ method and process assignments
        init_method = None
        for child in body.children:
            if child.type == "function_definition":
                name_node = child.child_by_field_name("name")
                if name_node and self._get_node_text(name_node, source_bytes) == "__init__":
                    init_method = child
                    break

        if not init_method:
            return

        init_body = init_method.child_by_field_name("body")
        if not init_body:
            return

        for stmt in init_body.children:
            if stmt.type != "expression_statement":
                continue

            for expr in stmt.children:
                if expr.type != "assignment":
                    continue

                left = expr.child_by_field_name("left")
                right = expr.child_by_field_name("right")

                if not left or not right:
                    continue

                # Left side must be self.field_name
                if left.type != "attribute":
                    continue
                left_text = self._get_node_text(left, source_bytes)
                if not left_text.startswith("self."):
                    continue
                field_name = left_text[5:]  # Strip "self."

                # Skip internal field names
                if field_name.startswith("_"):
                    continue

                # Skip duplicates
                if field_name in seen_field_names:
                    continue

                # Right side must be a call
                if right.type != "call":
                    continue

                func_node = right.child_by_field_name("function")
                if not func_node:
                    continue

                instantiated_class = self._get_node_text(func_node, source_bytes)
                base_name = instantiated_class.split(".")[-1] if "." in instantiated_class else instantiated_class

                if base_name and base_name[0].isupper():
                    # Original pattern: direct class instantiation
                    pass
                elif field_name in class_type_hints:
                    # Pattern B: function call RHS but field has class-level type hint
                    base_name = class_type_hints[field_name]
                else:
                    # Pattern C: try to resolve return type from same-class method
                    resolved = self._resolve_method_return_class(
                        body, base_name, source_bytes
                    )
                    if resolved:
                        base_name = resolved
                    else:
                        # Fallback: use full function call text as signature
                        base_name = instantiated_class

                seen_field_names.add(field_name)
                yield {
                    "name": field_name,
                    "type": "accessor",
                    "filePath": file_path,
                    "lineStart": stmt.start_point[0] + 1,
                    "lineEnd": stmt.end_point[0] + 1,
                    "signature": base_name,
                    "parentName": class_name,
                    "isExported": True,
                    "isSupportingType": False,
                    "parameters": [],
                    "inheritanceChain": [],
                    # Accessor points directly to this clean class name
                    "associatedType": [base_name],
                }

    def _resolve_method_return_class(
        self, class_body_node, method_name: str, source_bytes: bytes
    ) -> str:
        """
        Try to resolve the return class of a same-class method by checking
        its return type annotation.
        Returns the resolved class name, or empty string if not found.
        """
        for child in class_body_node.children:
            if child.type != "function_definition":
                continue
            name_node = child.child_by_field_name("name")
            if not name_node:
                continue
            if self._get_node_text(name_node, source_bytes) != method_name:
                continue
            # Found the method — check return type annotation
            return_type = child.child_by_field_name("return_type")
            if return_type:
                type_text = self._get_node_text(return_type, source_bytes).lstrip("-> ").strip()
                base = type_text.split("[")[0].strip()
                if base and base[0].isupper():
                    return base
        return ""

    def _get_decorators(self, node, source_bytes: bytes) -> list[str]:
        """Get all decorator names applied to a function or class."""
        decorators = []
        # Walk backward through siblings to find decorator nodes
        prev = node.prev_named_sibling
        while prev and prev.type == "decorator":
            decorators.append(self._get_node_text(prev, source_bytes))
            prev = prev.prev_named_sibling
        return decorators

    def _is_overload_decorator(self, node, source_bytes: bytes) -> bool:
        """
        Return True if this function/decorated_definition node has an @overload decorator.
        Handles both bare `@overload` and `@typing.overload`.
        """
        decorators = self._get_decorators(node, source_bytes)
        for dec in decorators:
            # Decorator text includes the leading '@', e.g. "@overload" or "@typing.overload"
            name = dec.lstrip("@").strip()
            if name in ("overload", "typing.overload"):
                return True
        return False

    def _collect_overloaded_names_from_body(
        self, body_node, source_bytes: bytes, class_name: str
    ) -> tuple[set[str], dict[str, list[str]]]:
        """
        Scan a class body and return:
        - The set of method names that have at least one @overload-decorated stub.
        - A dict mapping each overloaded name to accumulated associatedType tokens
          from all its @overload stubs (used to enrich the concrete implementation).
        """
        overloaded: set[str] = set()
        # name -> accumulated list of associated type tokens from stubs
        stub_types: dict[str, list[str]] = {}
        for child in body_node.children:
            # @overload stubs appear as decorated_definition nodes
            if child.type == "decorated_definition":
                func_def = None
                for sub in child.children:
                    if sub.type == "function_definition":
                        func_def = sub
                        break
                if func_def and self._is_overload_decorator(func_def, source_bytes):
                    name_node = func_def.child_by_field_name("name")
                    if name_node:
                        stub_name = self._get_node_text(name_node, source_bytes)
                        overloaded.add(stub_name)
                        # Accumulate return type tokens from this stub
                        stub_return = self._resolve_self_return_type(
                            self._extract_return_type(func_def, source_bytes), class_name
                        )
                        existing = stub_types.get(stub_name, [])
                        seen_in_existing = set(existing)
                        for t in extract_associated_types(stub_return, LANGUAGE):
                            if t not in seen_in_existing:
                                existing.append(t)
                                seen_in_existing.add(t)
                        stub_types[stub_name] = existing
        return overloaded, stub_types

    def _is_dataclass_or_protocol(self, node, source_bytes: bytes) -> bool:
        """Check if a class uses @dataclass decorator or inherits from Protocol/TypedDict/Enum."""
        # Check decorators
        decorators = self._get_decorators(node, source_bytes)
        for dec in decorators:
            if "dataclass" in dec:
                return True

        # Check superclasses
        superclass_node = node.child_by_field_name("superclasses")
        if superclass_node:
            text = self._get_node_text(superclass_node, source_bytes)
            if any(base in text for base in (
                "Protocol", "TypedDict", "BaseModel", "NamedTuple",
                "Enum", "IntEnum", "StrEnum", "Flag", "IntFlag",
            )):
                return True

        return False

    def _is_enum_class(self, node, source_bytes: bytes) -> bool:
        """Check if a class inherits from an Enum base (Enum, IntEnum, StrEnum, etc.)."""
        superclass_node = node.child_by_field_name("superclasses")
        if not superclass_node:
            return False
        text = self._get_node_text(superclass_node, source_bytes)
        return any(base in text for base in (
            "Enum", "IntEnum", "StrEnum", "Flag", "IntFlag",
        ))

    def _extract_enum_constants(
        self, class_node, class_name: str, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """
        Extract constant entities from a Python Enum subclass body.
        Handles assignment patterns like: ACTIVE = "active"  or  RED = auto()
        """
        body = class_node.child_by_field_name("body")
        if not body:
            return

        for child in body.children:
            if child.type != "expression_statement":
                continue
            for expr in child.children:
                if expr.type != "assignment":
                    continue
                left = expr.child_by_field_name("left")
                right = expr.child_by_field_name("right")
                if not left or not right:
                    continue
                if left.type != "identifier":
                    continue
                const_name = self._get_node_text(left, source_bytes)
                # Skip dunder / private names
                if const_name.startswith("_"):
                    continue
                value_text = self._get_node_text(right, source_bytes)
                sig = f"{const_name} = {value_text}"
                yield {
                    "name": const_name,
                    "type": "constant",
                    "filePath": file_path,
                    "lineStart": child.start_point[0] + 1,
                    "lineEnd": child.end_point[0] + 1,
                    "signature": self._clean_signature(sig),
                    "parentName": class_name,
                    "isExported": True,
                    "isSupportingType": True,
                    "parameters": [],
                    "inheritanceChain": [],
                    "aliases": [],
                    # Enum constants have no associated return type
                    "associatedType": [],
                }

    def _extract_class_fields(
        self, class_node, class_name: str, file_path: str, source_bytes: bytes,
        skip_names: set[str] | None = None
    ) -> Iterator[CodeEntityDict]:
        """
        Extract public fields from a class body as 'property' entities.
        Sources: class-level annotations and __init__ self.x = value assignments.
        Skips fields already yielded as accessors or enum constants (via skip_names).
        """
        body = class_node.child_by_field_name("body")
        if not body:
            return

        _skip = skip_names or set()
        seen: set[str] = set()

        # Pass 1: Class-level annotations (name: type  or  name: type = value)
        for child in body.children:
            if child.type == "expression_statement":
                for expr in child.children:
                    if expr.type == "assignment":
                        left = expr.child_by_field_name("left")
                        if not left or left.type != "identifier":
                            continue
                        field_name = self._get_node_text(left, source_bytes)
                        if field_name.startswith("_") or field_name in _skip or field_name in seen:
                            continue
                        # Check for type annotation
                        type_text = None
                        for c in expr.children:
                            if c.type == "type":
                                type_text = self._get_node_text(c, source_bytes).strip()
                                break
                        assoc_type = None
                        if type_text:
                            base = type_text.split("[")[0].strip()
                            if base and base[0].isupper() and base not in ("str", "int", "float", "bool", "bytes", "None", "Any"):
                                assoc_type = base
                        sig = f"{field_name}: {type_text}" if type_text else field_name
                        seen.add(field_name)
                        yield {
                            "name": field_name,
                            "type": "property",
                            "filePath": file_path,
                            "lineStart": child.start_point[0] + 1,
                            "lineEnd": child.end_point[0] + 1,
                            "signature": self._clean_signature(sig),
                            "parentName": class_name,
                            "isExported": True,
                            "isSupportingType": False,
                            "parameters": [],
                            "inheritanceChain": [],
                            "aliases": [],
                            # Extract named types from the raw field type annotation
                            "associatedType": extract_associated_types(type_text, LANGUAGE),
                        }

            elif child.type == "annotated_assignment":
                name_node = child.child_by_field_name("left")
                type_node = child.child_by_field_name("annotation")
                if not name_node or name_node.type != "identifier":
                    continue
                field_name = self._get_node_text(name_node, source_bytes)
                if field_name.startswith("_") or field_name in _skip or field_name in seen:
                    continue
                type_text = self._get_node_text(type_node, source_bytes).strip() if type_node else None
                assoc_type = None
                if type_text:
                    base = type_text.split("[")[0].strip()
                    if base and base[0].isupper() and base not in ("str", "int", "float", "bool", "bytes", "None", "Any"):
                        assoc_type = base
                sig = f"{field_name}: {type_text}" if type_text else field_name
                seen.add(field_name)
                yield {
                    "name": field_name,
                    "type": "property",
                    "filePath": file_path,
                    "lineStart": child.start_point[0] + 1,
                    "lineEnd": child.end_point[0] + 1,
                    "signature": self._clean_signature(sig),
                    "parentName": class_name,
                    "isExported": True,
                    "isSupportingType": False,
                    "parameters": [],
                    "inheritanceChain": [],
                    "aliases": [],
                    # Extract named types from the raw field type annotation
                    "associatedType": extract_associated_types(type_text, LANGUAGE),
                }

        # Pass 2: __init__ self.x = value assignments (including untyped)
        init_method = None
        for child in body.children:
            if child.type == "function_definition":
                name_node = child.child_by_field_name("name")
                if name_node and self._get_node_text(name_node, source_bytes) == "__init__":
                    init_method = child
                    break

        if not init_method:
            return

        init_body = init_method.child_by_field_name("body")
        if not init_body:
            return

        for stmt in init_body.children:
            if stmt.type != "expression_statement":
                continue
            for expr in stmt.children:
                if expr.type != "assignment":
                    continue
                left = expr.child_by_field_name("left")
                if not left or left.type != "attribute":
                    continue
                left_text = self._get_node_text(left, source_bytes)
                if not left_text.startswith("self."):
                    continue
                field_name = left_text[5:]  # Strip "self."
                if field_name.startswith("_") or field_name in _skip or field_name in seen:
                    continue
                seen.add(field_name)
                yield {
                    "name": field_name,
                    "type": "property",
                    "filePath": file_path,
                    "lineStart": stmt.start_point[0] + 1,
                    "lineEnd": stmt.end_point[0] + 1,
                    "signature": field_name,
                    "parentName": class_name,
                    "isExported": True,
                    "isSupportingType": False,
                    "parameters": [],
                    "inheritanceChain": [],
                    "aliases": [],
                    # Untyped __init__ assignment — no type info available
                    "associatedType": [],
                }

    def _extract_class_methods(
        self, class_node, class_name: str, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """Extract public methods from a class body.

        Overload handling: Python uses @overload decorator stubs before the real
        implementation. Only the concrete implementation (no @overload decorator) is
        extracted; it receives isOverloaded=True when overload stubs exist for that name.
        """
        body = class_node.child_by_field_name("body")
        if not body:
            return

        # Pre-scan: collect method names that have @overload stubs in this class body,
        # and accumulate their return type tokens for merging into the concrete impl.
        overloaded_names, overload_stub_types = self._collect_overloaded_names_from_body(body, source_bytes, class_name)

        for child in body.children:
            if child.type == "decorated_definition":
                # Method with decorators — find the actual function_definition inside
                func_def = None
                for sub in child.children:
                    if sub.type == "function_definition":
                        func_def = sub
                        break
                if not func_def:
                    continue

                # Skip @overload-decorated stubs — only the implementation is extracted
                if self._is_overload_decorator(func_def, source_bytes):
                    continue

                child = func_def

            if child.type != "function_definition":
                continue

            name_node = child.child_by_field_name("name")
            if not name_node:
                continue
            method_name = self._get_node_text(name_node, source_bytes)

            # Skip private/protected methods and dunder methods
            if not self._is_public_name(method_name):
                continue

            # Skip @internal/@private docstrings
            if self._has_internal_docstring(child, source_bytes):
                continue

            # Merge stub types (more specific) with impl return type, deduplicating
            return_type_text = self._resolve_self_return_type(
                self._extract_return_type(child, source_bytes), class_name
            )
            impl_types = extract_associated_types(return_type_text, LANGUAGE)
            stub_types = overload_stub_types.get(method_name, [])
            seen_merged: set[str] = set(stub_types)
            merged_types = list(stub_types)
            for t in impl_types:
                if t not in seen_merged:
                    merged_types.append(t)
                    seen_merged.add(t)

            yield {
                "name": method_name,
                "type": "method",
                "filePath": file_path,
                "lineStart": child.start_point[0] + 1,
                "lineEnd": child.end_point[0] + 1,
                "signature": self._extract_function_signature(child, source_bytes),
                "parentName": class_name,
                "isExported": True,
                "isSupportingType": False,
                # Mark as overloaded if @overload stubs exist for this method name
                "isOverloaded": method_name in overloaded_names,
                "parameters": self._extract_parameters(child, source_bytes),
                "inheritanceChain": [],
                # Stub types first (more typed), then impl type; deduplicated
                "associatedType": merged_types,
            }

    def extract(self, file_path: str, source_bytes: bytes) -> Iterator[CodeEntityDict]:
        """
        Parse a Python file and yield public code entities and alias records.
        Detects import-as aliases (from X import Y as Z) and variable aliases (Z = Y).

        Overload handling: @overload-decorated stubs are skipped entirely. The concrete
        implementation following the stubs is extracted and tagged isOverloaded=True.
        """
        
        # 1. FIX: Replace trailing commas before closing brackets/parentheses with a space.
        # This fixes tree-sitter parsing without altering byte offsets or line numbers.
        safe_source_bytes = re.sub(b',(\\s*[\\]\\)])', b' \\1', source_bytes)

        tree = self._parser.parse(safe_source_bytes)
        root = tree.root_node

        # Check if this is an __init__.py — all top-level defs are "exported"
        is_init = file_path.endswith("__init__.py")

        # Alias records to yield at the end
        alias_records: list[dict] = []

        # ============================================================
        # PRE-SCAN: Collect __all__ exports, alias patterns, and
        #           top-level @overload stub names
        # ============================================================

        all_exports: set[str] | None = None
        # Top-level function names that have @overload stubs (real impl is overloaded)
        top_level_overloaded: set[str] = set()
        # name -> accumulated associated type tokens from @overload stubs
        top_level_overload_types: dict[str, list[str]] = {}
        # Maps local name -> source module for imports (used for reexport detection in __init__.py)
        # e.g. `from langchain_core.messages import AIMessage` -> import_sources["AIMessage"] = "langchain_core.messages"
        import_sources: dict[str, str] = {}

        for child in root.children:
            # 2. FIX: Gracefully skip any malformed root-level nodes
            if child.type == "ERROR":
                continue

            if child.type == "expression_statement":
                for sub in child.children:
                    if sub.type == "assignment":
                        left = sub.child_by_field_name("left")
                        right = sub.child_by_field_name("right")
                        if left and self._get_node_text(left, safe_source_bytes) == "__all__":
                            if right:
                                # Parse the list of exported names
                                text = self._get_node_text(right, safe_source_bytes)
                                # Extract names from list like ["foo", "bar"]
                                all_exports = set()
                                for name in text.replace("[", "").replace("]", "").split(","):
                                    name = name.strip().strip("'\"")
                                    if name:
                                        all_exports.add(name)

            # Detect top-level @overload-decorated function stubs and accumulate their return types
            elif child.type == "decorated_definition":
                func_def = None
                for sub in child.children:
                    if sub.type == "function_definition":
                        func_def = sub
                        break
                if func_def and self._is_overload_decorator(func_def, safe_source_bytes):
                    name_node = func_def.child_by_field_name("name")
                    if name_node:
                        stub_name = self._get_node_text(name_node, safe_source_bytes)
                        top_level_overloaded.add(stub_name)
                        # Accumulate return type tokens from this stub
                        stub_return = self._extract_return_type(func_def, safe_source_bytes)
                        existing = top_level_overload_types.get(stub_name, [])
                        seen_in_existing = set(existing)
                        for t in extract_associated_types(stub_return, LANGUAGE):
                            if t not in seen_in_existing:
                                existing.append(t)
                                seen_in_existing.add(t)
                        top_level_overload_types[stub_name] = existing

            # --- from X import Y [as Z] ---
            elif child.type == "import_from_statement":
                # Extract the source module (the 'X' in 'from X import ...')
                source_mod = None
                source_mod_node = None
                for sub in child.children:
                    if sub.type in ("dotted_name", "relative_import"):
                        source_mod_node = sub
                        source_mod = self._get_node_text(sub, safe_source_bytes)
                        break

                for sub in child.children:
                    if sub == source_mod_node:
                        continue
                    if sub.type == "aliased_import":
                        # from X import Y as Z
                        name_node = sub.child_by_field_name("name")
                        alias_node = sub.child_by_field_name("alias")
                        if name_node and alias_node:
                            original = self._get_node_text(name_node, safe_source_bytes)
                            alias = self._get_node_text(alias_node, safe_source_bytes)
                            # Track where the local alias came from
                            if source_mod:
                                import_sources[alias] = source_mod
                            if original != alias:
                                alias_records.append({
                                    "type": "alias",
                                    "name": alias,
                                    "originalName": original,
                                    "filePath": file_path,
                                })
                    elif sub.type in ("identifier", "dotted_name"):
                        # from X import Y (unaliased) — local name == imported name
                        local_name = self._get_node_text(sub, safe_source_bytes)
                        if local_name not in ("import", "from") and source_mod:
                            import_sources[local_name] = source_mod

        # ============================================================
        # MAIN SCAN: Variable aliases and entity extraction
        # ============================================================

        # For __init__.py files: emit reexport alias records for publicly re-exported
        # names that were imported from another package. Applies to:
        #   1. Direct imports: from langchain_core import AIMessage
        #   2. Aliased imports: from langchain_core import AIMessage as _AI -> covered by alias chain
        #   3. Import + assign: from langchain_core import _AI; AIMessage = _AI -> handled below
        # Only names in __all__ (if defined) or all imported names (if no __all__).
        
        is_reexport_shim = bool(all_exports)  # any file with __all__ acts as a reexport surface

        if (is_init or is_reexport_shim) and import_sources:
            for local_name, source_mod in import_sources.items():
                # Filter by __all__ if defined
                is_public = (all_exports is None or local_name in all_exports) if is_init else (all_exports is not None and local_name in all_exports)
                # Skip private-looking names (they may be re-assigned to a public name below)
                if not is_public or local_name.startswith("_"):
                    continue
                alias_records.append({
                    "type": "alias",
                    "name": local_name,
                    "originalName": local_name,
                    "filePath": file_path,
                    "sourceModule": source_mod,
                })
            # if file_path == 'langchain-py/libs/langchain_v1/langchain/tools/__init__.py':
            #     from rich import print
            #     print(alias_records)


        for child in root.children:
            
            # 3. FIX: Secondary guard during main scan
            if child.type == "ERROR":
                continue

            # --- Z = Y (top-level variable alias, bare identifier RHS) ---
            if child.type == "expression_statement":
                for sub in child.children:
                    if sub.type == "assignment":
                        left = sub.child_by_field_name("left")
                        right = sub.child_by_field_name("right")
                        if not left or not right:
                            continue
                        # Only bare identifier on both sides (not __all__, not attribute access)
                        if left.type != "identifier" or right.type != "identifier":
                            continue
                        alias_name = self._get_node_text(left, safe_source_bytes)
                        original_name = self._get_node_text(right, safe_source_bytes)
                        if alias_name.startswith("_") or alias_name == "__all__":
                            continue
                        if alias_name != original_name:
                            # Check if RHS was imported from another package (import-assign-export pattern)
                            # e.g. from langchain_core import AIMessage as _AI; AIMessage = _AI
                            source_mod = import_sources.get(original_name)
                            rec: dict = {
                                "type": "alias",
                                "name": alias_name,
                                "originalName": original_name,
                                "filePath": file_path,
                            }
                            if source_mod and is_init:
                                # Re-exporting under a new public name from another package
                                rec["sourceModule"] = source_mod
                            alias_records.append(rec)

            # Handle decorated definitions (unwrap decorator to get the actual def/class)
            actual_node = child
            if child.type == "decorated_definition":
                func_def = None
                for sub in child.children:
                    if sub.type in ("function_definition", "class_definition"):
                        func_def = sub
                        break
                if func_def:
                    # Skip @overload stubs — only the concrete implementation is extracted
                    if func_def.type == "function_definition" and self._is_overload_decorator(func_def, safe_source_bytes):
                        continue
                    actual_node = func_def

            if actual_node.type == "function_definition":
                name_node = actual_node.child_by_field_name("name")
                if not name_node:
                    continue
                name = self._get_node_text(name_node, safe_source_bytes)

                # Only skip names with a leading underscore (true private/internal).
                # __all__ is intentionally NOT used as a hard filter — it only affects
                # star imports; functions not in __all__ are still directly importable.
                if not self._is_public_name(name):
                    continue

                # Skip @internal/@private
                if self._has_internal_docstring(actual_node, safe_source_bytes):
                    continue

                # isExported=True if no __all__ defined (whole module is public) or
                # if name is explicitly listed in __all__.
                is_exported = all_exports is None or name in all_exports

                # Merge stub types (more specific) with impl return type, deduplicating
                impl_types = extract_associated_types(self._extract_return_type(actual_node, safe_source_bytes), LANGUAGE)
                stub_types = top_level_overload_types.get(name, [])
                seen_merged: set[str] = set(stub_types)
                merged_types = list(stub_types)
                for t in impl_types:
                    if t not in seen_merged:
                        merged_types.append(t)
                        seen_merged.add(t)

                yield {
                    "name": name,
                    "type": "function",
                    "filePath": file_path,
                    "lineStart": actual_node.start_point[0] + 1,
                    "lineEnd": actual_node.end_point[0] + 1,
                    "signature": self._extract_function_signature(actual_node, safe_source_bytes),
                    "parentName": None,
                    "isExported": is_exported,
                    "isSupportingType": False,
                    # Mark as overloaded if @overload stubs exist for this top-level function
                    "isOverloaded": name in top_level_overloaded,
                    "parameters": self._extract_parameters(actual_node, safe_source_bytes),
                    "inheritanceChain": [],
                    "aliases": [],
                    # Stub types first (more typed), then impl return type; deduplicated
                    "associatedType": merged_types,
                }

            elif actual_node.type == "class_definition":
                name_node = actual_node.child_by_field_name("name")
                if not name_node:
                    continue
                name = self._get_node_text(name_node, safe_source_bytes)

                # Only skip names with a leading underscore (true private/internal).
                # __all__ is intentionally NOT used as a hard filter here either.
                if not self._is_public_name(name):
                    continue

                if self._has_internal_docstring(actual_node, safe_source_bytes):
                    continue

                # Determine if this class is a supporting type entity
                is_supporting = self._is_dataclass_or_protocol(actual_node, safe_source_bytes)

                # Extract class inheritance chain
                heritage = self._extract_class_heritage(actual_node, safe_source_bytes)
                # isExported=True if no __all__ defined or name is explicitly listed
                is_exported = all_exports is None or name in all_exports

                yield {
                    "name": name,
                    "type": "type" if is_supporting else "class",
                    "filePath": file_path,
                    "lineStart": actual_node.start_point[0] + 1,
                    "lineEnd": actual_node.end_point[0] + 1,
                    "signature": name,
                    "parentName": None,
                    "isExported": is_exported,
                    "isSupportingType": is_supporting,
                    "parameters": [],
                    "inheritanceChain": heritage,
                    "aliases": [],
                    # Self-referential: the class's own name is its associated type
                    "associatedType": [name],
                }

                # Extract public methods from the class
                for method_entity in self._extract_class_methods(
                    actual_node, name, file_path, safe_source_bytes
                ):
                    method_entity["aliases"] = []
                    yield method_entity

                # Extract enum constants if this is an Enum subclass
                enum_const_names: set[str] = set()
                if self._is_enum_class(actual_node, safe_source_bytes):
                    for const_entity in self._extract_enum_constants(
                        actual_node, name, file_path, safe_source_bytes
                    ):
                        const_entity["aliases"] = []
                        enum_const_names.add(const_entity["name"])
                        yield const_entity

                # Extract sub-resource accessor fields and collect names
                accessor_names: set[str] = set()
                for accessor_entity in self._extract_class_accessors(
                    actual_node, name, file_path, safe_source_bytes
                ):
                    accessor_entity["aliases"] = []
                    accessor_names.add(accessor_entity["name"])
                    yield accessor_entity

                # Extract remaining public fields as properties
                skip_names = accessor_names | enum_const_names
                for field_entity in self._extract_class_fields(
                    actual_node, name, file_path, safe_source_bytes, skip_names=skip_names
                ):
                    field_entity["aliases"] = []
                    yield field_entity

        # Yield all alias records at the end
        yield from alias_records

