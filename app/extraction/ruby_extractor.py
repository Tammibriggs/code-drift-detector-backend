"""
Ruby code entity extractor using Tree-sitter.
Extracts classes, modules, public methods, parameters, class inheritance,
and sub-resource accessor fields from Ruby source.
"""

from typing import Iterator
from tree_sitter_languages import get_parser
from app.extraction.base_extractor import BaseExtractor, CodeEntityDict
from app.extraction.internal_filters import is_internal_name, is_internal_path
from app.extraction.base_extractor import BaseExtractor, CodeEntityDict, extract_associated_types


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
        """Extract method parameters as a string for the signature."""
        params_node = node.child_by_field_name("parameters")
        if params_node:
            return self._clean_signature(self._get_node_text(params_node, source_bytes))
        return ""

    def _extract_parameters(self, node, source_bytes: bytes) -> list[dict]:
        """
        Extract ordered parameter list from a method definition.
        Ruby parameters: def foo(a, b = 5, *args, **opts, &block)
        Returns a list of { name, type, defaultValue, isOptional } dicts.
        """
        params_node = node.child_by_field_name("parameters")
        if not params_node:
            return []

        parameters = []
        for param in params_node.children:
            # Skip parentheses and commas
            if param.type in (",", "(", ")"):
                continue

            param_info = {
                "name": "",
                "type": None,  # Ruby is untyped
                "defaultValue": None,
                "isOptional": False,
            }

            if param.type == "identifier":
                # Plain parameter: def foo(x, y)
                param_info["name"] = self._get_node_text(param, source_bytes)

            elif param.type == "optional_parameter":
                # Default parameter: def foo(x = 5)
                for child in param.children:
                    if child.type == "identifier":
                        param_info["name"] = self._get_node_text(child, source_bytes)
                    elif child.type not in ("=",):
                        # The value part
                        if not param_info["defaultValue"]:
                            param_info["defaultValue"] = self._get_node_text(child, source_bytes)
                param_info["isOptional"] = True

            elif param.type == "splat_parameter":
                # *args
                for child in param.children:
                    if child.type == "identifier":
                        param_info["name"] = f"*{self._get_node_text(child, source_bytes)}"
                param_info["isOptional"] = True

            elif param.type == "hash_splat_parameter":
                # **opts
                for child in param.children:
                    if child.type == "identifier":
                        param_info["name"] = f"**{self._get_node_text(child, source_bytes)}"
                param_info["isOptional"] = True

            elif param.type == "block_parameter":
                # &block
                for child in param.children:
                    if child.type == "identifier":
                        param_info["name"] = f"&{self._get_node_text(child, source_bytes)}"
                param_info["isOptional"] = True

            elif param.type == "keyword_parameter":
                # key: or key: default_value
                for child in param.children:
                    if child.type == "identifier":
                        param_info["name"] = self._get_node_text(child, source_bytes)
                    elif child.type not in (":", "identifier"):
                        param_info["defaultValue"] = self._get_node_text(child, source_bytes)
                        param_info["isOptional"] = True

            if param_info["name"]:
                parameters.append(param_info)

        return parameters

    def _extract_class_heritage(self, class_node, source_bytes: bytes) -> list[str]:
        """
        Extract superclass from a class definition.
        Ruby: class Foo < Bar  →  ["Bar"]
        """
        heritage = []
        for child in class_node.children:
            if child.type == "superclass":
                for sub in child.children:
                    if sub.type in ("constant", "scope_resolution"):
                        name = self._get_node_text(sub, source_bytes)
                        heritage.append(name)
        return heritage

    def _extract_class_accessors(
        self, body_node, class_name: str, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """
        Extract sub-resource accessor fields from initialize method.
        Pattern: @users = Users.new(self)  →  accessor field
        Also detects attr_reader/attr_accessor for instance variable fields.
        """
        if not body_node:
            return

        # Find the initialize method
        for child in body_node.children:
            if child.type == "method":
                name_node = child.child_by_field_name("name")
                if not name_node:
                    continue
                if self._get_node_text(name_node, source_bytes) != "initialize":
                    continue

                init_body = child.child_by_field_name("body")
                if not init_body:
                    continue

                for stmt in init_body.children:
                    if stmt.type != "assignment":
                        continue

                    left = stmt.child_by_field_name("left")
                    right = stmt.child_by_field_name("right")

                    if not left or not right:
                        continue

                    # Left side must be @instance_var
                    left_text = self._get_node_text(left, source_bytes)
                    if not left_text.startswith("@") or left_text.startswith("@@"):
                        continue
                    field_name = left_text[1:]  # Strip "@"

                    # Right side must be a call (ClassName.new(...))
                    if right.type != "call":
                        continue

                    # Check for .new call
                    right_text = self._get_node_text(right, source_bytes)
                    if ".new" not in right_text:
                        continue

                    # Extract the class name (part before .new)
                    class_part = right_text.split(".new")[0].strip()

                    # Must be PascalCase (a class name)
                    base = class_part.split("::")[-1] if "::" in class_part else class_part
                    if not base or not base[0].isupper():
                        continue

                    yield {
                        "name": field_name,
                        "type": "accessor",
                        "filePath": file_path,
                        "lineStart": stmt.start_point[0] + 1,
                        "lineEnd": stmt.end_point[0] + 1,
                        "signature": base,
                        "parentName": class_name,
                        "isExported": True,
                        "isSupportingType": False,
                        "parameters": [],
                        "inheritanceChain": [],
                        "aliases": [],
                        # Accessor points to this extracted class name
                        "associatedType": [base],
                    }

    def _extract_class_fields(
        self, body_node, class_name: str, file_path: str, source_bytes: bytes,
        skip_names: set[str] | None = None
    ) -> Iterator[CodeEntityDict]:
        """
        Extract public fields from a class body as 'property' entities.
        Sources: attr_reader/attr_accessor declarations and @var = value in initialize.
        Skips fields already yielded as accessors (via skip_names).
        Ruby is untyped, so associatedType is always None.
        """
        if not body_node:
            return

        _skip = skip_names or set()
        seen: set[str] = set()

        # Pass 1: attr_reader / attr_accessor / attr_writer declarations
        for child in body_node.children:
            if child.type == "call":
                method_node = child.child_by_field_name("method")
                if not method_node:
                    continue
                method_name = self._get_node_text(method_node, source_bytes)
                if method_name not in ("attr_reader", "attr_accessor", "attr_writer"):
                    continue

                # Extract symbol arguments (:name, :email)
                args = child.child_by_field_name("arguments")
                if not args:
                    continue
                for arg in args.children:
                    if arg.type in ("simple_symbol", "symbol"):
                        sym_text = self._get_node_text(arg, source_bytes).lstrip(":")
                        if sym_text.startswith("_") or sym_text in _skip or sym_text in seen:
                            continue
                        seen.add(sym_text)
                        yield {
                            "name": sym_text,
                            "type": "property",
                            "filePath": file_path,
                            "lineStart": child.start_point[0] + 1,
                            "lineEnd": child.end_point[0] + 1,
                            "signature": f"{method_name} :{sym_text}",
                            "parentName": class_name,
                            "isExported": True,
                            "isSupportingType": False,
                            "parameters": [],
                            "inheritanceChain": [],
                            "aliases": [],
                            # Ruby is untyped — no type info available
                            "associatedType": [],
                        }

        # Pass 2: @var = value assignments in initialize (non-accessor)
        for child in body_node.children:
            if child.type != "method":
                continue
            name_node = child.child_by_field_name("name")
            if not name_node or self._get_node_text(name_node, source_bytes) != "initialize":
                continue

            init_body = child.child_by_field_name("body")
            if not init_body:
                continue

            for stmt in init_body.children:
                if stmt.type != "assignment":
                    continue
                left = stmt.child_by_field_name("left")
                if not left:
                    continue
                left_text = self._get_node_text(left, source_bytes)
                if not left_text.startswith("@") or left_text.startswith("@@"):
                    continue
                field_name = left_text[1:]  # Strip "@"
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
                    # Ruby is untyped — no type info available
                    "associatedType": [],
                }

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
                    "isOverloaded": False,  # Ruby does not support overloading
                    "parameters": self._extract_parameters(child, source_bytes),
                    "inheritanceChain": [],
                    "aliases": [],
                    # Ruby is untyped — no return type info available
                    "associatedType": [],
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
                    "isOverloaded": False,  # Ruby does not support overloading
                    "parameters": self._extract_parameters(child, source_bytes),
                    "inheritanceChain": [],
                    "aliases": [],
                    # Ruby is untyped — no return type info available
                    "associatedType": [],
                }

    def extract(self, file_path: str, source_bytes: bytes) -> Iterator[CodeEntityDict]:
        """Parse a Ruby file and yield all public code entities and alias records."""
        tree = self._parser.parse(source_bytes)
        root = tree.root_node

        # Alias records collected during extraction (e.g. constant re-exports)
        alias_records: list[dict] = []

        yield from self._extract_from_body(root, file_path, source_bytes, parent_name=None, alias_records=alias_records)

        # Yield alias records (e.g. constant re-export records) after all entities
        yield from alias_records

    def _extract_from_body(
        self, node, file_path: str, source_bytes: bytes, parent_name: str | None,
        alias_records: list | None = None
    ) -> Iterator[CodeEntityDict]:
        """Recursively extract entities from a node's children."""
        if alias_records is None:
            alias_records = []

        for child in node.children:

            if child.type == "class":
                name_node = child.child_by_field_name("name")
                if not name_node:
                    continue
                class_name = self._get_node_text(name_node, source_bytes)

                # Build fully qualified name if nested
                fq_name = f"{parent_name}::{class_name}" if parent_name else class_name

                # Extract class inheritance (class Foo < Bar)
                heritage = self._extract_class_heritage(child, source_bytes)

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
                    "parameters": [],
                    "inheritanceChain": heritage,
                    "aliases": [],
                    # Self-referential: the entity's own name is its associated type
                    "associatedType": [class_name],
                }

                # Extract methods from class body
                body = child.child_by_field_name("body")
                if body:
                    yield from self._extract_methods(body, fq_name, file_path, source_bytes)
                    # Extract accessor fields and collect names
                    accessor_names: set[str] = set()
                    for acc in self._extract_class_accessors(body, fq_name, file_path, source_bytes):
                        accessor_names.add(acc["name"])
                        yield acc
                    # Extract remaining fields as properties
                    for field in self._extract_class_fields(body, fq_name, file_path, source_bytes, skip_names=accessor_names):
                        yield field
                    # Recurse for nested classes/modules, passing alias_records through
                    yield from self._extract_from_body(body, file_path, source_bytes, fq_name, alias_records=alias_records)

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
                    "parameters": [],
                    "inheritanceChain": [],
                    "aliases": [],
                    # Self-referential: the module name is its own associated type
                    "associatedType": [mod_name],
                }

                # Extract methods and recurse, passing alias_records through
                body = child.child_by_field_name("body")
                if body:
                    yield from self._extract_methods(body, fq_name, file_path, source_bytes)
                    yield from self._extract_from_body(body, file_path, source_bytes, fq_name, alias_records=alias_records)

            # --- Constant assignment re-export: User = Internal::User ---
            # Ruby re-exports by assigning a constant from another module to a new constant name.
            # This is the primary Ruby re-export pattern, e.g.:
            #   module SDK
            #     User   = Internal::User    # SDK::User == Internal::User
            #     Client = Auth::Client
            #   end
            elif child.type == "assignment":
                left = child.child_by_field_name("left")
                right = child.child_by_field_name("right")
                if left and right:
                    # LHS must be a constant (uppercase first letter) — Ruby's export rule
                    if left.type == "constant":
                        const_name = self._get_node_text(left, source_bytes)
                        # Only emit for exported (uppercase) constant names
                        if const_name and const_name[0].isupper():
                            # RHS must be a scope_resolution (e.g. Internal::User) or constant
                            if right.type in ("scope_resolution", "constant"):
                                rhs_text = self._get_node_text(right, source_bytes)
                                # Extract original name (rightmost segment after ::)
                                if "::" in rhs_text:
                                    parts = rhs_text.split("::")
                                    original_name = parts[-1]
                                    # sourceModule is everything before the last segment
                                    source_module = "::".join(parts[:-1])
                                else:
                                    original_name = rhs_text
                                    source_module = None
                                alias_rec: dict = {
                                    "type": "alias",
                                    "name": const_name,
                                    "originalName": original_name,
                                    "filePath": file_path,
                                }
                                if source_module:
                                    alias_rec["sourceModule"] = source_module
                                alias_records.append(alias_rec)

            # Note: constant extraction removed (no longer using "constant" type)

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
                    "isOverloaded": False,  # Ruby does not support overloading
                    "parameters": self._extract_parameters(child, source_bytes),
                    "inheritanceChain": [],
                    "aliases": [],
                    # Ruby is untyped — no return type info available
                    "associatedType": [],
                }
