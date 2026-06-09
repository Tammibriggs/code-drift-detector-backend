"""
Java code entity extractor using Tree-sitter.
Extracts public classes, interfaces, methods, enums, parameters,
class/interface inheritance, and sub-resource accessor fields.
"""

from typing import Iterator
from tree_sitter_languages import get_parser
from app.extraction.base_extractor import BaseExtractor, CodeEntityDict, extract_associated_types
from app.extraction.internal_filters import is_internal_name, is_internal_path, has_internal_annotation

LANGUAGE = 'java'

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

    def _extract_return_type(self, node, source_bytes: bytes) -> str | None:
        """Extract the return type from a method declaration if available."""
        type_node = node.child_by_field_name("type")
        if type_node:
            return self._get_node_text(type_node, source_bytes).strip()
        return None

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

    def _extract_parameters(self, node, source_bytes: bytes) -> list[dict]:
        """
        Extract ordered parameter list from a method declaration.
        Java parameters: void foo(int a, String b, int... varargs)
        Returns a list of { name, type, defaultValue, isOptional } dicts.
        """
        params_node = node.child_by_field_name("parameters")
        if not params_node:
            return []

        parameters = []
        for param in params_node.children:
            if param.type not in ("formal_parameter", "spread_parameter"):
                continue

            param_info = {
                "name": "",
                "type": None,
                "defaultValue": None,  # Java has no default params
                "isOptional": param.type == "spread_parameter",
            }

            for child in param.children:
                if child.type == "identifier":
                    param_info["name"] = self._get_node_text(child, source_bytes)
                elif child.type in (
                    "type_identifier", "generic_type", "array_type",
                    "integral_type", "floating_point_type", "boolean_type",
                    "void_type", "scoped_type_identifier",
                ):
                    param_info["type"] = self._get_node_text(child, source_bytes)
                elif child.type == "variable_declarator":
                    # Varargs case: type... name
                    name_node = child.child_by_field_name("name")
                    if name_node:
                        param_info["name"] = self._get_node_text(name_node, source_bytes)

            if param_info["name"]:
                parameters.append(param_info)

        return parameters

    def _extract_class_heritage(self, node, source_bytes: bytes) -> list[str]:
        """
        Extract superclass and interfaces from a class/interface declaration.
        Handles 'extends' and 'implements' clauses.
        Returns list of parent class/interface names.
        """
        heritage = []
        for child in node.children:
            if child.type == "superclass":
                # extends ClassName
                for sub in child.children:
                    if sub.type in ("type_identifier", "generic_type", "scoped_type_identifier"):
                        name = self._get_node_text(sub, source_bytes)
                        # For generic types like List<String>, extract base name
                        if "<" in name:
                            name = name.split("<")[0].strip()
                        heritage.append(name)

            elif child.type == "super_interfaces":
                # implements InterfaceA, InterfaceB
                for sub in child.children:
                    if sub.type == "type_list":
                        for type_node in sub.children:
                            if type_node.type in (
                                "type_identifier", "generic_type",
                                "scoped_type_identifier",
                            ):
                                name = self._get_node_text(type_node, source_bytes)
                                if "<" in name:
                                    name = name.split("<")[0].strip()
                                heritage.append(name)

            elif child.type == "extends_interfaces":
                # interface Foo extends Bar, Baz
                for sub in child.children:
                    if sub.type == "type_list":
                        for type_node in sub.children:
                            if type_node.type in (
                                "type_identifier", "generic_type",
                                "scoped_type_identifier",
                            ):
                                name = self._get_node_text(type_node, source_bytes)
                                if "<" in name:
                                    name = name.split("<")[0].strip()
                                heritage.append(name)

        return heritage

    def _extract_class_accessors(
        self, class_node, class_name: str, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """
        Extract sub-resource accessor fields from a class body.
        Pattern: public final UsersService users = new UsersService(this);
        Also handles method-call RHS (e.g. users = initUsers()) when the
        field's declared type is explicitly available (Java always has explicit types).
        Uses seen_field_names to prevent duplicate accessor entries per field.
        """
        body = class_node.child_by_field_name("body")
        if not body:
            return

        # Track extracted field names to prevent duplicates
        seen_field_names: set[str] = set()

        for member in body.children:
            if member.type != "field_declaration":
                continue

            # Must be public
            if not self._is_public(member, source_bytes):
                continue

            # Get the field type (always explicit in Java)
            field_type = None
            for child in member.children:
                if child.type in (
                    "type_identifier", "generic_type",
                    "scoped_type_identifier",
                ):
                    field_type = self._get_node_text(child, source_bytes)
                    break

            if not field_type:
                continue

            # Check for variable_declarator with a new or method-call expression
            for child in member.children:
                if child.type != "variable_declarator":
                    continue

                name_node = child.child_by_field_name("name")
                value_node = child.child_by_field_name("value")

                if not name_node or not value_node:
                    continue

                field_name = self._get_node_text(name_node, source_bytes)

                # Skip duplicates
                if field_name in seen_field_names:
                    continue

                # Accept new expressions and method invocations (factory methods)
                if value_node.type not in ("object_creation_expression", "method_invocation"):
                    continue

                # Use the declared field type as signature (strip generics and namespaces)
                instantiated = field_type
                if "<" in instantiated:
                    instantiated = instantiated.split("<")[0].strip()
                if "." in instantiated:
                    instantiated = instantiated.split(".")[-1]

                seen_field_names.add(field_name)
                yield {
                    "name": field_name,
                    "type": "accessor",
                    "filePath": file_path,
                    "lineStart": member.start_point[0] + 1,
                    "lineEnd": member.end_point[0] + 1,
                    "signature": instantiated,
                    "parentName": class_name,
                    "isExported": True,
                    "isSupportingType": False,
                    "parameters": [],
                    "inheritanceChain": [],
                    "aliases": [],
                    # Accessor points directly to this clean class name
                    "associatedType": [instantiated],
                }

    def _extract_class_fields(
        self, class_node, class_name: str, file_path: str, source_bytes: bytes,
        skip_names: set[str] | None = None
    ) -> Iterator[CodeEntityDict]:
        """
        Extract public fields from a class body as 'property' entities.
        Skips fields already yielded as accessors (via skip_names).
        """
        body = class_node.child_by_field_name("body")
        if not body:
            return

        _skip = skip_names or set()

        for member in body.children:
            if member.type != "field_declaration":
                continue

            # Must be public (or at least not private/protected)
            if self._is_private_or_protected(member, source_bytes):
                continue

            # Get the field type
            field_type = None
            for child in member.children:
                if child.type in (
                    "type_identifier", "generic_type",
                    "scoped_type_identifier", "integral_type",
                    "floating_point_type", "boolean_type",
                    "array_type", "void_type",
                ):
                    field_type = self._get_node_text(child, source_bytes)
                    break

            # Extract each variable declarator in the field
            for child in member.children:
                if child.type != "variable_declarator":
                    continue

                name_node = child.child_by_field_name("name")
                if not name_node:
                    continue

                field_name = self._get_node_text(name_node, source_bytes)

                # Skip already-yielded accessors
                if field_name in _skip:
                    continue

                # Skip internal names
                if is_internal_name(field_name, language="java"):
                    continue

                # Build associatedType from declared type
                assoc_type = None
                if field_type:
                    base = field_type
                    if "<" in base:
                        base = base.split("<")[0].strip()
                    if "." in base:
                        base = base.split(".")[-1]
                    _JAVA_PRIMITIVES = {
                        "int", "long", "short", "byte", "float", "double",
                        "boolean", "char", "void", "String",
                    }
                    if base not in _JAVA_PRIMITIVES:
                        assoc_type = base

                sig = f"{field_type} {field_name}" if field_type else field_name

                yield {
                    "name": field_name,
                    "type": "property",
                    "filePath": file_path,
                    "lineStart": member.start_point[0] + 1,
                    "lineEnd": member.end_point[0] + 1,
                    "signature": self._clean_signature(sig),
                    "parentName": class_name,
                    "isExported": True,
                    "isSupportingType": False,
                    "parameters": [],
                    "inheritanceChain": [],
                    "aliases": [],
                    # Extract named types from the raw field type string
                    "associatedType": extract_associated_types(field_type, LANGUAGE),
                }

    def _extract_class_members(
        self, class_node, class_name: str, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """Extract public methods from a class body.

        Overload handling: Java supports method overloading where multiple methods share
        the same name but differ in parameters. We pick the LAST declaration (Java
        convention: most-specific/most-params variant last) and accumulate return type
        tokens from ALL overloads into that single entity's associatedType.
        """
        body = class_node.child_by_field_name("body")
        if not body:
            return

        # Group valid public method declarations by name.
        # Each group entry is a list of (member_node,) in source order.
        method_groups: dict[str, list] = {}
        for member in body.children:
            if member.type != "method_declaration":
                continue
            if self._is_private_or_protected(member, source_bytes):
                continue
            name_node = member.child_by_field_name("name")
            if not name_node:
                continue
            method_name = self._get_node_text(name_node, source_bytes)
            if is_internal_name(method_name, language="java"):
                continue
            if self._has_internal_javadoc(member, source_bytes):
                continue
            method_groups.setdefault(method_name, []).append(member)

        for method_name, members in method_groups.items():
            is_overloaded = len(members) > 1

            # Pick the last declaration in source order (Java convention: most params last)
            concrete = members[-1]

            # Accumulate return type tokens from ALL overload variants (deduplicated)
            seen_types: set[str] = set()
            accumulated_types: list[str] = []
            for m in members:
                for t in extract_associated_types(self._extract_return_type(m, source_bytes), LANGUAGE):
                    if t not in seen_types:
                        seen_types.add(t)
                        accumulated_types.append(t)

            yield {
                "name": method_name,
                "type": "method",
                "filePath": file_path,
                "lineStart": concrete.start_point[0] + 1,
                "lineEnd": concrete.end_point[0] + 1,
                "signature": self._extract_method_signature(concrete, source_bytes),
                "parentName": class_name,
                "isExported": True,
                "isSupportingType": False,
                # Mark as overloaded if multiple methods share this name in the class
                "isOverloaded": is_overloaded,
                "parameters": self._extract_parameters(concrete, source_bytes),
                "inheritanceChain": [],
                "aliases": [],
                # Accumulated from all overload variants; non-empty only for named return types
                "associatedType": accumulated_types,
            }

            # Note: constants (public static final) are no longer extracted

    def extract(self, file_path: str, source_bytes: bytes) -> Iterator[CodeEntityDict]:
        """Parse a Java file and yield all public code entities."""
        tree = self._parser.parse(source_bytes)
        root = tree.root_node
        
        # In Java, the import URI is determined by the 'package' declaration
        package_uri = None
        for child in root.children:
            if child.type == "package_declaration":
                for node in child.children:
                    if node.type in ("scoped_identifier", "identifier"):
                        package_uri = self._get_node_text(node, source_bytes)
                        break

        # Walk through program children to find top-level declarations
        for child in root.children:
            for entity in self._extract_declaration(child, file_path, source_bytes):
                entity["packageURI"] = package_uri
                yield entity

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

            # Extract class inheritance (extends/implements)
            heritage = self._extract_class_heritage(node, source_bytes)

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
                "parameters": [],
                "inheritanceChain": heritage,
                "aliases": [],
                # Self-referential: the class's own name is its associated type
                "associatedType": [name],
            }

            # Extract public methods from the class
            yield from self._extract_class_members(node, name, file_path, source_bytes)

            # Extract sub-resource accessor fields and collect names
            accessor_names: set[str] = set()
            for acc in self._extract_class_accessors(node, name, file_path, source_bytes):
                accessor_names.add(acc["name"])
                yield acc

            # Extract remaining public fields as properties
            for field in self._extract_class_fields(node, name, file_path, source_bytes, skip_names=accessor_names):
                yield field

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

            # Extract interface inheritance (extends)
            heritage = self._extract_class_heritage(node, source_bytes)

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
                "parameters": [],
                "inheritanceChain": heritage,
                "aliases": [],
                # Self-referential: the interface's own name is its associated type
                "associatedType": [name],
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
                                "parameters": self._extract_parameters(member, source_bytes),
                                "inheritanceChain": [],
                                "aliases": [],
                                # Extract named types from the raw return type string
                                "associatedType": extract_associated_types(self._extract_return_type(member, source_bytes), LANGUAGE),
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
                "parameters": [],
                "inheritanceChain": [],
                "aliases": [],
                # Self-referential: the enum's own name is its associated type
                "associatedType": [name],
            }

            # Extract constant members from the enum body
            body = node.child_by_field_name("body")
            if body:
                for member in body.children:
                    if member.type != "enum_constant":
                        continue
                    c_name_node = member.child_by_field_name("name")
                    if not c_name_node:
                        continue
                    c_name = self._get_node_text(c_name_node, source_bytes)

                    # Build signature: include arguments if present (e.g. RED(255, 0, 0))
                    args_node = member.child_by_field_name("arguments")
                    sig = c_name
                    if args_node:
                        sig += self._get_node_text(args_node, source_bytes)

                    yield {
                        "name": c_name,
                        "type": "constant",
                        "filePath": file_path,
                        "lineStart": member.start_point[0] + 1,
                        "lineEnd": member.end_point[0] + 1,
                        "signature": self._clean_signature(sig),
                        "parentName": name,
                        "isExported": True,
                        "isSupportingType": True,
                        "parameters": [],
                        "inheritanceChain": [],
                        "aliases": [],
                        # Enum constants have no associated return type
                        "associatedType": [],
                    }
