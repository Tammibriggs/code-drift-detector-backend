"""
TypeScript/JavaScript code entity extractor using Tree-sitter.
Extracts exported functions, classes, methods, interfaces, types, enums,
accessor fields, parameters, and class inheritance.

Change: After extracting a function entity, any associated types that are
defined locally in the same file but not exported are also extracted
(with isExported=False). This ensures that types used exclusively as
return/param types of exported functions are still captured in the index.
"""

from app.scanner import package_resolver
from enum import member
import re
from typing import Iterator
from tree_sitter_languages import get_parser, get_language
from app.extraction.base_extractor import BaseExtractor, CodeEntityDict, extract_associated_types
from app.extraction.internal_filters import is_internal_name, is_internal_path, has_internal_annotation

LANGUAGE = 'typescript'

# File extensions this extractor handles
TS_EXTENSIONS = {".ts", ".tsx", ".js", ".jsx", ".mjs", ".mts", ".cts", ".cjs"}

# Directories/patterns to skip
SKIP_PATTERNS = [
    "node_modules/", "dist/", ".next/", "build/", "coverage/",
    "__tests__/", "__mocks__/", ".test.", ".spec.", ".stories.",
]

# Supporting type entity types — stored in index but not flagged as "undocumented"
SUPPORTING_TYPES = {"interface", "type", "enum"}

# Declaration node types that can be pulled in implicitly.
# These are the kinds of top-level declarations we want to capture when
# they are referenced as an associated type of an exported function but
# are not themselves exported.
_IMPLICIT_DECL_TYPES = {
    "interface_declaration",
    "type_alias_declaration",
    "class_declaration",
    "abstract_class_declaration",
    "enum_declaration",
}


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

    def _extract_return_type(self, node, source_bytes: bytes) -> str | None:
        """Extract the return type from a function/method node if available."""
        for child in node.children:
            if child.type == "type_annotation":
                type_text = self._get_node_text(child, source_bytes)
                return type_text.lstrip(": ").strip()
        return None
    
    def _resolve_this_return_type(self, type_text: str | None, class_name: str) -> str | None:
        """
        Replace bare 'this' references in a return type annotation with the
        enclosing class name, so `: this` resolves to the actual class instead
        of being silently dropped (lowercase 'this' doesn't match the
        capitalized-token regex in extract_associated_types).
        """
        if not type_text:
            return type_text
        return re.sub(r'\bthis\b', class_name, type_text)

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

    def _collect_type_param_names(self, *nodes, source_bytes: bytes) -> set[str]:
        """Generic param names declared on a class/method — never real associated types."""
        names: set[str] = set()
        for node in nodes:
            if node is None:
                continue
            for child in node.children:
                if child.type != "type_parameters":
                    continue
                for param in child.children:
                    if param.type != "type_parameter":
                        continue
                    name_node = param.child_by_field_name("name")
                    if not name_node:
                        for c in param.children:
                            if c.type == "type_identifier":
                                name_node = c
                                break
                    if name_node:
                        names.add(self._get_node_text(name_node, source_bytes))
        return names


    def _infer_return_type_from_body(
        self, fn_node, source_bytes: bytes, max_depth: int = 3
    ) -> list[str]:
        """
        Fallback when a function/method has no explicit return-type annotation.
        Looks for `return <expr> as <Type>` (recursing through if/try/switch but
        not into nested functions), plus arrow-fn expression bodies, resolving
        any asserted name that's actually a block-local `type X = ...` alias.
        """
        body = next((c for c in fn_node.children if c.type == "statement_block"), None)

        local_aliases: dict[str, object] = {}
        if body is not None:
            for stmt in body.children:
                if stmt.type == "type_alias_declaration":
                    name_node = stmt.child_by_field_name("name")
                    if name_node:
                        local_aliases[self._get_node_text(name_node, source_bytes)] = stmt

        def _unwrap(expr):
            while expr and expr.type in ("parenthesized_expression", "await_expression"):
                nxt = next((c for c in expr.children if c.type not in ("(", ")", "await")), None)
                if nxt is None:
                    break
                expr = nxt
            return expr

        def _collect_returns(node, acc):
            for child in node.children:
                if child.type in ("function", "arrow_function", "function_expression",
                                "method_definition", "function_declaration"):
                    continue  # don't descend into nested functions
                if child.type == "return_statement":
                    expr = next((c for c in child.children if c.type not in ("return", ";")), None)
                    if expr is not None:
                        acc.append(expr)
                else:
                    _collect_returns(child, acc)

        return_exprs: list = []
        if body is not None:
            _collect_returns(body, return_exprs)
        else:
            # arrow fn with implicit expression body: (x) => expr as Type
            body_field = fn_node.child_by_field_name("body")
            if body_field is not None and body_field.type != "statement_block":
                return_exprs.append(body_field)

        def _resolve(token: str, depth: int) -> list[str]:
            if depth > max_depth or token not in local_aliases:
                return [token]
            value_node = local_aliases[token].child_by_field_name("value")
            if not value_node:
                return [token]
            raw = self._get_node_text(value_node, source_bytes)
            out: list[str] = []
            for t in extract_associated_types(raw, LANGUAGE):
                out.extend(_resolve(t, depth + 1))
            return out or [token]

        candidates, seen = [], set()
        for expr in return_exprs:
            expr = _unwrap(expr)
            if expr is None or expr.type != "as_expression":
                continue
            type_node = self._get_as_expression_type_node(expr)
            if not type_node:
                continue
            for token in extract_associated_types(self._get_node_text(type_node, source_bytes), LANGUAGE):
                for resolved in _resolve(token, 0):
                    if resolved not in seen:
                        seen.add(resolved)
                        candidates.append(resolved)
        return candidates
    
    def _get_as_expression_type_node(self, as_expr_node):
        """
        Return the asserted-type node of an `as_expression`
        (the `Promise<FullState>` in `x as Promise<FullState>`).

        tree-sitter-typescript does not reliably expose a `type` field on
        as_expression — child_by_field_name("type") can silently return None
        even on a well-formed cast. Fall back to position: the casted
        expression is always the first child, the literal `as` keyword (if
        present as its own child) is dropped, and whatever's left is the type.
        """
        type_node = as_expr_node.child_by_field_name("type")
        if type_node is not None:
            return type_node
        remaining = [c for c in as_expr_node.children if c.type not in ("as", "comment")]
        if len(remaining) >= 2:
            return remaining[-1]
        return None
        
    def _extract_parameters(self, node, source_bytes: bytes) -> list[dict]:
        """
        Extract ordered parameter list from a function/method/arrow-function node.
        Returns a list of { name, type, defaultValue, isOptional } dicts.
        """
        params_node = None
        for child in node.children:
            if child.type == "formal_parameters":
                params_node = child
                break

        if not params_node:
            return []

        parameters = []
        for param in params_node.children:
            # Skip parentheses and commas
            if param.type not in (
                "required_parameter", "optional_parameter",
                "rest_parameter", "identifier",
                # JS has simpler parameter nodes
                "assignment_pattern",
            ):
                continue

            param_info = {
                "name": "",
                "type": None,
                "defaultValue": None,
                "isOptional": param.type == "optional_parameter",
            }

            if param.type == "identifier":
                # Plain JS parameter: function foo(x, y)
                param_info["name"] = self._get_node_text(param, source_bytes)
            elif param.type == "assignment_pattern":
                # JS default parameter: function foo(x = 5)
                left = param.child_by_field_name("left")
                right = param.child_by_field_name("right")
                if left:
                    param_info["name"] = self._get_node_text(left, source_bytes)
                if right:
                    param_info["defaultValue"] = self._get_node_text(right, source_bytes)
                param_info["isOptional"] = True
            elif param.type == "rest_parameter":
                # Rest parameter: ...args
                for child in param.children:
                    if child.type == "identifier":
                        param_info["name"] = f"...{self._get_node_text(child, source_bytes)}"
                    elif child.type == "type_annotation":
                        type_text = self._get_node_text(child, source_bytes)
                        # Remove the leading ": " from type annotation
                        param_info["type"] = type_text.lstrip(": ").strip()
                param_info["isOptional"] = True
            else:
                # required_parameter or optional_parameter — TS typed params
                for child in param.children:
                    if child.type == "identifier":
                        param_info["name"] = self._get_node_text(child, source_bytes)
                    elif child.type == "type_annotation":
                        type_text = self._get_node_text(child, source_bytes)
                        param_info["type"] = type_text.lstrip(": ").strip()
                    elif child.type == "assignment_pattern":
                        # Default value in typed param: param: string = "default"
                        left = child.child_by_field_name("left")
                        right = child.child_by_field_name("right")
                        if left:
                            param_info["name"] = self._get_node_text(left, source_bytes)
                        if right:
                            param_info["defaultValue"] = self._get_node_text(right, source_bytes)
                        param_info["isOptional"] = True

            if param_info["name"]:
                parameters.append(param_info)

        return parameters

    def _extract_class_heritage(self, class_node, source_bytes: bytes) -> list[str]:
        """
        Extract inheritance chain from a class or interface declaration.
        Handles:
          - Classes: 'class_heritage' node with 'extends_clause' / 'implements_clause'
          - Interfaces: 'extends_type_clause' node (separate from class heritage)
        Returns list of parent class/interface names (generics stripped to base name).
        """
        heritage = []
        for child in class_node.children:
            if child.type == "class_heritage":
                # Classes: extends ClassName / implements InterfaceA, InterfaceB
                for clause in child.children:
                    if clause.type in ("extends_clause", "implements_clause"):
                        for type_node in clause.children:
                            # Skip the keyword itself ('extends', 'implements')
                            if type_node.type in ("extends", "implements"):
                                continue
                            if type_node.type in (
                                "identifier", "type_identifier",
                                "generic_type", "member_expression",
                            ):
                                name = self._get_node_text(type_node, source_bytes)
                                # For generic types like Array<T>, extract just the base name
                                if "<" in name:
                                    name = name.split("<")[0].strip()
                                heritage.append(name)

            elif child.type == "extends_type_clause":
                # Interfaces: extends TypeA<X>, TypeB
                # Tree-sitter parses this as a separate node (not inside class_heritage).
                for type_node in child.children:
                    if type_node.type == "extends":
                        continue
                    if type_node.type in (
                        "identifier", "type_identifier",
                        "generic_type", "member_expression",
                    ):
                        name = self._get_node_text(type_node, source_bytes)
                        if "<" in name:
                            name = name.split("<")[0].strip()
                        heritage.append(name)

        return heritage

    def _extract_type_heritage(self, decl, source_bytes: bytes) -> list[str]:
        """
        Extract an inheritance-like chain from a type_alias_declaration body.
        Collects the named constituent types from:
          - Union types  (A | B | C)  → [A, B, C]
          - Intersection types (A & B) → [A, B]
          - Conditional types (C extends X ? A : B) → result branches only [A, B]
            (the condition types are intentionally excluded)
        Generic base names are stripped: Array<T> → Array.
        """
        value_node = decl.child_by_field_name("value")
        if not value_node:
            return []

        heritage: list[str] = []
        seen: set[str] = set()

        # The alias's own generic parameters (e.g. `Types` in
        # `type MergedAgentState<Types extends AgentTypeConfig> = ...`) are not
        # meaningful "parent types" — skip them when they show up as bare type
        # arguments so recursing into generics doesn't reintroduce that noise.
        own_type_params = self._collect_type_param_names(decl, source_bytes=source_bytes)

        def _collect(node) -> None:
            """Recursively walk a type node and append named types to heritage."""
            if node.type in ("type_identifier", "identifier"):
                name = self._get_node_text(node, source_bytes)
                if name in own_type_params:
                    return
                if name not in seen:
                    seen.add(name)
                    heritage.append(name)

            elif node.type == "generic_type":
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = self._get_node_text(name_node, source_bytes)
                    if name not in own_type_params and name not in seen:
                        seen.add(name)
                        heritage.append(name)
                # NEW: recurse into the type arguments — a named type used as a
                # generic parameter (e.g. BuiltInState in Omit<BuiltInState<...>, "jumpTo">)
                # is a real associated type, not something to discard.
                for child in node.children:
                    if child.type != "type_arguments":
                        continue
                    for arg in child.children:
                        if arg.type in ("<", ">", ","):
                            continue
                        _collect(arg)

            elif node.type in ("union_type", "intersection_type"):
                # Union: A | B | C  (tree-sitter builds left-associatively)
                # Intersection: A & B
                # Walk all arms, skipping the operator tokens.
                for child in node.children:
                    if child.type in ("|", "&"):
                        continue
                    _collect(child)

            elif node.type == "conditional_type":
                # SomeType extends Constraint ? TrueResult : FalseResult
                # Only collect the *result* types (true and false branches),
                # NOT the condition types (SomeType / Constraint), because
                # the condition predicates are not meaningful as "parents".
                # Children order: [left, 'extends', right, '?', true, ':', false]
                found_question = False
                found_colon = False
                for child in node.children:
                    if child.type == "?":
                        found_question = True
                    elif child.type == ":":
                        found_colon = True
                    elif found_question and not found_colon:
                        # True branch
                        _collect(child)
                    elif found_colon:
                        # False branch (may itself be a nested conditional_type)
                        _collect(child)

            elif node.type == "parenthesized_type":
                # Strip surrounding parens and recurse
                for child in node.children:
                    if child.type not in ("(", ")"):
                        _collect(child)
            elif node.type == "array_type":
                # Unwrap: ThreadState<S>[] → recurse into ThreadState<S>
                for child in node.children:
                    if child.type not in ("[", "]"):
                        _collect(child)

        _collect(value_node)
        return heritage

    def _extract_type_name_from_annotation(self, node, source_bytes: bytes) -> str:
        """
        Extract the base class/type name from a type_annotation node.
        Handles generics (e.g. Promise<AuthClient> -> AuthClient),
        member expressions (API.KitchenSink -> KitchenSink), and union types.
        Returns the first PascalCase type found, or empty string.
        """
        text = self._get_node_text(node, source_bytes).lstrip(": ").strip()
        # Strip generics: take the outermost base type before '<'
        base = text.split("<")[0].strip()
        # Strip namespace prefix: API.KitchenSink -> KitchenSink
        base = base.split(".")[-1].strip()
        # Only return if it looks like a class name (PascalCase or $-prefixed)
        if base and (base[0].isupper() or base[0] == "$"):
            return base
        return ""

    def _resolve_method_return_class(
        self, class_node, method_name: str, source_bytes: bytes
    ) -> str:
        """
        Try to resolve the return class of a same-class private method.
        Looks for a method with the given name and checks its return type annotation.
        Returns the resolved class name, or empty string if not found.
        """
        body = None
        for child in class_node.children:
            if child.type == "class_body":
                body = child
                break
        if not body:
            return ""

        for member in body.children:
            if member.type not in ("method_definition", "public_method_definition"):
                continue
            name_node = member.child_by_field_name("name")
            if not name_node:
                continue
            if self._get_node_text(name_node, source_bytes) != method_name:
                continue
            # Found the method — look for return type annotation
            for child in member.children:
                if child.type == "type_annotation":
                    return self._extract_type_name_from_annotation(child, source_bytes)
        return ""

    def _extract_class_accessors(
        self, class_node, class_name: str, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """
        Extract sub-resource accessor fields from a class body.
        Handles three patterns:
          Pattern A: auth: AuthClient;                  (type annotation, no value)
          Pattern B: auth: AuthClient = createAuth()    (type annotation + call RHS)
          Pattern C: auth = createAuth()                (call RHS, no type annotation)
        For Pattern C, tries to resolve the return type from same-class method body.
        Falls back to the call text as signature if unresolvable.
        Uses seen_field_names to prevent duplicate accessor entries per field.
        """
        body = None
        for child in class_node.children:
            if child.type == "class_body":
                body = child
                break

        if not body:
            return

        # Track extracted field names to prevent duplicates across patterns
        seen_field_names: set[str] = set()

        for member in body.children:
            # Look for public_field_definition or field_definition
            if member.type not in ("public_field_definition", "field_definition"):
                continue

            name_node = member.child_by_field_name("name")
            if not name_node:
                continue

            field_name = self._get_node_text(name_node, source_bytes)

            # Skip already-yielded fields (duplicate prevention)
            if field_name in seen_field_names:
                continue

            # Skip private/protected fields
            is_private = False
            for child in member.children:
                if child.type in ("private", "protected", "accessibility_modifier"):
                    modifier_text = self._get_node_text(child, source_bytes)
                    if modifier_text in ("private", "protected"):
                        is_private = True
                        break
            if is_private:
                continue

            value_node = member.child_by_field_name("value")

            # Find type annotation node (if present)
            type_annotation_node = None
            for child in member.children:
                if child.type == "type_annotation":
                    type_annotation_node = child
                    break

            instantiated_class = ""

            if value_node and value_node.type == "new_expression":
                # Original pattern: new ClassName(...)
                for child in value_node.children:
                    if child.type in ("identifier", "type_identifier", "member_expression"):
                        instantiated_class = self._get_node_text(child, source_bytes)
                        if "." in instantiated_class:
                            instantiated_class = instantiated_class.split(".")[-1]
                        break

            elif type_annotation_node:
                # Pattern A (no value) or Pattern B (function call RHS with type):
                # Use the type annotation as the accessor's signature
                instantiated_class = self._extract_type_name_from_annotation(
                    type_annotation_node, source_bytes
                )

            elif value_node and value_node.type in (
                "call_expression", "await_expression", "member_expression"
            ):
                # Pattern C: function call RHS, no type annotation
                # Try to resolve the return class from a same-class method definition
                call_node = value_node
                if value_node.type == "await_expression":
                    for child in value_node.children:
                        if child.type == "call_expression":
                            call_node = child
                            break

                method_name = ""
                if call_node.type == "call_expression":
                    func_node = call_node.child_by_field_name("function")
                    if func_node:
                        func_text = self._get_node_text(func_node, source_bytes)
                        # Handle this._methodName(...) style calls
                        if "." in func_text:
                            method_name = func_text.split(".")[-1]
                        else:
                            method_name = func_text

                if method_name:
                    instantiated_class = self._resolve_method_return_class(
                        class_node, method_name, source_bytes
                    )

                # Fallback: store the call expression text as signature
                if not instantiated_class and call_node.type == "call_expression":
                    func_node = call_node.child_by_field_name("function")
                    if func_node:
                        instantiated_class = self._get_node_text(func_node, source_bytes)

            if not instantiated_class:
                continue

            seen_field_names.add(field_name)
            yield {
                "name": field_name,
                "type": "accessor",
                "filePath": file_path,
                "lineStart": member.start_point[0] + 1,
                "lineEnd": member.end_point[0] + 1,
                "signature": instantiated_class,
                "parentName": class_name,
                "isExported": True,
                "isSupportingType": False,
                "parameters": [],
                "inheritanceChain": [],
                # Accessor points directly to this extracted clean class name
                "associatedType": [instantiated_class],
            }

    def _extract_class_fields(
        self, class_node, class_name: str, file_path: str, source_bytes: bytes,
        skip_names: set[str] | None = None
    ) -> Iterator[CodeEntityDict]:
        """
        Extract public typed fields from a class body as 'property' entities.
        Skips fields already yielded as accessors (via skip_names).
        """
        body = None
        for child in class_node.children:
            if child.type == "class_body":
                body = child
                break

        if not body:
            return

        _skip = skip_names or set()

        for member in body.children:
            if member.type not in ("public_field_definition", "field_definition"):
                continue

            name_node = member.child_by_field_name("name")
            if not name_node:
                continue

            field_name = self._get_node_text(name_node, source_bytes)

            # Skip fields already yielded as accessors
            if field_name in _skip:
                continue

            # Skip private/protected fields
            is_private = False
            for child in member.children:
                if child.type in ("private", "protected", "accessibility_modifier"):
                    modifier_text = self._get_node_text(child, source_bytes)
                    if modifier_text in ("private", "protected"):
                        is_private = True
                        break
            if is_private:
                continue

            # Skip internal names
            if is_internal_name(field_name, language="typescript"):
                continue

            # Extract type annotation for associatedType
            assoc_type: list[str] = []
            for child in member.children:
                if child.type == "type_annotation":
                    raw_text = self._get_node_text(child, source_bytes).lstrip(": ").strip()
                    assoc_type = extract_associated_types(raw_text, LANGUAGE)
                    break

            # Build signature from the full field text
            sig = self._clean_signature(self._get_node_text(member, source_bytes))

            yield {
                "name": field_name,
                "type": "property",
                "filePath": file_path,
                "lineStart": member.start_point[0] + 1,
                "lineEnd": member.end_point[0] + 1,
                "signature": sig,
                "parentName": class_name,
                "isExported": True,
                "isSupportingType": False,
                "parameters": [],
                "inheritanceChain": [],
                "aliases": [],
                # Extract named types from the raw field type annotation
                "associatedType": assoc_type,
            }

    def _extract_class_methods(
        self, class_node, class_name: str, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """Extract public methods from a class body.

        Overload handling: TypeScript method overloads appear as method_definition nodes
        without a statement_block body (stubs end with ';'). Only the concrete implementation
        (has a statement_block child) is extracted; it receives isOverloaded=True when stubs
        exist for that method name.
        """
        body = None
        for child in class_node.children:
            if child.type == "class_body":
                body = child
                break

        if not body:
            return

        # Pre-scan: collect method names that have at least one bodyless overload stub.
        # Also accumulate return type tokens from all stubs for merging into the concrete impl.
        overloaded_names: set[str] = set()
        # name -> accumulated associated type tokens from stubs
        overload_stub_types: dict[str, list[str]] = {}
        for member in body.children:
            if member.type != "method_definition":
                continue
            # A bodyless method_definition has no statement_block child (it's an overload stub)
            has_body = any(c.type == "statement_block" for c in member.children)
            if not has_body:
                name_node = member.child_by_field_name("name")
                if name_node:
                    stub_name = self._get_node_text(name_node, source_bytes)
                    overloaded_names.add(stub_name)
                    # Accumulate return type tokens from this stub
                    stub_return = self._resolve_this_return_type(
                        self._extract_return_type(member, source_bytes), class_name
                    )
                    existing = overload_stub_types.get(stub_name, [])
                    seen_in_existing = set(existing)
                    for t in extract_associated_types(stub_return, LANGUAGE):
                        if t not in seen_in_existing:
                            existing.append(t)
                            seen_in_existing.add(t)
                    overload_stub_types[stub_name] = existing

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

            # Skip overload stubs (bodyless method_definition — no statement_block)
            has_body = any(c.type == "statement_block" for c in member.children)
            if not has_body:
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

            # Merge stub types (more typed) with the concrete impl return type, deduplicating.
            # Stubs come first since the implementation body often has `any` or no return annotation.
            return_type_text = self._resolve_this_return_type(
                self._extract_return_type(member, source_bytes), class_name
            )
            if return_type_text:
                impl_types = extract_associated_types(return_type_text, LANGUAGE)
            else:
                # No explicit annotation — infer from `return ... as Type` in the body.
                # Filter class/method type-parameter names here ONLY: they're artifacts
                # of resolving local type aliases (e.g. `type FullState = MergedAgentState<Types>`
                # → ["MergedAgentState", "Types"], where "Types" is just the placeholder).
                # Explicit annotations are left untouched — `Bag` in `GetInterruptType<Bag>`
                # is a real associated type, not noise, even though `Bag` is also the
                # class's own generic parameter.
                inferred_types = self._infer_return_type_from_body(member, source_bytes)
                type_param_names = self._collect_type_param_names(class_node, member, source_bytes=source_bytes)
                impl_types = [t for t in inferred_types if t not in type_param_names]
            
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
                "lineStart": member.start_point[0] + 1,
                "lineEnd": member.end_point[0] + 1,
                "signature": self._extract_signature(member, source_bytes),
                "parentName": class_name,
                "isExported": True,  # Parent class is exported
                "isSupportingType": False,
                # Mark as overloaded if any bodyless stub exists for this method name
                "isOverloaded": method_name in overloaded_names,
                "parameters": self._extract_parameters(member, source_bytes),
                "inheritanceChain": [],
                # Stub types first (more typed), then impl return type; deduplicated
                "associatedType": merged_types,
            }

    def _extract_named_type_text(self, node, source_bytes: bytes) -> str | None:
        """
        Extract a meaningful associatedType string from a type_annotation node.
        Returns the full annotation text when it contains at least one resolvable
        named identifier. Returns None for anonymous inline objects ({ ... }),
        plain primitives, and undefined/null-only unions.
        """
        text = self._get_node_text(node, source_bytes).lstrip(": ").strip()
        # Split union arms; ignore undefined/null/void/never/unknown
        arms = [a.strip() for a in text.split("|")]
        meaningful = [a for a in arms if a not in ("undefined", "null", "void", "never", "unknown")]
        if not meaningful:
            return None
        _PRIMITIVES = {"number", "string", "boolean", "any", "object", "bigint", "symbol"}
        for arm in meaningful:
            base = arm.split("<")[0].strip()
            if base.startswith("{") or base.startswith("("):
                continue  # Anonymous inline object / tuple
            if base in _PRIMITIVES:
                continue  # Plain primitive
            # Has a named identifier — return full annotation text
            return text
        return None

    def _extract_object_type_members(
        self, type_node, parent_name: str, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """
        Walk an object_type node's children and yield property/method entities.
        Handles property_signature (→ "property") and method_signature (→ "method").
        """
        for child in type_node.children:
            if child.type == "property_signature":
                name_node = child.child_by_field_name("name")
                if not name_node:
                    continue
                prop_name = self._get_node_text(name_node, source_bytes)
                if is_internal_name(prop_name, language="typescript"):
                    continue

                assoc_type = []
                for c in child.children:
                    if c.type == "type_annotation":
                        raw_text = self._get_node_text(c, source_bytes).lstrip(": ").strip()
                        assoc_type = extract_associated_types(raw_text, LANGUAGE)
                        break

                yield {
                    "name": prop_name,
                    "type": "property",
                    "filePath": file_path,
                    "lineStart": child.start_point[0] + 1,
                    "lineEnd": child.end_point[0] + 1,
                    "signature": self._clean_signature(
                        self._get_node_text(child, source_bytes)
                    ),
                    "parentName": parent_name,
                    "isExported": True,
                    "isSupportingType": True,
                    "parameters": [],
                    "inheritanceChain": [],
                    "aliases": [],
                    "associatedType": assoc_type,
                }

            elif child.type == "method_signature":
                name_node = child.child_by_field_name("name")
                if not name_node:
                    continue
                method_name = self._get_node_text(name_node, source_bytes)
                if is_internal_name(method_name, language="typescript"):
                    continue

                yield {
                    "name": method_name,
                    "type": "method",
                    "filePath": file_path,
                    "lineStart": child.start_point[0] + 1,
                    "lineEnd": child.end_point[0] + 1,
                    "signature": self._clean_signature(
                        self._get_node_text(child, source_bytes)
                    ),
                    "parentName": parent_name,
                    "isExported": True,
                    "isSupportingType": True,
                    "parameters": self._extract_parameters(child, source_bytes),
                    "inheritanceChain": [],
                    "aliases": [],
                    "associatedType": extract_associated_types(self._extract_return_type(child, source_bytes), LANGUAGE),
                }

    def _extract_interface_members(
        self, decl, name: str, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """Extract property and method members from an interface_declaration body."""
        body = decl.child_by_field_name("body")
        if not body:
            return
        yield from self._extract_object_type_members(body, name, file_path, source_bytes)

    def _walk_type_node_for_members(
        self, node, parent_name: str, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """
        Recursively walk a type node to find object_type bodies to extract members from.
        Handles: object_type, intersection_type, conditional_type, parenthesized_type.
        Does NOT recurse into union_type arms (ambiguous / non-structural).
        """
        if node.type == "object_type":
            yield from self._extract_object_type_members(node, parent_name, file_path, source_bytes)

        elif node.type == "intersection_type":
            for arm in node.children:
                if arm.type == "&":
                    continue
                yield from self._walk_type_node_for_members(arm, parent_name, file_path, source_bytes)

        elif node.type == "conditional_type":
            # A extends B ? TrueType : FalseType  — enter only the true branch
            found_question = False
            for child in node.children:
                if child.type == "?":
                    found_question = True
                elif found_question:
                    yield from self._walk_type_node_for_members(child, parent_name, file_path, source_bytes)
                    break

        elif node.type == "parenthesized_type":
            for child in node.children:
                if child.type not in ("(", ")"):
                    yield from self._walk_type_node_for_members(child, parent_name, file_path, source_bytes)

    def _extract_type_members(
        self, decl, name: str, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """
        Extract property/method members from a type_alias_declaration body.
        Handles object types, intersection types (incl. conditional arms),
        and parenthesized types. Yields nothing for unions, mapped types, etc.
        """
        value_node = decl.child_by_field_name("value")
        if not value_node:
            return
        yield from self._walk_type_node_for_members(value_node, name, file_path, source_bytes)

    def _extract_enum_members(
        self, decl, name: str, file_path: str, source_bytes: bytes
    ) -> Iterator[CodeEntityDict]:
        """Extract constant entities from an enum_declaration body."""
        body = None
        for child in decl.children:
            if child.type == "enum_body":
                body = child
                break
        if not body:
            return

        for child in body.children:
            if child.type == "enum_assignment":
                # Name = value  (e.g. Active = "active")
                const_name = ""
                value_text = ""
                for c in child.children:
                    if c.type == "property_identifier" and not const_name:
                        const_name = self._get_node_text(c, source_bytes)
                    elif c.type not in ("=", "property_identifier"):
                        value_text = self._get_node_text(c, source_bytes)
                if not const_name:
                    continue
                sig = f"{const_name} = {value_text}" if value_text else const_name
                yield {
                    "name": const_name,
                    "type": "constant",
                    "filePath": file_path,
                    "lineStart": child.start_point[0] + 1,
                    "lineEnd": child.end_point[0] + 1,
                    "signature": self._clean_signature(sig),
                    "parentName": name,
                    "isExported": True,
                    "isSupportingType": True,
                    "parameters": [],
                    "inheritanceChain": [],
                    "aliases": [],
                    "associatedType": [],
                }

            elif child.type == "property_identifier":
                # Bare enum member with no initializer (e.g. Pending)
                const_name = self._get_node_text(child, source_bytes)
                yield {
                    "name": const_name,
                    "type": "constant",
                    "filePath": file_path,
                    "lineStart": child.start_point[0] + 1,
                    "lineEnd": child.end_point[0] + 1,
                    "signature": const_name,
                    "parentName": name,
                    "isExported": True,
                    "isSupportingType": True,
                    "parameters": [],
                    "inheritanceChain": [],
                    "aliases": [],
                    "associatedType": [],
                }

    # ------------------------------------------------------------------ #
    #  NEW: implicit extraction of non-exported types                      #
    # ------------------------------------------------------------------ #

    def _extract_implicit_type(
        self,
        type_name: str,
        all_local_decls: dict,
        exported_names: dict,
        file_path: str,
        source_bytes: bytes,
        already_extracted: set[str],
    ) -> Iterator[CodeEntityDict]:
        """
        Yield entities for a locally-defined type that is NOT exported but is
        referenced as an associatedType of an exported function/method/class.

        Guards:
          - `type_name` must appear in `all_local_decls` (defined in this file).
          - `type_name` must NOT appear in `exported_names` (not already exported).
          - `type_name` must NOT be in `already_extracted` (deduplication).

        Entities yielded here carry `isExported=False` so downstream consumers
        can distinguish them from proper exports while still having their shape
        in the index.
        """
        if (
            type_name in already_extracted
            or type_name in exported_names
            or type_name not in all_local_decls
        ):
            return

        decl = all_local_decls[type_name]
        already_extracted.add(type_name)

        if decl.type == "interface_declaration":
            name_node = decl.child_by_field_name("name")
            if not name_node:
                return
            heritage = self._extract_class_heritage(decl, source_bytes)
            yield {
                "name": type_name,
                "type": "interface",
                "filePath": file_path,
                "lineStart": decl.start_point[0] + 1,
                "lineEnd": decl.end_point[0] + 1,
                "signature": type_name,
                "parentName": None,
                "isExported": False,           # ← not exported; pulled in implicitly
                "isSupportingType": True,
                "parameters": [],
                "inheritanceChain": heritage,
                "aliases": [],
                "associatedType": [type_name],
            }
            param_defaults = self._extract_type_param_defaults(decl, source_bytes)
            for member_entity in self._extract_interface_members(decl, type_name, file_path, source_bytes):
                member_entity["aliases"] = []
                member_entity["isExported"] = False
                if param_defaults:
                    member_entity["associatedType"] = self._substitute_type_params(
                        member_entity["associatedType"], param_defaults
                    )
                yield member_entity

        elif decl.type == "type_alias_declaration":
            heritage = self._extract_type_heritage(decl, source_bytes)
            yield {
                "name": type_name,
                "type": "type",
                "filePath": file_path,
                "lineStart": decl.start_point[0] + 1,
                "lineEnd": decl.end_point[0] + 1,
                "signature": type_name,
                "parentName": None,
                "isExported": False,
                "isSupportingType": True,
                "parameters": [],
                "inheritanceChain": heritage,
                "aliases": [],
                "associatedType": [type_name],
            }
            param_defaults = self._extract_type_param_defaults(decl, source_bytes)
            for member_entity in self._extract_type_members(decl, type_name, file_path, source_bytes):
                member_entity["aliases"] = []
                member_entity["isExported"] = False
                if param_defaults:
                    member_entity["associatedType"] = self._substitute_type_params(
                        member_entity["associatedType"], param_defaults
                    )
                yield member_entity

        elif decl.type in ("class_declaration", "abstract_class_declaration"):
            heritage = self._extract_class_heritage(decl, source_bytes)
            yield {
                "name": type_name,
                "type": "class",
                "filePath": file_path,
                "lineStart": decl.start_point[0] + 1,
                "lineEnd": decl.end_point[0] + 1,
                "signature": type_name,
                "parentName": None,
                "isExported": False,
                "isSupportingType": False,
                "parameters": [],
                "inheritanceChain": heritage,
                "aliases": [],
                "associatedType": [type_name],
            }
            for method_entity in self._extract_class_methods(decl, type_name, file_path, source_bytes):
                method_entity["aliases"] = []
                method_entity["isExported"] = False
                yield method_entity
            accessor_names: set[str] = set()
            for accessor_entity in self._extract_class_accessors(decl, type_name, file_path, source_bytes):
                accessor_entity["aliases"] = []
                accessor_entity["isExported"] = False
                accessor_names.add(accessor_entity["name"])
                yield accessor_entity
            for field_entity in self._extract_class_fields(decl, type_name, file_path, source_bytes, skip_names=accessor_names):
                field_entity["aliases"] = []
                field_entity["isExported"] = False
                yield field_entity

        elif decl.type == "enum_declaration":
            yield {
                "name": type_name,
                "type": "enum",
                "filePath": file_path,
                "lineStart": decl.start_point[0] + 1,
                "lineEnd": decl.end_point[0] + 1,
                "signature": type_name,
                "parentName": None,
                "isExported": False,
                "isSupportingType": True,
                "parameters": [],
                "inheritanceChain": [],
                "aliases": [],
                "associatedType": [type_name],
            }
            for member_entity in self._extract_enum_members(decl, type_name, file_path, source_bytes):
                member_entity["aliases"] = []
                member_entity["isExported"] = False
                yield member_entity

    def _extract_type_param_defaults(self, decl, source_bytes: bytes) -> dict[str, str]:
        """
        Extract generic type parameter default mappings from a type/interface declaration.

        For `type AIMessage<ToolCall = DefaultToolCall>`:
            returns {"ToolCall": "DefaultToolCall"}

        Only captures defaults that resolve to a named type (PascalCase identifier or
        generic base name). Params without a default, or whose default is a primitive
        or complex inline type that can't be reduced to a name, are omitted.
        """
        defaults: dict[str, str] = {}

        for child in decl.children:
            if child.type != "type_parameters":
                continue

            for param in child.children:
                if param.type != "type_parameter":
                    continue

                # --- Extract the parameter name ---
                # tree-sitter may expose it via field "name" or as the first type_identifier child
                name_node = param.child_by_field_name("name")
                if not name_node:
                    for c in param.children:
                        if c.type == "type_identifier":
                            name_node = c
                            break
                if not name_node:
                    continue
                param_name = self._get_node_text(name_node, source_bytes)

                # --- Find the default type (after '=') ---
                # tree-sitter may expose it via field "value", or it may just be
                # the node that immediately follows an '=' token.
                default_node = param.child_by_field_name("value")
                if not default_node:
                    found_eq = False
                    for c in param.children:
                        if c.type == "=":
                            found_eq = True
                        elif found_eq and c.type not in (",",):
                            default_node = c
                            break

                if not default_node:
                    continue

                default_text = self._get_node_text(default_node, source_bytes).strip()

                # Resolve to a base name; skip primitives / anonymous types
                if default_node.type in ("type_identifier", "identifier"):
                    defaults[param_name] = default_text
                elif default_node.type == "generic_type":
                    # e.g. Array<string>  →  "Array"
                    defaults[param_name] = default_text.split("<")[0].strip()
                else:
                    # Union, intersection, conditional, etc. — grab first PascalCase name
                    names = extract_associated_types(default_text, LANGUAGE)
                    if names:
                        defaults[param_name] = names[0]

        return defaults
    
    def _substitute_type_params(
        self,
        types: list[str],
        param_defaults: dict[str, str],
    ) -> list[str]:
        """
        Replace any generic type parameter name in `types` with its declared default.
        Deduplicates the result while preserving order.

        Example:
            types=["ToolCall", "InvalidToolCall"],
            param_defaults={"ToolCall": "DefaultToolCall"}
            → ["DefaultToolCall", "InvalidToolCall"]
        """
        if not param_defaults:
            return types
        seen: set[str] = set()
        result: list[str] = []
        for t in types:
            resolved = param_defaults.get(t, t)
            if resolved not in seen:
                seen.add(resolved)
                result.append(resolved)
        return result

    def extract(self, file_path: str, source_bytes: bytes) -> Iterator[CodeEntityDict]:
        """
        Parse a TS/JS file and yield exported code entities and alias records.
        Uses a 2-pass approach:
          Pass 1: Collect all exported names, import aliases, and variable aliases.
                  Also pre-scans for top-level function overload stubs (bodyless
                  function_declaration nodes) so the concrete implementation can be
                  tagged isOverloaded=True.
                  NEW: Also builds all_local_decls — a map of every top-level
                  declaration name → its AST node, regardless of export status.
          Pass 2: Process declarations, yield entities and alias records.
                  NEW: After each function/method entity, check its associatedTypes
                  against all_local_decls and pull in any non-exported ones.
        """
        parser, language = self._get_parser_and_language(file_path)
        tree = parser.parse(source_bytes)
        root = tree.root_node

        # ============================================================
        # PASS 1: Collect exports, imports, variable aliases, and
        #         top-level function overload stub names.
        #         NEW: also populate all_local_decls.
        # ============================================================

        # Maps internal_name -> list of exported alias names
        exported_names: dict[str, list[str]] = {}
        # Tracks which export_statement nodes contain inline declarations
        inline_export_ids: set[int] = set()
        # Alias records to yield at the end
        alias_records: list[dict] = []
        # Top-level function names that have at least one bodyless overload stub
        top_level_overloaded: set[str] = set()
        # name -> accumulated associated type tokens from top-level @overload stubs
        top_level_overload_types: dict[str, list[str]] = {}
        # Maps local imported name -> source module string (for import-then-export detection)
        import_sources: dict[str, str] = {}

        # NEW: Maps every top-level declaration name → its AST node.
        # Populated for ALL declarations (exported or not) so that Pass 2 can
        # pull in non-exported types referenced by exported functions.
        all_local_decls: dict[str, object] = {}

        for child in root.children:

            # ---- Collect all top-level named declarations (exported or not) ----
            # We do this first so the map is complete before export logic runs.
            if child.type in _IMPLICIT_DECL_TYPES:
                name_node = child.child_by_field_name("name")
                if name_node:
                    decl_name = self._get_node_text(name_node, source_bytes)
                    all_local_decls[decl_name] = child

            # --- import { X as Y } from './mod' or import { X } from 'mod' ---
            if child.type == "import_statement":
                # Find the source module string from this import statement
                source_mod = None
                for sibling in child.children:
                    if sibling.type == "string":
                        # Strip surrounding quotes from the module specifier
                        source_mod = self._get_node_text(sibling, source_bytes).strip("'\"")
                        break

                for clause in child.children:
                    if clause.type == "import_clause":
                        for named in clause.children:
                            if named.type == "named_imports":
                                for specifier in named.children:
                                    if specifier.type == "import_specifier":
                                        name_node = specifier.child_by_field_name("name")
                                        alias_node = specifier.child_by_field_name("alias")
                                        if name_node:
                                            original = self._get_node_text(name_node, source_bytes)
                                            local = self._get_node_text(alias_node, source_bytes) if alias_node else original
                                            # Track where this name was imported from (for import-then-export detection)
                                            if source_mod:
                                                import_sources[local] = source_mod
                                            # Only emit alias when there's an actual rename
                                            if alias_node and original != local:
                                                alias_records.append({
                                                    "type": "alias",
                                                    "name": local,
                                                    "originalName": original,
                                                    "filePath": file_path,
                                                })
                            elif named.type == "namespace_import":
                                # import * as ns from 'mod' -> import_sources["ns"] = mod
                                for ns_child in named.children:
                                    if ns_child.type == "identifier":
                                        ns_name = self._get_node_text(ns_child, source_bytes)
                                        if source_mod:
                                            import_sources[ns_name] = source_mod
                                        break

            # --- export statements ---
            elif child.type == "export_statement":
                decl = child.child_by_field_name("declaration")
                if decl:
                    # Inline export (e.g. `export class Foo` or `export function foo(...)`)
                    inline_export_ids.add(child.id)
                    # Also register the declared name(s) in exported_names so that
                    # post-declaration property assignments like `Annotation.Root = fn`
                    # are correctly recognised in Pass 2.
                    if decl.type == "lexical_declaration":
                        # `export const X = ...` / `export let X = ...`
                        for var_decl in decl.children:
                            if var_decl.type == "variable_declarator":
                                n = var_decl.child_by_field_name("name")
                                if n:
                                    nm = self._get_node_text(n, source_bytes)
                                    exported_names.setdefault(nm, []).append(nm)
                                # If RHS is a bare identifier, this is a variable alias:
                                # e.g. `export const useStream = injectStream`
                                v = var_decl.child_by_field_name("value")
                                if n and v and v.type in ("identifier", "type_identifier"):
                                    alias_nm = self._get_node_text(n, source_bytes)
                                    orig_nm = self._get_node_text(v, source_bytes)
                                    if alias_nm != orig_nm:
                                        alias_records.append({
                                            "type": "alias",
                                            "name": alias_nm,
                                            "originalName": orig_nm,
                                            "filePath": file_path,
                                        })
                    else:
                        # `export function foo`, `export class Foo`, `export interface Foo`, etc.
                        n = decl.child_by_field_name("name")
                        if n:
                            nm = self._get_node_text(n, source_bytes)
                            exported_names.setdefault(nm, []).append(nm)
                            # NEW: also register inline-exported declarations in all_local_decls
                            # so that if another function's associatedType points to an
                            # exported type in the same file, it's still present in the map
                            # (even though it won't be pulled in implicitly, the guard
                            # `type_name not in exported_names` prevents double-emission).
                            if decl.type in _IMPLICIT_DECL_TYPES:
                                all_local_decls[nm] = decl
                    if decl.type in ("function_declaration", "function_signature"):
                        has_body = decl.type == "function_declaration" and any(c.type == "statement_block" for c in decl.children)
                        if not has_body:
                            name_node = decl.child_by_field_name("name")
                            if name_node:
                                stub_name = self._get_node_text(name_node, source_bytes)
                                top_level_overloaded.add(stub_name)
                                stub_return = self._extract_return_type(decl, source_bytes)
                                existing = top_level_overload_types.get(stub_name, [])
                                seen_in_existing = set(existing)
                                for t in extract_associated_types(stub_return, LANGUAGE):
                                    if t not in seen_in_existing:
                                        existing.append(t)
                                        seen_in_existing.add(t)
                                top_level_overload_types[stub_name] = existing
                    continue

                # `export default Foo`
                value = child.child_by_field_name("value")
                if value and value.type in ("identifier", "type_identifier"):
                    internal_name = self._get_node_text(value, source_bytes)
                    if internal_name not in exported_names:
                        exported_names[internal_name] = []
                    # For default exports, documentation still uses the original name
                    exported_names[internal_name].append(internal_name)
                    continue

                # `export { Foo as Bar, Baz }` or `export { Foo } from "pkg"`
                # Check for a 'from' string literal (re-export with source)
                from_module = None
                for grand in child.children:
                    if grand.type == "string":
                        from_module = self._get_node_text(grand, source_bytes).strip("'\"")
                        break

                for grand in child.children:
                    if grand.type == "export_clause":
                        for specifier in grand.children:
                            if specifier.type == "export_specifier":
                                name_node = specifier.child_by_field_name("name")
                                alias_node = specifier.child_by_field_name("alias")
                                if name_node:
                                    internal_name = self._get_node_text(name_node, source_bytes)
                                    alias_name = self._get_node_text(alias_node, source_bytes) if alias_node else internal_name
                                    if internal_name not in exported_names:
                                        exported_names[internal_name] = []
                                    exported_names[internal_name].append(alias_name)

                                    # Determine sourceModule for this specifier:
                                    # 1. From 'from "pkg"' clause on the export statement
                                    # 2. From import_sources if this was previously imported
                                    source_mod = from_module or import_sources.get(internal_name)

                                    if from_module:
                                        # export { Foo } from "pkg" or export { Foo as Bar } from "pkg"
                                        alias_records.append({
                                            "type": "alias",
                                            "name": alias_name,
                                            "originalName": internal_name,
                                            "filePath": file_path,
                                            "sourceModule": from_module,
                                        })
                                    else:
                                        # export { Foo } (no 'from') — check if Foo was imported
                                        if internal_name in import_sources:
                                            # Import-then-export: re-export from the original source
                                            alias_records.append({
                                                "type": "alias",
                                                "name": alias_name,
                                                "originalName": internal_name,
                                                "filePath": file_path,
                                                "sourceModule": import_sources[internal_name],
                                            })
                                        elif alias_name != internal_name:
                                            # Plain local rename with no re-export info
                                            alias_records.append({
                                                "type": "alias",
                                                "name": alias_name,
                                                "originalName": internal_name,
                                                "filePath": file_path,
                                            })

                # `export * from "pkg"` or `export * as ns from "pkg"` — wildcard re-export
                # Emits a single alias record with name="*" and the source module set.
                # Post-processing applies this to ALL entities from that source package.
                has_export_clause = any(g.type == "export_clause" for g in child.children)
                if not has_export_clause and from_module:
                    alias_records.append({
                        "type": "alias",
                        "name": "*",
                        "originalName": "*",
                        "filePath": file_path,
                        "sourceModule": from_module,
                    })

            # --- CommonJS: module.exports.Y = X  /  exports.Y = X  /  module.exports = X ---
            # Also handles: ExportedName.Property = <fn>  (post-declaration property assignment)
            elif child.type == "expression_statement":
                for sub in child.children:
                    if sub.type != "assignment_expression":
                        continue
                    left = sub.child_by_field_name("left")
                    right = sub.child_by_field_name("right")
                    if not left or not right or left.type != "member_expression":
                        continue

                    left_text = self._get_node_text(left, source_bytes)

                    if right.type in ("identifier", "type_identifier"):
                        right_name = self._get_node_text(right, source_bytes)

                        if left_text == "module.exports":
                            # module.exports = X → mark X as exported
                            if right_name not in exported_names:
                                exported_names[right_name] = []
                            exported_names[right_name].append(right_name)
                        elif left_text.startswith("module.exports.") or left_text.startswith("exports."):
                            # module.exports.Y = X  or  exports.Y = X
                            prop = left.child_by_field_name("property")
                            if prop:
                                alias_name = self._get_node_text(prop, source_bytes)
                                if right_name not in exported_names:
                                    exported_names[right_name] = []
                                exported_names[right_name].append(alias_name)
                                if alias_name != right_name:
                                    alias_records.append({
                                        "type": "alias",
                                        "name": alias_name,
                                        "originalName": right_name,
                                        "filePath": file_path,
                                    })

            # --- const Y = X (variable alias, bare identifier RHS) ---
            elif child.type == "lexical_declaration":
                for var_decl in child.children:
                    if var_decl.type != "variable_declarator":
                        continue
                    name_node = var_decl.child_by_field_name("name")
                    value_node = var_decl.child_by_field_name("value")
                    if not name_node or not value_node:
                        continue
                    # Only bare identifier RHS (not function body, object, etc.)
                    if value_node.type not in ("identifier", "type_identifier"):
                        continue
                    alias_name = self._get_node_text(name_node, source_bytes)
                    original_name = self._get_node_text(value_node, source_bytes)
                    if alias_name != original_name:
                        alias_records.append({
                            "type": "alias",
                            "name": alias_name,
                            "originalName": original_name,
                            "filePath": file_path,
                        })

            # --- Detect top-level function overload stubs ---
            # A non-exported function_declaration without a statement_block body is an overload stub.
            # Exported stubs are handled inside the export_statement branch above.
            elif child.type in ("function_declaration", "function_signature"):
                has_body = child.type == "function_declaration" and any(c.type == "statement_block" for c in child.children)
                if not has_body:
                    name_node = child.child_by_field_name("name")
                    if name_node:
                        stub_name = self._get_node_text(name_node, source_bytes)
                        top_level_overloaded.add(stub_name)
                        # Accumulate return type tokens from this detached stub
                        stub_return = self._extract_return_type(child, source_bytes)
                        existing = top_level_overload_types.get(stub_name, [])
                        seen_in_existing = set(existing)
                        for t in extract_associated_types(stub_return, LANGUAGE):
                            if t not in seen_in_existing:
                                existing.append(t)
                                seen_in_existing.add(t)
                        top_level_overload_types[stub_name] = existing

        # ============================================================
        # PASS 2: Process declarations (inline exports + detached exports)
        # ============================================================

        # NEW: tracks which non-exported type names have already been implicitly
        # extracted, so we don't yield them more than once even when multiple
        # exported functions share the same associated type.
        implicitly_extracted: set[str] = set()

        # NEW: thin helper defined before _process_declaration so call sites
        # inside that function can reference it without a forward-reference issue.
        def _extract_implicit(type_name: str) -> Iterator[CodeEntityDict]:
            """Delegate to _extract_implicit_type with the closed-over state."""
            yield from self._extract_implicit_type(
                type_name,
                all_local_decls,
                exported_names,
                file_path,
                source_bytes,
                implicitly_extracted,
            )

        def _process_declaration(decl) -> Iterator[CodeEntityDict]:
            """Process a single declaration node and yield entity dicts."""
            entity = None

            if decl.type == "function_declaration":
                name_node = decl.child_by_field_name("name")
                if not name_node:
                    return
                name = self._get_node_text(name_node, source_bytes)

                if self._has_internal_jsdoc(decl, source_bytes):
                    return
                if is_internal_name(name, language="typescript"):
                    return

                # Skip overload stubs — bodyless function_declaration (no statement_block)
                has_body = any(c.type == "statement_block" for c in decl.children)
                if not has_body:
                    return

                # Merge stub types (more typed) with the concrete impl return type, deduplicating.
                impl_types = extract_associated_types(self._extract_return_type(decl, source_bytes), LANGUAGE)
                stub_types = top_level_overload_types.get(name, [])
                seen_merged = set(stub_types)
                merged_types = list(stub_types)
                for t in impl_types:
                    if t not in seen_merged:
                        merged_types.append(t)
                        seen_merged.add(t)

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
                    # Mark as overloaded if any bodyless stub exists for this function name
                    "isOverloaded": name in top_level_overloaded,
                    "parameters": self._extract_parameters(decl, source_bytes),
                    "inheritanceChain": [],
                    "aliases": [],
                    "associatedType": merged_types,
                }

            elif decl.type == "lexical_declaration":
                for var_decl in decl.children:
                    if var_decl.type != "variable_declarator":
                        continue
                    name_node = var_decl.child_by_field_name("name")
                    value_node = var_decl.child_by_field_name("value")
                    if not name_node:
                        continue
                    name = self._get_node_text(name_node, source_bytes)

                    if self._has_internal_jsdoc(decl, source_bytes):
                        continue
                    if is_internal_name(name, language="typescript"):
                        continue

                    # Unwrap `as_expression` (e.g. `fn as Type`) and
                    # `parenthesized_expression` (e.g. `(fn)`) to reach the
                    # underlying function node before the type-check.
                    fn_node = value_node
                    while fn_node and fn_node.type in (
                        "as_expression", "parenthesized_expression"
                    ):
                        # as_expression: first named child is the inner expression
                        # parenthesized_expression: first non-paren child
                        inner = None
                        for c in fn_node.children:
                            if c.type not in ("(", ")", "as", "type_identifier",
                                              "generic_type", "intersection_type",
                                              "union_type", "predefined_type",
                                              "type_query"):
                                inner = c
                                break
                        if inner is None or inner == fn_node:
                            break
                        fn_node = inner

                    # Only extract arrow functions / function expressions
                    is_function = fn_node and fn_node.type in (
                        "arrow_function", "function", "function_expression"
                    )
                    if is_function:
                        assoc_types = extract_associated_types(self._extract_return_type(fn_node, source_bytes), LANGUAGE)
                        sig = self._extract_signature(fn_node, source_bytes, name_override=name)
                        fn_entity = {
                            "name": name,
                            "type": "function",
                            "filePath": file_path,
                            "lineStart": var_decl.start_point[0] + 1,
                            "lineEnd": var_decl.end_point[0] + 1,
                            "signature": sig,
                            "parentName": None,
                            "isExported": True,
                            "isSupportingType": False,
                            "parameters": self._extract_parameters(fn_node, source_bytes),
                            "inheritanceChain": [],
                            "aliases": [],
                            "associatedType": assoc_types,
                        }
                        yield fn_entity
                        # NEW: pull in non-exported types referenced by this function
                        for t in assoc_types:
                            yield from _extract_implicit(t)
                return

            elif decl.type in ("class_declaration", "abstract_class_declaration"):
                name_node = decl.child_by_field_name("name")
                if not name_node:
                    return
                name = self._get_node_text(name_node, source_bytes)

                if self._has_internal_jsdoc(decl, source_bytes):
                    return
                if is_internal_name(name, language="typescript"):
                    return

                heritage = self._extract_class_heritage(decl, source_bytes)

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
                    "parameters": [],
                    "inheritanceChain": heritage,
                    "aliases": [],
                    "associatedType": [name],
                }
                yield entity

                # Extract public methods from the class
                for method_entity in self._extract_class_methods(decl, name, file_path, source_bytes):
                    method_entity["aliases"] = []
                    yield method_entity
                    # NEW: pull in non-exported types referenced by this method
                    for t in method_entity.get("associatedType", []):
                        yield from _extract_implicit(t)

                # Extract sub-resource accessor fields and collect names
                accessor_names: set[str] = set()
                for accessor_entity in self._extract_class_accessors(decl, name, file_path, source_bytes):
                    accessor_entity["aliases"] = []
                    accessor_names.add(accessor_entity["name"])
                    yield accessor_entity

                # Extract remaining public fields as properties
                for field_entity in self._extract_class_fields(decl, name, file_path, source_bytes, skip_names=accessor_names):
                    field_entity["aliases"] = []
                    yield field_entity
                return

            elif decl.type == "interface_declaration":
                name_node = decl.child_by_field_name("name")
                if not name_node:
                    return
                name = self._get_node_text(name_node, source_bytes)

                if self._has_internal_jsdoc(decl, source_bytes):
                    return
                if is_internal_name(name, language="typescript"):
                    return

                heritage = self._extract_class_heritage(decl, source_bytes)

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
                    "parameters": [],
                    "inheritanceChain": heritage,
                    "aliases": [],
                    "associatedType": [name],
                }
                yield entity

                # Extract property and method members from the interface body
                param_defaults = self._extract_type_param_defaults(decl, source_bytes)
                for member_entity in self._extract_interface_members(decl, name, file_path, source_bytes):
                    member_entity["aliases"] = []
                    if param_defaults:
                        member_entity["associatedType"] = self._substitute_type_params(
                            member_entity["associatedType"], param_defaults
                        )
                    yield member_entity
                return

            elif decl.type == "type_alias_declaration":
                name_node = decl.child_by_field_name("name")
                if not name_node:
                    return
                name = self._get_node_text(name_node, source_bytes)

                if self._has_internal_jsdoc(decl, source_bytes):
                    return
                if is_internal_name(name, language="typescript"):
                    return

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
                    "parameters": [],
                    # Collect named types from the type alias body:
                    # union arms (A | B | C), intersection constituents (A & B),
                    # and result branches of conditional types (C extends X ? A : B).
                    "inheritanceChain": self._extract_type_heritage(decl, source_bytes),
                    "aliases": [],
                    "associatedType": [name],
                }
                yield entity

                # Extract property and method members from the type body
                param_defaults = self._extract_type_param_defaults(decl, source_bytes)
                for member_entity in self._extract_type_members(decl, name, file_path, source_bytes):
                    member_entity["aliases"] = []
                    if param_defaults:
                        member_entity["associatedType"] = self._substitute_type_params(
                            member_entity["associatedType"], param_defaults
                        )
                    yield member_entity
                return

            elif decl.type == "enum_declaration":
                name_node = decl.child_by_field_name("name")
                if not name_node:
                    return
                name = self._get_node_text(name_node, source_bytes)

                if self._has_internal_jsdoc(decl, source_bytes):
                    return
                if is_internal_name(name, language="typescript"):
                    return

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
                    "parameters": [],
                    "inheritanceChain": [],
                    "aliases": [],
                    "associatedType": [name],
                }
                yield entity

                # Extract constant members from the enum body
                for member_entity in self._extract_enum_members(decl, name, file_path, source_bytes):
                    member_entity["aliases"] = []
                    yield member_entity
                return

            if entity:
                yield entity
                # NEW: for function entities built via the early-return path above
                # (function_declaration), pull in associated non-exported types now.
                if entity["type"] == "function":
                    for t in entity.get("associatedType", []):
                        yield from _extract_implicit(t)

        # Iterate root-level nodes: inline exports and detached definitions
        for child in root.children:
            is_inline_export = child.id in inline_export_ids

            if child.type == "export_statement" and is_inline_export:
                # Inline export: declaration is nested inside export_statement
                decl = child.child_by_field_name("declaration")
                if decl:
                    yield from _process_declaration(decl)

            elif child.type in (
                "function_declaration", "lexical_declaration",
                "class_declaration", "abstract_class_declaration",
                "interface_declaration", "type_alias_declaration",
                "enum_declaration",
            ):
                # Detached definition: only yield if the entity or its parent class is exported
                for entity in _process_declaration(child):
                    if entity["name"] in exported_names:
                        yield entity
                    elif entity.get("parentName") and entity["parentName"] in exported_names:
                        # Members (methods, accessors, properties, constants) whose parent is exported
                        yield entity
                    # NEW: implicitly-extracted entities (isExported=False) have no entry in
                    # exported_names by definition; they are identified by isExported=False and
                    # always yielded regardless of the exported_names check.
                    elif not entity.get("isExported", True):
                        yield entity

            elif child.type == "expression_statement":
                # Handle post-declaration property assignments on exported names:
                #   ExportedName.Property = (args) => expr
                # These are treated as methods whose parentName is the exported name.
                for sub in child.children:
                    if sub.type != "assignment_expression":
                        continue
                    left = sub.child_by_field_name("left")
                    right = sub.child_by_field_name("right")
                    if not left or not right or left.type != "member_expression":
                        continue

                    obj_node = left.child_by_field_name("object")
                    prop_node = left.child_by_field_name("property")
                    if not obj_node or not prop_node:
                        continue

                    parent_name = self._get_node_text(obj_node, source_bytes)
                    # Only handle if the object is a known exported name.
                    # exported_names now includes inline exports (populated in Pass 1).
                    if parent_name not in exported_names:
                        continue

                    prop_name = self._get_node_text(prop_node, source_bytes)
                    if is_internal_name(prop_name, language="typescript"):
                        continue

                    # Unwrap as_expression / parenthesized_expression on the RHS
                    fn_node = right
                    while fn_node and fn_node.type in (
                        "as_expression", "parenthesized_expression"
                    ):
                        inner = None
                        for c in fn_node.children:
                            if c.type not in ("(", ")", "as", "type_identifier",
                                              "generic_type", "intersection_type",
                                              "union_type", "predefined_type",
                                              "type_query"):
                                inner = c
                                break
                        if inner is None or inner == fn_node:
                            break
                        fn_node = inner

                    if fn_node and fn_node.type in (
                        "arrow_function", "function", "function_expression"
                    ):
                        assoc_types = extract_associated_types(self._extract_return_type(fn_node, source_bytes), LANGUAGE)
                        yield {
                            "name": prop_name,
                            "type": "method",
                            "filePath": file_path,
                            "lineStart": child.start_point[0] + 1,
                            "lineEnd": child.end_point[0] + 1,
                            "signature": self._extract_signature(
                                fn_node, source_bytes, name_override=prop_name
                            ),
                            "parentName": parent_name,
                            "isExported": True,
                            "isSupportingType": False,
                            "parameters": self._extract_parameters(fn_node, source_bytes),
                            "inheritanceChain": [],
                            "aliases": [],
                            "associatedType": assoc_types,
                        }
                        # NEW: pull in non-exported types referenced by this post-decl method
                        for t in assoc_types:
                            yield from _extract_implicit(t)

        # Yield all alias records at the end
        yield from alias_records