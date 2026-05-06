"""
Documentation reference extractor.
Parses Markdown files and extracts code-like terms as DocReference skeletons.
Handles inline backtick terms, fenced code blocks (with AST for typed blocks),
and endpoint patterns.
"""

import re
import uuid
from typing import Iterator, List, Dict, Any, Optional, Tuple, Set
from app.doc_extraction.classifier import classify_term
from app.constants import LANGUAGE_MAPPING, AST_SUPPORTED_LANGUAGES, SUPPORTED_LANGUAGES, FRAMEWORK_MAPPING


# --- Regex patterns for extracting code-like terms from Markdown ---

# Inline backtick: `term` (non-greedy, single backtick only)
INLINE_CODE_RE = re.compile(r"(?<!`)`([^`\n]+?)`(?!`)")

FENCED_BLOCK_RE = re.compile(
    r"^```([^\n]*)\n(.*?)^```",
    re.MULTILINE | re.DOTALL,
)

RE_SCRIPT = re.compile(r"<script[^>]*>(.*?)</script>", re.DOTALL | re.IGNORECASE)

# Markdown heading pattern (ATX style: # Heading, ## Heading, etc.)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

# Minimum length for inline terms to extract (skip single chars, operators)
MIN_TERM_LENGTH = 2

# Maximum surrounding text context (~100 chars before + ~100 chars after)
SURROUNDING_TEXT_RADIUS = 100

# --- Term filtering ---

NOISE_TERMS = {
    "true", "false", "null", "none", "nil", "undefined",
    "yes", "no", "on", "off",
    "http", "https", "ftp", "ssh",
    "json", "xml", "html", "css", "yaml", "toml",
    "utf-8", "utf8", "ascii",
    "ok", "error", "success", "fail", "warning",
    "fixme", "hack", "note",
    "e.g.", "i.e.", "etc.",
}

# URL pattern for rejecting URL-like terms
URL_LIKE_RE = re.compile(
    r"(https?://|www\.|.*\.com\b|.*\.org\b|.*\.io\b|.*\.net\b|.*\.dev\b|.*\.co\b)",
    re.IGNORECASE,
)

# Valid code identifier: camelCase, PascalCase, snake_case, SCREAMING_SNAKE,
# simple lowercase, function calls (with parens), and dot-qualified chains.
# Rejects: hyphens, spaces, URLs, file paths, versions, etc.
VALID_IDENTIFIER_RE = re.compile(
    r"^[a-zA-Z_$][a-zA-Z0-9_$]*"  # Base identifier
    r"(\([^)]*\))?$"               # Optional call parens
)

FILE_PATH_RE = re.compile(r"^[\./].*\.\w{1,6}$")
VERSION_RE = re.compile(r"^v?\d+\.\d+(\.\d+)?$")

# Dict representing a single extracted doc reference
DocRefDict = Dict[str, Any]  
# { 
#   _id: str,
#   rawText: str, 
#   extractionSource: str, 
#   sectionHeading: str, 
#   lineStart: int, 
#   lineEnd: int, 
#   probableKind: str, 
#   parent: Optional[str],
#   context: { "immediate": List[str], "local": List[str], "global": List[str] },
#   variableName: Optional[str],
#   firstSegment: Optional[str],
#   surroundingText: str,
#   codeBlockLanguage: Optional[str],
#   packageURI: Optional[str],
#   isDestructured: bool
# }

def _get_surrounding_text(content: str, start_idx: int, end_idx: int) -> str:
    ctx_start = max(0, start_idx - SURROUNDING_TEXT_RADIUS)
    ctx_end = min(len(content), end_idx + SURROUNDING_TEXT_RADIUS)
    return content[ctx_start:ctx_end].strip()

def _is_cli_like(term: str) -> bool:
    lower = term.strip().lower()
    cli_prefixes = ("npx ", "npm ", "yarn ", "pnpm ", "supabase ", "git ", "docker ", "kubectl ", "aws ", "gcloud ")
    if lower.startswith(cli_prefixes): return True
    if " --" in lower or " -" in lower: return True 
    return False

def _is_noise_term(term: str) -> bool:
    """Check if a term is noise (common words, file paths, versions, etc.)."""
    lower = term.strip().lower()
    if lower in NOISE_TERMS: return True
    if FILE_PATH_RE.match(term): return True
    if VERSION_RE.match(term): return True
    if len(term.strip()) < MIN_TERM_LENGTH: return True
    if term.strip().replace(".", "").replace("-", "").isdigit(): return True
    if _is_cli_like(term): return True
    return False


def _is_valid_code_term(term: str) -> bool:
    """
    Strict validation: only accept terms that resemble code identifiers.
    Accepts:
      - Compound identifiers: camelCase, PascalCase, snake_case, SCREAMING_SNAKE
      - Simple identifiers: all lowercase single words (add, execute)
      - Function calls: term() with parentheses
      - Qualified chains: dot-separated identifiers (supabase.auth)
    Rejects:
      - Hyphenated terms: supabase-js
      - Spaced terms: openid email profile
      - URLs: example.com, https://...
      - File paths, versions, etc.
    """
    stripped = term.strip()
    if not stripped:
        return False

    # Reject terms with spaces (multi-word non-identifiers)
    if " " in stripped:
        return False

    # Reject terms with hyphens (package names, CLI flags, etc.)
    if "-" in stripped:
        return False

    # Reject URL-like terms
    if URL_LIKE_RE.search(stripped):
        return False

    # Reject file paths
    if FILE_PATH_RE.match(stripped):
        return False

    # Reject version strings
    if VERSION_RE.match(stripped):
        return False

    # For dot-qualified chains (supabase.auth.signIn), validate each segment
    if "." in stripped:
        # Strip trailing parens for chain validation
        base = stripped.rstrip(")")
        paren_idx = base.find("(")
        if paren_idx != -1:
            base = base[:paren_idx]

        segments = base.split(".")
        # Each segment must look like a valid identifier
        for seg in segments:
            if not seg:
                return False
            if not VALID_IDENTIFIER_RE.match(seg):
                return False
        return True

    # Single term — must match a valid identifier pattern
    # Strip parens for validation: "add()" → "add"
    base = stripped
    paren_idx = base.find("(")
    if paren_idx != -1:
        base = base[:paren_idx]

    return bool(VALID_IDENTIFIER_RE.match(base))

def _get_line_number(content: str, char_offset: int) -> int:
    return content[:char_offset].count("\n") + 1

def _find_current_heading(content: str, char_offset: int) -> Optional[str]:
    best_heading = None
    for match in HEADING_RE.finditer(content):
        if match.start() <= char_offset:
            best_heading = match.group(2).strip()
        else:
            break
    return best_heading

def _normalize_ts_language(lang: str) -> str:
    lang = lang.lower()
    lang = FRAMEWORK_MAPPING.get(lang, lang)
    mapping = {
        "ts": "typescript", "js": "javascript", "py": "python",
        "golang": "go", "rb": "ruby",
        "jsx": "tsx", "tsx": "tsx",
        "mts": "typescript", "cts": "typescript",
        "mjs": "javascript", "cjs": "javascript"
    }
    return mapping.get(lang, lang)

def _get_framework(tags: Optional[List[str]]) -> Optional[str]:
    if not tags: return None
    for t in tags:
        if t.lower() in FRAMEWORK_MAPPING:
            return t.lower()
    return None

def split_chain(text: str) -> List[str]:
    """Split dot-separated string into components, respecting parentheses."""
    parts = []
    current = []
    depth = 0
    for char in text:
        if char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
        elif char == '.' and depth == 0:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return [p.strip() for p in parts if p.strip()]

def _emit_base(raw_text: str, line_offset: int, section_heading: Optional[str], surrounding_text: str, extraction_source: str, seen: set, imported_names: dict = None) -> Optional[DocRefDict]:
    if imported_names is None: imported_names = {}
    if raw_text in seen or _is_noise_term(raw_text):
        return None
    seen.add(raw_text)
    term_id = uuid.uuid4().hex
    base_raw = raw_text.split('(')[0]
    return {
        "_id": term_id,
        "rawText": raw_text,
        "extractionSource": extraction_source,
        "sectionHeading": section_heading,
        "lineStart": line_offset,
        "lineEnd": line_offset,
        "probableKind": classify_term(raw_text),
        "parent": None,
        "rootParentId": None,
        "context": {"immediate": [], "local": [], "global": []},
        "variableName": None,
        "firstSegment": raw_text.split('.')[0] if '.' in raw_text else None,
        "surroundingText": surrounding_text,
        "codeBlockLanguage": None,
        "packageURI": imported_names.get(base_raw),
        "isDestructured": False,
    }

def _emit_term_chain(chain_text: str, line_offset: int, section_heading: Optional[str], surrounding_text: str, extraction_source: str, seen: set, imported_names: dict = None) -> List[DocRefDict]:
    """Splits a member access string into multiple terms forming a term list."""
    if imported_names is None: imported_names = {}
    parts = split_chain(chain_text)
    refs = []
    parent_id = None
    chain_ids = []
    
    # firstSegment is only set for dot-chain terms, not single terms
    first_segment = parts[0] if len(parts) > 1 else None

    # Filter out pure noise parts, but don't mark seen for individual string splits unless they're alone
    for i, part in enumerate(parts):
        if not part or _is_noise_term(part): 
            continue
            
        is_last = (i == len(parts) - 1)
        term_id = uuid.uuid4().hex
        chain_ids.append(term_id)

        # Determine probableKind based on position in chain
        if "(" in part:
            kind = "callable"
        elif i == 0 and part[0].islower():
            kind = "unknown" # Potentially a variable to be resolved
        elif i > 0 and not is_last:
            kind = "accessor"
        elif is_last and i > 0:
            kind = "property"
        else:
            kind = classify_term(part)

        base_part = part.split('(')[0]
        
        ref = {
            "_id": term_id,
            "rawText": part,
            "extractionSource": extraction_source,
            "sectionHeading": section_heading,
            "lineStart": line_offset,
            "lineEnd": line_offset,
            "probableKind": kind,
            "parent": parent_id,
            "rootParentId": None,
            "context": {"immediate": [], "local": [], "global": []},
            "variableName": None,
            "firstSegment": first_segment,
            "surroundingText": surrounding_text,
            "codeBlockLanguage": None,
            "packageURI": imported_names.get(base_part),
            "isDestructured": False,
        }
        refs.append(ref)
        parent_id = term_id

    # Populate immediate context mutually, sorted by proximity
    for i, ref in enumerate(refs):
        immediate_tids = [tid for tid in chain_ids if tid != ref["_id"]]
        immediate_tids.sort(key=lambda tid: abs(chain_ids.index(tid) - i))
        ref["context"]["immediate"] = immediate_tids

    # Mark the full chain text as seen to avoid duplicate entire chains
    seen.add(chain_text)
    return refs


def _extract_inline_call_args(
    term: str,
    line_offset: int,
    section_heading: Optional[str],
    surrounding_text: str,
    seen: set,
    imported_names: dict = None,
) -> List[DocRefDict]:
    """
    For an inline callable term like `toThreadMessages(stream.messages)`,
    parse the top-level argument list and emit DocRef entries for any argument
    that is itself a valid code expression (dot-chain or plain identifier).

    Only the outermost argument list is processed (non-recursive), which covers
    the common pattern of passing a member-access expression as an argument.
    The shared `seen` set prevents duplicates with refs emitted from code blocks.
    """
    if imported_names is None:
        imported_names = {}

    # Find the outermost opening paren
    paren_idx = term.find("(")
    if paren_idx == -1:
        return []

    # Extract everything between the outermost parens
    args_str = term[paren_idx + 1:]
    if args_str.endswith(")"):
        args_str = args_str[:-1]

    # Split the argument string on commas at depth 0 (respecting nested parens)
    args: List[str] = []
    current: List[str] = []
    depth = 0
    for ch in args_str:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    if current:
        args.append("".join(current).strip())

    refs: List[DocRefDict] = []
    for arg in args:
        if not arg or not _is_valid_code_term(arg):
            # Skip literals, empty strings, or non-identifier tokens
            continue
        if "." in arg:
            # Dot-chain argument (e.g. stream.messages) — emit all chain parts
            refs.extend(
                _emit_term_chain(
                    arg, line_offset, section_heading, surrounding_text,
                    "inline_code", seen, imported_names
                )
            )
        else:
            # Plain identifier argument — emit a single base ref
            ref = _emit_base(
                arg, line_offset, section_heading, surrounding_text,
                "inline_code", seen, imported_names
            )
            if ref:
                refs.append(ref)
    return refs


# ==================== AST-based code block extraction ====================

def _extract_imports(root_node, source_bytes: bytes, language: str) -> dict:
    imported_names = {}
    code_text = source_bytes.decode("utf-8", errors="replace")

    # Pre-process script tags for Vue/Svelte if language is TSX/JSX
    if language in ("tsx", "jsx", "typescript", "ts") and "<script" in code_text.lower():
        for match in RE_SCRIPT.finditer(code_text):
            inner_code = match.group(1)
            if inner_code.strip():
                # Re-parse inner content as TypeScript
                try:
                    from tree_sitter_languages import get_parser as _get_parser
                    _ts_parser = _get_parser("typescript")
                    _inner_bytes = inner_code.encode("utf-8")
                    _inner_tree = _ts_parser.parse(_inner_bytes)
                    _inner_imports = _extract_imports(_inner_tree.root_node, _inner_bytes, "typescript")
                    imported_names.update(_inner_imports)
                except Exception:
                    pass
        # Strip script tags from code_text to avoid double processing or parse errors
        code_text = RE_SCRIPT.sub(lambda m: " " * (m.end() - m.start()), code_text)
        # Update source_bytes and we'll re-parse if needed? 
        # Actually, the caller passed root_node which was already parsed.
        # This is tricky because root_node is already bound to old bytes.
        # But for _extract_ts_imports_from_nodes below, we only care about the nodes.

    def _node_text(node):
        # We must use the original source_bytes here if node belongs to original tree
        # or the new bytes if we are in recursion.
        # To be safe, _extract_imports should probably take code_text instead of source_bytes.
        return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace").strip()
        
    if language in ["typescript", "ts", "javascript", "js", "tsx", "jsx"]:
        def _extract_ts_imports_from_nodes(nodes):
            """Extract imports from a list of AST nodes, including from <script> JSX elements."""
            for node in nodes:
                if node.type == "import_statement":
                    source_node = None
                    for child in node.children:
                        if child.type == "string":
                            source_node = child
                    if not source_node:
                        continue
                    pkg_uri = _node_text(source_node).strip("'\"")
                    
                    for child in node.children:
                        if child.type == "import_clause":
                            for sub in child.children:
                                if sub.type == "identifier":
                                    imported_names[_node_text(sub)] = pkg_uri
                                elif sub.type == "namespace_import":
                                    id_node = sub.child_by_field_name("alias") or sub.children[-1]
                                    if id_node and id_node.type == "identifier":
                                        imported_names[_node_text(id_node)] = pkg_uri
                                elif sub.type == "named_imports":
                                    for spec in sub.children:
                                        if spec.type == "import_specifier":
                                            alias_node = None
                                            name_node = None
                                            id_nodes = [c for c in spec.children if c.type == "identifier"]
                                            if len(id_nodes) == 1:
                                                name_node = id_nodes[0]
                                            elif len(id_nodes) == 2:
                                                name_node = id_nodes[0]
                                                alias_node = id_nodes[1]
                                                
                                            if alias_node:
                                                imported_names[_node_text(alias_node)] = pkg_uri
                                            elif name_node:
                                                imported_names[_node_text(name_node)] = pkg_uri
                
                # Skip jsx_element because we already handled <script> tags via regex above.
                # Other JSX elements are ignored for import extraction.
                pass

        _extract_ts_imports_from_nodes(root_node.children)

    elif language in ["python", "py"]:
        for node in root_node.children:
            if node.type == "import_from_statement":
                module_nodes = [c for c in node.children if c.type == "dotted_name"]
                if not module_nodes: continue
                pkg_uri = _node_text(module_nodes[0])
                for child in node.children:
                    if child.type == "dotted_name" and child != module_nodes[0]:
                        imported_names[_node_text(child)] = pkg_uri
                    elif child.type == "aliased_import":
                        alias_node = child.child_by_field_name("alias")
                        if alias_node:
                            imported_names[_node_text(alias_node)] = pkg_uri
            elif node.type == "import_statement":
                for child in node.children:
                    if child.type == "dotted_name":
                        pkg_uri = _node_text(child)
                        imported_names[pkg_uri] = pkg_uri
                        imported_names[pkg_uri.split(".")[0]] = pkg_uri
                    elif child.type == "aliased_import":
                        name_node = child.child_by_field_name("name") or child.children[0]
                        alias_node = child.child_by_field_name("alias")
                        if name_node and alias_node:
                            imported_names[_node_text(alias_node)] = _node_text(name_node)
    elif language in ["go", "golang"]:
        for node in root_node.children:
            if node.type == "import_declaration":
                def _process_spec(spec):
                    path_node = None
                    alias_node = None
                    for c in spec.children:
                        if c.type in ["interpreted_string_literal", "raw_string_literal", "string_literal"]:
                            path_node = c
                        elif c.type == "package_identifier":
                            alias_node = c
                    if path_node:
                        pkg_uri = _node_text(path_node).strip("'\"")
                        if alias_node:
                            imported_names[_node_text(alias_node)] = pkg_uri
                        else:
                            imported_names[pkg_uri.split("/")[-1]] = pkg_uri

                for child in node.children:
                    if child.type == "import_spec":
                        _process_spec(child)
                    elif child.type == "import_spec_list":
                        for spec in child.children:
                            if spec.type == "import_spec":
                                _process_spec(spec)
    elif language == "java":
        for node in root_node.children:
            if node.type == "import_declaration":
                for child in node.children:
                    if child.type == "scoped_identifier":
                        pkg_uri = _node_text(child)
                        imported_names[pkg_uri.split(".")[-1]] = pkg_uri
    elif language in ["ruby", "rb"]:
        for node in root_node.children:
            if node.type == "call":
                method_node = node.child_by_field_name("method")
                if not method_node: continue
                method_name = _node_text(method_node)
                if method_name in ["require", "require_relative"]:
                    args_node = node.child_by_field_name("arguments")
                    if args_node:
                        for arg in args_node.children:
                            if arg.type == "string":
                                pkg_uri_node = arg.child_by_field_name("content")
                                if pkg_uri_node:
                                    pass # Skipping direct URI assignment for Ruby for now
    return imported_names

def _extract_code_block_with_ast(
    code_body: str,
    language: str,
    line_offset: int,
    section_heading: Optional[str],
    surrounding_text: str,
) -> Iterator[DocRefDict]:
    # Recursively handle <script> tags for frameworks using SFC (Vue, Svelte)
    # We use regex because TSX parser is fragile inside script tags with generic types.
    if language.lower() in ("tsx", "jsx", "vue", "svelte") and "<script" in code_body.lower():
        for match in RE_SCRIPT.finditer(code_body):
            inner_code = match.group(1)
            if inner_code.strip():
                # Calculate line offset for inner code
                inner_start_line = code_body[:match.start(1)].count('\n')
                # Recurse as pure TypeScript
                yield from _extract_code_block_with_ast(
                    inner_code, "typescript", line_offset + inner_start_line,
                    section_heading, surrounding_text
                )
        # Strip script tags to avoid double processing in the main AST walk
        code_body = RE_SCRIPT.sub(lambda m: " " * (m.end() - m.start()), code_body)

    try:
        from tree_sitter_languages import get_parser
        ts_lang = _normalize_ts_language(language)
        parser = get_parser(ts_lang)
    except Exception:
        yield from _extract_code_block_with_regex(code_body, language, line_offset, section_heading, surrounding_text)
        return

    tree = parser.parse(code_body.encode("utf-8"))
    root = tree.root_node
    source_bytes = code_body.encode("utf-8")
    imported_names = _extract_imports(root, source_bytes, ts_lang)
    seen: set[str] = set()

    def _extract_identifiers_from_pattern(node) -> List[str]:
        """Extract all nested identifier names from a destructuring pattern (object/array)."""
        ids = []
        stack = [node]
        while stack:
            n = stack.pop()
            if n.type == "identifier":
                ids.append(source_bytes[n.start_byte:n.end_byte].decode("utf-8", errors="replace").strip())
            elif n.type in ("shorthand_property_identifier_pattern", "shorthand_property_identifier"):
                ids.append(source_bytes[n.start_byte:n.end_byte].decode("utf-8", errors="replace").strip())
            elif n.type == "pair_pattern":
                val = n.child_by_field_name("value")
                if val: stack.append(val)
            elif n.type == "assignment_pattern":
                left = n.child_by_field_name("left")
                if left: stack.append(left)
            else:
                for child in reversed(n.children):
                    stack.append(child)
        return ids

    def _node_text(node) -> str:
        return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    def _walk_iterative(root_node):
        stack = [root_node]
        visited = set()

        while stack:
            node = stack.pop()
            if node.id in visited:
                continue
            visited.add(node.id)

            # --- Call expressions ---
            if node.type in ("call_expression", "call"):
                func_node = node.child_by_field_name("function")
                args_node = node.child_by_field_name("arguments")

                # If function is complex (e.g. parenthesized arrow function IIFE), just process normally
                if func_node and func_node.type not in (
                    "identifier", "member_expression", "attribute", "selector_expression", "scoped_identifier"
                ):
                    for child in reversed(node.children):
                        stack.append(child)
                    continue

                if func_node:
                    func_text = _node_text(func_node)
                    if args_node:
                        args_text = _node_text(args_node).replace("\n", " ").strip()
                        if len(args_text) > 80: args_text = args_text[:77] + "..."
                        clean_call = f"{func_text}{args_text}"
                    else:
                        clean_call = f"{func_text}()"

                    term_line = line_offset + node.start_point[0]
                    # Use _emit_term_chain which splits the sequence automatically
                    refs = _emit_term_chain(clean_call, term_line, section_heading, surrounding_text, "code_block", seen, imported_names)
                    if refs:
                        parent_node = node.parent
                        if parent_node and parent_node.type == "await_expression":
                            parent_node = parent_node.parent
                        
                        if parent_node and parent_node.type in ("variable_declarator", "assignment_expression", "assignment", "short_var_declaration", "public_field_definition"):
                            var_node = parent_node.child_by_field_name("name") or parent_node.child_by_field_name("left")
                            if var_node:
                                if var_node.type in ("object_pattern", "array_pattern", "pattern_list"):
                                    varnames = _extract_identifiers_from_pattern(var_node)
                                    if varnames:
                                        refs[-1]["variableName"] = ",".join(varnames)
                                        refs[-1]["isDestructured"] = True
                                else:
                                    refs[-1]["variableName"] = _node_text(var_node).strip()
                                
                        for ref in refs:
                            yield ref

                if func_node:
                    visited.add(func_node.id)
                    _mark_subtree_visited(func_node, visited)
                if args_node:
                    for child in args_node.children:
                        stack.append(child)
                    visited.add(args_node.id)
                continue

            # --- Member/attribute access without call ---
            elif node.type in ("member_expression", "attribute", "selector_expression"):
                parent = node.parent
                is_call_function = (parent and parent.type in ("call_expression", "call") and parent.child_by_field_name("function") == node)
                if not is_call_function:
                    chain_text = _node_text(node)
                    term_line = line_offset + node.start_point[0]
                    for ref in _emit_term_chain(chain_text, term_line, section_heading, surrounding_text, "code_block", seen, imported_names):
                        yield ref
                _mark_subtree_visited(node, visited)
                continue

            # --- Type identifiers ---
            elif node.type in ("type_identifier", "type_annotation", "generic_type", "class_type"):
                type_text = _node_text(node)
                base_type = type_text.split("<")[0].strip() if "<" in type_text else type_text
                if base_type and base_type[0].isupper():
                    term_line = line_offset + node.start_point[0]
                    ref = _emit_base(base_type, term_line, section_heading, surrounding_text, "code_block", seen, imported_names)
                    if ref: yield ref

            # --- New expressions: new ClassName(...) with variable capture ---
            elif node.type in ("new_expression", "object_creation_expression"):
                constructor_node = None
                for child in node.children:
                    if child.type in ("identifier", "member_expression", "scoped_identifier"):
                        constructor_node = child
                        break

                if constructor_node:
                    class_name = _node_text(constructor_node)
                    term_line = line_offset + node.start_point[0]
                    ref = _emit_base(class_name, term_line, section_heading, surrounding_text, "code_block", seen, imported_names)
                    if ref:
                        # Find assignment left side
                        parent_node = node.parent
                        if parent_node and parent_node.type in ("variable_declarator", "assignment_expression", "assignment", "short_var_declaration", "public_field_definition"):
                            var_node = parent_node.child_by_field_name("name") or parent_node.child_by_field_name("left")
                            if var_node:
                                if var_node.type in ("object_pattern", "array_pattern", "pattern_list"):
                                    varnames = _extract_identifiers_from_pattern(var_node)
                                    if varnames:
                                        ref["variableName"] = ",".join(varnames)
                                        ref["isDestructured"] = True
                                else:
                                    ref["variableName"] = _node_text(var_node).strip()
                        yield ref

            # --- Skip script tags (already handled by regex extraction) ---
            elif node.type == "jsx_element":
                opening = node.children[0] if node.children and node.children[0].type == "jsx_opening_element" else None
                if opening and len(opening.children) > 1:
                    tag_name = _node_text(opening.children[1]).lower()
                    if tag_name == "script":
                        _mark_subtree_visited(node, visited)
                        continue
            
            # --- Skip class/function declarations entirely except for their bodies ---
            elif node.type in (
                "class_declaration",
                "interface_declaration",
                "type_alias_declaration",
                "enum_declaration",
                "class_definition",
                "function_definition",
                "function_declaration",
                "method_definition",
                "arrow_function",
            ):
                body_node = node.child_by_field_name("body")
                if not body_node:
                    for child in node.children:
                        if "block" in child.type or "body" in child.type:
                            body_node = child
                            break
                if body_node:
                    stack.append(body_node)
                continue

            for child in reversed(node.children):
                stack.append(child)

    def _mark_subtree_visited(node, visited: set):
        sub_stack = list(node.children)
        while sub_stack:
            child = sub_stack.pop()
            visited.add(child.id)
            sub_stack.extend(child.children)

    yield from _walk_iterative(root)
    # # Extract CLI from body
    # seen_cli = set()
    # yield from _extract_cli_from_code_block(code_body, line_offset, section_heading, surrounding_text, seen_cli)


# ==================== Regex-based code block extraction (fallback) ====================

def _extract_code_block_with_regex(
    code_body: str, language: str, line_offset: int, section_heading: Optional[str], surrounding_text: str
) -> Iterator[DocRefDict]:
    seen: set[str] = set()

    call_pattern = re.compile(r"\b((?:[a-zA-Z_]\w*\.)*[a-zA-Z_]\w*)\s*\(")
    for match in call_pattern.finditer(code_body):
        term = match.group(1)
        if _is_noise_term(term): continue
        paren_end = code_body.find(")", match.end())
        full_call = code_body[match.start():paren_end + 1] if paren_end != -1 else f"{term}()"
        term_line = line_offset + code_body[:match.start()].count("\n")
        for ref in _emit_term_chain(full_call, term_line, section_heading, surrounding_text, "code_block", seen):
            yield ref

    type_pattern = re.compile(r"\b([A-Z][a-zA-Z0-9]+)\b")
    for match in type_pattern.finditer(code_body):
        term = match.group(1)
        if term in seen or _is_noise_term(term): continue
        rest = code_body[match.end():].lstrip()
        if rest and rest[0] == "(": continue
        term_line = line_offset + code_body[:match.start()].count("\n")
        ref = _emit_base(term, term_line, section_heading, surrounding_text, "code_block", seen)
        if ref: yield ref

    accessor_pattern = re.compile(r"\b((?:[a-zA-Z_]\w*\.)+[a-zA-Z_]\w*)\b")
    for match in accessor_pattern.finditer(code_body):
        term = match.group(1)
        if term in seen or _is_noise_term(term): continue
        rest = code_body[match.end():].lstrip()
        if rest and rest[0] == "(": continue
        term_line = line_offset + code_body[:match.start()].count("\n")
        for ref in _emit_term_chain(term, term_line, section_heading, surrounding_text, "code_block", seen):
            yield ref

    # yield from _extract_cli_from_code_block(code_body, line_offset, section_heading, surrounding_text, seen)


# def _extract_cli_from_code_block(
#     code_body: str, line_offset: int, section_heading: Optional[str], surrounding_text: str, seen: set
# ) -> Iterator[DocRefDict]:
#     for match in CLI_DOLLAR_RE.finditer(code_body):
#         command = match.group(1).strip()
#         term_line = line_offset + code_body[:match.start()].count("\n")
#         ref = _emit_base(command, term_line, section_heading, surrounding_text, "cli_command", seen)
#         if ref:
#             ref["probableKind"] = "cli_command"
#             yield ref
# 
#     for match in CLI_FLAG_RE.finditer(code_body):
#         flag = match.group(1)
#         term_line = line_offset + code_body[:match.start()].count("\n")
#         ref = _emit_base(flag, term_line, section_heading, surrounding_text, "cli_command", seen)
#         if ref:
#             ref["probableKind"] = "cli_command"
#             yield ref


# ==================== Main extraction function ====================

def _build_skip_zones(content: str) -> List[Tuple[int, int]]:
    """
    Pre-scan fenced code blocks to find skip zones.
    A skip zone starts after an unsupported-language block ends and
    continues until the next supported-language block starts, or a new 
    H1/H2 header is encountered (or EOF).
    Inline terms within skip zones are not extracted.
    """
    # Collect all fenced blocks with their positions and language tags
    blocks = []
    for match in FENCED_BLOCK_RE.finditer(content):
        tokens = [t.lower() for t in (match.group(1) or "").split()]
        is_supported = not tokens or any(t in SUPPORTED_LANGUAGES for t in tokens)
        blocks.append({
            "start": match.start(),
            "end": match.end(),
            "is_supported": is_supported,
            "raw_tags": tokens
        })

    # Collect all H1/H2 heading start positions
    h1_h2_starts = [m.start() for m in HEADING_RE.finditer(content) if len(m.group(1)) <= 2]

    skip_zones: List[Tuple[int, int]] = []
    i = 0
    while i < len(blocks):
        block = blocks[i]
        if not block["is_supported"] and block["raw_tags"]:
            # Unsupported block found — start a skip zone from its start
            zone_start = block["start"]

            # Find the next supported block to end the skip zone
            zone_end = len(content)  # Default: until EOF
            for j in range(i + 1, len(blocks)):
                if blocks[j]["is_supported"]:
                    zone_end = blocks[j]["start"]
                    break
            
            # ALSO end at the next H1/H2 heading if it comes before zone_end
            for h_start in h1_h2_starts:
                if h_start > block["end"]: # Zone truly starts after the block
                    if h_start < zone_end:
                        zone_end = h_start
                    break

            skip_zones.append((zone_start, zone_end))
        i += 1

    return skip_zones


def _in_skip_zone(offset: int, skip_zones: List[Tuple[int, int]]) -> bool:
    """Check if a character offset falls within any skip zone."""
    for zone_start, zone_end in skip_zones:
        if zone_start <= offset < zone_end:
            return True
    return False


def extract_doc_references(content: str) -> Iterator[DocRefDict]:
    """
    Extract code-like terms from markdown documentation.
    Only extracts from supported-language code blocks and inline terms
    outside of skip zones (regions following unsupported code blocks).
    """
    seen_terms: set[str] = set()
    all_refs = []

    # Pre-scan to identify skip zones (after unsupported code blocks)
    skip_zones = _build_skip_zones(content)

    # 1. Fenced code blocks — only extract from supported languages
    for match in FENCED_BLOCK_RE.finditer(content):
        tokens = [t.lower() for t in (match.group(1) or "").split()]
        code_body = match.group(2)
        block_line = _get_line_number(content, match.start())
        section_heading = _find_current_heading(content, match.start())
        surrounding = _get_surrounding_text(content, match.start(), match.end())

        # Skip unsupported language code blocks
        if tokens and not any(t in SUPPORTED_LANGUAGES for t in tokens):
            continue

        # Find the first supported token as our language
        lang = ""
        for t in tokens:
            if t in SUPPORTED_LANGUAGES:
                lang = t
                break

        lang_canonical = FRAMEWORK_MAPPING.get(lang, lang) if lang else ""
        display_lang = LANGUAGE_MAPPING.get(lang_canonical, lang_canonical) if lang_canonical else None

        extractor = _extract_code_block_with_ast if lang_canonical in AST_SUPPORTED_LANGUAGES else _extract_code_block_with_regex
        for ref in extractor(code_body, lang_canonical, block_line + 1, section_heading, surrounding):
            ref["codeBlockLanguage"] = display_lang
            ref["codeBlockTags"] = tokens
            seen_terms.add(ref["rawText"])  # Prevent inline dupes
            all_refs.append(ref)

    # 2. Inline backtick terms — skip if inside a skip zone
    for match in INLINE_CODE_RE.finditer(content):
        term = match.group(1).strip()
        offset = match.start()

        # Discard trailing brackets for type-like array annotations (e.g. BaseMessage[])
        if term and term[0].isupper():
            while term.endswith("[]"):
                term = term[:-2]

        # Skip inline terms residing in a skip zone (after unsupported blocks)
        if _in_skip_zone(offset, skip_zones):
            continue

        # Validate that the term resembles a code entity
        if not _is_valid_code_term(term):
            continue

        line = _get_line_number(content, offset)
        section_heading = _find_current_heading(content, offset)
        surrounding = _get_surrounding_text(content, offset, match.end())

        # General code term — use chain splitter
        for ref in _emit_term_chain(term, line, section_heading, surrounding, "inline_code", seen_terms):
            all_refs.append(ref)

        # For inline callables, also emit refs for their arguments.
        # e.g. `toThreadMessages(stream.messages)` → also emit stream + messages.
        if "(" in term:
            for ref in _extract_inline_call_args(term, line, section_heading, surrounding, seen_terms):
                all_refs.append(ref)

    # ==================== Variable Resolution & Context Pass ====================
    # Sort references by line number first so we can resolve variables to their closest preceding definition
    all_refs.sort(key=lambda x: x["lineStart"])

    # Record true extraction order before sorting
    for i, ref in enumerate(all_refs):
        ref["extractionIndex"] = i

    # Build maps for local and global context
    global_ids = [r["_id"] for r in all_refs]
    local_map = {}
    for r in all_refs:
        sh = r["sectionHeading"] or "UNKNOWN"
        if sh not in local_map:
            local_map[sh] = []
        local_map[sh].append(r["_id"])

    # Resolve variables to Type definitions or function call (e.g. client -> Freeapiapp, agent -> createAgent({ model, tools: []});)
    for r in all_refs:
        if (r["probableKind"] == "unknown" or r['probableKind'] == 'callable') and r["parent"] is None and r["rawText"][0].islower():
            # First term in a chain, lowercase — likely an instantiated variable
            sh = r["sectionHeading"] or "UNKNOWN"
            # Get candidates preceding or at the current line, and reverse to check closest first
            resolved_term = None
            resolved_kind = None
            resolved_pkg = None
            resolved_parent = None
            
            def _check_candidates(candidates):
                nonlocal resolved_term, resolved_kind, resolved_pkg, resolved_parent
                
                best_cand = None
                best_score = -1
                
                r_fw = _get_framework(r.get("codeBlockTags"))
                r_source = r.get("extractionSource")

                r_lang = r.get("codeBlockLanguage")

                for cand in candidates:
                    if cand["_id"] == r["_id"]: continue
                    
                    cand_lang = cand.get("codeBlockLanguage")
                    if r_lang and cand_lang and r_lang != cand_lang:
                        continue
                        
                    varnames = (cand.get("variableName") or "").split(",")
                    # Extract base name to handle callables (e.g., "useStream('<user-id>')")
                    raw_name = r["rawText"].split('(')[0].strip()
                    
                    if raw_name in [v.strip() for v in varnames] and (r["firstSegment"] is None or r["rawText"] == r["firstSegment"]):
                        cand_fw = _get_framework(cand.get("codeBlockTags"))
                        
                        # Scoring logic
                        score = 0
                        if r_fw and cand_fw:
                            if r_fw == cand_fw:
                                score = 3 # Exact framework match
                            else:
                                continue # Conflict: different frameworks
                        elif r_fw and not cand_fw:
                            score = 2 # Specific usage matches generic assignment
                        elif not r_fw and cand_fw:
                            # Generic usage matches specific assignment
                            # (Allowed but with low score, and packageURI won't be inherited later)
                            score = 1
                        else:
                            score = 2 # Both generic

                        if score > best_score:
                            best_score = score
                            best_cand = cand
                            if score == 3: break # Optimal match found

                if best_cand:
                    if not best_cand.get("isDestructured"):
                        resolved_term = best_cand["rawText"]
                        resolved_kind = best_cand['probableKind']
                        resolved_parent = best_cand["parent"]
                        
                        # Apply packageURI inheritance rules
                        cand_fw = _get_framework(best_cand.get("codeBlockTags"))
                        if r_source == "code_block" and not r_fw and cand_fw:
                            # Generic code block matching specific assignment -> NO packageURI
                            resolved_pkg = None
                        else:
                            resolved_pkg = best_cand.get("packageURI")
                    else:
                        resolved_parent = best_cand["_id"]
                    return True
                return False

            # 1. Search local preceding
            local_preceding = [cand for cand in all_refs if cand["_id"] in local_map[sh] and cand["lineStart"] <= r["lineStart"]]
            local_preceding.reverse()
            _check_candidates(local_preceding)

            # 2. Search local succeeding
            if not resolved_term and not resolved_pkg and not resolved_parent:
                local_succeeding = [cand for cand in all_refs if cand["_id"] in local_map[sh] and cand["lineStart"] > r["lineStart"]]
                _check_candidates(local_succeeding)
            
            # 3. Search global preceding
            if not resolved_term and not resolved_pkg and not resolved_parent:
                global_preceding = [cand for cand in all_refs if cand["lineStart"] <= r["lineStart"]]
                global_preceding.reverse()
                _check_candidates(global_preceding)
                
            # 4. Search global succeeding
            if not resolved_term and not resolved_pkg and not resolved_parent:
                global_succeeding = [cand for cand in all_refs if cand["lineStart"] > r["lineStart"]]
                _check_candidates(global_succeeding)
            
            if resolved_term:
                r["rawText"] = resolved_term
                r["probableKind"] = resolved_kind
            
            if resolved_parent:
                r["parent"] = resolved_parent
                r['context']['immediate'].append(resolved_parent)
            
            if resolved_pkg and r.get("extractionSource") == "code_block":
                r["packageURI"] = resolved_pkg 

    # Find the root parent for each reference and assign it to rootParentId
    # Build a parent lookup dict for quick traversal
    parent_map = {r["_id"]: r.get("parent") for r in all_refs if r.get("parent")}
    for r in all_refs:
        if r.get("parent"):
            root_id = r.get("parent")
            visited = {r["_id"]}
            while root_id in parent_map:
                if root_id in visited:
                    break
                visited.add(root_id)
                root_id = parent_map[root_id]
            r["rootParentId"] = root_id

    # all_refs is already sorted by lineStart above
    id_to_index = {r["_id"]: r["extractionIndex"] for r in all_refs}

    # Assign contexts to each ref
    for r in all_refs:
        sh = r["sectionHeading"] or "UNKNOWN"
        target_idx = r["extractionIndex"]

        local_tids = [tid for tid in local_map[sh] if tid != r["_id"]]
        local_tids.sort(key=lambda tid: abs(id_to_index[tid] - target_idx))
        r["context"]["local"] = local_tids
        
        global_tids = [tid for tid in global_ids if tid != r["_id"]]
        global_tids.sort(key=lambda tid: abs(id_to_index[tid] - target_idx))
        r["context"]["global"] = global_tids
        
        yield r
