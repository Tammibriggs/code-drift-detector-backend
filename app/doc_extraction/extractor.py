"""
Documentation reference extractor.
Parses Markdown files and extracts code-like terms as DocReference skeletons.
Handles inline backtick terms, fenced code blocks (with AST for typed blocks),
and endpoint patterns.
"""

from app.doc_extraction.builtin_filter import is_builtin_reference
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

# Curly-brace expression in template/markup regions: {expression}
# Captures the content between { and } at depth 0 (non-nested).
# Used for JSX, Svelte, Solid, Astro, etc.
RE_CURLY_EXPR = re.compile(r"(?<!\$)\{([^{}]+?)\}")

# Quoted-attribute bindings in template/markup regions.
# Captures Vue (:attr="expr", v-bind:attr="expr"),
# Angular ([attr]="expr", (event)="expr"), and generic bind:attr="expr".
RE_QUOTED_ATTR_BINDING = re.compile(
    r'(?:'
    r'(?:v-bind)?:[a-zA-Z][\w.-]*'    # Vue: :attr or v-bind:attr
    r'|\[[a-zA-Z][\w.]*\]'             # Angular property: [attr]
    r'|\([a-zA-Z][\w.]*\)'             # Angular event: (event)
    r'|bind:[a-zA-Z][\w.-]*'           # Generic: bind:attr
    r')'
    r'='
    r'"([^"]+)"',                       # Capture the quoted value
    re.DOTALL,
)

# Vue structural / event directives that carry expression values.
# Group 1: the directive name (for, model, if, show, on:event, etc.)
# Group 2: the quoted expression value.
RE_VUE_DIRECTIVE = re.compile(
    r'v-([a-zA-Z][\w:.-]*)'
    r'='
    r'"([^"]+)"',
    re.DOTALL,
)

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

CHAIN_SKIP_PREFIXES = frozenset({"this", "self", "super"})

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

# Bracket-notation subscript: foo['bar'], foo["bar"], foo[`bar`]
# Captured groups: (1) the key string content
BRACKET_STRING_KEY_RE = re.compile(r"""\[(['"`])([a-zA-Z_$][a-zA-Z0-9_$]*)['"`]\]""")

# Bracket-notation with non-identifier content: foo[0], foo[expr], foo[0:2]
# Used to strip numeric/expression indices entirely.
BRACKET_NON_IDENT_RE = re.compile(r"""\[[^\]]*\]""")

# Svelte reactive prefix on any chain segment: $messages, $derived, $state, etc.
SVELTE_REACTIVE_RE = re.compile(r'(?<!\w)\$(?=[a-zA-Z_])')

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
#   packageURIs: List[str],
#   isDestructured: bool,
#   isVariableResolved: bool,
#   typeAnnotation: Optional[str],
#   callbackParamScope: Optional[Dict[str, Any]],
#     # { "callName": str, "callbackName": Optional[str], "params": List[str] }
#   functionParamScope: Optional[Dict[str, Any]],
#     # { "functionName": str, "params": List[str] }
# }

def _normalize_term(term: str) -> str:
    """
    Normalize a raw term string before chain splitting or validation.

    Transformations (applied left-to-right, repeated until stable):
      result['messages']        → result.messages
      result["messages"]        → result.messages
      result['messages'].content → result.messages.content
      result[0]                 → result          (numeric index stripped)
      result[expr]              → result          (non-identifier index stripped)
      Strip Svelte reactive $ prefix    ($messages    → messages)

    Only rewrites when the bracket key is a valid identifier; quoted numeric
    strings (e.g. foo['0']) are treated as non-identifier and stripped.
    """

    # Step 1 & 2: bracket normalization (existing logic)
    prev = None
    current = term
    while current != prev:
        prev = current
        # Replace ['key'], ["key"], [`key`] with .key
        current = BRACKET_STRING_KEY_RE.sub(r'.\2', current)
        # Strip remaining brackets (numeric indices, expressions)
        current = BRACKET_NON_IDENT_RE.sub('', current)
    # Clean up any leading dot that may result from stripping a leading bracket
    current = current.lstrip('.')

    # Step 3: strip $ from each segment independently so that
    # $messages.find() → messages.find() but foo.$bar → foo.bar too
    current = SVELTE_REACTIVE_RE.sub('', current)

    return current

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
    # if len(term.strip()) < MIN_TERM_LENGTH: return True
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
    stripped = _normalize_term(term.strip())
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

def _get_first_tag(tags: Optional[List[str]]) -> Optional[str]:
    if not tags:
        return None
    return tags[0].lower()

def split_chain(text: str) -> List[str]:
    """Split dot-separated string into components, respecting parentheses.

    Handles optional chaining (`?.`) by treating `?.` as a separator just like `.`,
    and strips trailing `?` from segment names (e.g. `values?` -> `values`).
    """
    parts = []
    current = []
    depth = 0
    i = 0
    while i < len(text):
        char = text[i]
        if char == '(':
            depth += 1
            current.append(char)
        elif char == ')':
            depth -= 1
            current.append(char)
        elif char == '?' and i + 1 < len(text) and text[i + 1] == '.' and depth == 0:
            # Optional chain `?.` -- treat as a dot separator, skip both chars
            parts.append("".join(current))
            current = []
            i += 2
            continue
        elif char == '.' and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
        i += 1
    parts.append("".join(current))
    # Strip trailing `?` from each segment (leftover optional chain markers)
    parts = [p.strip().rstrip("?") for p in parts if p.strip().rstrip("?")]

    # ← ADD: strip leading this/self/super segments
    while parts and parts[0].split('(')[0].strip() in CHAIN_SKIP_PREFIXES:
        parts = parts[1:]

    return parts

def _emit_base(raw_text: str, line_offset: int, section_heading: Optional[str], surrounding_text: str, extraction_source: str, seen: set, imported_names: dict = None, char_start: Optional[int] = None, char_end: Optional[int] = None) -> Optional[DocRefDict]:
    if imported_names is None: imported_names = {}
    original_raw_text = raw_text
    raw_text = _normalize_term(raw_text)
    if (raw_text, line_offset) in seen or _is_noise_term(raw_text):
        return None
    seen.add((raw_text, line_offset))
    term_id = uuid.uuid4().hex
    base_raw = raw_text.split('(')[0]  

    # For callable terms (e.g. useStream({...})), trim charEnd to just the
    # function name — excluding the opening paren and its parameters — so
    # that the highlight only covers the name, not the full call expression.
    if char_start is not None and char_end is not None and "(" in original_raw_text:
        paren_pos = original_raw_text.index("(")
        char_end = char_start + paren_pos

    return {
        "_id": term_id,
        "rawText": raw_text,
        "extractionSource": extraction_source,  
        "sectionHeading": section_heading,
        "lineStart": line_offset,
        "lineEnd": line_offset,
        "charStart": char_start,
        "charEnd": char_end,
        "probableKind": classify_term(raw_text),
        "parent": None,
        "rootParentId": None,
        "context": {"immediate": [], "local": [], "global": []},
        "variableName": None,
        "firstSegment": raw_text.split('.')[0] if '.' in raw_text else None,
        "surroundingText": surrounding_text,
        "codeBlockLanguage": None,
        "packageURIs": [uri] if (uri := imported_names.get(base_raw)) else [],
        "isDestructured": False,
        "isVariableResolved": False,
        "typeAnnotation": None,
        "callbackParamScope": None,
        "functionParamScope": None,
        "isLast": True,
    }

def _emit_term_chain(chain_text: str, line_offset: int, section_heading: Optional[str], surrounding_text: str, extraction_source: str, seen: set, imported_names: dict = None, dedup_key_offset: int = None, char_start: Optional[int] = None) -> List[DocRefDict]:
    """Splits a member access string into multiple terms forming a term list."""
    if imported_names is None: imported_names = {}
    # Keep the pre-normalization text around for offset lookups. Normalization
    # (bracket stripping, $ prefix removal) can shorten the string, and finding
    # parts in the *normalized* text while anchoring offsets to the *original*
    # source range causes drift for any part after a stripped segment (e.g. the
    # numeric index in `cp.tasks?.[0]?.name`) -- producing wrong/partial highlights.
    raw_chain_text = chain_text
    chain_text = _normalize_term(chain_text)
    dedup_key = dedup_key_offset if dedup_key_offset is not None else line_offset
    if (chain_text, dedup_key) in seen:
        return []
    parts = split_chain(chain_text)
    refs = []
    parent_id = None
    chain_ids = []

    first_segment = parts[0] if len(parts) > 1 else None

    current_search_idx = 0

    for i, part in enumerate(parts):
        if not part or _is_noise_term(part):
            continue

        is_last = (i == len(parts) - 1)
        term_id = uuid.uuid4().hex
        chain_ids.append(term_id)

        if "(" in part:
            kind = "callable"
        elif i == 0 and part[0].islower():
            kind = "unknown"
        elif i > 0 and not is_last:
            kind = "accessor"
        elif is_last and i > 0:
            kind = "property"
        else:
            kind = classify_term(part)

        base_part = part.split('(')[0]

        part_char_start = None
        part_char_end = None
        if char_start is not None:
            # Search in the RAW (pre-normalization) text so the found index lines
            # up with char_start's coordinate system.
            part_idx = raw_chain_text.find(part, current_search_idx)
            if part_idx != -1:
                part_char_start = char_start + part_idx
                highlight_len = len(base_part) if "(" in part else len(part)
                part_char_end = part_char_start + highlight_len
                current_search_idx = part_idx + len(part)

        ref = {
            "_id": term_id,
            "rawText": part,
            "extractionSource": extraction_source,
            "sectionHeading": section_heading,
            "lineStart": line_offset,
            "lineEnd": line_offset,
            "charStart": part_char_start,
            "charEnd": part_char_end,
            "probableKind": kind,
            "parent": parent_id,
            "rootParentId": None,
            "context": {"immediate": [], "local": [], "global": []},
            "variableName": None,
            "firstSegment": first_segment,
            "surroundingText": surrounding_text,
            "codeBlockLanguage": None,
            "packageURIs": [uri] if (uri := imported_names.get(base_part)) else [],
            "isDestructured": False,
            "isVariableResolved": False,
            "typeAnnotation": None,
            "callbackParamScope": None,
            "functionParamScope": None,
            "isLast": is_last,
        }
        parent_id = term_id
        refs.append(ref)


    # Populate immediate context with only preceding chain refs (closest first).
    # A ref cannot "know about" something that hasn't been resolved yet in the
    # chain, so we only look backward: stream→[], messages→[stream], value→[messages, stream].
    for i, ref in enumerate(refs):
        ref["context"]["immediate"] = [chain_ids[j] for j in range(i - 1, -1, -1)]

    dedup_key = dedup_key_offset if dedup_key_offset is not None else line_offset
    seen.add((chain_text, dedup_key))
    return refs


def _extract_inline_call_args(
    term: str,
    line_offset: int,
    section_heading: Optional[str],
    surrounding_text: str,
    seen: set,
    imported_names: dict = None,
    term_char_start: Optional[int] = None,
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
    current_search_idx = paren_idx + 1

    for arg in args:
        if not arg or not _is_valid_code_term(arg):
            # Skip literals, empty strings, or non-identifier tokens
            continue

        arg_char_start = None
        if term_char_start is not None:
            arg_idx = term.find(arg, current_search_idx)
            if arg_idx != -1:
                arg_char_start = term_char_start + arg_idx
                current_search_idx = arg_idx + len(arg)

        if "." in arg:
            # Dot-chain argument (e.g. stream.messages) — emit all chain parts
            refs.extend(
                _emit_term_chain(
                    arg, line_offset, section_heading, surrounding_text,
                    "inline_code", seen, imported_names, char_start=arg_char_start
                )
            )
        else:
            # Plain identifier argument — emit a single base ref
            ref = _emit_base(
                arg, line_offset, section_heading, surrounding_text,
                "inline_code", seen, imported_names,
                char_start=arg_char_start,
                char_end=(arg_char_start + len(arg) if arg_char_start is not None else None)
            )
            if ref:
                refs.append(ref)
    return refs


# ==================== AST-based code block extraction ====================

def _extract_imports(root_node, source_bytes: bytes, language: str, import_nodes: list = None) -> dict:
    if import_nodes is None: import_nodes = []
    imported_names = {}
    
    def add_import(name, pkg_uri, node):
        imported_names[name] = pkg_uri
        if node:
            import_nodes.append((name, pkg_uri, node.start_byte))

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
                    _inner_imports = _extract_imports(_inner_tree.root_node, _inner_bytes, "typescript", import_nodes)
                    imported_names.update(_inner_imports)
                except Exception:
                    pass
        # Strip script tags from code_text to avoid double processing or parse errors
        code_text = RE_SCRIPT.sub(lambda m: "".join("\n" if c == "\n" else " " for c in m.group(0)), code_text)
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
                                    add_import(_node_text(sub), pkg_uri, sub)
                                elif sub.type == "namespace_import":
                                    id_node = sub.child_by_field_name("alias") or sub.children[-1]
                                    if id_node and id_node.type == "identifier":
                                        add_import(_node_text(id_node), pkg_uri, id_node)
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
                                                add_import(_node_text(alias_node), pkg_uri, alias_node)
                                            elif name_node:
                                                add_import(_node_text(name_node), pkg_uri, name_node)
                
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
                        add_import(_node_text(child), pkg_uri, child)
                    elif child.type == "aliased_import":
                        alias_node = child.child_by_field_name("alias")
                        if alias_node:
                            add_import(_node_text(alias_node), pkg_uri, alias_node)
            elif node.type == "import_statement":
                for child in node.children:
                    if child.type == "dotted_name":
                        pkg_uri = _node_text(child)
                        add_import(pkg_uri, pkg_uri, child)
                        add_import(pkg_uri.split(".")[0], pkg_uri, child)
                    elif child.type == "aliased_import":
                        name_node = child.child_by_field_name("name") or child.children[0]
                        alias_node = child.child_by_field_name("alias")
                        if name_node and alias_node:
                            add_import(_node_text(alias_node), _node_text(name_node), alias_node)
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
                            add_import(_node_text(alias_node), pkg_uri, alias_node)
                        else:
                            add_import(pkg_uri.split("/")[-1], pkg_uri, path_node)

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
                        add_import(pkg_uri.split(".")[-1], pkg_uri, child)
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

# ==================== Template binding extraction ====================

def _process_template_expression(
    expr: str,
    line_offset: int,
    section_heading: Optional[str],
    surrounding_text: str,
    seen: set,
    imported_names: dict,
) -> List[DocRefDict]:
    """
    Process a single template expression string and emit doc references.
    Handles dot-chains, callables, and plain identifiers.
    Strips Svelte reactive prefixes ($) before validation.
    """
    refs: List[DocRefDict] = []
    expr = expr.strip()
    if not expr:
        return refs

    # Strip Svelte reactive prefix ($) for lookup, but keep original for rawText
    clean_expr = expr.lstrip("$") if expr.startswith("$") else expr

    # Skip expressions already extracted by the AST walker to avoid duplicates
    if (clean_expr, line_offset) in seen:
        return refs

    if not clean_expr or not _is_valid_code_term(clean_expr):
        return refs

    # Emit via chain splitter for dot-chains and callables
    if "." in clean_expr or "(" in clean_expr:
        refs.extend(
            _emit_term_chain(
                clean_expr, line_offset, section_heading,
                surrounding_text, "code_block", seen, imported_names
            )
        )
    else:
        # Plain identifier
        ref = _emit_base(
            clean_expr, line_offset, section_heading,
            surrounding_text, "code_block", seen, imported_names
        )
        if ref:
            refs.append(ref)

    return refs


def _extract_curly_brace_expressions(
    code_body: str,
    line_offset: int,
    section_heading: Optional[str],
    surrounding_text: str,
    seen: set,
    imported_names: dict,
) -> Iterator[DocRefDict]:
    """
    Extract code references from curly-brace expressions ({expr}) in template regions.
    Covers JSX, Svelte, Solid, Astro, etc. Runs on the post-script-stripped code body
    so only template/markup content is scanned.

    Skips:
    - Arrow functions (=>): handled by AST or not extractable as standalone refs
    - Object literals (containing ':'): not code references
    - String literals (starting with quote): not code identifiers
    - HTML tags (starting with <): nested markup
    """
    for match in RE_CURLY_EXPR.finditer(code_body):
        inner = match.group(1).strip()
        if not inner:
            continue

        # Skip arrow functions — extract the callable body instead
        if "=>" in inner:
            # For patterns like `() => stop()` or `() => joinStream(savedRunId)`,
            # extract the expression after the arrow
            arrow_idx = inner.index("=>")
            body = inner[arrow_idx + 2:].strip()
            if body:
                term_line = line_offset + code_body[:match.start()].count("\n")
                for ref in _process_template_expression(
                    body, term_line, section_heading, surrounding_text, seen, imported_names
                ):
                    yield ref
            continue

        # Skip object literals (key: value patterns)
        if ":" in inner and not inner.startswith("$"):
            continue

        # Skip string literals
        if inner.startswith(('"', "'", "`")):
            continue

        # Skip HTML tags
        if inner.startswith("<"):
            continue

        term_line = line_offset + code_body[:match.start()].count("\n")
        for ref in _process_template_expression(
            inner, term_line, section_heading, surrounding_text, seen, imported_names
        ):
            yield ref


def _extract_quoted_attr_bindings(
    code_body: str,
    line_offset: int,
    section_heading: Optional[str],
    surrounding_text: str,
    seen: set,
    imported_names: dict,
) -> Iterator[DocRefDict]:
    """
    Extract code references from quoted-attribute bindings in template regions.
    Covers Vue (:attr="expr"), Angular ([attr]="expr", (event)="expr"),
    and generic bind:attr="expr".

    Normal HTML attributes never use these prefixes, so any match
    contains a code expression in its quoted value.
    """
    for match in RE_QUOTED_ATTR_BINDING.finditer(code_body):
        value = match.group(1).strip()
        if not value:
            continue

        # Skip string literals and pure numbers
        if value.startswith(('"', "'", "`")) or value.replace(".", "").isdigit():
            continue

        # Skip HTML content
        if value.startswith("<"):
            continue

        term_line = line_offset + code_body[:match.start()].count("\n")
        for ref in _process_template_expression(
            value, term_line, section_heading, surrounding_text, seen, imported_names
        ):
            yield ref


def _extract_vue_directives(
    code_body: str,
    line_offset: int,
    section_heading: Optional[str],
    surrounding_text: str,
    seen: set,
    imported_names: dict,
) -> Iterator[DocRefDict]:
    """
    Extract code references from Vue structural/event directives.

    Handles:
    - v-for="item in expr" / "(item, idx) in expr" → extract the iterable `expr`
    - v-model, v-if, v-show, v-on:event, etc. → extract the quoted expression directly

    These are not matched by RE_QUOTED_ATTR_BINDING (which only covers shorthand
    :attr / [attr] / (event) forms) but still carry meaningful code expressions.
    """
    for match in RE_VUE_DIRECTIVE.finditer(code_body):
        directive = match.group(1)  # e.g. "for", "model", "if", "on:click"
        value = match.group(2).strip()
        if not value:
            continue

        term_line = line_offset + code_body[:match.start()].count("\n")

        if directive == "for":
            # v-for syntax: "item in expr" or "(item, idx) in expr"
            # Only the iterable expression (after `in`) is a code reference.
            in_idx = value.find(" in ")
            if in_idx == -1:
                continue
            iterable = value[in_idx + 4:].strip()
            if not iterable:
                continue
            for ref in _process_template_expression(
                iterable, term_line, section_heading, surrounding_text, seen, imported_names
            ):
                yield ref
        else:
            # All other v-* directives: the value is a direct expression
            # Skip string literals and pure numbers
            if value.startswith(('"', "'", "`")) or value.replace(".", "").isdigit():
                continue
            # Skip HTML content
            if value.startswith("<"):
                continue
            for ref in _process_template_expression(
                value, term_line, section_heading, surrounding_text, seen, imported_names
            ):
                yield ref

# ==================== Callback parameter scope collection ====================

def _collect_call_scopes(root_node, source_bytes: bytes, language: str) -> List[Dict[str, Any]]:
    """
    Walk the AST to find all standalone function calls (not method calls) that
    contain callback functions as arguments. For each callback, capture:
    - callName: the outer function call name (e.g. "useStream", "tool")
    - callbackName: the inner callback name if available (e.g. "onCreated", "Card"), or None for anonymous
    - params: set of parameter names from the callback's formal parameters
    - bodyStartByte / bodyEndByte: byte range of the callback body for spatial matching

    Standalone = the call_expression's function node is an identifier, NOT a
    member_expression (i.e. not a method call like stream.submit(...)).

    Supports TypeScript/JavaScript (arrow_function, function, method_definition) 
    and Python (lambda).
    """
    scopes: List[Dict[str, Any]] = []

    def _node_text(node) -> str:
        return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    def _extract_type_base_name(type_node) -> Optional[str]:
        """
        Extract the base type name from a type annotation node.
        Handles simple types (type_identifier) and generics (generic_type -> type_identifier).
        Returns None for complex/unresolvable types (e.g. union types, typeof expressions).
        """
        if type_node is None:
            return None
        # Simple type: ': RunData' -> type_annotation -> type_identifier
        if type_node.type == "type_identifier":
            return _node_text(type_node)
        # Simple identifier (Python type): ': dict' -> type -> identifier
        if type_node.type == "identifier":
            text = _node_text(type_node)
            # Only use PascalCase types — skip builtins like 'dict', 'str', 'int'
            return text if text and text[0].isupper() else None
        # Generic type: ': ToolRuntime<typeof ...>' -> type_annotation -> generic_type -> type_identifier
        if type_node.type == "generic_type":
            for child in type_node.children:
                if child.type == "type_identifier":
                    return _node_text(child)
        if type_node.type == "array_type":
            for child in type_node.children:
                if child.type == "type_identifier":
                    return _node_text(child)
        # TypeScript type_annotation wrapper: ': Type' -> type_annotation contains the actual type child
        if type_node.type == "type_annotation":
            for child in type_node.children:
                if child.type in ("type_identifier", "generic_type", "array_type"):
                    return _extract_type_base_name(child)
        # Python type wrapper: contains an identifier child
        if type_node.type == "type":
            for child in type_node.children:
                if child.type == "identifier":
                    return _extract_type_base_name(child)
        return None

    def _extract_object_type_map(obj_type_node) -> Dict[str, Optional[str]]:
        """
        Build a {propName → TypeName} map from an inline object type annotation, e.g.:
        { message: AIMessage; toolCalls: ToolCallWithResult[] }
        Used to resolve types for destructured parameter properties.
        """
        result: Dict[str, Optional[str]] = {}
        for child in obj_type_node.children:
            if child.type == "property_signature":
                prop_name = None
                prop_type = None
                for pc in child.children:
                    if pc.type in ("property_identifier", "identifier") and prop_name is None:
                        prop_name = _node_text(pc)
                    elif pc.type == "type_annotation":
                        prop_type = _extract_type_base_name(pc)
                if prop_name is not None:
                    result[prop_name] = prop_type
        return result

    def _extract_param_names(params_node, lang: str) -> Dict[str, Optional[str]]:
        """
        Extract all parameter identifier names from a formal_parameters or lambda_parameters node.
        Returns a dict mapping parameter names to their type annotation base name (or None if untyped).
        E.g. for `(input, config: ToolRuntime<typeof State>)` returns:
            {"input": None, "config": "ToolRuntime"}
        For destructured params with inline object types, e.g.:
            ({ message, toolCalls }: { message: AIMessage; toolCalls: ToolCallWithResult[] })
        returns:
            {"message": "AIMessage", "toolCalls": "ToolCallWithResult"}
        """
        names: Dict[str, Optional[str]] = {}
        if params_node is None:
            return names
        stack = [params_node]
        while stack:
            n = stack.pop()
            # TypeScript/JS: required_parameter / optional_parameter with optional type annotation
            if n.type in ("required_parameter", "optional_parameter"):
                param_name = None
                type_ann_node = None
                pattern_node = None

                # Collect children first — pattern appears before type_annotation in source
                # order, so a single-pass approach would set types to None before seeing them.
                for child in n.children:
                    if child.type == "identifier" and param_name is None:
                        param_name = _node_text(child)
                    elif child.type == "type_annotation":
                        type_ann_node = child
                    elif child.type in ("object_pattern", "array_pattern"):
                        pattern_node = child

                if pattern_node is not None:
                    # Destructured parameter: build a propName→TypeName map from the
                    # inline object type annotation (if present), then match each
                    # destructured identifier to its type.
                    obj_type_map: Dict[str, Optional[str]] = {}
                    if type_ann_node is not None:
                        for tc in type_ann_node.children:
                            if tc.type == "object_type":
                                obj_type_map = _extract_object_type_map(tc)
                                break

                    sub_stack = [pattern_node]
                    while sub_stack:
                        sc = sub_stack.pop()
                        if sc.type in ("shorthand_property_identifier_pattern",
                                    "shorthand_property_identifier"):
                            sid = _node_text(sc)
                            names[sid] = obj_type_map.get(sid)  # None if absent or untyped
                        else:
                            for sc_child in reversed(sc.children):
                                sub_stack.append(sc_child)
                elif param_name:
                    names[param_name] = (
                        _extract_type_base_name(type_ann_node) if type_ann_node else None
                    )
                continue  # Don't recurse further — we've fully handled this node

            # Standalone identifier directly under formal_parameters/lambda_parameters
            # (e.g. Python lambda params, or JS params without type annotations)
            elif n.type == "identifier" and n.parent and n.parent.type in (
                "lambda_parameters", "formal_parameters", "parameters",
            ):
                names[_node_text(n)] = None

            # TypeScript/JS: destructured parameter at top level (rare — usually inside required_parameter)
            elif n.type in ("shorthand_property_identifier_pattern", "shorthand_property_identifier"):
                names[_node_text(n)] = None

            # Python typed_parameter: extract the parameter name and its type annotation
            elif n.type == "typed_parameter":
                param_name = None
                type_name = None
                for child in n.children:
                    if child.type == "identifier" and param_name is None:
                        param_name = _node_text(child)
                    elif child.type == "type":
                        type_name = _extract_type_base_name(child)
                if param_name:
                    names[param_name] = type_name
                continue  # Don't recurse further into type annotations

            else:
                for child in reversed(n.children):
                    stack.append(child)

        return names


    def _get_body_node(func_node):
        """Get the body node of a function/arrow_function/lambda. Returns the body node and its byte range."""
        # Arrow function / regular function: look for body field or statement_block/expression child
        body = func_node.child_by_field_name("body")
        if body:
            return body
        # Fallback: find statement_block or parenthesized_expression child
        for child in func_node.children:
            if child.type in ("statement_block", "parenthesized_expression", "expression_statement", "block"):
                return child
        # Lambda: the body is everything after the ':'
        # For Python lambdas, the body is the expression after the colon
        if func_node.type == "lambda":
            # The body is the last non-punctuation child
            for child in reversed(func_node.children):
                if child.type not in ("lambda", "lambda_parameters", ":"):
                    return child
        return None

    def _process_callback(func_like_node, call_name: str, callback_name: Optional[str], lang: str, kind: str = "callback"):
        """Process a single callback function node and add its scope to the scopes list."""
        # Find the parameter node
        params_node = func_like_node.child_by_field_name("parameters")
        if not params_node:
            # Try lambda_parameters for Python lambdas
            for child in func_like_node.children:
                if child.type in ("formal_parameters", "lambda_parameters", "parameters"):
                    params_node = child
                    break

        # Returns dict: {param_name: type_annotation_or_None}
        param_names_with_types = _extract_param_names(params_node, lang)
        if not param_names_with_types:
            return

        # Find the body node to determine byte range
        body_node = _get_body_node(func_like_node)
        if not body_node:
            return

        scopes.append({
            "callName": call_name,
            "callbackName": callback_name,
            "params": param_names_with_types,  # dict: {name: type_or_None}
            "bodyStartByte": body_node.start_byte,
            "bodyEndByte": body_node.end_byte,
            "kind": kind,  
        })

    def _scan_object_for_callbacks(obj_node, call_name: str, lang: str):
        """
        Scan an object literal for method_definitions and pairs whose values are
        arrow_functions. These represent named callbacks within a function call.
        Recurses into nested objects to handle patterns like:
        defineRegistry(catalog, { components: { Card: (...) => ... } })
        """
        for child in obj_node.children:
            # method_definition: onCreated(run) { ... }
            if child.type == "method_definition":
                name_node = child.child_by_field_name("name")
                cb_name = _node_text(name_node) if name_node else None
                _process_callback(child, call_name, cb_name, lang)

            # pair: Card: ({ props }) => ... OR nested object
            elif child.type == "pair":
                key_node = child.child_by_field_name("key")
                val_node = child.child_by_field_name("value")
                if not val_node:
                    continue
                if val_node.type in ("arrow_function", "function"):
                    cb_name = _node_text(key_node) if key_node else None
                    _process_callback(val_node, call_name, cb_name, lang)
                elif val_node.type == "object":
                    # Recurse into nested objects (e.g. { components: { Card: ... } })
                    _scan_object_for_callbacks(val_node, call_name, lang)

    # Walk the entire AST looking for call expressions
    stack = [root_node]
    while stack:
        node = stack.pop()

        is_call = False
        if language in ("typescript", "ts", "javascript", "js", "tsx", "jsx"):
            is_call = node.type == "call_expression"
        elif language in ("python", "py"):
            is_call = node.type == "call"

        if is_call:
            func_node = node.child_by_field_name("function")
            args_node = node.child_by_field_name("arguments")

            # Only handle standalone function calls (identifier), NOT method calls (member_expression)
            if func_node and func_node.type == "identifier" and args_node:
                call_name = _node_text(func_node)

                # Scan all children of the arguments node for callback patterns
                for arg_child in args_node.children:
                    # --- Pattern 1: Direct arrow_function or function argument ---
                    # e.g. tool(async (input, config) => { ... })
                    #      useCallback((message) => { ... })
                    if arg_child.type in ("arrow_function", "function"):
                        _process_callback(arg_child, call_name, None, language)

                    # --- Pattern 2: Python lambda argument ---
                    # e.g. some_function(lambda x, y: x.value + y.value)
                    elif arg_child.type == "lambda":
                        _process_callback(arg_child, call_name, None, language)

                    # --- Pattern 3: Python keyword argument containing a lambda ---
                    # e.g. some_function(callback=lambda data: data.process())
                    elif arg_child.type == "keyword_argument":
                        key_node = arg_child.child_by_field_name("name")
                        val_node = arg_child.child_by_field_name("value")
                        if val_node and val_node.type == "lambda":
                            cb_name = _node_text(key_node) if key_node else None
                            _process_callback(val_node, call_name, cb_name, language)

                    # --- Pattern 4: Object argument containing method_definitions or arrow function pairs ---
                    # e.g. useStream({ onCreated(run) { ... } })
                    #      defineRegistry(catalog, { components: { Card: ({ props }) => ... } })
                    elif arg_child.type == "object":
                        _scan_object_for_callbacks(arg_child, call_name, language)

        # Always recurse into children
        for child in reversed(node.children):
            stack.append(child)

    seen_body_ranges: Set[Tuple[int, int]] = {
        (s["bodyStartByte"], s["bodyEndByte"]) for s in scopes
    }

    if language in ("typescript", "ts", "javascript", "js", "tsx", "jsx"):
        func_def_types = frozenset({
            "function_declaration", "function",
            "method_definition", "arrow_function",
        })
    elif language in ("python", "py"):
        func_def_types = frozenset({"function_definition"})
    else:
        func_def_types = frozenset()

    def_stack = [root_node]

    while def_stack:
        node = def_stack.pop()
        if node.type in func_def_types:
            body_node = _get_body_node(node)
            if body_node:
                body_range = (body_node.start_byte, body_node.end_byte)
                if body_range not in seen_body_ranges:
                    # Resolve the function's own name for labelling
                    name_node = node.child_by_field_name("name")
                    func_name: Optional[str] = (
                        _node_text(name_node) if name_node else None
                    )
                    # Arrow functions assigned to variables: `const foo = (x: T) => ...`
                    if func_name is None and node.type == "arrow_function":
                        parent = node.parent
                        if parent and parent.type == "variable_declarator":
                            nn = parent.child_by_field_name("name")
                            if nn:
                                func_name = _node_text(nn)
                    _process_callback(
                        node,
                        call_name=func_name or "<function>",
                        callback_name=None,
                        lang=language,
                        kind="function_def",  
                    )
                    seen_body_ranges.add(body_range)
        for child in reversed(node.children):
            def_stack.append(child)

    return scopes


def _apply_callback_param_labels(
    refs: List[DocRefDict],
    call_scopes: List[Dict[str, Any]],
    line_offset: int,
    source_bytes: bytes,
) -> None:
    """
    For each ref whose firstSegment (or rawText if single-segment) matches a
    callback parameter name, apply the callbackParamScope label.

    Only labels the first-segment ref itself (where rawText == firstSegment),
    not children. Uses byte-range matching to determine if a ref falls within
    a callback body.

    If the matched parameter has a type annotation (e.g. `config: ToolRuntime<...>`),
    the ref's rawText is replaced with the type name and probableKind is set to
    "type_like". This enables the downstream resolver and resolve_inline_package_uris
    pass to properly resolve the reference and assign package URIs.
    """
    if not call_scopes:
        return

    # Pre-compute line byte offsets once for all refs
    lines = source_bytes.split(b'\n')
    # Cumulative byte offsets for each line start (index i = byte offset of line i)
    line_byte_offsets = [0]
    for line in lines:
        line_byte_offsets.append(line_byte_offsets[-1] + len(line) + 1)  # +1 for newline

    for ref in refs:
        first_seg = ref.get("firstSegment")
        raw_text = ref.get("rawText", "")

        if ref.get('probableKind') != 'unknown':
            continue

        # Only label the first-segment ref itself, not children.
        # For single-segment refs: firstSegment is None but rawText is the name.
        # For chain refs: firstSegment is set and we only label when rawText == firstSegment.
        if first_seg is not None and raw_text != first_seg:
            continue

        # The candidate name to match against callback params
        candidate_name = first_seg or raw_text
        if not candidate_name:
            continue

        # Convert the ref's line number to a byte offset for spatial matching.
        # ref lineStart is relative to the doc page, line_offset is the code block's
        # start line in the doc. The difference gives us the line within the code block.
        ref_line_in_block = ref.get("lineStart", 0) - line_offset
        if ref_line_in_block < 0:
            ref_line_in_block = 0

        line_idx = min(ref_line_in_block, len(lines) - 1)
        line_start_byte = line_byte_offsets[line_idx]
        line_end_byte = line_byte_offsets[line_idx + 1] if line_idx + 1 < len(line_byte_offsets) else line_start_byte + len(lines[line_idx])

        # Check each scope to see if this ref falls within a callback body
        # and its candidate name matches a callback parameter.
        # scope["params"] is a dict: {param_name: type_annotation_or_None}
        for scope in sorted(call_scopes, key=lambda s: s["bodyEndByte"] - s["bodyStartByte"]):
            # Overlap check instead of point-containment: robust when the ref sits
            # on the same physical line as the body's opening byte.
            if (scope["bodyStartByte"] < line_end_byte
                    and scope["bodyEndByte"] > line_start_byte
                    and candidate_name in scope["params"]):
                type_annotation = scope["params"][candidate_name]
                if scope["kind"] == 'callback':
                    ref["callbackParamScope"] = {
                        "callName": scope["callName"],
                        "callbackName": scope["callbackName"],
                        "params": sorted(scope["params"].keys()),
                    }
                else:
                    ref["functionParamScope"] = {
                        "functionName": scope["callName"],
                        "params": sorted(scope["params"].keys()),
                    }
                if type_annotation:
                    ref["rawText"] = type_annotation
                    ref["probableKind"] = "type_like"
                break


def _extract_code_block_with_ast(
    code_body: str,
    language: str,
    line_offset: int,
    section_heading: Optional[str],
    surrounding_text: str,
    code_block_tags: Optional[List[str]] = None,
    defined_entities: Optional[Dict[str, str]] = None,
    block_char_offset: Optional[int] = None,
) -> Iterator[DocRefDict]:
    if defined_entities is None:
        defined_entities = {}
    # Recursively handle <script> tags for frameworks using SFC (Vue, Svelte)
    # We use regex because TSX parser is fragile inside script tags with generic types.
    if language.lower() in ("tsx", "jsx", "vue", "svelte") and "<script" in code_body.lower():
        for match in RE_SCRIPT.finditer(code_body):
            inner_code = match.group(1)
            if inner_code.strip():
                # Calculate line offset for inner code
                inner_start_line = code_body[:match.start(1)].count('\n')
                inner_char_offset = (block_char_offset + match.start(1)) if block_char_offset is not None else None
                # Recurse as pure TypeScript
                yield from _extract_code_block_with_ast(
                    inner_code, "typescript", line_offset + inner_start_line,
                    section_heading, surrounding_text, defined_entities=defined_entities,
                    block_char_offset=inner_char_offset
                )
        # Strip script tags to avoid double processing in the main AST walk
        code_body = RE_SCRIPT.sub(lambda m: "".join("\n" if c == "\n" else " " for c in m.group(0)), code_body)

    try:
        from tree_sitter_languages import get_parser
        ts_lang = _normalize_ts_language(language)
        parser = get_parser(ts_lang)
    except Exception:
        yield from _extract_code_block_with_regex(
            code_body, language, line_offset, section_heading, surrounding_text, defined_entities=defined_entities
        )
        return

    tree = parser.parse(code_body.encode("utf-8"))
    root = tree.root_node
    source_bytes = code_body.encode("utf-8")
    import_nodes = []
    imported_names = _extract_imports(root, source_bytes, ts_lang, import_nodes)
    seen: set = set()

    for name, pkg_uri, start_byte in import_nodes:
        row = source_bytes[:start_byte].count(b'\n')
        term_line = line_offset + row
        char_start = None
        char_end = None
        if block_char_offset is not None:
            char_start = block_char_offset + len(source_bytes[:start_byte].decode("utf-8", errors="replace"))
            char_end = char_start + len(name)
        # Use the specific pkg_uri from the import tuple directly, rather than
        # looking up imported_names[name], which would be overwritten if the same
        # name is imported from multiple packages (e.g. useStream from react/vue/svelte/angular).
        ref = _emit_base(name, term_line, section_heading, surrounding_text, "code_block", seen, imported_names, char_start=char_start, char_end=char_end)
        if ref:
            ref["packageURIs"] = [pkg_uri]
            yield ref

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

    def _get_node_char_range(n) -> Tuple[Optional[int], Optional[int]]:
        if block_char_offset is None or n is None:
            return None, None
        char_start = block_char_offset + len(source_bytes[:n.start_byte].decode("utf-8", errors="replace"))
        char_end = block_char_offset + len(source_bytes[:n.end_byte].decode("utf-8", errors="replace"))
        return char_start, char_end

    def _find_new_expr_in_chain(node):
        """Recursively find a new_expression at the root of a call/member chain.
        E.g. for `new StateGraph(State).addNode(...).compile()`, the call chain
        nests deeply but always bottoms out at the new_expression."""
        if node.type in ("new_expression", "object_creation_expression"):
            return node
        if node.type in ("call_expression", "call"):
            func = node.child_by_field_name("function")
            if func and func.type in ("member_expression", "attribute"):
                obj = func.child_by_field_name("object")
                if obj:
                    return _find_new_expr_in_chain(obj)
        return None

    def _is_method_definition(node) -> bool:
        if node.type == "method_definition":
            return True
        curr = node.parent
        while curr:
            if curr.type in ("class_definition", "class_declaration"):
                return True
            if curr.type in ("function_definition", "function_declaration", "method_definition", "arrow_function"):
                return False
            curr = curr.parent
        return False

    def _walk_iterative(root_node):
        def _process_new_expression(new_node):
            constructor_node = None
            for child in new_node.children:
                if child.type in ("identifier", "member_expression", "scoped_identifier"):
                    constructor_node = child
                    break

            if constructor_node:
                class_name = _node_text(constructor_node)
                term_line = line_offset + new_node.start_point[0]
                c_start, c_end = _get_node_char_range(constructor_node)
                ref = _emit_base(class_name, term_line, section_heading, surrounding_text, "code_block", seen, imported_names, char_start=c_start, char_end=c_end)
                if ref:
                    # Find assignment left side
                    parent_node = new_node.parent
                    
                    while parent_node and parent_node.type == "parenthesized_expression":
                        parent_node = parent_node.parent
                        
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
                    return ref
            return None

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

                # Tracks a new_expression ref (e.g. StateGraph) found at the root of a
                # multi-level method chain, so it can be wired as the parent of the first
                # chained method after _emit_term_chain builds the rest of the refs.
                captured_new_ref = None
                deep_new_expr = None

                if func_node:
                    func_text = _node_text(func_node)

                    # Detect chained calls on a `new` expression, e.g.:
                    #   new StateGraph(RouterState).addNode(...)
                    # Here func_node is a member_expression whose object is a new_expression.
                    # We must not include the raw `new Foo(...)` text in the chain — instead,
                    # push the new_expression back onto the stack so it gets handled by the
                    # dedicated new_expression handler, and only emit the method call (.addNode).
                    if func_node.type in ("member_expression", "attribute"):
                        obj_child = func_node.child_by_field_name("object")
                        if obj_child and obj_child.type in ("new_expression", "object_creation_expression"):
                            # One-level chain: new Foo(args).method(...)
                            # Emit the new_expression immediately to ensure it precedes the method chain
                            new_ref = _process_new_expression(obj_child)
                            if new_ref:
                                yield new_ref
                            
                            # Emit only the method name portion of the chain
                            prop_child = func_node.child_by_field_name("property")
                            if prop_child:
                                prop_text = _node_text(prop_child)
                                if args_node:
                                    args_text = _node_text(args_node).replace("\n", " ").strip()
                                    if len(args_text) > 80: args_text = args_text[:77] + "..."
                                    clean_call = f"{prop_text}{args_text}"
                                else:
                                    clean_call = f"{prop_text}()"
                                term_line = line_offset + node.start_point[0]
                                prop_char_start, _ = _get_node_char_range(prop_child)
                                refs = _emit_term_chain(clean_call, term_line, section_heading, surrounding_text, "code_block", seen, imported_names, char_start=prop_char_start)
                                if refs and new_ref:
                                    # Wire the constructor as the true root of the method chain
                                    refs[0]["parent"] = new_ref["_id"]
                                    constructor_name = new_ref["rawText"]
                                    for ref in refs:
                                        ref["firstSegment"] = constructor_name
                                    # Cross-link immediate contexts so StateGraph and all method
                                    # refs are mutually visible as chain neighbours.
                                    # new_ref was already yielded but dicts are mutable, so this
                                    # update is reflected in the all_refs list downstream.
                                    method_ids = [ref["_id"] for ref in refs]
                                    new_ref["context"]["immediate"].extend(method_ids)
                                    for ref in refs:
                                        if new_ref["_id"] not in ref["context"]["immediate"]:
                                            ref["context"]["immediate"].insert(0, new_ref["_id"])
                                for ref in refs:
                                    yield ref
                            # Mark func_node and all its children EXCEPT obj_child as visited,
                            # so the new_expression (obj_child) can still be processed by its
                            # own handler when the stack reaches it (though we already yielded it,
                            # letting it hit the stack ensures any further traversal is valid).
                            visited.add(func_node.id)
                            for child in func_node.children:
                                if child != obj_child:
                                    visited.add(child.id)
                                    _mark_subtree_visited(child, visited)
                            if args_node:
                                for child in args_node.children:
                                    stack.append(child)
                                visited.add(args_node.id)
                            continue

                        # Multi-level chain: new Foo(args)\n  .method1()\n  .method2()\n  .compile()
                        # The new_expression is buried deep in nested call_expressions.
                        # Detect this by recursively searching the chain root.
                        elif obj_child and obj_child.type in ("call_expression", "call"):
                            deep_new_expr = _find_new_expr_in_chain(obj_child)
                            if deep_new_expr is not None:
                                # Emit the new_expression immediately to ensure it precedes the method chain
                                new_ref = _process_new_expression(deep_new_expr)
                                if new_ref:
                                    yield new_ref
                                    # Capture so we can wire it as parent of the first method ref below
                                    captured_new_ref = new_ref
                                    
                                # Strip "new ClassName(args)" from the start of func_text
                                # so _emit_term_chain only sees the method chain portion
                                new_expr_text = _node_text(deep_new_expr)
                                if func_text.startswith(new_expr_text):
                                    func_text = func_text[len(new_expr_text):].lstrip(".\n\r \t")

                    if args_node:
                         args_text = _node_text(args_node).replace("\n", " ").strip()
                         if len(args_text) > 80: args_text = args_text[:77] + "..."
                         clean_call = f"{func_text}{args_text}"
                    else:
                         clean_call = f"{func_text}()"

                    term_line = line_offset + node.start_point[0]
                    c_start, _ = _get_node_char_range(func_node)
                    if c_start is not None and deep_new_expr is not None:
                        func_text_raw = _node_text(func_node)
                        if func_text_raw.startswith(new_expr_text):
                            c_start += len(new_expr_text) + (len(func_text_raw[len(new_expr_text):]) - len(func_text))
                    # Use _emit_term_chain which splits the sequence automatically
                    refs = _emit_term_chain(clean_call, term_line, section_heading, surrounding_text, "code_block", seen, imported_names, char_start=c_start)
                    if refs:
                        parent_node = node.parent
                        if parent_node and parent_node.type == "await_expression":
                            parent_node = parent_node.parent
                        
                        while parent_node and parent_node.type == "parenthesized_expression":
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

                        # Wire the constructor (e.g. StateGraph) as the true root of the chain.
                        # The method refs built by _emit_term_chain form their own sub-chain;
                        # link the first method's parent to the new_expression ref so that
                        # rootParentId propagation (done later) traces back to StateGraph.
                        if captured_new_ref:
                            refs[0]["parent"] = captured_new_ref["_id"]
                            # Overwrite firstSegment for every method ref to the constructor name,
                            # so all refs in the chain share the same root anchor.
                            constructor_name = captured_new_ref["rawText"]
                            for ref in refs:
                                ref["firstSegment"] = constructor_name
                            # Cross-link immediate contexts so StateGraph and all method
                            # refs are mutually visible as chain neighbours.
                            # captured_new_ref was already yielded but dicts are mutable,
                            # so this update is reflected in the all_refs list downstream.
                            method_ids = [ref["_id"] for ref in refs]
                            captured_new_ref["context"]["immediate"].extend(method_ids)
                            for ref in refs:
                                if captured_new_ref["_id"] not in ref["context"]["immediate"]:
                                    ref["context"]["immediate"].insert(0, captured_new_ref["_id"])
                                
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

            # --- TypeScript 'as' cast expressions: extract the inner expression ---
            elif node.type == "as_expression":
                # The value being cast (left side) is the first child
                inner_node = None
                for child in node.children:
                    if child.type not in ("as",) and "type" not in child.type:
                        inner_node = child
                        break
                if inner_node:
                    stack.append(inner_node)
                continue

            # --- Member/attribute access without call ---
            elif node.type in ("member_expression", "attribute", "selector_expression"):
                parent = node.parent
                is_call_function = (parent and parent.type in ("call_expression", "call") and parent.child_by_field_name("function") == node)
                if not is_call_function:
                    # Check if the object side is a parenthesized_expression (e.g. `(expr as T)?.prop`).
                    # In that case, descend into the parenthesized child and emit only the trailing
                    # property name, rather than the messy full chain text.
                    obj_child = node.child_by_field_name("object")
                    if obj_child and obj_child.type == "parenthesized_expression":
                        # Push the parenthesized child back to be processed (will hit as_expression handler)
                        stack.append(obj_child)
                        # Emit just the property name portion
                        prop_child = node.child_by_field_name("property")
                        if prop_child:
                            prop_text = _node_text(prop_child)
                            term_line = line_offset + prop_child.start_point[0]
                            prop_char_start, prop_char_end = _get_node_char_range(prop_child)
                            ref = _emit_base(prop_text, term_line, section_heading, surrounding_text, "code_block", seen, imported_names, char_start=prop_char_start, char_end=prop_char_end)
                            if ref: yield ref
                        visited.add(node.id)
                        # Mark only the non-parenthesized parts visited so obj_child is still processed
                        for child in node.children:
                            if child != obj_child:
                                visited.add(child.id)
                        continue
                    else:
                        chain_text = _node_text(node)
                        term_line = line_offset + node.start_point[0]
                        c_start, _ = _get_node_char_range(node)
                        for ref in _emit_term_chain(chain_text, term_line, section_heading, surrounding_text, "code_block", seen, imported_names, char_start=c_start):
                            yield ref
                _mark_subtree_visited(node, visited)
                continue

            # --- Type identifiers (including in parameter type annotations) ---
            # Handles TypeScript-style types: type_identifier, type_annotation, generic_type<T>, class_type
            # Skips Python-style generic_type (uses [] not <>) — those are handled by the `type` handler below.
            elif node.type in ("type_identifier", "type_annotation", "generic_type", "class_type"):
                type_text = _node_text(node)
                # Skip Python-style generics (Callable[[A], B]) — apply the `type` handler logic here
                if node.type == "generic_type" and "[" in type_text and "<" not in type_text:
                    for child in node.children:
                        if child.type == "identifier":
                            type_name = _node_text(child)
                            if type_name and type_name[0].isupper() and not _is_noise_term(type_name):
                                term_line = line_offset + child.start_point[0]
                                c_start, c_end = _get_node_char_range(child)
                                ref = _emit_base(type_name, term_line, section_heading, surrounding_text, "code_block", seen, imported_names, char_start=c_start, char_end=c_end)
                                if ref: yield ref
                        else:
                            stack.append(child)
                    continue
                base_type = type_text.split("<")[0].strip() if "<" in type_text else type_text
                # Strip leading ': ' from type annotations
                if base_type.startswith(":"):
                    base_type = base_type[1:].strip()
                # Strip trailing [] for array types (e.g., ThreadState[])
                base_type = base_type.rstrip("[]")
                if base_type and base_type[0].isupper():
                    term_line = line_offset + node.start_point[0]
                    # Since base_type could have stripped ": " or "[]", let's find base_type within the node text or just use node's char range:
                    c_start, c_end = _get_node_char_range(node)
                    if c_start is not None:
                        # Find base_type in node text to get exact offset
                        node_text = _node_text(node)
                        offset = node_text.find(base_type)
                        if offset != -1:
                            c_start += offset
                            c_end = c_start + len(base_type)
                    ref = _emit_base(base_type, term_line, section_heading, surrounding_text, "code_block", seen, imported_names, char_start=c_start, char_end=c_end)
                    if ref: yield ref
                # Always descend into type nodes to find nested type_identifiers
                for child in reversed(node.children):
                    stack.append(child)
                continue

            # --- New expressions: new ClassName(...) with variable capture ---
            elif node.type in ("new_expression", "object_creation_expression"):
                ref = _process_new_expression(node)
                if ref:
                    yield ref

            # --- Skip script tags (already handled by regex extraction) ---
            elif node.type == "jsx_element":
                opening = node.children[0] if node.children and node.children[0].type == "jsx_opening_element" else None
                if opening and len(opening.children) > 1:
                    tag_name = _node_text(opening.children[1]).lower()
                    if tag_name == "script":
                        _mark_subtree_visited(node, visited)
                        continue
            
            # --- Decorated definitions (Python: @decorator\ndef fn...) ---
            elif node.type == "decorated_definition":
                # Descend into all children: decorator(s) and the actual function/class
                for child in reversed(node.children):
                    stack.append(child)
                continue

            # --- Decorators: @wrap_model_call, @app.route("/"), etc. ---
            elif node.type == "decorator":
                # Find the callable or identifier inside the decorator
                for child in node.children:
                    if child.type in ("identifier", "call"):
                        # emit the decorator name as a code reference
                        deco_text = _node_text(child).split("(")[0].strip()
                        if deco_text and not _is_noise_term(deco_text):
                            term_line = line_offset + node.start_point[0]
                            c_start, c_end = _get_node_char_range(child)
                            if c_start is not None:
                                c_end = c_start + len(deco_text)
                            ref = _emit_base(deco_text, term_line, section_heading, surrounding_text, "code_block", seen, imported_names, char_start=c_start, char_end=c_end)
                            if ref:
                                ref["probableKind"] = "callable"
                                yield ref
                        # Also descend into call args if it's a decorator call
                        if child.type == "call":
                            args_node = child.child_by_field_name("arguments")
                            if args_node:
                                stack.append(args_node)
                continue

            # --- Python typed parameters: `request: ModelRequest` ---
            elif node.type in ("typed_parameter", "typed_default_parameter"):
                # Push only the type annotation child, not the parameter name identifier
                for child in node.children:
                    if child.type == "type":
                        stack.append(child)
                continue

            # --- Python/generic type expressions: extract all identifier leaves ---
            # Covers: type, generic_type, type_parameter, subscript, list/tuple (inside [[A], B])
            elif node.type in ("type", "generic_type", "type_parameter", "subscript", "list", "tuple"):
                # Emit all direct identifier children as type references
                for child in node.children:
                    if child.type == "identifier":
                        type_name = _node_text(child)
                        if type_name and type_name[0].isupper() and not _is_noise_term(type_name):
                            term_line = line_offset + child.start_point[0]
                            c_start, c_end = _get_node_char_range(child)
                            ref = _emit_base(type_name, term_line, section_heading, surrounding_text, "code_block", seen, imported_names, char_start=c_start, char_end=c_end)
                            if ref: yield ref
                    else:
                        # Recurse into nested types (e.g. type_parameter contains more `type` nodes)
                        stack.append(child)
                continue
            # --- Class Inheritance ---
            elif node.type in ("class_heritage", "heritage_clause", "extends_clause", "implements_clause") or (node.type == "argument_list" and node.parent and node.parent.type == "class_definition"):
                for child in node.children:
                    if child.type in ("identifier", "type_identifier"):
                        name = _node_text(child)
                        if name and name[0].isupper() and not _is_noise_term(name):
                            term_line = line_offset + child.start_point[0]
                            c_start, c_end = _get_node_char_range(child)
                            ref = _emit_base(name, term_line, section_heading, surrounding_text, "code_block", seen, imported_names, char_start=c_start, char_end=c_end)
                            if ref: yield ref
                    else:
                        stack.append(child)
                continue

            # --- Skip class/function declarations except for their bodies, parameter types and return types ---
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
                if node.type in ("class_declaration", "class_definition", "enum_declaration"):
                    name_node = node.child_by_field_name("name")
                    if name_node:
                        name_text = _node_text(name_node).strip()
                        if name_text:
                            defined_entities[name_text] = "type_like"
                elif node.type in ("function_declaration", "function_definition"):
                    if not _is_method_definition(node):
                        name_node = node.child_by_field_name("name")
                        if name_node:
                            name_text = _node_text(name_node).strip()
                            if name_text:
                                defined_entities[name_text] = "callable"
                elif node.type == "arrow_function":
                    if not _is_method_definition(node):
                        parent = node.parent
                        if parent and parent.type == "variable_declarator":
                            name_node = parent.child_by_field_name("name")
                            if name_node:
                                name_text = _node_text(name_node).strip()
                                if name_text:
                                    defined_entities[name_text] = "callable"
                        elif parent and parent.type in ("assignment_expression", "assignment"):
                            name_node = parent.child_by_field_name("left")
                            if name_node:
                                name_text = _node_text(name_node).strip()
                                if name_text:
                                    defined_entities[name_text] = "callable"

                body_node = node.child_by_field_name("body")
                if not body_node:
                    for child in node.children:
                        if "block" in child.type or "body" in child.type:
                            body_node = child
                            break
                if body_node:
                    stack.append(body_node)
                # Also descend into formal_parameters to capture type annotations
                params_node = node.child_by_field_name("parameters")
                if params_node:
                    stack.append(params_node)
                # Also descend into return type annotation
                return_type_node = node.child_by_field_name("return_type")
                if not return_type_node:
                    # Python stores return type as a `type` child directly on function_definition
                    for child in node.children:
                        if child.type == "type" and child != params_node:
                            return_type_node = child
                            break
                if return_type_node:
                    stack.append(return_type_node)
                # Also descend into class inheritance clauses
                if node.type in ("class_declaration", "class_definition", "interface_declaration"):
                    for child in node.children:
                        if child.type in ("class_heritage", "heritage_clause", "extends_clause", "implements_clause"):
                            stack.append(child)
                        elif child.type == "argument_list" and node.type == "class_definition":
                            stack.append(child)
                continue

            for child in reversed(node.children):
                stack.append(child)

    def _mark_subtree_visited(node, visited: set):
        sub_stack = list(node.children)
        while sub_stack:
            child = sub_stack.pop()
            visited.add(child.id)
            sub_stack.extend(child.children)

    # Collect all refs from the AST walk and template binding extractors
    # into a list so we can apply callback parameter scope labels before yielding.
    all_block_refs: List[DocRefDict] = list(_walk_iterative(root))

    # Extract template binding references from markup regions.
    # Only runs for languages that can contain template markup (JSX, Vue, Svelte, Angular).
    # At this point, <script> tags have already been stripped and processed separately,
    # so code_body only contains template/markup content — no risk of double-extraction.
    # Determine if template binding extraction should run.
    # Check both the normalized language and the original code block tags
    # because framework languages (e.g., angular) get mapped to 'typescript'
    # during normalization, losing the framework context.
    template_langs = {"tsx", "jsx", "vue", "svelte", "angular", "react", "next", "nextjs", "solid", "astro"}
    has_template = (
        language.lower() in template_langs
        or _normalize_ts_language(language) in ("tsx", "jsx")
        or any(t in template_langs for t in (code_block_tags or []))
    )
    if has_template:
        # Curly-brace expressions: {stream.messages}, {$isLoading}, {() => stop()}, etc.
        all_block_refs.extend(_extract_curly_brace_expressions(
            code_body, line_offset, section_heading, surrounding_text, seen, imported_names
        ))
        # Quoted-attribute bindings: :messages="stream.messages", [messages]="stream.messages()", etc.
        all_block_refs.extend(_extract_quoted_attr_bindings(
            code_body, line_offset, section_heading, surrounding_text, seen, imported_names
        ))
        # Vue structural/event directives: v-for="item in expr", v-model, v-if, v-on:event, etc.
        all_block_refs.extend(_extract_vue_directives(
            code_body, line_offset, section_heading, surrounding_text, seen, imported_names
        ))

    # Apply callback parameter scope labels to first-segment refs.
    # This identifies refs like "run" in "run.run_id" that originate from callback
    # parameters (e.g. useStream({ onCreated(run) { ... } })) and labels them
    # with metadata about the enclosing function call and callback.
    call_scopes = _collect_call_scopes(root, source_bytes, ts_lang)
    if call_scopes:
        _apply_callback_param_labels(all_block_refs, call_scopes, line_offset, source_bytes)

    yield from all_block_refs


# ==================== Regex-based code block extraction (fallback) ====================

def _extract_code_block_with_regex(
    code_body: str, language: str, line_offset: int, section_heading: Optional[str], surrounding_text: str,
    code_block_tags: Optional[List[str]] = None,
    defined_entities: Optional[Dict[str, str]] = None,
    block_char_offset: Optional[int] = None,
) -> Iterator[DocRefDict]:
    if defined_entities is None:
        defined_entities = {}

    # Simple regex definition detection
    def_pattern = re.compile(r"\b(def|function|class)\s+([a-zA-Z_]\w*)")
    for match in def_pattern.finditer(code_body):
        kind_keyword = match.group(1)
        name = match.group(2)
        if kind_keyword == "class":
            defined_entities[name] = "type_like"
        else:
            # If language is python or contains python def signature, check if it's a class method
            is_method = False
            if kind_keyword == "def":
                rest = code_body[match.end():].lstrip()
                if rest.startswith("("):
                    close_idx = rest.find(")")
                    if close_idx != -1:
                        params = rest[1:close_idx].strip()
                        if params.startswith("self") or params.startswith("cls"):
                            is_method = True
            if not is_method:
                defined_entities[name] = "callable"

    seen: set = set()

    call_pattern = re.compile(r"\b((?:[a-zA-Z_]\w*\.)*[a-zA-Z_]\w*)\s*\(")
    for match in call_pattern.finditer(code_body):
        term = match.group(1)
        if _is_noise_term(term): continue
        paren_end = code_body.find(")", match.end())
        full_call = code_body[match.start():paren_end + 1] if paren_end != -1 else f"{term}()"
        term_line = line_offset + code_body[:match.start()].count("\n")
        char_start = (block_char_offset + match.start()) if block_char_offset is not None else None
        for ref in _emit_term_chain(full_call, term_line, section_heading, surrounding_text, "code_block", seen, char_start=char_start):
            yield ref

    type_pattern = re.compile(r"\b([A-Z][a-zA-Z0-9]+)\b")
    for match in type_pattern.finditer(code_body):
        term = match.group(1)
        term_line = line_offset + code_body[:match.start()].count("\n")
        if (term, term_line) in seen or _is_noise_term(term): continue
        rest = code_body[match.end():].lstrip()
        if rest and rest[0] == "(": continue
        char_start = (block_char_offset + match.start()) if block_char_offset is not None else None
        char_end = (char_start + len(term)) if char_start is not None else None
        ref = _emit_base(term, term_line, section_heading, surrounding_text, "code_block", seen, char_start=char_start, char_end=char_end)
        if ref: yield ref

    accessor_pattern = re.compile(r"\b((?:[a-zA-Z_]\w*\.)+[a-zA-Z_]\w*)\b")
    for match in accessor_pattern.finditer(code_body):
        term = match.group(1)
        term_line = line_offset + code_body[:match.start()].count("\n")
        if (term, term_line) in seen or _is_noise_term(term): continue
        rest = code_body[match.end():].lstrip()
        if rest and rest[0] == "(": continue
        char_start = (block_char_offset + match.start()) if block_char_offset is not None else None
        for ref in _emit_term_chain(term, term_line, section_heading, surrounding_text, "code_block", seen, char_start=char_start):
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

def is_compound_name(name: str) -> bool:
    """
    Check if a name is a compound name (camelCase, PascalCase, or snake_case).
    """
    name_stripped = name.strip("_")
    if "_" in name_stripped:
        parts = [p for p in name_stripped.split("_") if p]
        if len(parts) > 1:
            return True
            
    # Transition from lowercase to uppercase
    if re.search(r'[a-z][A-Z]', name_stripped):
        return True
        
    return False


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


def _build_language_zones(content: str) -> List[Tuple[int, int, str]]:
    """
    Scan for ::: language containers (e.g. :::python, :::js) and return a list
    of tuples (start_char_offset, end_char_offset, display_language).
    
    This function parses the document line by line, keeping track of character
    offsets, and detects ranges where a specific programming language container
    is active.
    """
    zones = []
    lines = content.splitlines(keepends=True)
    current_lang = None
    zone_start = None
    current_offset = 0

    for line in lines:
        line_len = len(line)
        stripped = line.strip()
        if stripped == ":::":
            if current_lang is not None:
                # End the current active language zone
                zones.append((zone_start, current_offset, current_lang))
                current_lang = None
                zone_start = None
        elif stripped.startswith(":::"):
            tag = stripped[3:].strip()
            if tag:
                # Flat nesting model: if a new container starts without closing the previous,
                # close the previous zone at this boundary first.
                if current_lang is not None:
                    zones.append((zone_start, current_offset, current_lang))
                
                lang_lower = tag.lower()
                lang_canonical = FRAMEWORK_MAPPING.get(lang_lower, lang_lower)
                display_lang = LANGUAGE_MAPPING.get(lang_canonical, lang_canonical)
                if display_lang in ("typescript", "javascript"):
                    display_lang = "typescript"
                
                # Check if this resolved language/framework is supported
                if display_lang in SUPPORTED_LANGUAGES or lang_lower in SUPPORTED_LANGUAGES:
                    current_lang = display_lang or lang_lower
                    zone_start = current_offset + line_len
                else:
                    current_lang = None
                    zone_start = None
        current_offset += line_len

    if current_lang is not None:
        zones.append((zone_start, len(content), current_lang))

    return zones


def extract_doc_references(content: str) -> Iterator[DocRefDict]:
    """
    Extract code-like terms from markdown documentation.
    Only extracts from supported-language code blocks and inline terms
    outside of skip zones (regions following unsupported code blocks).
    """
    seen_terms: set[str] = set()
    all_refs = []
    defined_on_page: Dict[str, str] = {}

    # Pre-scan to identify skip zones (after unsupported code blocks)
    skip_zones = _build_skip_zones(content)

    # Pre-scan to identify language zones (inside ::: containers)
    language_zones = _build_language_zones(content)

    # 1. Fenced code blocks — only extract from supported languages
    for match in FENCED_BLOCK_RE.finditer(content):
        tokens = [t.lower() for t in (match.group(1) or "").split()]
        code_body = match.group(2)
        block_line = _get_line_number(content, match.start())
        section_heading = _find_current_heading(content, match.start())
        surrounding = _get_surrounding_text(content, match.start(), match.end())

        # Skip code blocks with no tag or those not containing any supported languages
        if not tokens or not any(t in SUPPORTED_LANGUAGES for t in tokens):
            continue

        # Find the first supported token as our language
        lang = ""
        for t in tokens:
            if t in SUPPORTED_LANGUAGES:
                lang = t
                break

        lang_canonical = FRAMEWORK_MAPPING.get(lang, lang) if lang else ""
        display_lang = LANGUAGE_MAPPING.get(lang_canonical, lang_canonical) if lang_canonical else None
        
        # Coerce both typescript and javascript display languages to 'typescript'
        # to ensure consistency during variable resolution and context comparisons.
        if display_lang in ("typescript", "javascript"):
            display_lang = "typescript"

        block_char_offset = match.start(2)
        extractor = _extract_code_block_with_ast if lang_canonical in AST_SUPPORTED_LANGUAGES else _extract_code_block_with_regex
        for ref in extractor(code_body, lang_canonical, block_line + 1, section_heading, surrounding, code_block_tags=tokens, defined_entities=defined_on_page, block_char_offset=block_char_offset):
            ref["codeBlockLanguage"] = display_lang
            ref["codeBlockTags"] = tokens
            seen_terms.add(ref["rawText"])  # Prevent inline dupes
            all_refs.append(ref)

    # 2. Inline backtick terms — skip if inside a skip zone
    for match in INLINE_CODE_RE.finditer(content):
        term = match.group(1).strip()
        offset = match.start()

        # Unwrap surrounding quotes so that e.g. `"pending"` is extracted as `pending`.
        # This handles string-valued enum/lifecycle literals documented inside backticks.
        if (
            len(term) >= 2
            and term[0] in ('"', "'")
            and term[-1] == term[0]
        ):
            continue

        # Discard trailing brackets for type-like array annotations (e.g. BaseMessage[])
        term_char_start = match.start(1) + (len(match.group(1)) - len(match.group(1).lstrip()))
        term_char_end = term_char_start + len(term)
        if term and term[0].isupper():
            while term.endswith("[]"):
                term = term[:-2]
                term_char_end -= 2

        # Skip inline terms residing in a skip zone (after unsupported blocks)
        if _in_skip_zone(offset, skip_zones):
            continue

        # Validate that the term resembles a code entity
        if not _is_valid_code_term(term):
            continue

        line = _get_line_number(content, offset)
        section_heading = _find_current_heading(content, offset)
        surrounding = _get_surrounding_text(content, offset, match.end())

        # Determine if this inline reference falls within a detected language zone
        ref_lang = None
        for start, end, lang in language_zones:
            if start <= offset < end:
                ref_lang = lang
                break

        # General code term — use chain splitter
        for ref in _emit_term_chain(term, line, section_heading, surrounding, "inline_code", seen_terms, dedup_key_offset=offset, char_start=term_char_start):
            if ref_lang:
                ref["codeBlockLanguage"] = ref_lang
            all_refs.append(ref)

        # For inline callables, also emit refs for their arguments.
        # e.g. `toThreadMessages(stream.messages)` → also emit stream + messages.
        if "(" in term:
            for ref in _extract_inline_call_args(term, line, section_heading, surrounding, seen_terms, term_char_start=term_char_start):
                if ref_lang:
                    ref["codeBlockLanguage"] = ref_lang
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

    parent_to_ref = {r["parent"]: r for r in all_refs if r["parent"]}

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

                best_cand = None
                best_score = -1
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

                if best_cand and not (
                    best_score == 1 and
                    is_builtin_reference(best_cand, parent_to_ref)
                ):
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
                            resolved_pkg = best_cand.get("packageURIs", [])
                    else:
                        if r_source == "code_block":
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
                r['isVariableResolved'] = True      
            
            if resolved_parent:
                r["parent"] = resolved_parent
                if r.get('probableKind') == 'unknown':
                    r["probableKind"] = 'property'
                r['context']['immediate'].append(resolved_parent)
            
            if resolved_pkg and r.get("extractionSource") == "code_block":
                r["packageURIs"] = resolved_pkg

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

    # Page-level defined entity elimination
    eliminated_ids = set()
    filtered_refs = []
    
    # First pass: identify directly eliminated references
    for ref in all_refs:
        raw_text = ref.get("rawText") or ""
        normalized_name = raw_text.split("(")[0].strip()

        # Check if the normalized name is defined on the page
        if normalized_name in defined_on_page:
            defined_kind = defined_on_page[normalized_name]
            
            # Check if name is compound
            if is_compound_name(normalized_name):
                # Compound name: remove all similar references
                eliminated_ids.add(ref["_id"])
                continue
            else:
                # Single-word name: only remove if same probable kind
                if ref.get("probableKind") == defined_kind:
                    eliminated_ids.add(ref["_id"])
                    continue
                    
        filtered_refs.append(ref)
        
    # Second pass: eliminate children of eliminated references to maintain chain consistency
    final_refs = []
    for ref in filtered_refs:
        parent_id = ref.get("parent")
        root_parent_id = ref.get("rootParentId")
        if (parent_id and parent_id in eliminated_ids) or (root_parent_id and root_parent_id in eliminated_ids):
            eliminated_ids.add(ref["_id"])
            continue
        final_refs.append(ref)
        
    # Filter out unresolved codeblock unknowns before rebuilding indexes and maps.
    # This prevents them from polluting the local/global contexts of other valid references.
    def _is_unresolved_codeblock_unknown(r) -> bool:
        pkg_uris = r.get('packageURIs')
        return (
            r.get('probableKind') == 'unknown' 
            and r.get('extractionSource') == 'code_block'  
            and not r.get('isVariableResolved')
            and not r.get('firstSegment')
            and not r.get('parent')
            and not pkg_uris
        )

    all_refs = [r for r in final_refs if not _is_unresolved_codeblock_unknown(r)]

    # Rebuild indexes and maps for the remaining references
    global_ids = [r["_id"] for r in all_refs]
    local_map = {}
    for r in all_refs:
        sh = r["sectionHeading"] or "UNKNOWN"
        if sh not in local_map:
            local_map[sh] = []
        local_map[sh].append(r["_id"])

    # Update extractionIndex for remaining references
    for i, ref in enumerate(all_refs):
        ref["extractionIndex"] = i

     # all_refs is already sorted by lineStart above
    id_to_index = {r["_id"]: r["extractionIndex"] for r in all_refs}

    # Build a quick id -> ref lookup for language/framework filtering below
    id_to_ref = {r["_id"]: r for r in all_refs}
    
    # Since immediate only contains backward chain refs, any ref F that lists
    # R in its immediate context is a forward sibling of R — invert that here.
    forward_chain_map: Dict[str, Set[str]] = {}
    for r in all_refs:
        for ancestor_id in r["context"]["immediate"]:
            forward_chain_map.setdefault(ancestor_id, set()).add(r["_id"])

    # Assign contexts to each ref
    for r in all_refs:

        sh = r["sectionHeading"] or "UNKNOWN"
        target_idx = r["extractionIndex"]
        r_lang = r.get("codeBlockLanguage")
        r_fw = _get_framework(r.get("codeBlockTags"))
        r_first_tag = _get_first_tag(r.get("codeBlockTags"))

        def _is_lang_fw_compatible(tid: str) -> bool:
            """Return True if the candidate ref at tid is compatible with the
            target ref's language and framework constraints.

            A candidate is compatible when:
            - It has no language/framework of its own (language-neutral), OR
            - Its language matches the target ref's language (if the target
              has one), AND its framework matches the target ref's framework
              (if the target has one).
            """
            cand = id_to_ref.get(tid)
            if not cand:
                return True
            cand_lang = cand.get("codeBlockLanguage")
            cand_fw = _get_framework(cand.get("codeBlockTags"))
            # Language check: only reject if both sides have a language and they differ
            if r_lang and cand_lang and cand_lang != r_lang:
                return False
            # Framework check: only reject if both sides have a framework and they differ
            if r_fw and cand_fw and cand_fw != r_fw:
                return False
            return True

        forward_siblings = forward_chain_map.get(r["_id"], set())
        
        ref_parent = id_to_ref.get(r.get('parent'), {})
        has_func_param_scope = (
            (r.get('probableKind') == "type_like"
                and r.get('functionParamScope')) 
            or (ref_parent.get('probableKind') == "type_like"
                and ref_parent.get('functionParamScope')
            )
        )

        if  (r.get('probableKind') == 'unknown' or ref_parent.get('probableKind') == 'unknown' or has_func_param_scope) and r.get('extractionSource') == 'code_block' and r.get('firstSegment'):
            # --- LOCAL ---
            local_tids = [tid for tid in local_map[sh] if tid != r["_id"] and _is_lang_fw_compatible(tid) and tid not in forward_siblings]

            if local_tids and r_first_tag and len(r.get("codeBlockTags")) == 1:
                local_tids_by_tag = [
                    tid for tid in local_tids
                    if _get_first_tag(id_to_ref.get(tid, {}).get("codeBlockTags")) == r_first_tag
                ]
                if local_tids_by_tag:
                    local_tids = local_tids_by_tag

            local_tids.sort(key=lambda tid: abs(id_to_index[tid] - target_idx))
            r["context"]["local"] = local_tids

            # --- GLOBAL ---
            global_tids = [tid for tid in global_ids if tid != r["_id"] and _is_lang_fw_compatible(tid) and tid not in forward_siblings]

            if global_tids and r_first_tag and len(r.get("codeBlockTags")) == 1:
                global_tids_by_tag = [
                    tid for tid in global_tids
                    if _get_first_tag(id_to_ref.get(tid, {}).get("codeBlockTags")) == r_first_tag
                ]
                if global_tids_by_tag:
                    global_tids = global_tids_by_tag

            global_tids.sort(key=lambda tid: abs(id_to_index[tid] - target_idx))
            r["context"]["global"] = global_tids

        yield r