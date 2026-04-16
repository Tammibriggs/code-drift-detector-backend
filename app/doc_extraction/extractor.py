"""
Documentation reference extractor.
Parses Markdown files and extracts code-like terms as DocReference skeletons.
Handles inline backtick terms, fenced code blocks (with AST for typed blocks),
and endpoint patterns.
"""

from ctypes.wintypes import PINT
import re
import uuid
from typing import Iterator, List, Dict, Any, Optional, Tuple, Set
from app.doc_extraction.classifier import classify_term


# --- Regex patterns for extracting code-like terms from Markdown ---

# Inline backtick: `term` (non-greedy, single backtick only)
INLINE_CODE_RE = re.compile(r"(?<!`)`([^`\n]+?)`(?!`)")

# Fenced code block: ```lang\ncode\n``` (captures language tag and body)
FENCED_BLOCK_RE = re.compile(
    r"^```(\w*)\s*\n(.*?)^```",
    re.MULTILINE | re.DOTALL,
)

# Markdown heading pattern (ATX style: # Heading, ## Heading, etc.)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

# Minimum length for inline terms to extract (skip single chars, operators)
MIN_TERM_LENGTH = 2

# Maximum surrounding text context (~100 chars before + ~100 chars after)
SURROUNDING_TEXT_RADIUS = 100

# Languages that Tree-sitter can parse for AST-based code block extraction
AST_SUPPORTED_LANGUAGES = {
    "typescript", "ts", "javascript", "js",
    "python", "py",
    "go", "golang",
    "java",
    "ruby", "rb",
    "jsx", "tsx",
}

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

# Languages we have code entity extractors for (skip all others)
SUPPORTED_LANGUAGES = {
    "typescript", "ts", "javascript", "js",
    "python", "py",
    "go", "golang",
    "java",
    "ruby", "rb",
    "jsx", "tsx",
}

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
#   surroundingText: str 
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
    mapping = {
        "ts": "typescript", "js": "javascript", "py": "python",
        "golang": "go", "rb": "ruby",
        "jsx": "tsx", "tsx": "tsx"
    }
    return mapping.get(lang.lower(), lang.lower())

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

def _emit_base(raw_text: str, line_offset: int, section_heading: Optional[str], surrounding_text: str, extraction_source: str, seen: set) -> Optional[DocRefDict]:
    if raw_text in seen or _is_noise_term(raw_text):
        return None
    seen.add(raw_text)
    term_id = uuid.uuid4().hex
    return {
        "_id": term_id,
        "rawText": raw_text,
        "extractionSource": extraction_source,
        "sectionHeading": section_heading,
        "lineStart": line_offset,
        "lineEnd": line_offset,
        "probableKind": classify_term(raw_text),
        "parent": None,
        "context": {"immediate": [], "local": [], "global": []},
        "variableName": None,
        "firstSegment": raw_text.split('.')[0] if '.' in raw_text else None,
        "surroundingText": surrounding_text,
    }

def _emit_term_chain(chain_text: str, line_offset: int, section_heading: Optional[str], surrounding_text: str, extraction_source: str, seen: set) -> List[DocRefDict]:
    """Splits a member access string into multiple terms forming a term list."""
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
        if is_last and "(" in part:
            kind = "callable"
        elif i == 0 and part[0].islower() and "(" not in part:
            kind = "unknown" # Potentially a variable to be resolved
        elif i > 0 and not (is_last and "(" in part):
            kind = "accessor"
        else:
            kind = classify_term(part)

        ref = {
            "_id": term_id,
            "rawText": part,
            "extractionSource": extraction_source,
            "sectionHeading": section_heading,
            "lineStart": line_offset,
            "lineEnd": line_offset,
            "probableKind": kind,
            "parent": parent_id,
            "context": {"immediate": [], "local": [], "global": []},
            "variableName": None,
            "firstSegment": first_segment,
            "surroundingText": surrounding_text,
        }
        refs.append(ref)
        parent_id = term_id

    # Populate immediate context mutually
    for ref in refs:
        ref["context"]["immediate"] = [tid for tid in chain_ids if tid != ref["_id"]]

    # Mark the full chain text as seen to avoid duplicate entire chains
    seen.add(chain_text)
    return refs


# ==================== AST-based code block extraction ====================

def _extract_code_block_with_ast(
    code_body: str,
    language: str,
    line_offset: int,
    section_heading: Optional[str],
    surrounding_text: str,
) -> Iterator[DocRefDict]:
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
    seen: set[str] = set()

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
                    refs = _emit_term_chain(clean_call, term_line, section_heading, surrounding_text, "code_block", seen)
                    if refs:
                        parent_node = node.parent
                        if parent_node and parent_node.type == "await_expression":
                            parent_node = parent_node.parent
                        
                        if parent_node and parent_node.type in ("variable_declarator", "assignment_expression"):
                            var_node = parent_node.child_by_field_name("name") or parent_node.child_by_field_name("left")
                            if var_node:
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
                    for ref in _emit_term_chain(chain_text, term_line, section_heading, surrounding_text, "code_block", seen):
                        yield ref
                _mark_subtree_visited(node, visited)
                continue

            # --- Type identifiers ---
            elif node.type in ("type_identifier", "type_annotation", "generic_type", "class_type"):
                type_text = _node_text(node)
                base_type = type_text.split("<")[0].strip() if "<" in type_text else type_text
                if base_type and base_type[0].isupper():
                    term_line = line_offset + node.start_point[0]
                    ref = _emit_base(base_type, term_line, section_heading, surrounding_text, "code_block", seen)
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
                    ref = _emit_base(class_name, term_line, section_heading, surrounding_text, "code_block", seen)
                    if ref:
                        # Find assignment left side
                        parent_node = node.parent
                        if parent_node and parent_node.type in ("variable_declarator", "assignment_expression"):
                            var_node = parent_node.child_by_field_name("name") or parent_node.child_by_field_name("left")
                            if var_node:
                                ref["variableName"] = _node_text(var_node).strip()
                        yield ref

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
    continues until the next supported-language block starts (or EOF).
    Inline terms within skip zones are not extracted.
    """
    # Collect all fenced blocks with their positions and language tags
    blocks = []
    for match in FENCED_BLOCK_RE.finditer(content):
        language = (match.group(1) or "").lower()
        blocks.append({
            "language": language,
            "start": match.start(),
            "end": match.end(),
            "is_supported": language in SUPPORTED_LANGUAGES or language == "",
        })

    skip_zones: List[Tuple[int, int]] = []
    i = 0
    while i < len(blocks):
        block = blocks[i]
        if not block["is_supported"] and block["language"] != "":
            # Unsupported block found — start a skip zone from its start
            zone_start = block["start"]

            # Find the next supported block to end the skip zone
            zone_end = len(content)  # Default: until EOF
            for j in range(i + 1, len(blocks)):
                if blocks[j]["is_supported"]:
                    zone_end = blocks[j]["start"]
                    break
                # If the next block is also unsupported, extend the skip zone past it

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
        language = match.group(1) or ""
        code_body = match.group(2)
        block_line = _get_line_number(content, match.start())
        section_heading = _find_current_heading(content, match.start())
        surrounding = _get_surrounding_text(content, match.start(), match.end())

        # Skip unsupported language code blocks
        if language.lower() not in SUPPORTED_LANGUAGES and language != "":
            continue

        extractor = _extract_code_block_with_ast if language.lower() in AST_SUPPORTED_LANGUAGES else _extract_code_block_with_regex
        for ref in extractor(code_body, language, block_line + 1, section_heading, surrounding):
            seen_terms.add(ref["rawText"])  # Prevent inline dupes
            all_refs.append(ref)

    # 2. Inline backtick terms — skip if inside a skip zone
    for match in INLINE_CODE_RE.finditer(content):
        term = match.group(1).strip()
        offset = match.start()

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

    # ==================== Variable Resolution & Context Pass ====================
    # Build maps for local and global context
    global_ids = [r["_id"] for r in all_refs]
    local_map = {}
    for r in all_refs:
        sh = r["sectionHeading"] or "UNKNOWN"
        if sh not in local_map:
            local_map[sh] = []
        local_map[sh].append(r["_id"])

    # Resolve variables to Type definitions (e.g. client -> Freeapiapp)
    for r in all_refs:
        if r["probableKind"] == "unknown" and r["parent"] is None and r["rawText"][0].islower():
            # First term in a chain, lowercase — likely an instantiated variable
            sh = r["sectionHeading"] or "UNKNOWN"
            local_candidates = [cand for cand in all_refs if cand["_id"] in local_map[sh]]
            
            resolved_class = None
            resolved_kind = None
            # Search local
            for cand in local_candidates:
                if cand.get("variableName") == r["rawText"] and r["rawText"] == r["firstSegment"]:
                    resolved_class = cand["rawText"]
                    resolved_kind = cand['probableKind']
                    break
            
            # Search global if not found
            if not resolved_class:
                for cand in all_refs:
                    if cand.get("variableName") == r["rawText"] and r["rawText"] == r["firstSegment"]:
                        resolved_class = cand["rawText"]
                        resolved_kind = cand['probableKind']
                        break
            
            if resolved_class:
                r["rawText"] = resolved_class
                r["probableKind"] = resolved_kind 
            # else:
            #     r["probableKind"] = "accessor"

    # Sort references by line number to ensure chronological output in JSON
    all_refs.sort(key=lambda x: x["lineStart"])

    # Assign contexts to each ref
    for r in all_refs:
        sh = r["sectionHeading"] or "UNKNOWN"
        r["context"]["local"] = [tid for tid in local_map[sh] if tid != r["_id"]]
        r["context"]["global"] = [tid for tid in global_ids if tid != r["_id"]]
        yield r
