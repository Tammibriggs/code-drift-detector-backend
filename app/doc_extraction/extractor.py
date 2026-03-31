"""
Documentation reference extractor.
Parses Markdown files and extracts code-like terms as DocReference skeletons.
Handles inline backtick terms, fenced code blocks (with AST for typed blocks),
and endpoint patterns.
"""

import re
import uuid
from typing import Iterator, List, Dict, Any, Optional
from app.doc_extraction.classifier import classify_term


# --- Regex patterns for extracting code-like terms from Markdown ---

# Inline backtick: `term` (non-greedy, single backtick only)
INLINE_CODE_RE = re.compile(r"(?<!`)`([^`\n]+?)`(?!`)")

# Fenced code block: ```lang\ncode\n``` (captures language tag and body)
FENCED_BLOCK_RE = re.compile(
    r"^```(\w*)\s*\n(.*?)^```",
    re.MULTILINE | re.DOTALL,
)

# API endpoint patterns: GET /path, POST /api/v1/users, etc.
ENDPOINT_RE = re.compile(
    r"\b(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s+(/[a-zA-Z0-9_/:.\-{}*]+)",
    re.IGNORECASE,
)

# Path-only patterns in backticks: `/api/v1/users`, `/users/:id`
PATH_RE = re.compile(r"^/[a-zA-Z0-9_/:.\-{}*]+$")

# # CLI command patterns: `$ command --flag`, `npx my-cli build`, `--flag`
# CLI_DOLLAR_RE = re.compile(r"^\$\s+(.+)$", re.MULTILINE)
# CLI_FLAG_RE = re.compile(r"(?<!\w)(--?[a-zA-Z][a-zA-Z0-9\-]*)")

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
}

# --- Term filtering ---

NOISE_TERMS = {
    "true", "false", "null", "none", "nil", "undefined",
    "yes", "no", "on", "off",
    "http", "https", "ftp", "ssh",
    "json", "xml", "html", "css", "yaml", "toml",
    "utf-8", "utf8", "ascii",
    "ok", "error", "success", "fail", "warning",
    "todo", "fixme", "hack", "note",
    "e.g.", "i.e.", "etc.",
}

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
    lower = term.strip().lower()
    if lower in NOISE_TERMS: return True
    if FILE_PATH_RE.match(term): return True
    if VERSION_RE.match(term): return True
    if len(term.strip()) < MIN_TERM_LENGTH: return True
    if term.strip().replace(".", "").replace("-", "").isdigit(): return True
    if _is_cli_like(term): return True
    return False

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
        "surroundingText": surrounding_text,
    }

def _emit_term_chain(chain_text: str, line_offset: int, section_heading: Optional[str], surrounding_text: str, extraction_source: str, seen: set) -> List[DocRefDict]:
    """Splits a member access string into multiple terms forming a term list."""
    parts = split_chain(chain_text)
    refs = []
    parent_id = None
    chain_ids = []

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
                    for ref in _emit_term_chain(clean_call, term_line, section_heading, surrounding_text, "code_block", seen):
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

            # --- Individual Identifier in certain contexts ---
            elif node.type == "identifier" and node.parent:
                if node.parent.type in ("class_declaration", "interface_declaration", "type_alias_declaration", "enum_declaration", "class_definition", "function_definition"):
                    name = _node_text(node)
                    if name[0:1].isupper():
                        term_line = line_offset + node.start_point[0]
                        ref = _emit_base(name, term_line, section_heading, surrounding_text, "code_block", seen)
                        if ref: yield ref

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

def extract_doc_references(content: str) -> Iterator[DocRefDict]:
    seen_terms: set[str] = set()
    all_refs = []

    # 1. Endpoint patterns
    for match in ENDPOINT_RE.finditer(content):
        term = f"{match.group(1).upper()} {match.group(2)}"
        line = _get_line_number(content, match.start())
        ref = _emit_base(term, line, _find_current_heading(content, match.start()), _get_surrounding_text(content, match.start(), match.end()), "endpoint", seen_terms)
        if ref:
            ref["probableKind"] = "endpoint"
            all_refs.append(ref)

    # 2. Fenced code blocks
    for match in FENCED_BLOCK_RE.finditer(content):
        language = match.group(1) or ""
        code_body = match.group(2)
        block_line = _get_line_number(content, match.start())
        section_heading = _find_current_heading(content, match.start())
        surrounding = _get_surrounding_text(content, match.start(), match.end())

        extractor = _extract_code_block_with_ast if language.lower() in AST_SUPPORTED_LANGUAGES else _extract_code_block_with_regex
        for ref in extractor(code_body, language, block_line + 1, section_heading, surrounding):
            seen_terms.add(ref["rawText"]) # Prevent inline dupes
            all_refs.append(ref)

    # 3. Inline backtick terms
    for match in INLINE_CODE_RE.finditer(content):
        term = match.group(1).strip()
        line = _get_line_number(content, match.start())
        section_heading = _find_current_heading(content, match.start())
        surrounding = _get_surrounding_text(content, match.start(), match.end())

        if PATH_RE.match(term) or ENDPOINT_RE.match(term):
            ref = _emit_base(term, line, section_heading, surrounding, "endpoint", seen_terms)
            if ref:
                ref["probableKind"] = "endpoint"
                all_refs.append(ref)
            continue

        # if CLI_FLAG_RE.match(term):
        #     ref = _emit_base(term, line, section_heading, surrounding, "cli_command", seen_terms)
        #     if ref:
        #         ref["probableKind"] = "cli_command"
        #         all_refs.append(ref)
        #     continue

        # General code term - use chain splitter
        for ref in _emit_term_chain(term, line, section_heading, surrounding, "inline_code", seen_terms):
            all_refs.append(ref)

    # # 4. Extract CLI $ commands (outside of backticks)
    # for match in CLI_DOLLAR_RE.finditer(content):
    #     command = match.group(1).strip()
    #     line = _get_line_number(content, match.start())
    #     ref = _emit_base(command, line, _find_current_heading(content, match.start()), _get_surrounding_text(content, match.start(), match.end()), "cli_command", seen_terms)
    #     if ref:
    #         ref["probableKind"] = "cli_command"
    #         all_refs.append(ref)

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
    # We look for any term with variableName == un-resolved variable term.
    for r in all_refs:
        if r["probableKind"] == "unknown" and r["parent"] is None and r["rawText"][0].islower():
            # It's the first term in a chain, and lowercase. Likely an instantiated variable.
            # Look in local context first, then global
            sh = r["sectionHeading"] or "UNKNOWN"
            local_candidates = [cand for cand in all_refs if cand["_id"] in local_map[sh]]
            
            resolved_class = None
            # Search local
            for cand in local_candidates:
                if cand.get("variableName") == r["rawText"]:
                    resolved_class = cand["rawText"]
                    break
            
            # Search global if not found
            if not resolved_class:
                for cand in all_refs:
                    if cand.get("variableName") == r["rawText"]:
                        resolved_class = cand["rawText"]
                        break
            
            if resolved_class:
                # Resolve variable to its class name (acting as an instantiated type itself)
                r["rawText"] = resolved_class
                r["probableKind"] = "type_like" 
                # Note: This is an accessor conceptually, or maybe it should be "type_like" since it's now a Class.
                # Assuming "accessor" keeps it in the context chain logic.
            else:
                # Fallback to accessor if no variable mapping exists
                r["probableKind"] = "accessor"

    # Finally assign contexts to each ref
    for r in all_refs:
        sh = r["sectionHeading"] or "UNKNOWN"
        r["context"]["local"] = [tid for tid in local_map[sh] if tid != r["_id"]]
        r["context"]["global"] = [tid for tid in global_ids if tid != r["_id"]]
        yield r
