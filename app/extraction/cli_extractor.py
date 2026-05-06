"""
CLI Command Extractor using Tree-sitter.
Extracts CLI commands, subcommands, and flags from 5 major CLI frameworks:
- Commander.js (JS/TS)
- yargs (JS/TS)
- Click (Python)
- argparse (Python)
- Cobra (Go)

Each extracted entity has type="cli_command", with flags stored in signature
and parent commands tracked via parentName.
"""

import re
from typing import Iterator
from tree_sitter_languages import get_parser
from app.extraction.base_extractor import BaseExtractor, CodeEntityDict


# Framework detection patterns (searched in raw source text)
COMMANDER_IMPORT_RE = re.compile(
    r"""(?:require\s*\(\s*['"]commander['"]\s*\)|import\s+.+\s+from\s+['"]commander['"])""",
)
YARGS_IMPORT_RE = re.compile(
    r"""(?:require\s*\(\s*['"]yargs['"]\s*\)|import\s+.+\s+from\s+['"]yargs['"])""",
)
CLICK_IMPORT_RE = re.compile(r"""import\s+click|from\s+click\s+import""")
ARGPARSE_IMPORT_RE = re.compile(r"""import\s+argparse|from\s+argparse\s+import""")
COBRA_IMPORT_RE = re.compile(r""""github\.com/spf13/cobra""")

# File extensions each sub-extractor handles
JS_TS_EXTENSIONS = (".ts", ".js", ".mjs", ".tsx", ".jsx", ".mts", ".cts", ".cjs")
PYTHON_EXTENSIONS = (".py",)
GO_EXTENSIONS = (".go",)


class CLIExtractor(BaseExtractor):
    """Extracts CLI command entities from source files using Tree-sitter."""

    def __init__(self):
        # Parsers are lazily created per language
        self._parsers: dict[str, object] = {}

    def _get_parser(self, lang: str):
        """Get or create a Tree-sitter parser for the given language."""
        if lang not in self._parsers:
            self._parsers[lang] = get_parser(lang)
        return self._parsers[lang]

    def can_handle(self, file_path: str) -> bool:
        """Returns True for JS/TS/Python/Go files (CLI commands can live in any of them)."""
        return (
            file_path.endswith(JS_TS_EXTENSIONS)
            or file_path.endswith(PYTHON_EXTENSIONS)
            or file_path.endswith(GO_EXTENSIONS)
        )

    def _get_node_text(self, node, source_bytes: bytes) -> str:
        """Extract the raw text content of a Tree-sitter node."""
        return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    def _strip_quotes(self, text: str) -> str:
        """Remove surrounding quotes from a string literal."""
        return text.strip("'\"` ")

    # ==================== Commander.js ====================

    def _extract_commander(
        self, root, source_bytes: bytes, file_path: str
    ) -> Iterator[CodeEntityDict]:
        """
        Extract CLI commands from Commander.js usage.
        Looks for .command('name') and .option('--flag') chained calls.
        """
        commands_found: dict[str, dict] = {}  # command_name -> { flags, line, parent }

        # Walk the entire AST looking for call_expression nodes
        stack = [root]
        while stack:
            node = stack.pop()

            if node.type == "call_expression":
                func = node.child_by_field_name("function")
                args = node.child_by_field_name("arguments")

                if func and func.type == "member_expression":
                    prop_node = func.child_by_field_name("property")
                    if prop_node:
                        method_name = self._get_node_text(prop_node, source_bytes)

                        if method_name == "command" and args:
                            # .command('deploy') or .command('deploy <env>')
                            cmd_name = self._extract_first_string_arg(args, source_bytes)
                            if cmd_name:
                                # Split "deploy <env>" -> name="deploy"
                                base_name = cmd_name.split()[0] if " " in cmd_name else cmd_name
                                commands_found[base_name] = {
                                    "full_usage": cmd_name,
                                    "flags": [],
                                    "line": node.start_point[0] + 1,
                                    "end_line": node.end_point[0] + 1,
                                    "parent": None,
                                }

                        elif method_name == "option" and args:
                            # .option('--force', 'force deploy')
                            flag = self._extract_first_string_arg(args, source_bytes)
                            if flag:
                                # Attach to the most recently defined command
                                if commands_found:
                                    last_cmd = list(commands_found.keys())[-1]
                                    commands_found[last_cmd]["flags"].append(flag)

                        elif method_name == "name" and args:
                            # .name('mycli') — sets the program name (parent for all commands)
                            prog_name = self._extract_first_string_arg(args, source_bytes)
                            if prog_name:
                                for cmd in commands_found.values():
                                    if cmd["parent"] is None:
                                        cmd["parent"] = prog_name

            for child in node.children:
                stack.append(child)

        # Yield extracted commands
        for cmd_name, info in commands_found.items():
            sig_parts = [info.get("full_usage", cmd_name)]
            sig_parts.extend(info["flags"])
            yield {
                "name": cmd_name,
                "type": "cli_command",
                "filePath": file_path,
                "lineStart": info["line"],
                "lineEnd": info["end_line"],
                "signature": " ".join(sig_parts),
                "parentName": info["parent"],
                "isExported": True,
                "isSupportingType": False,
                "parameters": [],
                "inheritanceChain": [],
            }

    # ==================== yargs ====================

    def _extract_yargs(
        self, root, source_bytes: bytes, file_path: str
    ) -> Iterator[CodeEntityDict]:
        """
        Extract CLI commands from yargs usage.
        Looks for .command('name', 'description', ...) calls.
        """
        stack = [root]
        while stack:
            node = stack.pop()

            if node.type == "call_expression":
                func = node.child_by_field_name("function")
                args = node.child_by_field_name("arguments")

                if func and func.type == "member_expression":
                    prop_node = func.child_by_field_name("property")
                    if prop_node and self._get_node_text(prop_node, source_bytes) == "command":
                        if args:
                            cmd_name = self._extract_first_string_arg(args, source_bytes)
                            if cmd_name:
                                base_name = cmd_name.split()[0] if " " in cmd_name else cmd_name
                                yield {
                                    "name": base_name,
                                    "type": "cli_command",
                                    "filePath": file_path,
                                    "lineStart": node.start_point[0] + 1,
                                    "lineEnd": node.end_point[0] + 1,
                                    "signature": cmd_name,
                                    "parentName": None,
                                    "isExported": True,
                                    "isSupportingType": False,
                                    "parameters": [],
                                    "inheritanceChain": [],
                                }

            for child in node.children:
                stack.append(child)

    # ==================== Click (Python) ====================

    def _extract_click(
        self, root, source_bytes: bytes, file_path: str
    ) -> Iterator[CodeEntityDict]:
        """
        Extract CLI commands from Python Click decorators.
        Looks for @click.command() and @click.group() on function definitions,
        and @click.option('--flag') for flags.
        """
        for node in self._iter_nodes(root):
            if node.type != "decorated_definition":
                continue

            # Collect decorators and function def
            decorators = []
            func_def = None
            for child in node.children:
                if child.type == "decorator":
                    decorators.append(child)
                elif child.type == "function_definition":
                    func_def = child

            if not func_def:
                continue

            # Check if any decorator is @click.command or @click.group
            is_cli = False
            parent_group = None
            flags = []

            for dec in decorators:
                dec_text = self._get_node_text(dec, source_bytes)

                if "@click.command" in dec_text or "@click.group" in dec_text:
                    is_cli = True
                elif ".command" in dec_text:
                    # @some_group.command() — parent is the group variable name
                    # Extract group name from @group_name.command()
                    match = re.match(r"@(\w+)\.command", dec_text)
                    if match:
                        parent_group = match.group(1)
                        is_cli = True

                if "@click.option" in dec_text or "@click.argument" in dec_text:
                    # Extract the flag/argument name from the decorator
                    flag_match = re.search(r"""['"](-{1,2}[\w-]+)['"]""", dec_text)
                    if flag_match:
                        flags.append(flag_match.group(1))

            if not is_cli:
                continue

            # Get function name as the command name
            name_node = func_def.child_by_field_name("name")
            if not name_node:
                continue
            cmd_name = self._get_node_text(name_node, source_bytes)

            sig_parts = [cmd_name] + flags
            yield {
                "name": cmd_name,
                "type": "cli_command",
                "filePath": file_path,
                "lineStart": node.start_point[0] + 1,
                "lineEnd": node.end_point[0] + 1,
                "signature": " ".join(sig_parts),
                "parentName": parent_group,
                "isExported": True,
                "isSupportingType": False,
                "parameters": [],
                "inheritanceChain": [],
            }

    # ==================== argparse (Python) ====================

    def _extract_argparse(
        self, root, source_bytes: bytes, file_path: str
    ) -> Iterator[CodeEntityDict]:
        """
        Extract CLI arguments from Python argparse.
        Looks for parser.add_argument('--flag', ...) calls and
        subparsers.add_parser('name') calls.
        """
        flags = []
        subcommands = []

        for node in self._iter_nodes(root):
            if node.type != "call":
                continue

            func = node.child_by_field_name("function")
            args = node.child_by_field_name("arguments")
            if not func or not args:
                continue

            func_text = self._get_node_text(func, source_bytes)

            if func_text.endswith(".add_argument"):
                # parser.add_argument('--verbose', ...)
                flag = self._extract_first_string_arg_python(args, source_bytes)
                if flag and flag.startswith("-"):
                    flags.append({
                        "flag": flag,
                        "line": node.start_point[0] + 1,
                        "end_line": node.end_point[0] + 1,
                    })

            elif func_text.endswith(".add_parser"):
                # subparsers.add_parser('deploy', ...)
                sub_name = self._extract_first_string_arg_python(args, source_bytes)
                if sub_name:
                    subcommands.append({
                        "name": sub_name,
                        "line": node.start_point[0] + 1,
                        "end_line": node.end_point[0] + 1,
                    })

        # Yield subcommands as CLI entities
        for sub in subcommands:
            yield {
                "name": sub["name"],
                "type": "cli_command",
                "filePath": file_path,
                "lineStart": sub["line"],
                "lineEnd": sub["end_line"],
                "signature": sub["name"],
                "parentName": None,
                "isExported": True,
                "isSupportingType": False,
                "parameters": [],
                "inheritanceChain": [],
            }

        # Yield the main parser's flags as a single CLI entity if no subcommands exist
        if flags and not subcommands:
            all_flags = " ".join(f["flag"] for f in flags)
            yield {
                "name": "main",
                "type": "cli_command",
                "filePath": file_path,
                "lineStart": flags[0]["line"],
                "lineEnd": flags[-1]["end_line"],
                "signature": all_flags,
                "parentName": None,
                "isExported": True,
                "isSupportingType": False,
                "parameters": [],
                "inheritanceChain": [],
            }

    # ==================== Cobra (Go) ====================

    def _extract_cobra(
        self, root, source_bytes: bytes, file_path: str
    ) -> Iterator[CodeEntityDict]:
        """
        Extract CLI commands from Go Cobra framework.
        Looks for &cobra.Command{ Use: "name", ... } struct literals.
        """
        for node in self._iter_nodes(root):
            # Look for composite_literal with type cobra.Command
            if node.type != "composite_literal":
                continue

            # The type is a qualified_type node (cobra.Command)
            type_text = ""
            for child in node.children:
                if child.type == "qualified_type":
                    type_text = self._get_node_text(child, source_bytes)
                    break

            if "cobra.Command" not in type_text:
                continue

            # Find the literal_value (the { ... } body)
            body = None
            for child in node.children:
                if child.type == "literal_value":
                    body = child
                    break

            if not body:
                continue

            cmd_name = None
            parent_name = None

            # Look for keyed_element nodes containing Use: "name"
            for element in body.children:
                if element.type != "keyed_element":
                    continue

                # Each keyed_element has literal_element children wrapping
                # the key (identifier) and value (interpreted_string_literal)
                key_text = None
                value_text = None

                for child in element.children:
                    if child.type == "literal_element":
                        # Could be either the key or the value
                        for sub in child.children:
                            if sub.type == "identifier":
                                key_text = self._get_node_text(sub, source_bytes)
                            elif sub.type == "interpreted_string_literal":
                                value_text = self._strip_quotes(
                                    self._get_node_text(sub, source_bytes)
                                )

                if not key_text or not value_text:
                    continue

                if key_text == "Use":
                    # Use: "deploy [flags]" -> name = "deploy"
                    cmd_name = value_text.split()[0] if " " in value_text else value_text

            if cmd_name:
                yield {
                    "name": cmd_name,
                    "type": "cli_command",
                    "filePath": file_path,
                    "lineStart": node.start_point[0] + 1,
                    "lineEnd": node.end_point[0] + 1,
                    "signature": cmd_name,
                    "parentName": parent_name,
                    "isExported": True,
                    "isSupportingType": False,
                    "parameters": [],
                    "inheritanceChain": [],
                }

    # ==================== Helper methods ====================

    def _extract_first_string_arg(self, args_node, source_bytes: bytes) -> str | None:
        """Extract the first string literal argument from a JS/TS arguments node."""
        for child in args_node.children:
            if child.type in ("string", "template_string"):
                return self._strip_quotes(self._get_node_text(child, source_bytes))
        return None

    def _extract_first_string_arg_python(self, args_node, source_bytes: bytes) -> str | None:
        """Extract the first string literal argument from a Python argument_list node."""
        for child in args_node.children:
            if child.type == "string":
                raw = self._get_node_text(child, source_bytes)
                return self._strip_quotes(raw)
        return None

    def _iter_nodes(self, root):
        """Iterate over all nodes in the AST (breadth-first)."""
        stack = [root]
        while stack:
            node = stack.pop()
            yield node
            for child in node.children:
                stack.append(child)

    # ==================== Main extract entry point ====================

    def extract(self, file_path: str, source_bytes: bytes) -> Iterator[CodeEntityDict]:
        """
        Parse a source file and yield CLI command entities.
        Detects framework usage via import patterns, then runs the appropriate
        sub-extractor. Yields nothing if no CLI framework is detected.
        """
        source_text = source_bytes.decode("utf-8", errors="replace")

        if file_path.endswith(JS_TS_EXTENSIONS):
            lang = "tsx" if file_path.endswith((".tsx", ".jsx")) else "typescript"
            parser = self._get_parser(lang)
            tree = parser.parse(source_bytes)
            root = tree.root_node

            # Check Commander.js
            if COMMANDER_IMPORT_RE.search(source_text):
                yield from self._extract_commander(root, source_bytes, file_path)

            # Check yargs
            if YARGS_IMPORT_RE.search(source_text):
                yield from self._extract_yargs(root, source_bytes, file_path)

        elif file_path.endswith(PYTHON_EXTENSIONS):
            parser = self._get_parser("python")
            tree = parser.parse(source_bytes)
            root = tree.root_node

            # Check Click
            if CLICK_IMPORT_RE.search(source_text):
                yield from self._extract_click(root, source_bytes, file_path)

            # Check argparse
            if ARGPARSE_IMPORT_RE.search(source_text):
                yield from self._extract_argparse(root, source_bytes, file_path)

        elif file_path.endswith(GO_EXTENSIONS):
            parser = self._get_parser("go")
            tree = parser.parse(source_bytes)
            root = tree.root_node

            # Check Cobra
            if COBRA_IMPORT_RE.search(source_text):
                yield from self._extract_cobra(root, source_bytes, file_path)
