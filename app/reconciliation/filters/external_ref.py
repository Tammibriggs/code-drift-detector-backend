"""
Filter 1: External Reference Filter.
Eliminates doc terms that match standard library / system names.
Uses per-language lists of built-in globals, types, and functions.
"""

from app.reconciliation.candidate_finder import Candidate


# --- Standard library names per language ---
# These are common names that appear in documentation but refer to the language's
# standard library, not the project's own code entities.

STDLIB_NAMES: dict[str, set[str]] = {
    "typescript": {
        # Built-in globals
        "console", "Promise", "Array", "Map", "Set", "WeakMap", "WeakSet",
        "Object", "String", "Number", "Boolean", "Symbol", "BigInt",
        "JSON", "Math", "Date", "RegExp", "Error", "TypeError",
        "RangeError", "SyntaxError", "ReferenceError", "URIError",
        "Function", "Proxy", "Reflect", "Intl", "import"
        # Common built-in methods
        "parseInt", "parseFloat", "isNaN", "isFinite",
        "setTimeout", "setInterval", "clearTimeout", "clearInterval",
        "fetch", "Request", "Response", "Headers", "URL", "URLSearchParams",
        "Buffer", "process", "require", "module", "exports", "__dirname", "__filename",
        # TypeScript utility types
        "Partial", "Required", "Readonly", "Record", "Pick", "Omit",
        "Exclude", "Extract", "NonNullable", "ReturnType", "InstanceType",
        "Parameters", "ConstructorParameters", "Awaited",
        # Common Node.js modules
        "EventEmitter", "Stream", "Readable", "Writable", "Transform",
    },
    "javascript": set(),  # Will be merged with typescript

    "python": {
        # Built-in functions
        "print", "len", "range", "enumerate", "zip", "map", "filter",
        "sorted", "reversed", "list", "dict", "set", "tuple", "frozenset",
        "str", "int", "float", "bool", "bytes", "bytearray",
        "type", "isinstance", "issubclass", "hasattr", "getattr", "setattr",
        "open", "input", "super", "property", "classmethod", "staticmethod",
        "abs", "min", "max", "sum", "round", "pow", "divmod",
        "id", "hash", "repr", "format", "vars", "dir",
        # Common standard library modules
        "os", "sys", "json", "re", "math", "datetime", "time",
        "collections", "itertools", "functools", "pathlib", "typing",
        "abc", "io", "copy", "logging", "unittest", "dataclasses",
        # Typing module types
        "Optional", "Union", "Any", "List", "Dict", "Set", "Tuple",
        "Callable", "Iterator", "Generator", "Sequence", "Mapping",
        "TypeVar", "Generic", "Protocol", "TypedDict", "Literal",
    },

    "go": {
        # Built-in types
        "string", "int", "int8", "int16", "int32", "int64",
        "uint", "uint8", "uint16", "uint32", "uint64",
        "float32", "float64", "complex64", "complex128",
        "bool", "byte", "rune", "error", "any",
        # Built-in functions
        "make", "new", "len", "cap", "append", "copy", "delete",
        "close", "panic", "recover", "print", "println",
        # Common standard library packages
        "fmt", "context", "sync", "http", "io", "os", "log",
        "strings", "strconv", "errors", "testing", "time",
        "json", "xml", "sql", "net", "crypto", "encoding",
        "Reader", "Writer", "Closer", "ReadWriter",
        "Context", "Mutex", "WaitGroup", "Once",
    },

    "java": {
        # Root namespaces
        "java", "javax",
        # java.lang.*
        "Object", "String", "Integer", "Long", "Double", "Float",
        "Boolean", "Byte", "Short", "Character", "Number",
        "System", "Runtime", "Thread", "Runnable",
        "Exception", "RuntimeException", "Error", "Throwable",
        "NullPointerException", "IllegalArgumentException",
        "ClassNotFoundException", "IOException",
        "StringBuilder", "StringBuffer", "Math",
        "Class", "ClassLoader", "Comparable", "Iterable",
        "Cloneable", "AutoCloseable",
        # java.util.*
        "List", "ArrayList", "LinkedList", "Map", "HashMap", "TreeMap",
        "Set", "HashSet", "TreeSet", "Queue", "Deque", "Stack",
        "Collections", "Arrays", "Optional", "Iterator",
        "Stream", "Collectors", "Function", "Predicate", "Consumer",
        "Supplier", "BiFunction", "CompletableFuture",
    },

    "ruby": {
        # Kernel methods
        "puts", "print", "p", "pp", "require", "require_relative",
        "raise", "fail", "catch", "throw", "loop", "sleep",
        "rand", "srand", "exit", "abort",
        # Built-in classes
        "Object", "String", "Integer", "Float", "Array", "Hash",
        "Symbol", "Regexp", "Range", "Proc", "Lambda", "Method",
        "File", "Dir", "IO", "Struct", "Comparable", "Enumerable",
        "Kernel", "Module", "Class", "BasicObject",
        "NilClass", "TrueClass", "FalseClass",
        "StandardError", "RuntimeError", "ArgumentError", "TypeError",
    },
}

# Merge JS with TS (TS is a superset)
STDLIB_NAMES["javascript"] = STDLIB_NAMES["typescript"]

# Build a combined set for language-agnostic checks
ALL_STDLIB_NAMES = set()
for names in STDLIB_NAMES.values():
    ALL_STDLIB_NAMES.update(names)


def is_stdlib_reference(
    raw_text: str,
    first_segment: str | None,
    surrounding_text: str | None,
    languages: set[str] | None,
) -> bool:
    """
    Core logic to determine if a term matches STDLIB names
    and is not wrapped/extended by the project wrapper context.
    Uses a scoped stdlib set built from the detected project languages.
    """
    base_name = raw_text.strip()
    paren_idx = base_name.find("(")
    if paren_idx != -1:
        base_name = base_name[:paren_idx].strip()

    # Build scoped stdlib set from detected project languages
    if languages:
        stdlib_set: set[str] = set()
        for lang in languages:
            stdlib_set.update(STDLIB_NAMES.get(lang, set()))
    else:
        # No languages detected — use empty set (no false positives)
        stdlib_set = set()

    # Match if either the base name or the tracked first segment is stdlib
    is_stdlib = (
        base_name in stdlib_set or 
        (first_segment and first_segment in stdlib_set)
    )

    if not is_stdlib:
        return False  # Not a stdlib name

    # The name matches a stdlib name. Check surrounding text for context:
    if surrounding_text:
        lower_context = surrounding_text.lower()
        # Indicators that the project overrides/wraps the stdlib name
        override_hints = [
            "extends", "implements", "wraps", "overrides",
            "custom", "our", "this", "the sdk", "the client",
            "we provide", "this library",
        ]
        for hint in override_hints:
            if hint in lower_context:
                return False  # Likely a project wrapper

    return True


def filter_external_references(
    candidates: list[Candidate],
    raw_text: str,
    probable_kind: str | None,
    surrounding_text: str | None,
    languages: set[str] | None = None,
    first_segment: str | None = None,
) -> list[Candidate] | None:
    """
    Filter 1: External Reference Filter.

    Checks if the doc term refers to a standard library name rather than
    a project entity. If so, returns None to signal that ALL candidates
    should be eliminated (the term is not a project reference).

    Returns:
    - None: term is a stdlib reference, eliminate all candidates
    - candidates list (unchanged): term is not stdlib, pass through
    """
    if is_stdlib_reference(raw_text, first_segment, surrounding_text, languages):
        return None
        
    return candidates
