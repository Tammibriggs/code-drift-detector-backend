"""
Abstract base class for all language/framework extractors.
Each extractor yields CodeEntity dicts from source file bytes.
"""

from abc import ABC, abstractmethod
from typing import Iterator
import re

# Defines what an extracted entity looks like before MongoDB insertion
CodeEntityDict = dict  # { name, type, filePath, lineStart, lineEnd, signature, parentName, isExported, isSupportingType, isOverloaded, parameters, inheritanceChain, aliases, reExportedFrom, packageURI, associatedType, [language populated by orchestrator] }
# type values: "function" | "method" | "class" | "interface" | "type" | "enum" | "property" | "constant" | "endpoint" | "cli_command" | "config_key" | "error_code" | "accessor"
# "property"  — a named field/property in an interface, object type body, or class body
# "constant"  — a named constant value in an enum (TS/Java) or Enum subclass (Python)
# isOverloaded — True when the function/method has overload signatures; only the concrete implementation (with a body) is extracted
# associatedType — list[str]: ordered list of named (non-primitive) type tokens extracted from the
#                  return type / field type annotation. Empty list when no meaningful type found.
#                  For overloaded functions/methods, types from ALL overload stubs are accumulated
#                  and deduplicated into the concrete implementation's list.

# Alias record emitted by extractors for re-exports and import aliases.
# Distinguished from entities by type == "alias".
# Fields:
#   name         — the local/new name (alias or re-exported name)
#   originalName — the entity's canonical name in the source package
#   filePath     — the file where this alias/re-export is declared
#   sourceModule — (optional) raw module specifier string when this record also signals a re-export
#                  (e.g. "@langchain/core/messages", "langchain_core", "example.com/internal/core")
#                  None/absent for purely local aliases (e.g. import { Foo as Bar } from "./utils")
#                  When present, the post-processor will add the re-exporting package URI to entity.reExportedFrom[]
AliasDict = dict  # { type: "alias", name, originalName, filePath, [sourceModule], [language populated by orchestrator] }


# ---------------------------------------------------------------------------
# Built-in type filter used by extract_associated_types().
# Names that appear here are excluded from associatedType lists even if they
# are capitalised, because they are framework/stdlib containers — not user
# code entities that the reconciler would ever need to resolve.
# ---------------------------------------------------------------------------
_BUILT_IN_TYPES_BY_LANG: dict[str, frozenset[str]] = {
    "typescript": frozenset({
        "Array", "Promise", "Object", "Function", "Error", "Symbol",
        "Map", "Set", "WeakMap", "WeakSet", "WeakRef",
        "Record", "Readonly", "Partial", "Required", "Pick", "Omit",
        "Exclude", "Extract", "ReturnType", "Parameters", "InstanceType",
        "ConstructorParameters", "NonNullable", "Awaited", "ThisType",
        "Date", "RegExp", "Math", "JSON", "URL", "URLSearchParams",
        "Response", "Request", "Headers", "FormData", "ReadableStream",
        "WritableStream", "TransformStream", "EventTarget", "Event",
        "CustomEvent", "AbortSignal", "AbortController",
        "Uint8Array", "Int8Array", "ArrayBuffer", "DataView", 
        "AsyncGenerator", "Generator",
    }),
    "python": frozenset({
        "Optional", "Union", "List", "Dict", "Tuple", "Set", "Type",
        "Callable", "Iterator", "Generator", "AsyncIterator",
        "AsyncGenerator", "Awaitable", "Coroutine", "Sequence",
        "Mapping", "MutableMapping", "MutableSequence", "Any", "Final",
        "ClassVar", "Literal", "TypeVar", "Generic", "Protocol",
        "TypedDict", "NamedTuple", "Annotated", "Self", "Never", 
        # built-in types / singletons that are capitalised
        "None", "True", "False",
        "Exception", "BaseException", "ValueError", "TypeError",
        "KeyError", "IndexError", "AttributeError", "RuntimeError",
        "StopIteration", "NotImplementedError", "OSError", "IOError",
        "NotImplemented", "Ellipsis",
    }),
    "java": frozenset({
        "String", "Integer", "Long", "Boolean", "Double", "Float",
        "Short", "Byte", "Character", "Number", "Class",
        "Enum", "Void", "List", "ArrayList", "LinkedList",
        "HashMap", "TreeMap", "LinkedHashMap", "HashSet",
        "TreeSet", "LinkedHashSet", "Collection", "Iterable",
        "Optional", "Stream", "Comparable", "Runnable",
        "Thread", "Throwable", "Exception", "RuntimeException",
        "StringBuilder", "StringBuffer",
    }),
    "go": frozenset({
        "Context", "Error",
    }),
}

# Shared types that are built-ins regardless of language — currently empty,
# but the slot exists for genuine cross-language names if they arise.
_BUILT_IN_TYPES_COMMON: frozenset[str] = frozenset()

# Aliases so call sites that use shorthand ("ts", "js") still resolve correctly.
_LANG_ALIASES: dict[str, str] = {
    "ts": "typescript",
    "js": "typescript",    # JS shares the same runtime type names
    "javascript": "typescript",
    "py": "python",
    "golang": "go",
}

def _builtins_for_lang(lang: str) -> frozenset[str]:
    """Return the union of common built-ins and the language-specific set."""
    key = _LANG_ALIASES.get(lang.lower(), lang.lower())
    lang_specific = _BUILT_IN_TYPES_BY_LANG.get(key, frozenset())
    return _BUILT_IN_TYPES_COMMON | lang_specific


def extract_associated_types(raw_type_str: str | None, lang: str) -> list[str]:
    """
    Extract an ordered, deduplicated list of named type tokens from a raw
    type annotation string (return type, field type, etc.).

    Strategy: scan for capitalised word tokens (PascalCase / $-prefixed),
    require at least 2 characters (filters single-letter generics T, K, V),
    then remove built-in/stdlib type names for the given language.

    Examples:
        "ThreadState<StateType>[]",   lang="typescript" → ["ThreadState", "StateType"]
        "Promise<AuthClient>",        lang="typescript" → ["AuthClient"]
        "string | MyType | null",     lang="typescript" → ["MyType"]
        "Optional[MyModel]",          lang="python"     → ["MyModel"]
        "List<MyEntity>",             lang="java"       → ["MyEntity"]
        "void",                       lang="go"         → []
        None,                         lang="python"     → []
    """
    if not raw_type_str:
        return []

    builtins = _builtins_for_lang(lang)

    # Match capitalised tokens of 2+ chars (excludes single-letter generics T, K, V)
    tokens = re.findall(r'\b[A-Z$][A-Za-z0-9_]+\b', raw_type_str)

    seen: set[str] = set()
    result: list[str] = []
    for token in tokens:
        if token not in builtins and token not in seen:
            seen.add(token)
            result.append(token)
    return result


class BaseExtractor(ABC):
    """Abstract base for all language/framework code entity extractors."""

    @abstractmethod
    def can_handle(self, file_path: str) -> bool:
        """Returns True if this extractor should process the given file path."""
        ...

    @staticmethod
    def _clean_signature(sig: str) -> str:
        """Collapse whitespace (including newlines) into single spaces."""
        return re.sub(r"\s+", " ", sig).strip()

    @abstractmethod
    def extract(self, file_path: str, source_bytes: bytes) -> Iterator[CodeEntityDict]:
        """
        Parse source code and yield CodeEntity dicts.

        Each dict must contain:
        - name (str): Entity name, e.g. "getUserSettings"
        - type (str): One of "function", "method", "class", "interface", "type", "enum",
                       "constant", "endpoint", "cli_command", "accessor"
        - filePath (str): Relative file path in the repo
        - lineStart (int | None): Starting line number (1-indexed)
        - lineEnd (int | None): Ending line number (1-indexed)
        - signature (str): Full signature string
        - parentName (str | None): Parent class name if this is a method
        - isExported (bool): Whether explicitly exported
        - isSupportingType (bool): True for interfaces/types/enums (not flagged as undocumented)
        - parameters (list[dict]): Ordered list of {name, type, defaultValue, isOptional}
        - inheritanceChain (list[str]): Direct parent classes/interfaces
        - associatedType (list[str]): Ordered list of named type tokens extracted from the
                                       return/field type. Empty list when not applicable.
                                       For overloaded entities, accumulated from all overload stubs.
        """
        ...
