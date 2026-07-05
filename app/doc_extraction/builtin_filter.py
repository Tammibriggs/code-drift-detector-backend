"""
Built-in Reference Filter for Doc Extraction.

Filters out references to language built-ins, standard library names, and
framework-specific built-in functions BEFORE variable resolution runs.
This prevents built-ins from polluting variable resolution, context building,
and downstream reconciliation, and avoids the cost of candidate finding for
terms that will never match a project entity.

Strategy per extraction source:
  - code_block:   Use codeBlockLanguage + codeBlockTags for precise scoped lookup.
  - inline_code:  Use pageLanguages (languages present on the page) which is
                  populated by extract_page_languages() in post_processing.py.
                  Falls back to language-agnostic built-ins if pageLanguages
                  is not yet available (pre-annotation stage).
"""

import re
from typing import List, Dict, Any, Optional


# ---------------------------------------------------------------------------
# Standard library names — per language
# These are language built-in globals, types, and common stdlib names that
# are almost never project entities.
# NOTE: javascript and typescript are unified under "typescript" because the
#       extractor coerces both to "typescript" in codeBlockLanguage.
# ---------------------------------------------------------------------------

STDLIB_NAMES: Dict[str, set] = {
    "typescript": {
        # Built-in globals
        "console", "Promise", "Array", "Map", "Set", "WeakMap", "WeakSet",
        "Object", "String", "Number", "Boolean", "Symbol", "BigInt",
        "JSON", "Math", "Date", "RegExp", "Error", "TypeError",
        "RangeError", "SyntaxError", "ReferenceError", "URIError",
        "Function", "Proxy", "Reflect", "Intl",
        # Common built-in functions
        "parseInt", "parseFloat", "isNaN", "isFinite",
        "setTimeout", "setInterval", "clearTimeout", "clearInterval",
        "fetch", "Request", "Response", "Headers", "URL", "URLSearchParams",
        "Buffer", "process", "require", "module", "exports",
        "window", "localStorage", "sessionStorage",
        # TypeScript utility types
        "Partial", "Required", "Readonly", "Record", "Pick", "Omit",
        "Exclude", "Extract", "NonNullable", "ReturnType", "InstanceType",
        "Parameters", "ConstructorParameters", "Awaited",
        # Common Node.js modules
        "EventEmitter", "Stream", "Readable", "Writable", "Transform",
    },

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

# javascript is unified with typescript (the extractor coerces both to "typescript")
STDLIB_NAMES["javascript"] = STDLIB_NAMES["typescript"]


# ---------------------------------------------------------------------------
# Framework-specific built-in callables / reactivity primitives
# Keyed by the framework name as it appears in codeBlockTags.
# ---------------------------------------------------------------------------

FRAMEWORK_BUILTINS: Dict[str, set] = {
    "vue": {
        # Composition API
        "computed", "ref", "reactive", "readonly", "shallowRef", "shallowReactive",
        "shallowReadonly", "triggerRef", "customRef", "toRef", "toRefs", "toRaw",
        "markRaw", "isRef", "isProxy", "isReactive", "isReadonly", "unref",
        # Lifecycle hooks
        "onMounted", "onUnmounted", "onBeforeMount", "onBeforeUnmount",
        "onUpdated", "onBeforeUpdate", "onActivated", "onDeactivated",
        "onErrorCaptured", "onRenderTracked", "onRenderTriggered",
        # Watchers
        "watch", "watchEffect", "watchPostEffect", "watchSyncEffect",
        # Dependency injection
        "provide", "inject",
        # SFC helpers
        "defineProps", "defineEmits", "defineExpose", "defineModel",
        "defineOptions", "defineSlots", "withDefaults", "useAttrs", "useSlots",
        # App / lifecycle
        "createApp", "defineComponent", "defineAsyncComponent",
        "nextTick", "resolveComponent", "resolveDirective",
        "withDirectives", "withModifiers",
        # Router (vue-router is commonly paired)
        "useRoute", "useRouter",
    },

    "svelte": {
        # Svelte 5 runes
        "$state", "$derived", "$effect", "$props", "$bindable",
        "$inspect", "$host",
        # Svelte 4 stores / lifecycle
        "onMount", "onDestroy", "beforeUpdate", "afterUpdate",
        "tick", "setContext", "getContext", "hasContext", "getAllContexts",
        "createEventDispatcher",
        # Svelte store helpers (writable, readable, derived)
        "writable", "readable", "derived", "get",
    },

    "react": {
        # Hooks
        "useState", "useEffect", "useCallback", "useMemo", "useRef",
        "useReducer", "useContext", "useLayoutEffect", "useImperativeHandle",
        "useDebugValue", "useDeferredValue", "useTransition", "useId",
        "useSyncExternalStore", "useInsertionEffect", "useActionState",
        "useOptimistic", "useFormStatus",
        # React core
        "createElement", "createContext", "createRef", "createPortal",
        "forwardRef", "memo", "lazy", "startTransition", "act",
        "cloneElement", "isValidElement", "Children",
        # Common JSX helpers / components
        "Suspense", "Fragment", "StrictMode", "Profiler",
    },

    "next": {
        # App router hooks / functions
        "useRouter", "useSearchParams", "usePathname", "useParams",
        "useSelectedLayoutSegment", "useSelectedLayoutSegments",
        "notFound", "redirect", "permanentRedirect",
        "revalidatePath", "revalidateTag", "unstable_cache",
        "cookies", "headers", "after",
        # next/link / image / font are components, not functions
        # Server actions / data fetching
        "generateStaticParams", "generateMetadata",
        "fetch",
    },
    "nextjs": set(),   # Will be merged with "next"

    "angular": {
        # Signals API (Angular 16+)
        "signal", "computed", "effect", "toSignal", "toObservable",
        "input", "output", "model",
        # DI / core
        "inject", "runInInjectionContext",
        "Component", "Directive", "Pipe", "Injectable",
        "NgModule", "Input", "Output", "HostListener",
        "EventEmitter", "ElementRef", "ViewChild", "ContentChild",
        "ChangeDetectorRef", "ApplicationRef",
        # Lifecycle
        "OnInit", "OnDestroy", "OnChanges", "AfterViewInit",
        "AfterContentInit", "DoCheck",
    },
}

# nextjs is an alias for next
FRAMEWORK_BUILTINS["nextjs"] = FRAMEWORK_BUILTINS["next"]


# ---------------------------------------------------------------------------
# Built-in prototype / instance methods
# These are filtered when they appear as chain children (have a parent)
# because they are almost always array/object/promise built-ins, not project methods.
# When they appear standalone as root refs they are NOT filtered, because a
# project could define its own `find()` or `map()` function.
# ---------------------------------------------------------------------------

JS_BUILTIN_METHODS: set = {
    # Array.prototype
    "find", "findIndex", "findLast", "findLastIndex",
    "map", "filter", "reduce", "reduceRight", "forEach",
    "some", "every", "includes", "indexOf", "lastIndexOf",
    "flat", "flatMap", "slice", "splice", "join",
    "push", "pop", "shift", "unshift", "concat",
    "sort", "reverse", "fill", "copyWithin",
    "keys", "entries", "at",
    # Object / Array static helpers
    "assign", "defineProperty", "freeze", "keys",
     "entries", "fromEntries", "from", "of", "isArray",
    # Promise.prototype / static
    "then", "catch", "finally",
    "all", "allSettled", "any", "race", "resolve", "reject",
    # String.prototype
    "split", "trim", "trimStart", "trimEnd",
    "startsWith", "endsWith", "includes",
    "replace", "replaceAll", "match", "matchAll",
    "padStart", "padEnd", "repeat", "charAt", "charCodeAt",
    "substring", "slice", "toUpperCase", "toLowerCase",
    # Common generic methods that are always built-in as chain children
    "toString", "valueOf", "hasOwnProperty", "toJSON",
    "toFixed", "toPrecision", "toLocaleString", "bind",
}

PYTHON_BUILTIN_METHODS: set = {
    # list methods
    "append", "extend", "insert", "remove", "pop", "clear",
    "index", "count", "sort", "reverse", "copy",
    # dict methods
    "get", "items", "keys", "values", "update", "setdefault",
    "pop", "popitem",
    # str methods
    "join", "split", "strip", "lstrip", "rstrip",
    "replace", "format", "encode", "decode",
    "startswith", "endswith", "upper", "lower", "capitalize",
    "find", "index", "count",
    # set methods
    "add", "discard", "union", "intersection", "difference",
    # common
    "close", "read", "write", "flush",
}


# ---------------------------------------------------------------------------
# Language-agnostic conservative set for inline terms whose page has NO
# detected languages at all (rare, but defensive).
# Only names that are built-in in virtually every supported language and
# are essentially never project entity names.
# ---------------------------------------------------------------------------

LANGUAGE_AGNOSTIC_BUILTINS: set = {
    "console", "print", "println", "puts",
    "typeof", "instanceof",
    "import", "require", "exports", "module",
}


# Override-hint phrases: if the surrounding text contains any of these as whole words
# (or whole phrases), the name might be a project wrapper — don't filter.
# Using word-boundary regex to avoid substring false-positives (e.g. "our " inside "your ").
_OVERRIDE_HINTS: tuple = (
    r"\bextends\b",
    r"\bimplements\b",
    r"\bwraps\b",
    r"\boverrides\b",
    r"\bcustom\b",
    r"\bour\b",
    r"the sdk",
    r"the client",
    r"we provide",
    r"this library",
)
# Pre-compile all patterns for performance
_OVERRIDE_HINT_RES = tuple(re.compile(p) for p in _OVERRIDE_HINTS)


# ---------------------------------------------------------------------------
# Pre-built lookup structures for O(1) checks
# ---------------------------------------------------------------------------

def _build_combined_set(langs: List[str]) -> set:
    """Return a unified stdlib set for a list of language names."""
    combined: set = set()
    for lang in langs:
        combined.update(STDLIB_NAMES.get(lang, set()))
    return combined


def _build_framework_set(tags: List[str]) -> set:
    """Return a unified framework-builtin set for a list of code block tags."""
    combined: set = set()
    for tag in tags:
        combined.update(FRAMEWORK_BUILTINS.get(tag.lower(), set()))
    return combined

def _build_method_set(langs: List[str]) -> set:
    """Return a unified framework-builtin set for a list of code block tags."""
    combined: set = set()
    methods = {
        "typescript": JS_BUILTIN_METHODS,
        "python": PYTHON_BUILTIN_METHODS,
    }
    for lang in langs:
        combined.update(methods.get(lang.lower(), set()))
    return combined

# ---------------------------------------------------------------------------
# Core predicate
# ---------------------------------------------------------------------------

def _is_name_builtin(name: str, ref: Dict[str, Any]) -> bool:
    """Helper to check if a specific name is a built-in under the reference context."""
    if not name:
        return False

    base_name = name.strip()
    paren_idx = base_name.find("(")
    if paren_idx != -1:
        base_name = base_name[:paren_idx].strip()

    if not base_name:
        return False

    source = ref.get("extractionSource") or ""

    if source == "code_block":
        # Framework built-ins
        tags = ref.get("codeBlockTags") or []
        if tags:
            fw_set = _build_framework_set(tags)
            if base_name in fw_set:
                return True

        # Stdlib
        lang = ref.get("codeBlockLanguage") or ""
        if lang:
            stdlib_set = _build_combined_set([lang])
            if base_name in stdlib_set:
                return True

    elif source == "inline_code":
        # Scoped check using page languages
        page_langs = ref.get("pageLanguages") or []
        if page_langs:
            stdlib_set = _build_combined_set(page_langs)
            if base_name in stdlib_set:
                return True

        # Fallback
        if base_name in LANGUAGE_AGNOSTIC_BUILTINS:
            return True

    return False


def is_builtin_reference(ref: Dict[str, Any], parent_to_ref : Dict[str, str] = None) -> bool:
    """
    Return True if the given DocRefDict refers to a language or framework built-in
    and should be excluded from further processing.

    Decision logic:
    1. Extract the base name (strip call args).
    2. Check if the reference itself or its firstSegment is identified as a built-in.
       Checking firstSegment ensures that child references of a built-in (like console.log
       or Math.max) are correctly filtered out as well.
    3. If the reference is a chain child (has a parent), also check if it is a built-in
       JS or Python prototype method (like array.find).
    """
    raw_text: str = ref.get("rawText", "")
    if not raw_text:
        return False

    base_name = raw_text.strip()
    paren_idx = base_name.find("(")
    if paren_idx != -1:
        base_name = base_name[:paren_idx].strip()

    if not base_name:
        return False

    is_variable_resolved = ref.get('isVariableResolved')
    surrounding: str = ref.get("surroundingText") or ""
    has_parent: bool = ref.get("parent") is not None

    matched = False

    # Check if either the name itself or the first segment of the chain is a built-in
    if _is_name_builtin(base_name, ref):
        matched = True
    else:
        first_seg = ref.get("firstSegment")
        if first_seg:
            # Strip parens/args from first segment if present
            base_first = first_seg.strip()
            p_idx = base_first.find("(")
            if p_idx != -1:
                base_first = base_first[:p_idx].strip()
            if base_first and _is_name_builtin(base_first, ref):
                matched = True

    # Check chain-child prototype methods
    if not matched and has_parent:
        source = ref.get("extractionSource") or ""
        if source == "code_block":
            lang = ref.get("codeBlockLanguage") or ""
            if lang in ("typescript", "javascript"):
                if base_name in JS_BUILTIN_METHODS:
                    matched = True
            elif lang == "python":
                if base_name in PYTHON_BUILTIN_METHODS:
                    matched = True
    
    if is_variable_resolved:
        page_langs = ref.get("pageLanguages") or []
        method_set = _build_method_set(page_langs)
        # print(base_name in method_set)
        if base_name in method_set:
            if parent_to_ref:
                child = parent_to_ref.get(ref.get("_id"))
                if child:
                    child['parent'] = ref['parent']
                    child['context']['immediate'].insert(0, ref['parent'])
            matched = True


    if not matched:
        return False

    # --- Override check: surrounding text may indicate a project wrapper ---
    if surrounding:
        lower_ctx = surrounding.lower()
        for hint in _OVERRIDE_HINTS:
            if hint in lower_ctx:
                return False  # Keep it, likely project override

    return True


# ---------------------------------------------------------------------------
# Batch filter
# ---------------------------------------------------------------------------

def filter_builtin_references(all_refs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Remove all doc references that are identified as language/framework built-ins.
    Called in extract_doc_references() immediately before the variable resolution pass.

    Returns a new filtered list; the original list is not modified.
    """
    # Build a quick id -> ref lookup for language/framework filtering below
    parent_to_ref = {r["parent"]: r for r in all_refs if r["parent"]}

    filtered = [ref for ref in all_refs if not is_builtin_reference(ref, parent_to_ref)]
    removed_count = len(all_refs) - len(filtered)
    if removed_count:
        import logging
        logging.getLogger(__name__).debug(
            "builtin_filter: removed %d built-in reference(s) from %d total",
            removed_count, len(all_refs),
        )
    return filtered
