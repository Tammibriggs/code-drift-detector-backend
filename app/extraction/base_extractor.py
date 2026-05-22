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
        - associatedType (str | None): Return type, class name, or initialized class
        """
        ...
