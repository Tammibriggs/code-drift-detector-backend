"""
Candidate finder for the reconciliation engine.
Uses two-stage matching to find potential CodeEntity candidates for each doc term:
1. Aho-Corasick exact match (O(n) automaton over all entity names)
2. Levenshtein fuzzy match (for naming convention drift / typos)
"""

import re
from dataclasses import dataclass, field
from ahocorasick_rs import AhoCorasick, MatchKind
from rapidfuzz.distance import Levenshtein


# Maximum edit distance for fuzzy matching
MAX_LEVENSHTEIN_DISTANCE = 2

# Minimum term length for fuzzy matching (very short terms produce too many false matches)
MIN_FUZZY_TERM_LENGTH = 4


@dataclass
class Candidate:
    """A CodeEntity candidate for a given doc term."""
    entity_id: str           # MongoDB ObjectId as string
    name: str                # Entity name (e.g., "executeMethod")
    entity_type: str         # Entity type (e.g., "method", "class")
    parent_name: str | None  # Parent class/type name (e.g., "HttpClient")
    file_path: str           # File where the entity is defined
    parameters: list[dict]   # Entity parameter list
    inheritance_chain: list[str]  # Direct parents
    signature: str           # Full signature
    language: str            # The language of the code entity
    package_uri: str | None  # The package URI of the entity
    line_start: int | None = None
    line_end: int | None = None
    match_type: str = "exact"  # "exact" or "fuzzy"
    edit_distance: int = 0     # 0 for exact, >0 for fuzzy


def _normalize_name(name: str) -> str:
    """
    Normalize a name for case-insensitive comparison.
    Converts camelCase/PascalCase to lowercase, strips underscores.
    E.g., "getUserSettings" → "getusersettings"
         "get_user_settings" → "getusersettings"
    """
    # Remove underscores and convert to lowercase
    return re.sub(r"[_\-]", "", name).lower()


def _extract_base_name(raw_text: str) -> str:
    """
    Extract the base identifier name from a doc reference rawText.
    - "client.users.list()" → "list"
    - "getUserSettings(userId)" → "getUserSettings"
    - "DefaultHttpClient" → "DefaultHttpClient"
    - "GET /api/v1/users" → "/api/v1/users"
    """
    text = raw_text.strip()

    # Strip parentheses and their contents
    paren_idx = text.find("(")
    if paren_idx != -1:
        text = text[:paren_idx].strip()

    # Take the last segment after dots
    if "." in text:
        text = text.rsplit(".", 1)[-1]

    return text.strip()


def _extract_qualifier(raw_text: str) -> str | None:
    """
    Extract the qualifier (parent) from a qualified reference.
    - "client.users.list()" → "users"
    - "HttpClient.executeMethod()" → "HttpClient"
    - "list()" → None
    """
    text = raw_text.strip()

    # Strip parentheses
    paren_idx = text.find("(")
    if paren_idx != -1:
        text = text[:paren_idx].strip()

    parts = text.split(".")
    if len(parts) >= 2:
        return parts[-2]

    return None


class CandidateFinder:
    """
    Finds candidate CodeEntities that may match a given doc reference term.
    Built once per reconciliation run with all entities from the repository.
    """

    def __init__(self, entities: list[dict]):
        """
        Initialize with a list of CodeEntity dicts (from MongoDB).
        Builds the Aho-Corasick automaton for fast exact matching.
        """
        self._entities = entities

        # Build name → entity mapping (multiple entities can share a name)
        self._name_to_entities: dict[str, list[dict]] = {}
        for entity in entities:
            name = entity["name"]
            if name not in self._name_to_entities:
                self._name_to_entities[name] = []
            self._name_to_entities[name].append(entity)

        # Build alias → entity mapping for alias-aware lookups
        self._alias_to_entities: dict[str, list[dict]] = {}
        for entity in entities:
            for alias in entity.get("aliases", []):
                if alias not in self._alias_to_entities:
                    self._alias_to_entities[alias] = []
                self._alias_to_entities[alias].append(entity)

        # Build normalized name → original names mapping for fuzzy matching
        self._normalized_to_names: dict[str, set[str]] = {}
        for name in self._name_to_entities:
            norm = _normalize_name(name)
            if norm not in self._normalized_to_names:
                self._normalized_to_names[norm] = set()
            self._normalized_to_names[norm].add(name)
        # Also index alias names for case-insensitive matching
        for alias in self._alias_to_entities:
            norm = _normalize_name(alias)
            if norm not in self._normalized_to_names:
                self._normalized_to_names[norm] = set()
            self._normalized_to_names[norm].add(alias)

        # Build Aho-Corasick automaton over all entity names
        all_names = list(self._name_to_entities.keys())
        if all_names:
            self._automaton = AhoCorasick(all_names, matchkind=MatchKind.Standard)
        else:
            self._automaton = None

        # Pre-compute normalized names for fuzzy matching
        self._all_normalized = list(self._normalized_to_names.keys())
        self._candidate_cache = {}

    def find_candidates(self, raw_text: str, code_block_language: str | None = None, package_uris: list[str] | None = None, page_languages: list[str] | None = None) -> list[Candidate]:
        """
        Find all candidate entities for a given doc reference term.
        Returns a list of Candidate objects sorted by match quality.
        """
        base_name = _extract_base_name(raw_text)

        # Cache lookup
        package_uris_key = tuple(sorted(package_uris)) if package_uris else None
        page_languages_key = tuple(sorted(page_languages)) if page_languages else None
        cache_key = (base_name, code_block_language, package_uris_key, page_languages_key)

        if cache_key in self._candidate_cache:
            return list(self._candidate_cache[cache_key])

        qualifier = _extract_qualifier(raw_text)

        if not base_name:
            return []

        candidates: list[Candidate] = []
        seen_ids: set[str] = set()

        def _is_language_match(entity_lang: str) -> bool:
            if code_block_language:
                return entity_lang.lower() == code_block_language.lower()
            if page_languages:
                return entity_lang.lower() in (l.lower() for l in page_languages)
            return True

        def _is_package_match(entity_package: str | None, re_exported_from: list[str] | None = None) -> bool:
            # If no packageURIs on the ref, allow any entity
            if not package_uris:
                return True
            # Match if the entity's primary packageURI is a substring of any ref packageURI
            if entity_package and any(entity_package in uri for uri in package_uris):
                return True
            # Also match if any reExportedFrom entry is a substring of any ref packageURI.
            # This allows e.g. `from "langchain"` to match an entity defined in `@langchain/core`
            # that was re-exported by the `langchain` package.
            if re_exported_from:
                if any(pkg and any(pkg in uri for uri in package_uris) for pkg in re_exported_from):
                    return True
            return False

        # --- Stage 1: Exact match (by entity name, then by alias name) ---
        exact_entities = self._name_to_entities.get(base_name, [])
        for entity in exact_entities:
            if not _is_language_match(entity.get("language", "")) or not _is_package_match(
                entity.get("packageURI"), entity.get("reExportedFrom")
            ):
                continue
            eid = str(entity["_id"])
            if eid not in seen_ids:
                seen_ids.add(eid)
                candidates.append(self._make_candidate(entity, "exact", 0))

        # Also check alias names for exact match
        alias_entities = self._alias_to_entities.get(base_name, [])
        for entity in alias_entities:
            if not _is_language_match(entity.get("language", "")) or not _is_package_match(
                entity.get("packageURI"), entity.get("reExportedFrom")
            ):
                continue
            eid = str(entity["_id"])
            if eid not in seen_ids:
                seen_ids.add(eid)
                candidates.append(self._make_candidate(entity, "exact", 0))

        # # --- Stage 2: Case-insensitive exact match ---
        # if not candidates:
        #     norm = _normalize_name(base_name)
        #     matching_names = self._normalized_to_names.get(norm, set())
        #     for name in matching_names:
        #         if name == base_name:
        #             continue  # Already checked in Stage 1
        #         # Look up by entity name
        #         for entity in self._name_to_entities.get(name, []):
        #             if not _is_language_match(entity.get("language", "")):
        #                 continue
        #             eid = str(entity["_id"])
        #             if eid not in seen_ids:
        #                 seen_ids.add(eid)
        #                 candidates.append(self._make_candidate(entity, "exact", 0))
        #         # Also look up by alias name
        #         for entity in self._alias_to_entities.get(name, []):
        #             if not _is_language_match(entity.get("language", "")):
        #                 continue
        #             eid = str(entity["_id"])
        #             if eid not in seen_ids:
        #                 seen_ids.add(eid)
        #                 candidates.append(self._make_candidate(entity, "exact", 0))

        # # --- Stage 3: Fuzzy match (only if exact match found 0 candidates) ---
        # if not candidates and len(base_name) >= MIN_FUZZY_TERM_LENGTH:
        #     norm_term = _normalize_name(base_name)
        #     for norm_name in self._all_normalized:
        #         dist = Levenshtein.distance(norm_term, norm_name)
        #         if 0 < dist <= MAX_LEVENSHTEIN_DISTANCE:
        #             original_names = self._normalized_to_names[norm_name]
        #             for name in original_names:
        #                 for entity in self._name_to_entities.get(name, []):
        #                     if not _is_language_match(entity.get("language", "")):
        #                         continue
        #                     eid = str(entity["_id"])
        #                     if eid not in seen_ids:
        #                         seen_ids.add(eid)
        #                         candidates.append(
        #                             self._make_candidate(entity, "fuzzy", dist)
        #                         )

        # # --- Pre-filter by qualifier if available ---
        # if qualifier and len(candidates) > 1:
        #     qualified = [
        #         c for c in candidates
        #         if c.parent_name and (
        #             c.parent_name == qualifier
        #             or _normalize_name(c.parent_name) == _normalize_name(qualifier)
        #             # Also match if qualifier is an alias of the parent entity
        #             or any(
        #                 qualifier in e.get("aliases", []) or _normalize_name(qualifier) in [_normalize_name(a) for a in e.get("aliases", [])]
        #                 for e in self._name_to_entities.get(c.parent_name, [])
        #             )
        #         )
        #     ]
        #     # Only narrow if the qualifier actually matched something
        #     if qualified:
        #         candidates = qualified

        # Sort: exact before fuzzy, then by edit distance
        candidates.sort(key=lambda c: (0 if c.match_type == "exact" else 1, c.edit_distance))

        self._candidate_cache[cache_key] = candidates
        return list(candidates)

    def _make_candidate(self, entity: dict, match_type: str, edit_distance: int) -> Candidate:
        """Create a Candidate from a MongoDB entity dict."""
        return Candidate(
            entity_id=str(entity["_id"]),
            name=entity["name"],
            entity_type=entity.get("type", ""),
            parent_name=entity.get("parentName"),
            file_path=entity.get("filePath", ""),
            parameters=entity.get("parameters", []),
            inheritance_chain=entity.get("inheritanceChain", []),
            signature=entity.get("signature", ""),
            language=entity.get("language", ""),
            package_uri=entity.get("packageURI"),
            line_start=entity.get("lineStart"),
            line_end=entity.get("lineEnd"),
            match_type=match_type,
            edit_distance=edit_distance,
        )
