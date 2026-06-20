from rich import print

"""
Code Entity Post-Processing — shared alias and re-export resolution.

This module contains logic that runs after raw entity extraction to:
  1. Alias merge: register renamed exports on the canonical entity's aliases[].
  2. Re-export merge: populate reExportedFrom[] on entities that are re-exported
     from a different package, including propagation to all class/type members.
"""

from app.scanner.package_resolver import get_package_uri


def _resolve_source_module(specifier: str, language: str | None) -> str:
    """
    Resolve a raw module specifier string to a canonical package URI.

    - JS/TS bare specifiers may have sub-paths that need stripping:
        '@langchain/core/messages'  -> '@langchain/core'
        'langchain/utils'           -> 'langchain'
    - For all other languages the specifier is already the package URI.
    - Relative specifiers (starting with '.') are returned unchanged so the
      caller can detect them and keep the current package.
    """
    if language in ("typescript", "javascript"):
        # Scoped packages: @scope/name/sub -> @scope/name
        if specifier.startswith("@"):
            parts = specifier.split("/")
            return "/".join(parts[:2]) if len(parts) > 2 else specifier
        # Plain packages: name/sub -> name (skip relative paths)
        if "/" in specifier and not specifier.startswith("."):
            return specifier.split("/")[0]
    return specifier


def _is_package_uri_match(ent_pkg: str | None, ref_pkg: str | None, lang: str | None, name = None) -> bool:
    """
    Check whether two package URI strings refer to the same package.

    Handles fuzzy prefix matching across '/' and '.' separators so that,
    e.g., 'langchain_core' matches 'langchain_core.messages'.
    """
    if not ent_pkg or not ref_pkg:
        return False

    def get_segments(pkg: str) -> list[str]:
        p = pkg.lower()
        for char in ("/", "."):
            p = p.replace(char, " ")
        return [s for s in p.split() if s]

    ent_segs = get_segments(ent_pkg)
    ref_segs = get_segments(ref_pkg)
    if not ent_segs or not ref_segs:
        return False
    
    if lang == 'python':
        # if ent_pkg == 'prebuilt':
        #     print(lang, ent_segs, ref_segs)
        if any(pkg in ref_segs for pkg in ent_segs):
            # print('reached', lang, ent_segs, ref_segs)
            return True
    # Either package is a prefix of the other
    if len(ent_segs) <= len(ref_segs):
        if ref_segs[: len(ent_segs)] == ent_segs:
            return True
    if len(ref_segs) <= len(ent_segs):
        if ent_segs[: len(ref_segs)] == ref_segs:
            return True
    return False


def process_aliases_and_reexports(
    alias_records: list[dict],
    entities: list[dict],
    package_map: dict,
) -> list[dict]:
    """
    Resolve alias chains and re-export annotations on a flat list of entities.

    Args:
        alias_records: Records whose 'type' == 'alias', as yielded by extractors.
        entities: All non-alias code entity records for the same repository.
        package_map: Mapping used by get_package_uri() to resolve file paths to
                     package URIs.

    Returns:
        The mutated `entities` list (alias records are not included).

    What this does
    --------------
    Part 1 — Alias merge:
        For each non-wildcard alias (e.g. `export { Foo as Bar }`), walk the
        alias chain until the canonical defining entity is found and append the
        alias name to its `aliases[]` field.

    Part 2 — Re-export merge:
        For each alias that carries a `sourceModule`, annotate the target entity
        with the re-exporting package URI in `reExportedFrom[]`.

        For **named** re-exports, also propagate the re-exporting package to all
        member entities (methods, properties, accessors, constants) whose
        `parentName` matches the target and belong to the same package.  This
        ensures references like `reexported_pkg.ClassName.memberName` are
        resolved correctly.

        Wildcard re-exports already cover all entities in the source package, so
        no additional member propagation is needed there.
    """
    if not alias_records or not entities:
        return entities

    # ------------------------------------------------------------------
    # Build fast-lookup indexes
    # ------------------------------------------------------------------

    # (name, language) -> list of entities — for resolving re-export targets
    entity_by_name_lang: dict[tuple[str, str], list[dict]] = {}
    for ent in entities:
        lang = ent.get("language")
        entity_by_name_lang.setdefault((ent["name"], lang), []).append(ent)

    # (parentName, packageURI, language) -> list of member entities
    # Using packageURI in the key guarantees that we only propagate to members
    # that belong to the same package as their parent, even when identical class
    # names exist across different packages.
    members_by_parent_pkg_lang: dict[tuple[str, str, str], list[dict]] = {}
    for ent in entities:
        parent = ent.get("parentName")
        if not parent:
            continue
        pkg = ent.get("packageURI") or ""
        lang = ent.get("language")
        members_by_parent_pkg_lang.setdefault((parent, pkg, lang), []).append(ent)

    # (alias_name, packageURI, language) -> originalName — for alias chain resolution
    alias_graph: dict[tuple[str, str, str], str] = {}
    for alias in alias_records:
        lang = alias.get("language")
        pkg = get_package_uri(alias.get("filePath", ""), package_map) or ""
        alias_graph[(alias["name"], pkg, lang)] = alias["originalName"]

    # ------------------------------------------------------------------
    # Helper: propagate a re-exporting package to a parent entity and all
    # of its directly nested members.
    # ------------------------------------------------------------------
    def _propagate_re_export(parent_ent: dict, re_exporting_pkg: str) -> None:
        """Append re_exporting_pkg to parent_ent and all its member entities."""
        # Annotate the parent itself
        if re_exporting_pkg not in parent_ent.get("reExportedFrom", []):
            parent_ent.setdefault("reExportedFrom", []).append(re_exporting_pkg)

        # Propagate to all members sharing the same (parentName, packageURI, language)
        parent_name = parent_ent["name"]
        parent_pkg = parent_ent.get("packageURI") or ""
        parent_lang = parent_ent.get("language")
        for member in members_by_parent_pkg_lang.get(
            (parent_name, parent_pkg, parent_lang), []
        ):
            if re_exporting_pkg not in member.get("reExportedFrom", []):
                member.setdefault("reExportedFrom", []).append(re_exporting_pkg)

    # ------------------------------------------------------------------
    # Process each alias record
    # ------------------------------------------------------------------
    for alias in alias_records:
        lang = alias.get("language")
        alias_name = alias["name"]
        original_name = alias["originalName"]
        source_module = alias.get("sourceModule")  # None for local aliases

        # --- Part 1: Alias merge (alias_name -> entity.aliases[]) ---
        # Skip wildcard re-exports (name='*') — they have no alias to register
        if alias_name != original_name and alias_name != "*":
            alias_pkg = get_package_uri(alias.get("filePath", ""), package_map) or ""
            # Chain-resolve originalName to the real defining entity in the same package
            current = original_name
            for _ in range(10):
                has_entity = any(
                    _is_package_uri_match(ent.get("packageURI"), alias_pkg, lang)
                    for ent in entity_by_name_lang.get((current, lang), [])
                )
                if (current, alias_pkg, lang) in alias_graph and not has_entity:
                    current = alias_graph[(current, alias_pkg, lang)]
                else:
                    break
            target = None
            for ent in entity_by_name_lang.get((current, lang), []):
                if _is_package_uri_match(ent.get("packageURI"), alias_pkg, lang):
                    target = ent
                    break
            if target and target.get("type") in ("class", "function"):
                if alias_name not in target.get("aliases", []):
                    target.setdefault("aliases", []).append(alias_name)

        # --- Part 2: Re-export merge (sourceModule -> entity.reExportedFrom[]) ---
        if source_module:
            # Determine the package URI of the file doing the re-exporting
            re_exporting_pkg = get_package_uri(alias.get("filePath", ""), package_map)
            if not re_exporting_pkg:
                continue

            # Resolve the raw module specifier to a canonical package URI
            src_pkg = _resolve_source_module(source_module, lang)

            # Relative/local imports stay in the same package
            target_pkg = re_exporting_pkg if src_pkg.startswith(".") else src_pkg
            
            if alias_name == "*":
                # Wildcard re-export: annotate ALL entities from the source package.
                # Members are already covered because every member entity will be
                # iterated here independently.
                for ent in entities:
                    if (
                        ent.get("language") == lang
                        and _is_package_uri_match(ent.get("packageURI"), target_pkg, lang, original_name)
                        and re_exporting_pkg != ent.get("packageURI")
                    ):
                        if re_exporting_pkg not in ent.get("reExportedFrom", []):
                            ent.setdefault("reExportedFrom", []).append(re_exporting_pkg)
            else:
                # if alias.get('name') == 'BaseMessage' and lang == 'python':
                #     print("Reexport:", ent.get("packageURI"), target_pkg, re_exporting_pkg, lang)
                # Named re-export: find the parent entity by its canonical name.
                target = None
                for ent in entity_by_name_lang.get((original_name, lang), []):
                    if ent.get("type") in ("class", "function", 'interface', 'type') and _is_package_uri_match(ent.get("packageURI"), target_pkg, lang, original_name):
                        
                        target = ent
                        # if alias.get('name') == 'ToolRuntime' and lang == 'python':
                        #     print(target, re_exporting_pkg, target.get("packageURI"))
                        break

                if target and re_exporting_pkg != target.get("packageURI"):
                    # Propagate to the parent and all its members in the same package
                    _propagate_re_export(target, re_exporting_pkg)

                    # If the export was also renamed, register the alias on the parent
                    if alias_name != original_name:
                        if alias_name not in target.get("aliases", []):
                            target.setdefault("aliases", []).append(alias_name)

    return entities
