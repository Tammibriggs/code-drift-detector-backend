"""
LLM Fallback Filter using Google GenAI (gemini-2.5-flash).

Exposes two checks:
1. llm_check_stdlib_sync / _async: Determines if a term is a standard library/built-in
   reference based on surrounding documentation context.
2. llm_disambiguate_sync / _async: Invoked when the previous filters couldn't narrow 
   candidates to a single winner. Uses the LLM to select the best candidate.
"""

from ahocorasick_rs import ahocorasick_rs
import logging
from app.config import settings
from app.reconciliation.candidate_finder import Candidate
import json
from rich import print
import asyncio
import json
import logging

try:
    from google import genai
    from google.genai import types
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

logger = logging.getLogger(__name__)

# Minimum candidates required to trigger LLM disambiguation fallback
MIN_CANDIDATES_FOR_LLM = 2

# Maximum candidates to send to the LLM (keeps prompt small)
MAX_CANDIDATES_FOR_LLM = 5

# --- Prompts ---

STDLIB_SYSTEM_PROMPT = """You are a code documentation analysis assistant for a project.
Your task is to determine whether a code-like term extracted from documentation refers to:
A) A built-in, standard library, language global, or native platform API (e.g., `console.log`, `process.env`, `Array.map`, `int`, `String`).
B) A specific class, method, or entity in the developer's project/SDK.

If the term is a standard library/system reference (A), respond with exactly the word: STDLIB
If the term is a project-specific entity (B), or you are unsure, respond with exactly the word: PROJECT"""

def _build_stdlib_prompt(raw_text: str, surrounding_text: str | None, languages: set[str] | None) -> str:
    lang_str = ", ".join(sorted(languages)) if languages else "unknown"
    parts = [
        f"Language context: {lang_str}",
        f"Documentation term: `{raw_text}`",
        "",
    ]
    if surrounding_text:
        parts.append(f"Surrounding documentation text:\n{surrounding_text}")
        parts.append("")
    parts.append("Is this a standard library/built-in type/function (STDLIB) or a project entity (PROJECT)?")
    return "\n".join(parts)


DISAMBIGUATION_SYSTEM_PROMPT = """You are a code documentation analysis assistant.
Your task is to determine which code entity a documentation reference is referring to.
You will be given:
1. A documentation term (code-like text from a doc page)
2. The surrounding text context from the documentation
3. A list of candidate code entities that share the same or similar name

Respond with ONLY the index (0-based) of the best matching candidate, or -1 if none match.
Do NOT include any explanation — just the number."""

def _build_disambiguation_prompt(
    raw_text: str,
    surrounding_text: str | None,
    candidates: list[Candidate],
) -> str:
    """Build the user prompt for the LLM disambiguation call."""
    prompt_parts = [
        f"Documentation term: `{raw_text}`",
        "",
    ]
    if surrounding_text:
        prompt_parts.append(f"Context:\n{surrounding_text}")
        prompt_parts.append("")

    prompt_parts.append("Candidates:")
    for i, c in enumerate(candidates[:MAX_CANDIDATES_FOR_LLM]):
        parent_str = f"{c.parent_name}." if c.parent_name else ""
        match_info = f" (fuzzy, edit distance {c.edit_distance})" if c.match_type == "fuzzy" else ""
        prompt_parts.append(
            f"  [{i}] {parent_str}{c.name} ({c.entity_type}) — "
            f"signature: {c.signature}{match_info}"
        )
        if c.parameters:
            param_strs = [
                f"{p['name']}: {p.get('type', '?')}" for p in c.parameters
            ]
            prompt_parts.append(f"       params: ({', '.join(param_strs)})")

    prompt_parts.append("")
    prompt_parts.append("Which candidate (index) does the documentation term refer to? Answer with just the number, or -1 if none match.")
    return "\n".join(prompt_parts)


def _get_genai_client() -> "genai.Client | None":
    if not HAS_GENAI:
        logger.warning("google-genai not installed — LLM fallback unavailable")
        return None
    api_key = settings.gemini_api_key
    if not api_key:
        logger.debug("No GEMINI_API_KEY set in config — skipping LLM fallback")
        return None
    return genai.Client(api_key=api_key)


# --- Sync Functions ---

def llm_check_stdlib_sync(raw_text: str, surrounding_text: str | None, languages: set[str] | None) -> bool:
    """Use Gemini to evaluate if a doc term is a stdlib reference. Returns True if STDLIB."""
    client = _get_genai_client()
    if not client:
        return False
        
    prompt = _build_stdlib_prompt(raw_text, surrounding_text, languages)
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash-lite',
            contents=[prompt],
            config=types.GenerateContentConfig(
                system_instruction=STDLIB_SYSTEM_PROMPT,
                temperature=0.0,
                max_output_tokens=5,
            ),
        )
        text = response.text.strip().upper() if response.text else ""
        if "STDLIB" in text:
            return True
        return False
    except Exception as e:
        logger.warning(f"LLM stdlib check failed for '{raw_text}': {e}")
        return False


def llm_disambiguate_sync(
    raw_text: str,
    surrounding_text: str | None,
    candidates: list[Candidate],
) -> Candidate | None:
    """
    Synchronous wrapper for LLM disambiguation.
    Used when the reconciliation pipeline runs outside an async context.
    """
    if len(candidates) < MIN_CANDIDATES_FOR_LLM:
        return None

    client = _get_genai_client()
    if not client:
        return None

    user_prompt = _build_disambiguation_prompt(raw_text, surrounding_text, candidates)
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=[user_prompt],
            config=types.GenerateContentConfig(
                system_instruction=DISAMBIGUATION_SYSTEM_PROMPT,
                temperature=0.0,
                max_output_tokens=10,
            ),
        )
        answer = response.text.strip() if response.text else ""
        try:
            index = int(answer)
        except ValueError:
            logger.warning(f"LLM returned non-integer response: {answer}")
            return None

        if index < 0 or index >= min(len(candidates), MAX_CANDIDATES_FOR_LLM):
            return None

        logger.info(
            f"LLM disambiguated '{raw_text}' → candidate [{index}] "
            f"{candidates[index].name} ({candidates[index].entity_type})"
        )
        return candidates[index]
    except Exception as e:
        logger.warning(f"LLM fallback failed for '{raw_text}': {e}")
        return None


# --- Async Functions ---

async def llm_check_stdlib_async(raw_text: str, surrounding_text: str | None, languages: set[str] | None) -> bool:
    """Async version: use Gemini to evaluate if a doc term is a stdlib reference."""
    client = _get_genai_client()
    if not client:
        return False
        
    prompt = _build_stdlib_prompt(raw_text, surrounding_text, languages)
    try:
        response = await client.aio.models.generate_content(
            model='gemini-2.5-flash',
            contents=[prompt],
            config=types.GenerateContentConfig(
                system_instruction=STDLIB_SYSTEM_PROMPT,
                temperature=0.0,
                max_output_tokens=5,
            ),
        )
        text = response.text.strip().upper() if response.text else ""
        if "STDLIB" in text:
            return True
        return False
    except Exception as e:
        logger.warning(f"LLM stdlib check failed for '{raw_text}': {e}")
        return False


async def llm_disambiguate_async(
    raw_text: str,
    surrounding_text: str | None,
    candidates: list[Candidate],
) -> Candidate | None:
    if len(candidates) < MIN_CANDIDATES_FOR_LLM:
        return None

    client = _get_genai_client()
    if not client:
        return None

    user_prompt = _build_disambiguation_prompt(raw_text, surrounding_text, candidates)
    try:
        response = await client.aio.models.generate_content(
            model='gemini-2.5-flash',
            contents=[user_prompt],
            config=types.GenerateContentConfig(
                system_instruction=DISAMBIGUATION_SYSTEM_PROMPT,
                temperature=0.0,
                max_output_tokens=10,
            ),
        )
        answer = response.text.strip() if response.text else ""
        try:
            index = int(answer)
        except ValueError:
            logger.warning(f"LLM returned non-integer response: {answer}")
            return None

        if index < 0 or index >= min(len(candidates), MAX_CANDIDATES_FOR_LLM):
            return None

        logger.info(
            f"LLM disambiguated '{raw_text}' → candidate [{index}] "
            f"{candidates[index].name} ({candidates[index].entity_type})"
        )
        return candidates[index]
    except Exception as e:
        logger.warning(f"LLM fallback failed for '{raw_text}': {e}")
        return None


# --- Batch Parameter Parent Resolution ---

logger = logging.getLogger(__name__)

PARAMETER_RESOLVER_SYSTEM_PROMPT = """You are a code documentation analysis assistant.
Your task is to link local parameters or loop variables (defined and used within code blocks) to the source reference they actually represent, from the page's documentation.

You will be given:
1. The code blocks from the page, with line numbers.
2. A list of candidate source references. Each has a 0-based index, name, a `root_has_package_uris` flag, and — when available — the exact source line where it appears (`source`) and its full property chain from root to leaf (`chain`), so you don't need to cross-reference its line number against the code blocks yourself.
3. A list of target parameter/variable slots to resolve. Each slot has a short key (e.g. "t0", "t1"), a name, an optional type annotation, an optional function name for locating it in the code blocks, a line number, the property accesses already made on it elsewhere in its function body (`used as`), and a list of candidate indices it is allowed to choose from — pre-filtered to plausible candidates for that specific parameter's location in the code.

Apply the following rules in strict priority order, stopping at the first rule that applies:

**Rule 1 — Syntactic binding (always takes priority)**
If the target has a clear, locally visible binding site in the code, use only that site to determine its source — never what the parameter is used alongside inside the function body.

- For-loop iteration: `for doc in collection.documents` or `for (const cell of row.cells)` → `doc`/`cell`'s source is the collection being iterated (`documents` / `cells`).
- Named function parameter with a visible call site: `function renderBadge(tag) {...}` defined, and `renderBadge(config.primaryTag)` called somewhere on the page → `tag`'s source is `primaryTag`, the argument passed at the call site.

**Rule 2 — No binding site present**
If the target has no locally visible binding site anywhere in the code blocks (e.g. a named function that is defined but never called on this page), resolve only if BOTH of the following hold:

- **Name match**: the parameter's name corresponds to part of the candidate's name (e.g. parameter `run` matching candidate `session.run`).
- **Usage-shape match**: the target's `used as` properties mirror the candidate's own usage elsewhere on the page (visible in the candidate's `source`/`chain`, or in how the candidate or its siblings are accessed in other code blocks).

A target's type annotation, when given, is context to help you judge whether a usage-shape match is genuine (does the way the body uses this parameter look consistent with that type?) — it is not itself a standalone signal, and candidates do not carry a type to compare it against.

If the parameter name is common or generic (e.g. `item`, `data`, `value`, `config`, `options`, `result`, `props`, `state`, `el`, `node`), the usage-shape match must be specific — multiple distinctive property accesses, not just one generic one — before resolving.

If either signal is missing or weak, use "-1".

**Preference (tiebreaker, applied after both rules)**
Among equally plausible candidates in a slot's allowed list, prefer the one where `root_has_package_uris` is `true` over one where it's `false`.

Each slot lists the SPECIFIC indices it is allowed to choose from, plus "-1". Never output an index outside that slot's own allowed list.

**Before finalizing each answer, verify it with these checks:**

1. **Locate the binding**: Identify the specific line where this parameter gets its value — a call site (Rule 1) or corroborating signals (Rule 2). Can you point to it?

2. **Rule 1 — call site confirmation**: If you applied Rule 1, find the explicit call or instantiation in the code blocks where the candidate is passed as the argument for this parameter. If you cannot point to that line, you have no binding site — switch to Rule 2 or use "-1".

3. **Rule 2 — both signals required**: If you applied Rule 2, confirm name match AND usage-shape match both genuinely hold. If only one holds, change to "-1".

4. **Body-usage trap**: Ask — does the candidate appear at the parameter's binding point, or only somewhere inside a function body? A candidate that is called, passed as an argument, or otherwise used inside the body of some function tells you nothing about what the parameter receives. Seeing a parameter name re-used as a key, variable, or argument inside an unrelated function is not evidence of a source. If the candidate does not appear at the actual binding point, reject it and use "-1".

**Examples**

Rule 1 — For-loop iteration:
`for doc in collection.documents` → `doc` iterates over `documents`. Source: `documents`.
`for (const cell of row.cells) { cell.value }` → `cell` iterates over `cells`. Source: `cells`.

Rule 1 — Named function, call site visible:
`function renderBadge(tag) { return tag.color }` defined, and called as `renderBadge(config.primaryTag)` on the same page → `tag` is bound to `primaryTag` at the call site. Source: `primaryTag`.

Rule 2 — No binding site:
`function summarizeRun(run: RunResult)` is defined but never called. Signals: (1) name — `run` corresponds to the `run` segment of candidate `session.run`; (2) usage-shape — property accesses in the body (`run.execution?.run_id`, `run.status`, `run.steps`) mirror usages of the same candidate elsewhere on the page. Both signals agree → resolve to that candidate.

Body-usage trap:
`function MessageCard({ message }: { message: ChatMessage })` is defined. Elsewhere on the page, `socket.emit("send", { message: draft.text })` appears. The word `message` occurs as a key inside an `emit(...)` call, but that call is inside another function's body and has no role in defining what `MessageCard`'s `message` parameter receives. `emit` does not appear at `MessageCard`'s call site. Reject `emit` as the source — it is a body-usage false match.

Output a single JSON object mapping each slot key (exactly as given) to the index of its source candidate as a string:
{
  "t0": "3",
  "t1": "-1"
}
Do not include any explanation or markdown formatting other than the JSON object.
"""

async def llm_resolve_parameter_parents_batch_async(
    code_blocks: list[str],
    candidates: list[dict],
    targets: list[dict],
    timeout_seconds: float = 180.0
) -> dict[str, int]:
    """Use Gemini to batch resolve parameter/variable true parents in a page, with model fallback and timeouts.

    Targets are addressed via short positional slot keys (t0, t1, ...) rather
    than their real _id in the schema/prompt exchange. Each target dict is
    expected to carry its own "valid_indices" — indices into `candidates`
    that the caller has already determined are plausible for that specific
    target (e.g. derived from that parameter's own context references),
    not just a same-language match. Per-slot enums are built from exactly
    that list (plus "-1"), which keeps the structured-output schema small
    (avoiding 400 'too many states' errors from the API) while making it
    structurally impossible for the model to return an out-of-range or
    otherwise irrelevant candidate index.
    """
    client = _get_genai_client()
    if not client:
        return {}

    if not targets or not candidates:
        return {}

    # Map each target to a short, schema-friendly slot key. Order is fixed
    # by `targets`, so we can reconstruct the real _id afterward without
    # ever putting the real _id into the schema or prompt's structured part.
    slot_keys = [f"t{i}" for i in range(len(targets))]
    slot_key_to_target_id = {slot_keys[i]: targets[i]["_id"] for i in range(len(targets))}

    # Format the prompt
    code_blocks_formatted = []
    for idx, block in enumerate(code_blocks):
        code_blocks_formatted.append(f"--- Code Block #{idx} ---\n{block}")

    candidates_formatted = []
    for idx, c in enumerate(candidates):
        lines = [
            f"  [{idx}] name: {c['rawText']}, line: {c['lineStart']}, "
            f"parent: {c.get('parent') or 'None'}, probableKind: {c['probableKind']}, "
            f"root_has_package_uris: {c.get('root_has_package_uris', False)}"
        ]
        if c.get("sourceLine"):
            lines.append(f"       source: {c['sourceLine']}")
        if c.get("sourceChain"):
            lines.append(f"       chain: {c['sourceChain']}")
        candidates_formatted.append("\n".join(lines))
    
    # Per-target valid candidate indices come pre-filtered from the caller
    # (derived from each target's own context refs, already scoped to that
    # specific parameter's location). Each defaults to "no valid indices"
    # rather than silently allowing every candidate, since an empty list
    # here should mean -1, not "anything goes".
    target_valid_indices: list[list[int]] = [
        sorted(set(t.get("valid_indices") or [])) for t in targets
    ]

    targets_formatted = []
    for i, t in enumerate(targets):
        valid_idx_str = ", ".join(str(idx) for idx in target_valid_indices[i]) or "(none — must use -1)"
        fn_name = t.get("functionName")
        fn_str = f", functionName: {fn_name}" if fn_name else ""

        lines = [
            f"  Slot: {slot_keys[i]}, Name: {t['rawText']}, Line: {t['lineStart']}, "
            f"typeAnnotation: {t.get('typeAnnotation') or 'None'}{fn_str}"
        ]

        usage = t.get("usageProperties") or []
        if usage:
            lines.append("       used as: ." + ", .".join(usage))

        # Recap of just this slot's own allowed candidates, by name + chain,
        # so the model doesn't have to scan the full pooled list to find them.
        recap = []
        for idx in target_valid_indices[i]:
            c = candidates[idx]
            chain = c.get("sourceChain")
            label = c["rawText"] + (f" ({chain})" if chain else "")
            recap.append(f"[{idx}] {label}")
        lines.append("       candidates for this slot: " + ("; ".join(recap) if recap else "(none — must use -1)"))

        lines.append(f"       allowed indices: {valid_idx_str}")
        targets_formatted.append("\n".join(lines))

    max_valid_index = len(candidates) - 1
    user_prompt = (
        "CODE BLOCKS:\n" + "\n\n".join(code_blocks_formatted) + "\n\n"
        f"CANDIDATES (valid indices: -1 to {max_valid_index}):\n" + "\n".join(candidates_formatted) + "\n\n"
        "TARGET SLOTS TO RESOLVE:\n" + "\n".join(targets_formatted) + "\n\n"
        "Map each slot key to the index (as a string) of its source candidate, "
        "using only that slot's own allowed indices. Output a raw JSON object."
    )

    # Schema: each slot gets its OWN enum, restricted to that target's
    # pre-filtered valid indices (plus "-1"). This is what makes an invalid
    # or irrelevant match structurally impossible rather than just
    # discouraged in the prompt text.
    response_schema = types.Schema(
        type=types.Type.OBJECT,
        properties={
            slot_keys[i]: types.Schema(
                type=types.Type.STRING,
                enum=["-1"] + [str(idx) for idx in target_valid_indices[i]],
            )
            for i in range(len(targets))
        },
        required=slot_keys,
    )

    # Cascade list of models to try in order of preference
    models_to_try = [
        "gemini-2.5-flash",
        # "gemini-2.5-flash-lite",
        # "gemini-3.1-flash-lite",
        # "gemini-3.5-flash",
    ]

    for model_name in models_to_try:
        try:
            config_kwargs = {
                "system_instruction": PARAMETER_RESOLVER_SYSTEM_PROMPT,
                "temperature": 0.0,
                "response_mime_type": "application/json",
                "response_schema": response_schema,
            }

            # Only add thinking_config for Gemini 3 models
            if model_name.startswith("gemini-3"):
                config_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.MEDIUM,
                )

            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=model_name,
                    contents=[user_prompt],
                    config=types.GenerateContentConfig(**config_kwargs),
                ),
                timeout=timeout_seconds,
            )

            text = response.text.strip() if response.text else "{}"
            result = json.loads(text)

            cleaned_result = {}
            for slot_key, idx_str in result.items():
                target_id = slot_key_to_target_id.get(slot_key)
                if target_id is None:
                    # Model echoed back a slot key we never gave it
                    logger.warning(f"Unrecognized slot key '{slot_key}' in LLM response, skipping")
                    continue
                try:
                    idx = int(idx_str)
                except (ValueError, TypeError):
                    logger.warning(f"Non-integer index '{idx_str}' for slot '{slot_key}', skipping")
                    continue
                # Defensive re-check even though the schema should guarantee
                # this — cheap insurance against API/schema-enforcement quirks
                if idx < -1 or idx > max_valid_index:
                    logger.warning(f"Out-of-range index {idx} for slot '{slot_key}' despite schema enum, skipping")
                    continue
                cleaned_result[target_id] = idx

            return cleaned_result

        except asyncio.TimeoutError:
            logger.warning(f"Batch resolution timed out after {timeout_seconds}s using model: {model_name}. Retrying next model...")
        except Exception as e:
            logger.warning(f"Batch resolution failed using model {model_name}: {e}. Retrying next model...")

    # If all models fail
    logger.error("All scheduled Gemini models failed or timed out during parameter resolution.")
    return {}