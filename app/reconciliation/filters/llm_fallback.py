"""
LLM Fallback Filter using Google GenAI (gemini-2.5-flash).

Exposes two checks:
1. llm_check_stdlib_sync / _async: Determines if a term is a standard library/built-in
   reference based on surrounding documentation context.
2. llm_disambiguate_sync / _async: Invoked when the previous filters couldn't narrow 
   candidates to a single winner. Uses the LLM to select the best candidate.
"""

import logging
from app.config import settings
from app.reconciliation.candidate_finder import Candidate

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
