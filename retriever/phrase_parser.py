"""
Query phrase parser.

Decomposes a free-text query into garment, scene/action, and whole-outfit
style phrases, e.g.

    "A red tie and a white shirt in a formal setting."
    -> garment_phrases: ["red tie", "white shirt"]
    -> scene_phrases:   ["formal setting"]
    -> global_phrases:  []

This is the step that keeps compositional structure alive through to
scoring — see rerank.py for why collapsing this into one pooled query
vector is exactly the failure mode we're avoiding.

Primary path: an LLM call with a fixed JSON schema (flexible, handles
negation and compound phrases well). Fallback path: a simple heuristic
splitter, used if the API call fails or no API key is configured — this
keeps the retriever runnable in offline/dev environments without a hard
dependency on external API availability.
"""

import json
import logging
import re
from dataclasses import dataclass, field

import config
from retriever.openrouter_client import OpenRouterClient, OpenRouterError

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You decompose a fashion image-search query into three lists of short phrases:

- garment_phrases: phrases describing a specific clothing item, each phrase keeping its \
own color/style modifiers attached (e.g. "red tie", "white shirt", "bright yellow raincoat").
- scene_phrases: phrases describing location, setting, action, or pose \
(e.g. "modern office", "park bench", "sitting", "walking"). These are matched \
against the whole image, so never discard an action merely because it appears next to a garment.
- global_phrases: phrases describing the overall outfit, dress code, or fashion style rather \
than one localized garment (e.g. "casual weekend outfit", "professional business attire").

Rules:
- Keep each garment phrase to one garment and its own modifiers — never merge two garments \
into one phrase, and never let one garment's modifier apply to another.
- Put whole-look style constraints in global_phrases, not garment_phrases or scene_phrases.
- Output ONLY valid JSON, no other text, in exactly this shape:
{"garment_phrases": ["..."], "scene_phrases": ["..."], "global_phrases": ["..."]}
"""

FEW_SHOT_EXAMPLES = [
    {
        "query": "A red tie and a white shirt in a formal setting.",
        "output": {
            "garment_phrases": ["red tie", "white shirt"],
            "scene_phrases": ["formal setting"],
            "global_phrases": [],
        },
    },
    {
        "query": "Someone wearing a blue shirt sitting on a park bench.",
        "output": {
            "garment_phrases": ["blue shirt"],
            "scene_phrases": ["sitting", "park bench"],
            "global_phrases": [],
        },
    },
    {
        "query": "Casual weekend outfit for a city walk.",
        "output": {
            "garment_phrases": [],
            "scene_phrases": ["city walk"],
            "global_phrases": ["casual weekend outfit"],
        },
    },
]

PARSED_QUERY_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "parsed_fashion_query",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "garment_phrases": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "scene_phrases": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "global_phrases": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["garment_phrases", "scene_phrases", "global_phrases"],
            "additionalProperties": False,
        },
    },
}


@dataclass
class ParsedQuery:
    garment_phrases: list[str]
    scene_phrases: list[str]
    # Overall outfit/style constraints scored against the FashionCLIP
    # whole-image embedding. The default preserves the original constructor.
    global_phrases: list[str] = field(default_factory=list)


def _decode_parsed_query(raw: str) -> ParsedQuery:
    """Decode and validate the LLM response instead of trusting provider coercion."""
    parsed = json.loads(raw)
    required_keys = {"garment_phrases", "scene_phrases"}
    expected_keys = required_keys | {"global_phrases"}
    if (
        not isinstance(parsed, dict)
        or not required_keys.issubset(parsed)
        or not set(parsed).issubset(expected_keys)
    ):
        raise ValueError("parsed query must be an object with the supported schema keys")

    decoded: dict[str, list[str]] = {}
    for key in expected_keys:
        value = parsed.get(key, [])
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ValueError(f"{key} must be an array of strings")
        phrases = [item.strip() for item in value]
        if any(not phrase for phrase in phrases):
            raise ValueError(f"{key} cannot contain empty phrases")
        decoded[key] = phrases

    return ParsedQuery(
        garment_phrases=decoded["garment_phrases"],
        scene_phrases=decoded["scene_phrases"],
        global_phrases=decoded["global_phrases"],
    )


_ACTION_OR_POSE_RE = re.compile(
    r"\b(sitting|seated|standing|walking|running|posing|kneeling|crouching|"
    r"jumping|dancing|lying|leaning|holding|carrying)\b"
)
_GLOBAL_STYLE_RE = re.compile(
    r"\b(outfit|attire|ensemble|dress\s+code|aesthetic|streetwear|athleisure|"
    r"business\s+casual|smart\s+casual|weekend\s+look|overall\s+look)\b"
)


def _append_unique(items: list[str], value: str) -> None:
    if value and value not in items:
        items.append(value)


def _clean_garment_chunk(chunk: str) -> str:
    """Remove subject/action wording that belongs to whole-image channels."""
    cleaned = _ACTION_OR_POSE_RE.sub(" ", chunk)
    cleaned = re.sub(
        r"^(?:someone|somebody|a person|person|a man|a woman|man|woman)\s+"
        r"(?:wearing|in|with)\s+",
        "",
        cleaned,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned


def _heuristic_fallback(query: str) -> ParsedQuery:
    """
    Simple, dependency-free fallback: split on conjunctions and common
    scene-introducing prepositions ("in", "at", "on", "for"), then bucket
    each chunk as a garment phrase if it contains a known garment noun,
    otherwise treat it as a scene phrase. Deliberately conservative — it
    will under-split unusual phrasing, but that degrades gracefully to
    "less compositional precision," not a crash.
    """
    chunks = re.split(
        r"\band\b|,|\binside\b|\boutside\b|\bin\b|\bat\b|\bon\b|\bfor\b",
        query.lower(),
    )
    garment_phrases, scene_phrases, global_phrases = [], [], []
    for chunk in (c.strip(" .") for c in chunks):
        if not chunk:
            continue
        has_garment = any(
            re.search(rf"(?<!\w){re.escape(noun)}(?!\w)", chunk)
            for noun in config.GARMENT_VOCABULARY
        )
        is_global_style = bool(_GLOBAL_STYLE_RE.search(chunk))

        # An action embedded in a garment/style chunk ("blue shirt sitting")
        # must also reach the vanilla-CLIP whole-image channel.
        if has_garment or is_global_style:
            for match in _ACTION_OR_POSE_RE.finditer(chunk):
                _append_unique(scene_phrases, match.group(0))

        if is_global_style:
            _append_unique(global_phrases, chunk)
        elif has_garment:
            _append_unique(garment_phrases, _clean_garment_chunk(chunk))
        else:
            _append_unique(scene_phrases, chunk)
    return ParsedQuery(
        garment_phrases=garment_phrases,
        scene_phrases=scene_phrases,
        global_phrases=global_phrases,
    )


class PhraseParser:
    def __init__(self):
        self._client = (
            OpenRouterClient(config.OPENROUTER_API_KEY)
            if config.OPENROUTER_API_KEY
            else None
        )

    def parse(self, query: str) -> ParsedQuery:
        if self._client is None:
            logger.warning("No OPENROUTER_API_KEY configured — using heuristic phrase parser.")
            return _heuristic_fallback(query)

        try:
            examples_text = "\n\n".join(
                f'Query: "{ex["query"]}"\nOutput: {json.dumps(ex["output"])}' for ex in FEW_SHOT_EXAMPLES
            )
            raw = self._client.chat_completion(
                model=config.PHRASE_PARSER_MODEL,
                max_tokens=300,
                temperature=0.0,
                response_format=PARSED_QUERY_RESPONSE_FORMAT,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"{examples_text}\n\nQuery: \"{query}\"\nOutput:",
                    },
                ],
            )
            return _decode_parsed_query(raw)
        except (OpenRouterError, ValueError, KeyError, TypeError) as exc:
            logger.warning("LLM phrase parsing failed (%s) — falling back to heuristic parser.", exc)
            return _heuristic_fallback(query)
