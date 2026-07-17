"""
Query phrase parser.

Decomposes a free-text query into garment phrases and scene phrases, e.g.

    "A red tie and a white shirt in a formal setting."
    -> garment_phrases: ["red tie", "white shirt"]
    -> scene_phrases:   ["formal setting"]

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
from dataclasses import dataclass

import anthropic

import config

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You decompose a fashion image-search query into two lists of short phrases:

- garment_phrases: phrases describing a specific clothing item, each phrase keeping its \
own color/style modifiers attached (e.g. "red tie", "white shirt", "bright yellow raincoat").
- scene_phrases: phrases describing location, setting, or overall vibe/style \
(e.g. "modern office", "park bench", "casual weekend").

Rules:
- Keep each garment phrase to one garment and its own modifiers — never merge two garments \
into one phrase, and never let one garment's modifier apply to another.
- Output ONLY valid JSON, no other text, in exactly this shape:
{"garment_phrases": ["..."], "scene_phrases": ["..."]}
"""

FEW_SHOT_EXAMPLES = [
    {
        "query": "A red tie and a white shirt in a formal setting.",
        "output": {"garment_phrases": ["red tie", "white shirt"], "scene_phrases": ["formal setting"]},
    },
    {
        "query": "Someone wearing a blue shirt sitting on a park bench.",
        "output": {"garment_phrases": ["blue shirt"], "scene_phrases": ["park bench"]},
    },
    {
        "query": "Casual weekend outfit for a city walk.",
        "output": {"garment_phrases": ["casual weekend outfit"], "scene_phrases": ["city walk"]},
    },
]


@dataclass
class ParsedQuery:
    garment_phrases: list[str]
    scene_phrases: list[str]


def _heuristic_fallback(query: str) -> ParsedQuery:
    """
    Simple, dependency-free fallback: split on conjunctions and common
    scene-introducing prepositions ("in", "at", "on", "for"), then bucket
    each chunk as a garment phrase if it contains a known garment noun,
    otherwise treat it as a scene phrase. Deliberately conservative — it
    will under-split unusual phrasing, but that degrades gracefully to
    "less compositional precision," not a crash.
    """
    chunks = re.split(r"\band\b|,|\bin\b|\bat\b|\bon\b|\bfor\b", query.lower())
    garment_phrases, scene_phrases = [], []
    for chunk in (c.strip(" .") for c in chunks):
        if not chunk:
            continue
        if any(noun in chunk for noun in config.GARMENT_VOCABULARY):
            garment_phrases.append(chunk)
        else:
            scene_phrases.append(chunk)
    return ParsedQuery(garment_phrases=garment_phrases, scene_phrases=scene_phrases)


class PhraseParser:
    def __init__(self):
        self._client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY) if config.ANTHROPIC_API_KEY else None

    def parse(self, query: str) -> ParsedQuery:
        if self._client is None:
            logger.warning("No ANTHROPIC_API_KEY configured — using heuristic phrase parser.")
            return _heuristic_fallback(query)

        try:
            examples_text = "\n\n".join(
                f'Query: "{ex["query"]}"\nOutput: {json.dumps(ex["output"])}' for ex in FEW_SHOT_EXAMPLES
            )
            response = self._client.messages.create(
                model=config.PHRASE_PARSER_MODEL,
                max_tokens=300,
                system=SYSTEM_PROMPT,
                messages=[{
                    "role": "user",
                    "content": f"{examples_text}\n\nQuery: \"{query}\"\nOutput:",
                }],
            )
            raw = response.content[0].text.strip()
            parsed = json.loads(raw)
            return ParsedQuery(
                garment_phrases=parsed.get("garment_phrases", []),
                scene_phrases=parsed.get("scene_phrases", []),
            )
        except (anthropic.APIError, json.JSONDecodeError, KeyError, IndexError) as exc:
            logger.warning("LLM phrase parsing failed (%s) — falling back to heuristic parser.", exc)
            return _heuristic_fallback(query)
