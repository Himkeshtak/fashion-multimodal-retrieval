"""
Stage 3 (optional): VLM verification.

Sends each of the top-k candidates plus the original query through an
OpenRouter vision model, asking a direct yes/no compositional check. This is the most
accurate stage and the most expensive — which is exactly why it only ever
runs on a small, already-reranked top-k, never on Stage 1's top-N or the
full corpus. Skipped entirely if no API key is configured, since it's
explicitly an optional precision pass, not a required stage.
"""

import base64
import io
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

import config
from retriever.openrouter_client import OpenRouterClient, OpenRouterError
from retriever.rerank import ScoredCandidate

logger = logging.getLogger(__name__)

VERIFY_MAX_IMAGE_DIMENSION = 1280
VERIFY_JPEG_QUALITY = 85

VERIFY_PROMPT_TEMPLATE = (
    'Query: "{query}"\n\n'
    "Does this image match the query? Consider every attribute in the query "
    "(garment type, color, and setting) — a partial match is not a match. "
    "Return a strict match only when every observable constraint is satisfied."
)

VERIFY_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "image_query_verification",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "match": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            "required": ["match", "reason"],
            "additionalProperties": False,
        },
    },
}


@dataclass
class VerifiedCandidate:
    candidate: ScoredCandidate
    # None means verification was skipped or failed. It is intentionally
    # distinct from True so evaluation never counts an API error as a match.
    verified: bool | None
    reason: str = ""


def _encode_image_b64(path: str) -> tuple[str, str]:
    """Normalize a source image into a bounded JPEG data payload."""
    with Image.open(Path(path)) as source:
        image = ImageOps.exif_transpose(source)
        image.thumbnail(
            (VERIFY_MAX_IMAGE_DIMENSION, VERIFY_MAX_IMAGE_DIMENSION),
            Image.Resampling.LANCZOS,
        )

        if image.mode in {"RGBA", "LA"} or "transparency" in image.info:
            rgba = image.convert("RGBA")
            rgb = Image.new("RGB", rgba.size, "white")
            rgb.paste(rgba, mask=rgba.getchannel("A"))
            image = rgb
        elif image.mode != "RGB":
            image = image.convert("RGB")

        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=VERIFY_JPEG_QUALITY, optimize=True)

    encoded = base64.standard_b64encode(buffer.getvalue()).decode("ascii")
    return encoded, "image/jpeg"


def _decode_verification(raw: str) -> tuple[bool, str]:
    parsed = json.loads(raw)
    expected_keys = {"match", "reason"}
    if not isinstance(parsed, dict) or set(parsed) != expected_keys:
        raise ValueError("verification must be an object with exactly the schema keys")
    if type(parsed["match"]) is not bool:
        raise ValueError("verification match must be a boolean")
    if not isinstance(parsed["reason"], str):
        raise ValueError("verification reason must be a string")
    return parsed["match"], parsed["reason"].strip()


def verify_candidates(query: str, candidates: list[ScoredCandidate]) -> list[VerifiedCandidate]:
    if not config.OPENROUTER_API_KEY:
        logger.info("No OPENROUTER_API_KEY configured — skipping Stage 3 VLM verification.")
        return [
            VerifiedCandidate(candidate=c, verified=None, reason="verification skipped")
            for c in candidates
        ]

    results = []

    # One persistent client reuses its connection across the bounded top-k
    # verification pass and is closed deterministically afterward.
    with OpenRouterClient(config.OPENROUTER_API_KEY) as client:
        for candidate in candidates:
            try:
                image_b64, media_type = _encode_image_b64(candidate.source_path)
                answer = client.chat_completion(
                    model=config.VLM_VERIFY_MODEL,
                    max_tokens=120,
                    temperature=0.0,
                    response_format=VERIFY_RESPONSE_FORMAT,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": VERIFY_PROMPT_TEMPLATE.format(query=query)},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{media_type};base64,{image_b64}"
                                },
                            },
                        ],
                    }],
                )
                verified, reason = _decode_verification(answer)
            except (OpenRouterError, OSError, ValueError, KeyError, TypeError) as exc:
                logger.warning(
                    "VLM verification failed for %s (%s) — preserving candidate as unknown.",
                    candidate.image_id,
                    exc,
                )
                verified = None
                reason = f"verification error: {exc}"

            results.append(VerifiedCandidate(candidate=candidate, verified=verified, reason=reason))

    # Verified matches first, explicit non-matches last, and unknown/error
    # results in between. Stable sorting preserves Stage-2 order within each
    # group, and every candidate remains present.
    results.sort(key=lambda result: 0 if result.verified is True else 2 if result.verified is False else 1)
    return results
