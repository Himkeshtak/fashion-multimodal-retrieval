"""
Stage 3 (optional): VLM verification.

Sends each of the top-k candidates plus the original query to Claude with
vision, asking a direct yes/no compositional check. This is the most
accurate stage and the most expensive — which is exactly why it only ever
runs on a small, already-reranked top-k, never on Stage 1's top-N or the
full corpus. Skipped entirely if no API key is configured, since it's
explicitly an optional precision pass, not a required stage.
"""

import base64
import logging
from dataclasses import dataclass
from pathlib import Path

import anthropic

import config
from retriever.rerank import ScoredCandidate

logger = logging.getLogger(__name__)

VERIFY_PROMPT_TEMPLATE = (
    'Query: "{query}"\n\n'
    "Does this image match the query? Consider every attribute in the query "
    "(garment type, color, and setting) — a partial match is not a match. "
    'Respond with ONLY "yes" or "no".'
)


@dataclass
class VerifiedCandidate:
    candidate: ScoredCandidate
    verified: bool


def _encode_image_b64(path: str) -> tuple[str, str]:
    ext = Path(path).suffix.lower().lstrip(".")
    media_type = f"image/{'jpeg' if ext == 'jpg' else ext}"
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8"), media_type


def verify_candidates(query: str, candidates: list[ScoredCandidate]) -> list[VerifiedCandidate]:
    if not config.ANTHROPIC_API_KEY:
        logger.info("No ANTHROPIC_API_KEY configured — skipping Stage 3 VLM verification.")
        return [VerifiedCandidate(candidate=c, verified=True) for c in candidates]

    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    results = []

    for candidate in candidates:
        try:
            image_b64, media_type = _encode_image_b64(candidate.source_path)
            response = client.messages.create(
                model=config.VLM_VERIFY_MODEL,
                max_tokens=5,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_b64}},
                        {"type": "text", "text": VERIFY_PROMPT_TEMPLATE.format(query=query)},
                    ],
                }],
            )
            answer = response.content[0].text.strip().lower()
            verified = answer.startswith("y")
        except (anthropic.APIError, OSError, IndexError) as exc:
            logger.warning("VLM verification failed for %s (%s) — keeping candidate unverified.", candidate.image_id, exc)
            verified = True  # fail open: don't silently drop a result because the verifier errored

        results.append(VerifiedCandidate(candidate=candidate, verified=verified))

    # Verified matches first, but nothing is discarded outright — an
    # imperfect verifier call shouldn't be able to make a relevant result
    # disappear entirely, only reorder it.
    results.sort(key=lambda r: r.verified, reverse=True)
    return results
