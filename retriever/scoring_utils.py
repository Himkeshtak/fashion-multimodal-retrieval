"""
Pure scoring utilities — no model imports here on purpose.

Splitting these out of rerank.py means the actual sum-of-max scoring logic
can be unit tested without loading FashionCLIP, Grounding DINO, or Chroma —
those are all model/IO concerns, not logic concerns, and mixing them would
mean every test of "does the math work" also pays the cost (and flakiness)
of loading multi-hundred-MB models.
"""

import numpy as np


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Assumes both vectors are already L2-normalized (true for every embedding in this codebase)."""
    return float(np.dot(a, b))


def normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def label_matches_phrase(region_label: str, phrase: str) -> bool:
    """
    Cheap symbolic pre-filter: only compare a garment phrase against
    regions whose detector label appears in that phrase. This is what
    stops "red" from being able to match a "pants" region when the query
    said "red tie" — the comparison is scoped before similarity is even
    computed, not just weighted afterward.
    """
    return region_label.lower() in phrase.lower()
