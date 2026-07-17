"""
Smoke tests for the parts of the pipeline that are pure logic — no model
weights, no network access, no GPU required. These intentionally don't
touch FashionCLIP/Grounding DINO/Claude directly; that would need real
model downloads and API keys, which don't belong in a fast test suite.

Run with: python -m pytest tests/ -v
"""

import numpy as np

from retriever.phrase_parser import _heuristic_fallback
from retriever.scoring_utils import cosine, label_matches_phrase, normalize


def test_label_matches_phrase_matches_when_label_in_phrase():
    assert label_matches_phrase("tie", "a red tie") is True


def test_label_matches_phrase_rejects_wrong_garment():
    assert label_matches_phrase("pants", "a red tie") is False


def test_cosine_of_identical_unit_vectors_is_one():
    v = np.array([1.0, 0.0, 0.0])
    assert abs(cosine(v, v) - 1.0) < 1e-6


def test_cosine_of_orthogonal_vectors_is_zero():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert abs(cosine(a, b)) < 1e-6


def test_normalize_returns_unit_vector():
    v = np.array([3.0, 4.0])
    n = normalize(v)
    assert abs(np.linalg.norm(n) - 1.0) < 1e-6


def test_normalize_handles_zero_vector_without_dividing_by_zero():
    v = np.array([0.0, 0.0])
    n = normalize(v)
    assert np.array_equal(n, v)


def test_heuristic_fallback_splits_garment_and_scene_phrases():
    parsed = _heuristic_fallback("a red tie and a white shirt in a formal setting")
    assert any("tie" in p for p in parsed.garment_phrases)
    assert any("shirt" in p for p in parsed.garment_phrases)
    assert any("formal setting" in p for p in parsed.scene_phrases)


def test_heuristic_fallback_handles_single_garment_query():
    parsed = _heuristic_fallback("a bright yellow raincoat")
    assert len(parsed.garment_phrases) == 1
    assert "raincoat" in parsed.garment_phrases[0]
