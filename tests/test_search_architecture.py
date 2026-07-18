"""Architecture-alignment tests for the search orchestrator.

These tests use small fakes so they verify control flow without loading model
weights, opening Chroma, or making network requests.
"""

from __future__ import annotations

from types import SimpleNamespace

from retriever.phrase_parser import ParsedQuery
from retriever.rerank import ScoredCandidate
import retriever.search as search


class _FakeParser:
    def parse(self, query: str) -> ParsedQuery:
        return ParsedQuery(
            garment_phrases=["blue shirt"],
            scene_phrases=["park"],
            global_phrases=[],
        )


class _FakeSceneClassifier:
    def __init__(self):
        self.encoded_queries: list[str] = []

    def encode_text(self, query: str):
        self.encoded_queries.append(query)
        return [0.0, 1.0]


class _FakeStore:
    def __init__(self):
        self.vanilla_searches: list[tuple[object, int]] = []

    def search_scene_global(self, embedding, top_n: int):
        self.vanilla_searches.append((embedding, top_n))
        return [{
            "image_id": "vanilla-image",
            "distance": 0.1,
            "metadata": {
                "source_path": "vanilla.jpg",
                "scene_label": "park",
            },
        }]


def _make_engine() -> search.SearchEngine:
    engine = search.SearchEngine.__new__(search.SearchEngine)
    engine.phrase_parser = _FakeParser()
    engine.fashion_embedder = SimpleNamespace()
    engine.scene_classifier = _FakeSceneClassifier()
    engine.store = _FakeStore()
    return engine


def _patch_retrieval_stages(monkeypatch) -> None:
    fashion_candidates = [{
        "image_id": "fashion-image",
        "distance": 0.2,
        "metadata": {
            "source_path": "fashion.jpg",
            "scene_label": "park",
        },
    }]
    reranked = [ScoredCandidate(
        image_id="reranked-image",
        score=1.5,
        source_path="reranked.jpg",
        scene_label="park",
        phrase_matches={"blue shirt": 0.8, "park": 0.7},
    )]

    monkeypatch.setattr(
        search,
        "recall_candidates",
        lambda query, embedder, store: fashion_candidates,
    )
    monkeypatch.setattr(
        search,
        "score_candidates",
        lambda parsed, candidates, embedder, classifier, store: reranked,
    )


def test_normal_search_skips_independent_evaluation_baselines(monkeypatch):
    engine = _make_engine()
    _patch_retrieval_stages(monkeypatch)

    run = engine.run_query_detailed("blue shirt in a park", k=1)

    assert engine.scene_classifier.encoded_queries == []
    assert engine.store.vanilla_searches == []
    assert run.vanilla_clip_results == []
    assert run.fashion_clip_results == []
    assert [item.image_id for item in run.final_results] == ["reranked-image"]
    assert run.timings["vanilla_recall_seconds"] == 0.0


def test_evaluation_mode_explicitly_collects_both_baselines(monkeypatch):
    engine = _make_engine()
    _patch_retrieval_stages(monkeypatch)

    run = engine.run_query_detailed(
        "blue shirt in a park",
        k=1,
        include_baselines=True,
    )

    assert engine.scene_classifier.encoded_queries == ["blue shirt in a park"]
    assert len(engine.store.vanilla_searches) == 1
    assert engine.store.vanilla_searches[0][1] == 1
    assert [item.image_id for item in run.vanilla_clip_results] == ["vanilla-image"]
    assert [item.image_id for item in run.fashion_clip_results] == ["fashion-image"]
    assert [item.image_id for item in run.final_results] == ["reranked-image"]
