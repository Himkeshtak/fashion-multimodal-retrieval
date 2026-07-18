"""Fast validation tests for evaluation artifacts; no models or network calls."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from eval.evaluate import _serialize_results, _validate_index, _verification_summary, run_evaluation
from eval.evaluate_annotations import _validate_complete_corpus
from eval.score_manual_judgments import score


class _FakeCollection:
    def __init__(self, ids, metadatas):
        self._ids = list(ids)
        self._metadatas = list(metadatas)

    def count(self):
        return len(self._ids)

    def get(self, include):
        return {"ids": self._ids, "metadatas": self._metadatas}


def _write_manifest(tmp_path, names):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({
        "count": len(names),
        "images": [{"file_name": name} for name in names],
    }))
    return path


def test_validate_index_requires_complete_matching_collections(tmp_path):
    names = ["a.jpg", "b.jpg"]
    manifest = _write_manifest(tmp_path, names)
    store = SimpleNamespace(
        global_collection=_FakeCollection(
            ["id-a", "id-b"],
            [{"source_path": "data/a.jpg"}, {"source_path": "data/b.jpg"}],
        ),
        scene_collection=_FakeCollection(
            ["id-a", "id-b"],
            [{"scene_label": "x"}, {"scene_label": "y"}],
        ),
    )

    status = _validate_index(store, expected_index_size=None, manifest_path=manifest)

    assert status["complete"] is True
    assert status["global"] == status["scene"] == 2


def test_validate_index_rejects_partial_scene_collection(tmp_path):
    manifest = _write_manifest(tmp_path, ["a.jpg", "b.jpg"])
    store = SimpleNamespace(
        global_collection=_FakeCollection(
            ["id-a", "id-b"],
            [{"source_path": "a.jpg"}, {"source_path": "b.jpg"}],
        ),
        scene_collection=_FakeCollection(["id-a"], [{"scene_label": "x"}]),
    )

    with pytest.raises(RuntimeError, match="incomplete"):
        _validate_index(store, expected_index_size=None, manifest_path=manifest)


def test_run_evaluation_rejects_verify_without_key_before_loading_models(monkeypatch):
    monkeypatch.setattr("eval.evaluate.config.OPENROUTER_API_KEY", "")
    monkeypatch.setattr(
        "eval.evaluate.SearchEngine",
        lambda: pytest.fail("SearchEngine must not load without a verification key"),
    )

    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        run_evaluation(verify=True)


def test_run_evaluation_explicitly_enables_comparison_baselines(tmp_path, monkeypatch):
    queries_path = tmp_path / "queries.json"
    queries_path.write_text(json.dumps([{
        "id": "q1",
        "type": "test",
        "query": "blue shirt in a park",
        "relevant_image_ids": [],
    }]))
    monkeypatch.setattr("eval.evaluate.EVAL_QUERIES_PATH", queries_path)
    monkeypatch.setattr(
        "eval.evaluate._validate_index",
        lambda store, **kwargs: {
            "expected": 1,
            "global": 1,
            "scene": 1,
            "manifest": None,
            "complete": True,
        },
    )

    candidate = SimpleNamespace(
        image_id="image-1",
        score=0.9,
        source_path="data/image-1.jpg",
        scene_label="park",
        phrase_matches={},
    )
    captured = {}

    class FakeSearchEngine:
        store = object()

        def run_query_detailed(self, query, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                parsed_query=SimpleNamespace(
                    garment_phrases=["blue shirt"],
                    scene_phrases=["park"],
                    global_phrases=[],
                ),
                vanilla_clip_results=[candidate],
                fashion_clip_results=[candidate],
                reranked_results=[candidate],
                final_results=[candidate],
                verification={},
                timings={},
            )

    monkeypatch.setattr("eval.evaluate.SearchEngine", FakeSearchEngine)

    output = run_evaluation(
        k=1,
        verify=False,
        expected_index_size=1,
        manifest_path=None,
    )

    assert captured["include_baselines"] is True
    assert set(output["queries"][0]["systems"]) == {
        "vanilla_clip",
        "fashion_clip",
        "region_scene_rerank",
    }


def test_verification_summary_counts_errors_without_promoting_them():
    summary = _verification_summary({
        "match": {"verified": True, "reason": "all constraints visible"},
        "reject": {"verified": False, "reason": "wrong color"},
        "error": {"verified": True, "reason": "verification error: timeout"},
    }, expected=4)

    assert summary == {
        "expected": 4,
        "attempted": 4,
        "succeeded": 2,
        "errors": 2,
        "matched": 1,
        "rejected": 1,
    }


def test_verification_summary_treats_skipped_outcomes_as_unresolved():
    summary = _verification_summary({
        "skipped": {"verified": None, "reason": "verification skipped"},
    }, expected=1)

    assert summary["attempted"] == 0
    assert summary["succeeded"] == 0
    assert summary["errors"] == 1


def test_final_serialization_exposes_authoritative_rank_and_vlm_status():
    result = SimpleNamespace(
        image_id="image-1",
        score=0.25,
        source_path="data/image-1.jpg",
        scene_label="office",
        phrase_matches={},
    )

    serialized = _serialize_results(
        [result],
        verification={"image-1": {"verified": True, "reason": "match"}},
        final_order=True,
    )[0]

    assert serialized["final_rank"] == 1
    assert serialized["score_semantics"] == "stage2_region_scene_score"
    assert serialized["vlm_verification"]["verified"] is True


def test_annotation_diagnostics_reject_partial_index_log():
    manifest = {
        "count": 2,
        "images": [{"file_name": "a.jpg"}, {"file_name": "b.jpg"}],
    }
    index_log = [{"image_id": "id-a", "source_path": "a.jpg"}]
    retrieval = {"evaluation_status": "complete", "index_size": 2, "queries": []}

    with pytest.raises(RuntimeError, match="Index log is incomplete"):
        _validate_complete_corpus(manifest, index_log, retrieval)


def _retrieval_and_judgments():
    results = [
        {
            "rank": rank,
            "image_id": f"image-{rank}",
            "source_path": f"data/image-{rank}.jpg",
        }
        for rank in range(1, 11)
    ]
    retrieval = {
        "k": 10,
        "evaluation_status": "complete",
        "queries": [{"id": "q1", "systems": {"baseline": results}}],
    }
    judgments = {
        "protocol": "test",
        "queries": {
            "q1": {
                result["image_id"]: {
                    "source_path": result["source_path"],
                    "relevant": True,
                    "grade": 2,
                    "constraints": {"required": True},
                }
                for result in results
            }
        },
    }
    return retrieval, judgments


def test_manual_scoring_accepts_complete_consistent_pool():
    retrieval, judgments = _retrieval_and_judgments()

    result = score(retrieval, judgments)

    assert result["macro_average"]["baseline"]["precision_at_10"] == 1.0


def test_manual_scoring_reports_openrouter_verifier_confusion_matrix():
    retrieval, judgments = _retrieval_and_judgments()
    retrieval["verify"] = True
    retrieval["queries"][0]["verification"] = {
        f"image-{rank}": {"verified": rank <= 8, "status": "success"}
        for rank in range(1, 11)
    }

    result = score(retrieval, judgments)

    aggregate = result["openrouter_verifier"]["aggregate"]
    assert aggregate["tp"] == 8
    assert aggregate["fn"] == 2
    assert aggregate["precision"] == 1.0
    assert aggregate["recall"] == 0.8


def test_manual_scoring_rejects_incomplete_or_inconsistent_judgment():
    retrieval, judgments = _retrieval_and_judgments()
    judgments["queries"]["q1"]["image-1"]["constraints"]["required"] = None

    with pytest.raises(ValueError, match="incomplete constraints"):
        score(retrieval, judgments)
