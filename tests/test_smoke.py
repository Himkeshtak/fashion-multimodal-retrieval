"""
Smoke tests for the parts of the pipeline that are pure logic — no model
weights, no network access, no GPU required. These intentionally don't
touch FashionCLIP/Grounding DINO/OpenRouter directly; that would need real
model downloads and API keys, which don't belong in a fast test suite.

Run with: python -m pytest tests/ -v
"""

import base64
import io
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
import pytest

from indexer.preprocess import stable_image_id
from retriever.openrouter_client import OpenRouterClient, OpenRouterError
from retriever.phrase_parser import ParsedQuery, _decode_parsed_query, _heuristic_fallback
from retriever.rerank import ScoredCandidate, score_candidates
from retriever.scoring_utils import cosine, label_matches_phrase, normalize
import retriever.vlm_verify as vlm_verify


def _completion_response(content: str, status_code: int = 200, headers: dict | None = None):
    return httpx.Response(
        status_code,
        json={"choices": [{"message": {"content": content}}]},
        headers=headers,
        request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"),
    )


class _FakeHttpClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def post(self, url, headers, json):
        self.requests.append({"url": url, "headers": headers, "json": json})
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def close(self):
        pass


def test_label_matches_phrase_matches_when_label_in_phrase():
    assert label_matches_phrase("tie", "a red tie") is True


def test_label_matches_phrase_rejects_wrong_garment():
    assert label_matches_phrase("pants", "a red tie") is False


def test_label_matches_phrase_handles_compound_detector_labels():
    assert label_matches_phrase("raincoat jumpsuit", "a bright yellow raincoat") is True
    assert label_matches_phrase("pants jeans", "blue pants") is True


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


def test_heuristic_fallback_does_not_match_tie_inside_attire():
    parsed = _heuristic_fallback("professional business attire inside a modern office")
    assert parsed.garment_phrases == []
    assert any("business attire" in phrase for phrase in parsed.global_phrases)
    assert any("modern office" in phrase for phrase in parsed.scene_phrases)


def test_heuristic_fallback_keeps_action_in_whole_image_channel():
    parsed = _heuristic_fallback(
        "Someone wearing a blue shirt sitting on a park bench."
    )

    assert parsed.garment_phrases == ["a blue shirt"]
    assert "sitting" in parsed.scene_phrases
    assert all("sitting" not in phrase for phrase in parsed.garment_phrases)
    assert any("park bench" in phrase for phrase in parsed.scene_phrases)


def test_heuristic_fallback_routes_overall_style_to_global_channel():
    parsed = _heuristic_fallback("Casual weekend outfit for a city walk.")

    assert parsed.garment_phrases == []
    assert parsed.global_phrases == ["casual weekend outfit"]
    assert any("city walk" in phrase for phrase in parsed.scene_phrases)


def test_structured_phrase_response_requires_exact_string_arrays():
    parsed = _decode_parsed_query(
        '{"garment_phrases":[" red tie "],"scene_phrases":["formal setting"]}'
    )
    assert parsed.garment_phrases == ["red tie"]
    assert parsed.global_phrases == []

    with pytest.raises(ValueError):
        _decode_parsed_query('[]')
    with pytest.raises(ValueError):
        _decode_parsed_query(
            '{"garment_phrases":"red tie","scene_phrases":["formal setting"]}'
        )


def test_reranker_scores_action_and_style_against_whole_image_vectors():
    class FakeFashionEmbedder:
        def __init__(self):
            self.calls = []

        def encode_texts_batch(self, phrases):
            self.calls.append(list(phrases))
            return np.array([[1.0, 0.0] for _ in phrases])

    class FakeSceneClassifier:
        def __init__(self):
            self.calls = []

        def encode_text(self, phrase):
            self.calls.append(phrase)
            return np.array([0.0, 1.0])

    class FakeStore:
        def get_regions_for_images(self, image_ids):
            return {image_id: [] for image_id in image_ids}

        def get_scene_for_images(self, image_ids):
            return {
                "match": np.array([0.0, 1.0]),
                "miss": np.array([0.0, -1.0]),
            }

        def get_global_for_images(self, image_ids):
            return {
                "match": np.array([1.0, 0.0]),
                "miss": np.array([-1.0, 0.0]),
            }

    candidates = [
        {
            "image_id": image_id,
            "distance": 0.5,
            "metadata": {"source_path": f"{image_id}.jpg", "scene_label": ""},
        }
        for image_id in ("miss", "match")
    ]
    fashion_embedder = FakeFashionEmbedder()
    scene_classifier = FakeSceneClassifier()

    results = score_candidates(
        ParsedQuery(
            garment_phrases=[],
            scene_phrases=["sitting"],
            global_phrases=["casual weekend outfit"],
        ),
        candidates,
        fashion_embedder,
        scene_classifier,
        FakeStore(),
    )

    assert [result.image_id for result in results] == ["match", "miss"]
    assert fashion_embedder.calls == [["casual weekend outfit"]]
    assert scene_classifier.calls == ["sitting"]
    assert results[0].phrase_matches["casual weekend outfit"] > 0.99
    assert results[0].phrase_matches["sitting"] > 0.99


def test_stable_image_id_is_repeatable_and_relative_to_corpus_root():
    root = Path("corpus")
    path = root / "nested" / "look.jpg"
    assert stable_image_id(path, root) == stable_image_id(path, root)
    assert stable_image_id(path, root) != stable_image_id(root / "look.jpg", root)


def test_openrouter_client_sends_auth_schema_and_provider_requirement():
    fake_http = _FakeHttpClient([_completion_response("ok")])
    client = OpenRouterClient(api_key="test-key", http_client=fake_http)
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": "result", "strict": True, "schema": {"type": "object"}},
    }
    result = client.chat_completion(
        model="test/model",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=5,
        response_format=response_format,
    )

    assert result == "ok"
    request = fake_http.requests[0]
    assert request["url"].endswith("/chat/completions")
    assert request["headers"]["Authorization"] == "Bearer test-key"
    assert request["json"]["model"] == "test/model"
    assert request["json"]["response_format"] == response_format
    assert request["json"]["provider"] == {"require_parameters": True}


def test_openrouter_client_retries_transient_transport_error(monkeypatch):
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    fake_http = _FakeHttpClient([
        httpx.ReadTimeout("temporary timeout", request=request),
        _completion_response("recovered"),
    ])
    delays = []
    monkeypatch.setattr("retriever.openrouter_client.time.sleep", delays.append)
    client = OpenRouterClient(
        api_key="test-key",
        max_retries=1,
        backoff_seconds=0.01,
        http_client=fake_http,
    )

    result = client.chat_completion(
        model="test/model",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=5,
    )

    assert result == "recovered"
    assert len(fake_http.requests) == 2
    assert delays == [0.01]


def test_openrouter_client_bounds_rate_limit_retries(monkeypatch):
    fake_http = _FakeHttpClient([
        _completion_response("rate limited", status_code=429, headers={"Retry-After": "0"}),
        _completion_response("rate limited", status_code=429, headers={"Retry-After": "0"}),
        _completion_response("rate limited", status_code=429, headers={"Retry-After": "0"}),
    ])
    delays = []
    monkeypatch.setattr("retriever.openrouter_client.time.sleep", delays.append)
    client = OpenRouterClient(api_key="test-key", max_retries=2, http_client=fake_http)

    with pytest.raises(OpenRouterError, match="HTTP 429"):
        client.chat_completion(
            model="test/model",
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=5,
        )

    assert len(fake_http.requests) == 3
    assert delays == [0.0, 0.0]


def test_verification_decoder_rejects_string_false():
    with pytest.raises(ValueError):
        vlm_verify._decode_verification('{"match":"false","reason":"wrong type"}')


def test_verification_image_payload_is_bounded_jpeg(tmp_path):
    source = tmp_path / "large.png"
    Image.new("RGBA", (2000, 1000), (255, 0, 0, 128)).save(source)

    encoded, media_type = vlm_verify._encode_image_b64(str(source))
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as normalized:
        assert max(normalized.size) <= vlm_verify.VERIFY_MAX_IMAGE_DIMENSION
        assert normalized.mode == "RGB"
        assert normalized.format == "JPEG"
    assert media_type == "image/jpeg"


def test_verification_errors_are_unknown_and_not_sorted_as_matches(tmp_path, monkeypatch):
    source = tmp_path / "candidate.jpg"
    Image.new("RGB", (32, 32), "white").save(source)
    candidates = [
        ScoredCandidate(image_id="no", score=3.0, source_path=str(source), scene_label=""),
        ScoredCandidate(image_id="error", score=2.0, source_path=str(source), scene_label=""),
        ScoredCandidate(image_id="yes", score=1.0, source_path=str(source), scene_label=""),
    ]
    answers = iter([
        '{"match":false,"reason":"not a match"}',
        '{"match":"false","reason":"invalid provider output"}',
        '{"match":true,"reason":"all constraints match"}',
    ])
    calls = []

    class StubOpenRouterClient:
        def __init__(self, api_key):
            assert api_key == "test-key"

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return None

        def chat_completion(self, **kwargs):
            calls.append(kwargs)
            return next(answers)

    monkeypatch.setattr(vlm_verify.config, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(vlm_verify, "OpenRouterClient", StubOpenRouterClient)

    results = vlm_verify.verify_candidates("a white shirt", candidates)

    assert [result.candidate.image_id for result in results] == ["yes", "error", "no"]
    assert [result.verified for result in results] == [True, None, False]
    assert "verification error" in results[1].reason
    image_url = calls[0]["messages"][0]["content"][1]["image_url"]["url"]
    assert image_url.startswith("data:image/jpeg;base64,")
    assert calls[0]["response_format"] == vlm_verify.VERIFY_RESPONSE_FORMAT
