"""
Stage 2: rerank via sum-of-max late interaction.

This is the module that actually solves the compositional-binding problem
vanilla CLIP has. Instead of comparing one pooled query vector to one
pooled image vector, each parsed garment/scene phrase is scored
independently against the image's own region/scene vectors, and only the
BEST match per phrase counts — then those per-phrase maximums are summed
into one final score. This is the same aggregation rule ColBERT uses for
text retrieval (MaxSim) and FILIP uses for cross-modal retrieval, applied
here at region/phrase granularity instead of raw token granularity, which
is a better fit for fashion since garments are naturally region-sized.

Why sum-of-max and not averaging the phrase embeddings together first:
averaging would collapse "red tie" and "white shirt" back into one blended
vector before comparison — exactly the bag-of-words failure this whole
design exists to avoid. Scoring each phrase independently and only then
combining scores keeps every phrase's binding intact through to the final
number.
"""

from dataclasses import dataclass, field

import numpy as np

from indexer.embedder import FashionClipEmbedder
from indexer.scene_classifier import SceneClassifier
from indexer.vector_store import VectorStore
from retriever.phrase_parser import ParsedQuery
from retriever.scoring_utils import cosine, label_matches_phrase, normalize


@dataclass
class ScoredCandidate:
    image_id: str
    score: float
    source_path: str
    scene_label: str
    phrase_matches: dict[str, float] = field(default_factory=dict)  # phrase -> best similarity, for debugging


def _embed_scene_phrase(scene_classifier: SceneClassifier, phrase: str) -> np.ndarray:
    """
    Scene phrases are scored in the vanilla-CLIP space, matching how scene
    embeddings were produced at index time (see scene_classifier.py) —
    scoring them with FashionCLIP instead would compare vectors from two
    different embedding spaces, which is meaningless despite both being
    cosine similarities.
    """
    inputs = scene_classifier.processor(text=[phrase], return_tensors="pt", padding=True).to(
        scene_classifier.device
    )
    features = scene_classifier.model.get_text_features(**inputs)
    embedding = features.detach().cpu().numpy().squeeze(0)
    return normalize(embedding)


def score_candidates(
    parsed_query: ParsedQuery,
    candidates: list[dict],
    fashion_embedder: FashionClipEmbedder,
    scene_classifier: SceneClassifier,
    store: VectorStore,
) -> list[ScoredCandidate]:
    image_ids = [c["image_id"] for c in candidates]
    regions_by_image = store.get_regions_for_images(image_ids)
    scene_by_image = store.get_scene_for_images(image_ids)

    garment_phrase_embeddings = {
        phrase: fashion_embedder.encode_text(phrase) for phrase in parsed_query.garment_phrases
    }
    scene_phrase_embeddings = {
        phrase: _embed_scene_phrase(scene_classifier, phrase) for phrase in parsed_query.scene_phrases
    }

    scored = []
    for candidate in candidates:
        image_id = candidate["image_id"]
        metadata = candidate["metadata"]
        regions = regions_by_image.get(image_id, [])
        scene_embedding = scene_by_image.get(image_id)

        total_score = 0.0
        phrase_matches: dict[str, float] = {}

        for phrase, phrase_embedding in garment_phrase_embeddings.items():
            candidate_regions = [r for r in regions if label_matches_phrase(r["label"], phrase)] or regions
            if not candidate_regions:
                continue
            best = max(cosine(phrase_embedding, r["embedding"]) for r in candidate_regions)
            total_score += best
            phrase_matches[phrase] = best

        for phrase, phrase_embedding in scene_phrase_embeddings.items():
            if scene_embedding is None:
                continue
            sim = cosine(phrase_embedding, scene_embedding)
            total_score += sim
            phrase_matches[phrase] = sim

        # Fallback: a query with no parsed phrases (or a candidate with no
        # region/scene matches at all) still gets ranked by Stage 1's
        # pooled-embedding distance rather than being dropped to zero.
        if not phrase_matches:
            total_score = 1.0 - candidate["distance"]

        scored.append(ScoredCandidate(
            image_id=image_id,
            score=total_score,
            source_path=metadata.get("source_path", ""),
            scene_label=metadata.get("scene_label", ""),
            phrase_matches=phrase_matches,
        ))

    scored.sort(key=lambda c: c.score, reverse=True)
    return scored
