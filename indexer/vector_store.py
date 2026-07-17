"""
Vector storage via Chroma (chosen per the assignment's own guidance: pick
the easiest, most convenient vector DB rather than hand-rolling one — the
ML logic is the thing being assessed, not database engineering).

Two collections, matching the two-stage retrieval design:

  global_embeddings  -- one vector per image, ANN-searched in Stage 1 (recall)
  region_embeddings  -- multiple vectors per image (one per detected garment),
                         only ever fetched by image_id for the Stage 2
                         candidate set, never ANN-searched directly. This
                         is what keeps Stage 2 cheap: it's a lookup over a
                         few hundred candidates, not a search over the
                         full corpus.

Persisted to disk (PersistentClient) so re-running the retriever doesn't
require re-indexing every time.
"""

from typing import Any

import chromadb
import numpy as np

import config


class VectorStore:
    def __init__(self, persist_dir: str | None = None):
        self.client = chromadb.PersistentClient(path=persist_dir or str(config.VECTOR_DB_DIR))
        self.global_collection = self.client.get_or_create_collection(
            name="global_embeddings",
            metadata={"hnsw:space": "cosine"},
        )
        self.region_collection = self.client.get_or_create_collection(
            name="region_embeddings",
            metadata={"hnsw:space": "cosine"},
        )
        # Scene embeddings get their own collection rather than living only
        # in global_embeddings' metadata, because Chroma metadata values
        # must be scalars — a full embedding vector can't be stored there.
        # Mirrors region_embeddings' access pattern: never ANN-searched
        # directly, only fetched by image_id for the Stage-2 candidate set.
        self.scene_collection = self.client.get_or_create_collection(
            name="scene_embeddings",
            metadata={"hnsw:space": "cosine"},
        )

    # -- writes (indexer side) -------------------------------------------------

    def add_global(self, image_id: str, embedding: np.ndarray, metadata: dict[str, Any]) -> None:
        self.global_collection.upsert(
            ids=[image_id],
            embeddings=[embedding.tolist()],
            metadatas=[metadata],
        )

    def add_regions(
        self,
        image_id: str,
        region_ids: list[str],
        embeddings: list[np.ndarray],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not region_ids:
            return
        self.region_collection.upsert(
            ids=region_ids,
            embeddings=[e.tolist() for e in embeddings],
            metadatas=metadatas,
        )

    def add_scene(self, image_id: str, embedding: np.ndarray, scene_label: str) -> None:
        self.scene_collection.upsert(
            ids=[image_id],
            embeddings=[embedding.tolist()],
            metadatas=[{"image_id": image_id, "scene_label": scene_label}],
        )

    # -- reads (retriever side) -------------------------------------------------

    def search_global(self, query_embedding: np.ndarray, top_n: int) -> list[dict[str, Any]]:
        """Stage 1 recall: ANN search over the whole corpus."""
        results = self.global_collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_n,
        )
        return [
            {"image_id": image_id, "distance": distance, "metadata": metadata}
            for image_id, distance, metadata in zip(
                results["ids"][0], results["distances"][0], results["metadatas"][0]
            )
        ]

    def get_regions_for_images(self, image_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        """
        Stage 2 fetch: direct metadata-filtered lookup, NOT an ANN search.
        This is what keeps reranking cost independent of corpus size — it
        only ever touches the candidate set produced by Stage 1.
        """
        if not image_ids:
            return {}
        results = self.region_collection.get(
            where={"image_id": {"$in": image_ids}},
            include=["embeddings", "metadatas"],
        )
        by_image: dict[str, list[dict[str, Any]]] = {img_id: [] for img_id in image_ids}
        for embedding, metadata in zip(results["embeddings"], results["metadatas"]):
            by_image.setdefault(metadata["image_id"], []).append(
                {"embedding": np.array(embedding), "label": metadata["label"], "box": metadata["box"]}
            )
        return by_image

    def get_scene_for_images(self, image_ids: list[str]) -> dict[str, np.ndarray]:
        """Same lookup-by-id pattern as get_regions_for_images, for scene phrase scoring."""
        if not image_ids:
            return {}
        results = self.scene_collection.get(ids=image_ids, include=["embeddings"])
        return {img_id: np.array(embedding) for img_id, embedding in zip(results["ids"], results["embeddings"])}
