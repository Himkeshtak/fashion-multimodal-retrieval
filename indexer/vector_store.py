"""
Vector storage via Chroma (chosen per the assignment's own guidance: pick
the easiest, most convenient vector DB rather than hand-rolling one — the
ML logic is the thing being assessed, not database engineering).

Three collections, matching the two-stage retrieval design while keeping
FashionCLIP and vanilla-CLIP vectors in their own compatible spaces:

  global_embeddings  -- one vector per image, ANN-searched in Stage 1 (recall)
  region_embeddings  -- multiple vectors per image (one per detected garment),
                         only ever fetched by image_id for the Stage 2
                         candidate set, never ANN-searched directly. This
                         is what keeps Stage 2 cheap: it's a lookup over a
                         few hundred candidates, not a search over the
                         full corpus.
  scene_embeddings   -- one vanilla-CLIP vector per image, fetched by image_id
                         for Stage 2 scene/action scoring. It is ANN-searched
                         only for the independent vanilla-CLIP eval baseline.

Persisted to disk (PersistentClient) so re-running the retriever doesn't
require re-indexing every time.
"""

from typing import Any

import chromadb
import numpy as np
from chromadb.config import Settings

import config


class VectorStore:
    def __init__(self, persist_dir: str | None = None):
        self.client = chromadb.PersistentClient(
            path=persist_dir or str(config.VECTOR_DB_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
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

    def clear_image(self, image_id: str) -> None:
        """Remove a partial/old record before atomically replacing an image."""
        self.global_collection.delete(ids=[image_id])
        self.scene_collection.delete(ids=[image_id])
        self.region_collection.delete(where={"image_id": image_id})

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

    def has_complete_image(self, image_id: str) -> bool:
        """Return True when the required global and scene records exist.

        Region records are not required because an image can validly have no
        garment detections. Checking both required records lets an interrupted
        indexing run safely resume instead of accepting a partial write.
        """
        global_ids = self.global_collection.get(ids=[image_id], include=["metadatas"])["ids"]
        scene_ids = self.scene_collection.get(ids=[image_id], include=["metadatas"])["ids"]
        return bool(global_ids and scene_ids)

    def snapshot_image_status(self) -> tuple[set[str], set[str]]:
        """Return ``(complete_ids, any_ids)`` using one scan per collection.

        Indexing used to issue two point lookups and a metadata-filtered delete
        for every candidate image.  The filtered region delete becomes
        progressively more expensive as the collection grows.  A startup
        snapshot keeps resume semantics intact while making the common case --
        a brand-new image -- require no Chroma read/delete at all.

        ``any_ids`` includes region-only records, so a process interrupted
        before writing its global completion marker will still be cleared and
        rebuilt on the next run.
        """
        global_rows = self.global_collection.get(include=["metadatas"])
        scene_rows = self.scene_collection.get(include=["metadatas"])
        region_rows = self.region_collection.get(include=["metadatas"])

        global_ids = set(global_rows["ids"])
        scene_ids = set(scene_rows["ids"])
        region_image_ids = {
            metadata["image_id"]
            for metadata in region_rows.get("metadatas") or []
            if metadata and isinstance(metadata.get("image_id"), str)
        }
        complete_ids = global_ids & scene_ids
        any_ids = global_ids | scene_ids | region_image_ids
        return complete_ids, any_ids

    def reconstruct_index_metadata(self, image_ids: set[str]) -> dict[str, dict[str, Any]]:
        """Rebuild index-log rows for completed images from persisted records.

        The Chroma collections are the durable source of truth.  Reconstructing
        the human-readable log here means an interrupted run can resume without
        losing metadata for images whose completion markers were already
        committed before the interruption.
        """
        if not image_ids:
            return {}

        requested_ids = sorted(image_ids)
        global_rows = self.global_collection.get(
            ids=requested_ids,
            include=["metadatas"],
        )
        scene_rows = self.scene_collection.get(
            ids=requested_ids,
            include=["embeddings", "metadatas"],
        )
        region_rows = self.region_collection.get(include=["metadatas"])

        global_by_id = dict(zip(global_rows["ids"], global_rows["metadatas"]))
        scene_by_id = {
            image_id: (embedding, metadata)
            for image_id, embedding, metadata in zip(
                scene_rows["ids"],
                scene_rows["embeddings"],
                scene_rows["metadatas"],
            )
        }
        regions_by_id: dict[str, list[tuple[str, dict[str, Any]]]] = {
            image_id: [] for image_id in requested_ids
        }
        for region_id, metadata in zip(
            region_rows["ids"],
            region_rows.get("metadatas") or [],
        ):
            if not metadata:
                continue
            image_id = metadata.get("image_id")
            if image_id in image_ids:
                regions_by_id[image_id].append((region_id, metadata))

        entries: dict[str, dict[str, Any]] = {}
        for image_id in requested_ids:
            global_metadata = global_by_id.get(image_id)
            scene_row = scene_by_id.get(image_id)
            if global_metadata is None or scene_row is None:
                continue
            scene_embedding, scene_metadata = scene_row
            regions = sorted(regions_by_id[image_id], key=lambda row: row[0])
            entries[image_id] = {
                "image_id": image_id,
                "source_path": global_metadata["source_path"],
                "scene_label": scene_metadata.get(
                    "scene_label", global_metadata.get("scene_label", "")
                ),
                "scene_embedding": (
                    scene_embedding.tolist()
                    if hasattr(scene_embedding, "tolist")
                    else list(scene_embedding)
                ),
                "num_regions": len(regions),
                "region_labels": [metadata.get("label", "") for _, metadata in regions],
            }
        return entries

    def search_global(self, query_embedding: np.ndarray, top_n: int) -> list[dict[str, Any]]:
        """Stage 1 recall: ANN search over the whole corpus."""
        collection_size = self.global_collection.count()
        if collection_size == 0:
            return []
        results = self.global_collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_n, collection_size),
        )
        return [
            {"image_id": image_id, "distance": distance, "metadata": metadata}
            for image_id, distance, metadata in zip(
                results["ids"][0], results["distances"][0], results["metadatas"][0]
            )
        ]

    def search_scene_global(self, query_embedding: np.ndarray, top_n: int) -> list[dict[str, Any]]:
        """Vanilla-CLIP global-image baseline using the stored scene vectors."""
        collection_size = self.scene_collection.count()
        if collection_size == 0:
            return []
        results = self.scene_collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_n, collection_size),
        )
        image_ids = results["ids"][0]
        global_rows = self.global_collection.get(ids=image_ids, include=["metadatas"])
        global_metadata = dict(zip(global_rows["ids"], global_rows["metadatas"]))
        return [
            {
                "image_id": image_id,
                "distance": distance,
                "metadata": global_metadata.get(image_id, {}),
            }
            for image_id, distance in zip(image_ids, results["distances"][0])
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

    def get_global_for_images(self, image_ids: list[str]) -> dict[str, np.ndarray]:
        """Fetch FashionCLIP whole-image vectors for overall-style scoring."""
        if not image_ids:
            return {}
        results = self.global_collection.get(ids=image_ids, include=["embeddings"])
        return {
            img_id: np.array(embedding)
            for img_id, embedding in zip(results["ids"], results["embeddings"])
        }
