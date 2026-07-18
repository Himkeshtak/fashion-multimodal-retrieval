"""
Indexer CLI — orchestrates the full offline pipeline:

  raw image
    -> preprocess (validate, dedupe, resize)
    -> scene classification (vanilla CLIP, zero-shot)
    -> garment detection (Grounding DINO, open-vocab)
    -> region cropping
    -> region embeddings (FashionCLIP, one per detected garment)
    -> global embedding (FashionCLIP, whole image)
    -> vector store (global_embeddings + region_embeddings +
                     scene_embeddings collections)

Run once per dataset (or incrementally — upserts mean re-running on the
same images is safe). Usage:

    python -m indexer.build_index --images data/raw/val_test2020 --out data/metadata
"""

import argparse
import json
import logging
from pathlib import Path

from tqdm import tqdm

import config
from indexer.detector import GarmentDetector
from indexer.embedder import FashionClipEmbedder
from indexer.preprocess import Deduplicator, iter_image_paths, preprocess_image, stable_image_id
from indexer.region_cropper import crop_regions
from indexer.scene_classifier import SceneClassifier
from indexer.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _index_batch(
    batch,
    scene_classifier: SceneClassifier,
    detector: GarmentDetector,
    embedder: FashionClipEmbedder,
    store: VectorStore,
    crop_batch_size: int,
) -> dict[str, dict]:
    """Run every model on a microbatch and persist completed image records."""
    paths = [item[0] for item in batch]
    image_ids = [item[1] for item in batch]
    images = [item[2] for item in batch]
    clear_existing = [item[3] for item in batch]

    scenes = scene_classifier.classify_batch(images)
    detections_by_image = detector.detect_batch(images)
    regions_by_image = [
        crop_regions(image, detections)
        for image, detections in zip(images, detections_by_image)
    ]
    global_embeddings = embedder.encode_images_batch(images)

    flat_crops = [region.crop for regions in regions_by_image for region in regions]
    flat_region_embeddings = []
    for start in range(0, len(flat_crops), crop_batch_size):
        flat_region_embeddings.extend(
            embedder.encode_images_batch(flat_crops[start:start + crop_batch_size])
        )

    metadata_entries = {}
    region_offset = 0
    for path, image_id, scene, regions, global_embedding, should_clear in zip(
        paths,
        image_ids,
        scenes,
        regions_by_image,
        global_embeddings,
        clear_existing,
    ):
        region_embeddings = flat_region_embeddings[
            region_offset:region_offset + len(regions)
        ]
        region_offset += len(regions)

        # The global record is the completion marker and is written last.
        if should_clear:
            store.clear_image(image_id)
        region_ids = [f"{image_id}::{index}" for index in range(len(regions))]
        region_metadatas = [
            {
                "image_id": image_id,
                "label": region.label,
                "box": json.dumps(region.box),
                "detector_score": region.score,
            }
            for region in regions
        ]
        store.add_regions(image_id, region_ids, region_embeddings, region_metadatas)
        store.add_scene(image_id=image_id, embedding=scene.embedding, scene_label=scene.label)
        store.add_global(
            image_id=image_id,
            embedding=global_embedding,
            metadata={"source_path": str(path), "scene_label": scene.label},
        )

        metadata_entries[image_id] = {
            "image_id": image_id,
            "source_path": str(path),
            "scene_label": scene.label,
            "scene_embedding": scene.embedding.tolist(),
            "num_regions": len(regions),
            "region_labels": [region.label for region in regions],
        }
    return metadata_entries


def build_index(
    images_dir: Path,
    metadata_out_dir: Path,
    persist_dir: Path | None = None,
    limit: int | None = None,
    batch_size: int = 1,
    crop_batch_size: int = 16,
) -> dict[str, int]:
    logger.info("Loading models (scene classifier, detector, embedder)...")
    scene_classifier = SceneClassifier()
    detector = GarmentDetector()
    embedder = FashionClipEmbedder()
    store = VectorStore(persist_dir=str(persist_dir) if persist_dir else None)
    complete_image_ids, existing_image_ids = store.snapshot_image_status()
    logger.info(
        "Loaded index status: %d complete images, %d images with any records",
        len(complete_image_ids),
        len(existing_image_ids),
    )

    deduplicator = Deduplicator()
    log_path = metadata_out_dir / "index_log.json"
    metadata_by_id = store.reconstruct_index_metadata(complete_image_ids)
    if log_path.exists():
        try:
            existing_log = {
                entry["image_id"]: entry
                for entry in json.loads(log_path.read_text())
                if entry["image_id"] in complete_image_ids
            }
            # Preserve any future log-only fields while letting the durable
            # vector-store reconstruction win for canonical fields.
            for image_id, reconstructed in metadata_by_id.items():
                existing_log.setdefault(image_id, {}).update(reconstructed)
            metadata_by_id = existing_log
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            logger.warning("Ignoring unreadable existing metadata log at %s", log_path)

    image_paths = list(iter_image_paths(images_dir))
    if limit is not None:
        image_paths = image_paths[:limit]
    logger.info("Found %d candidate image files under %s", len(image_paths), images_dir)

    indexed_count = 0
    skipped_existing_count = 0
    skipped_invalid_or_duplicate_count = 0

    if batch_size < 1 or crop_batch_size < 1:
        raise ValueError("batch_size and crop_batch_size must be positive")

    pending = []
    progress = tqdm(total=len(image_paths), desc="Indexing")
    for path in image_paths:
        image = preprocess_image(path, deduplicator)
        if image is None:
            skipped_invalid_or_duplicate_count += 1
            progress.update(1)
            continue

        image_id = stable_image_id(path, images_dir)
        if image_id in complete_image_ids:
            skipped_existing_count += 1
            progress.update(1)
            continue

        pending.append((path, image_id, image, image_id in existing_image_ids))
        if len(pending) == batch_size:
            metadata_by_id.update(_index_batch(
                pending,
                scene_classifier,
                detector,
                embedder,
                store,
                crop_batch_size,
            ))
            indexed_count += len(pending)
            progress.update(len(pending))
            pending = []

    if pending:
        metadata_by_id.update(_index_batch(
            pending,
            scene_classifier,
            detector,
            embedder,
            store,
            crop_batch_size,
        ))
        indexed_count += len(pending)
        progress.update(len(pending))
    progress.close()

    metadata_out_dir.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as f:
        json.dump(
            sorted(metadata_by_id.values(), key=lambda entry: entry["source_path"]),
            f,
            indent=2,
        )

    summary = {
        "candidates": len(image_paths),
        "indexed": indexed_count,
        "skipped_existing": skipped_existing_count,
        "skipped_invalid_or_duplicate": skipped_invalid_or_duplicate_count,
    }
    logger.info("Index summary: %s. Metadata log written to %s", summary, log_path)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Build the fashion image search index.")
    parser.add_argument("--images", type=Path, required=True, help="Directory of raw images to index.")
    parser.add_argument(
        "--out", type=Path, default=config.METADATA_DIR, help="Directory to write the metadata log."
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=config.VECTOR_DB_DIR,
        help="Directory for the persistent Chroma index.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Deterministically index only the first N sorted image paths.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of full images per model microbatch.",
    )
    parser.add_argument(
        "--crop-batch-size",
        type=int,
        default=16,
        help="Number of detected garment crops per FashionCLIP batch.",
    )
    args = parser.parse_args()
    build_index(
        args.images,
        args.out,
        persist_dir=args.persist_dir,
        limit=args.limit,
        batch_size=args.batch_size,
        crop_batch_size=args.crop_batch_size,
    )


if __name__ == "__main__":
    main()
