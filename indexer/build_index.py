"""
Indexer CLI — orchestrates the full offline pipeline:

  raw image
    -> preprocess (validate, dedupe, resize)
    -> scene classification (vanilla CLIP, zero-shot)
    -> garment detection (Grounding DINO, open-vocab)
    -> region cropping
    -> region embeddings (FashionCLIP, one per detected garment)
    -> global embedding (FashionCLIP, whole image)
    -> vector store (global_embeddings + region_embeddings collections)

Run once per dataset (or incrementally — upserts mean re-running on the
same images is safe). Usage:

    python -m indexer.build_index --images data/raw/val_test2020 --out data/metadata
"""

import argparse
import json
import logging
import uuid
from pathlib import Path

from tqdm import tqdm

import config
from indexer.detector import GarmentDetector
from indexer.embedder import FashionClipEmbedder
from indexer.preprocess import Deduplicator, iter_image_paths, preprocess_image
from indexer.region_cropper import crop_regions
from indexer.scene_classifier import SceneClassifier
from indexer.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_index(images_dir: Path, metadata_out_dir: Path) -> None:
    logger.info("Loading models (scene classifier, detector, embedder)...")
    scene_classifier = SceneClassifier()
    detector = GarmentDetector()
    embedder = FashionClipEmbedder()
    store = VectorStore()

    deduplicator = Deduplicator()
    metadata_log = []

    image_paths = list(iter_image_paths(images_dir))
    logger.info("Found %d candidate image files under %s", len(image_paths), images_dir)

    for path in tqdm(image_paths, desc="Indexing"):
        image = preprocess_image(path, deduplicator)
        if image is None:
            continue  # corrupt or duplicate — already logged in preprocess.py

        image_id = str(uuid.uuid4())

        # -- scene / context -------------------------------------------------
        scene = scene_classifier.classify(image)

        # -- garment detection + region crops --------------------------------
        detections = detector.detect(image)
        regions = crop_regions(image, detections)

        # -- embeddings -------------------------------------------------------
        global_embedding = embedder.encode_image(image)
        region_embeddings = embedder.encode_images_batch([r.crop for r in regions]) if regions else []

        # -- persist to vector store ------------------------------------------
        store.add_global(
            image_id=image_id,
            embedding=global_embedding,
            metadata={
                "source_path": str(path),
                "scene_label": scene.label,
            },
        )
        store.add_scene(image_id=image_id, embedding=scene.embedding, scene_label=scene.label)

        region_ids = [f"{image_id}::{i}" for i in range(len(regions))]
        region_metadatas = [
            {
                "image_id": image_id,
                "label": region.label,
                "box": json.dumps(region.box),
                "detector_score": region.score,
            }
            for region in regions
        ]
        store.add_regions(image_id, region_ids, list(region_embeddings), region_metadatas)

        metadata_log.append({
            "image_id": image_id,
            "source_path": str(path),
            "scene_label": scene.label,
            "scene_embedding": scene.embedding.tolist(),
            "num_regions": len(regions),
            "region_labels": [r.label for r in regions],
        })

    metadata_out_dir.mkdir(parents=True, exist_ok=True)
    log_path = metadata_out_dir / "index_log.json"
    with open(log_path, "w") as f:
        json.dump(metadata_log, f, indent=2)

    logger.info("Indexed %d images. Metadata log written to %s", len(metadata_log), log_path)


def main():
    parser = argparse.ArgumentParser(description="Build the fashion image search index.")
    parser.add_argument("--images", type=Path, required=True, help="Directory of raw images to index.")
    parser.add_argument(
        "--out", type=Path, default=config.METADATA_DIR, help="Directory to write the metadata log."
    )
    args = parser.parse_args()
    build_index(args.images, args.out)


if __name__ == "__main__":
    main()
