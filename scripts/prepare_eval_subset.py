"""Create a deterministic, validated 1,000-image Fashionpedia eval corpus.

The source archive contains 3,200 images while the official validation JSON
labels 1,158 of them. This script ranks those labeled filenames by SHA-256,
validates and perceptually deduplicates them, then hard-links the first N valid
unique images into a frozen corpus directory. A copy fallback is used when the
filesystem cannot create hard links.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

from indexer.preprocess import Deduplicator, load_and_validate


def ranked_filenames(annotation_path: Path) -> list[str]:
    data = json.loads(annotation_path.read_text())
    filenames = {entry["file_name"] for entry in data["images"]}
    return sorted(
        filenames,
        key=lambda name: (hashlib.sha256(name.encode("utf-8")).hexdigest(), name),
    )


def prepare_subset(
    annotation_path: Path,
    source_dir: Path,
    output_dir: Path,
    manifest_path: Path,
    count: int,
) -> list[dict]:
    existing_images = [
        path for path in output_dir.glob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ] if output_dir.exists() else []
    if existing_images:
        raise RuntimeError(
            f"Refusing to mix a new manifest with {len(existing_images)} existing images in {output_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    deduplicator = Deduplicator()
    selected = []

    for filename in ranked_filenames(annotation_path):
        source = source_dir / filename
        if not source.exists():
            continue
        image = load_and_validate(source)
        if image is None or deduplicator.is_duplicate(image):
            continue

        destination = output_dir / filename
        try:
            os.link(source, destination)
            link_type = "hardlink"
        except OSError:
            shutil.copy2(source, destination)
            link_type = "copy"

        selected.append({
            "file_name": filename,
            "source_path": str(source),
            "eval_path": str(destination),
            "selection_hash": hashlib.sha256(filename.encode("utf-8")).hexdigest(),
            "materialization": link_type,
        })
        if len(selected) == count:
            break

    if len(selected) != count:
        raise RuntimeError(f"Only found {len(selected)} valid unique images; requested {count}")

    manifest = {
        "selection": "SHA-256(file_name) order over Fashionpedia validation annotations",
        "count": len(selected),
        "annotation_path": str(annotation_path),
        "source_dir": str(source_dir),
        "images": selected,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a deterministic Fashionpedia eval subset.")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    args = parser.parse_args()
    selected = prepare_subset(
        args.annotations, args.source, args.output, args.manifest, args.count
    )
    print(f"Prepared {len(selected)} images in {args.output}")
    print(f"Manifest: {args.manifest}")


if __name__ == "__main__":
    main()
