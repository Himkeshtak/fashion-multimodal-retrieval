"""
Preprocessing: validate, resize, and deduplicate raw images before they
ever reach a model. Cheap operations run first so expensive model calls
(detection, embedding) never waste time on corrupt or duplicate files.
"""

import hashlib
import logging
from pathlib import Path
from typing import Iterator

import imagehash
from PIL import Image, ImageOps, UnidentifiedImageError

import config

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def stable_image_id(path: Path, images_dir: Path) -> str:
    """Create a deterministic ID from the image's corpus-relative path."""
    relative_path = path.resolve().relative_to(images_dir.resolve()).as_posix()
    return hashlib.sha256(relative_path.encode("utf-8")).hexdigest()


def iter_image_paths(root: Path) -> Iterator[Path]:
    """Yield every image file under `root`, recursively."""
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path


def load_and_validate(path: Path) -> Image.Image | None:
    """
    Open an image and verify it's actually readable.

    Returns None (rather than raising) for corrupt files, so a single bad
    file in a 500-1000+ image dataset doesn't kill a long indexing run.
    """
    try:
        img = Image.open(path)
        img.verify()  # cheap structural check
        img = Image.open(path)  # re-open: verify() consumes the file handle
        img = ImageOps.exif_transpose(img)  # respect camera orientation metadata
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        logger.warning("Skipping unreadable image %s: %s", path, exc)
        return None


def resize_max_dimension(img: Image.Image, max_dim: int = config.MAX_IMAGE_DIMENSION) -> Image.Image:
    """
    Resize so the longer side is at most `max_dim`, preserving aspect ratio.

    Why: FashionCLIP and Grounding DINO both internally resize to fixed
    input sizes anyway, so feeding them huge source images just costs I/O
    and RAM for no accuracy gain. Capping here keeps indexing throughput
    predictable regardless of how the source dataset was photographed.
    """
    w, h = img.size
    if max(w, h) <= max_dim:
        return img
    scale = max_dim / float(max(w, h))
    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)


class Deduplicator:
    """
    Perceptual-hash based deduplication.

    Why perceptual hash and not exact byte/MD5 hash: fashion datasets
    scraped from multiple sources commonly contain the same photo
    re-saved at different resolutions or compression levels, which have
    different bytes but should be treated as duplicates. Perceptual
    hashing (average hash) is robust to that while still being cheap
    (no model inference needed).
    """

    def __init__(self, hamming_threshold: int = 4):
        self.hamming_threshold = hamming_threshold
        self._seen_hashes: list[imagehash.ImageHash] = []

    def is_duplicate(self, img: Image.Image) -> bool:
        h = imagehash.average_hash(img)
        for seen in self._seen_hashes:
            if h - seen <= self.hamming_threshold:
                return True
        self._seen_hashes.append(h)
        return False


def preprocess_image(path: Path, deduplicator: Deduplicator) -> Image.Image | None:
    """Full preprocessing step for one image: validate, dedupe, resize."""
    img = load_and_validate(path)
    if img is None:
        return None
    if deduplicator.is_duplicate(img):
        logger.info("Skipping near-duplicate image %s", path)
        return None
    return resize_max_dimension(img)
