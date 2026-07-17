"""
Crop detected garment regions out of the source image.

Deliberately the simplest module in the codebase — no model inference here.
Kept as its own file (rather than inlined into detector.py or embedder.py)
so the crop strategy — padding, minimum size filtering — can be tuned
independently of both detection and embedding.
"""

from dataclasses import dataclass

from PIL import Image

from indexer.detector import Detection

MIN_REGION_SIDE_PX = 20   # discard slivers too small to embed meaningfully
CROP_PADDING_FRACTION = 0.05  # small padding so tight boxes don't clip garment edges


@dataclass
class Region:
    label: str
    score: float
    box: tuple[float, float, float, float]
    crop: Image.Image


def crop_regions(image: Image.Image, detections: list[Detection]) -> list[Region]:
    regions = []
    img_w, img_h = image.size

    for det in detections:
        x0, y0, x1, y1 = det.box
        w, h = x1 - x0, y1 - y0
        if w < MIN_REGION_SIDE_PX or h < MIN_REGION_SIDE_PX:
            continue

        pad_x, pad_y = w * CROP_PADDING_FRACTION, h * CROP_PADDING_FRACTION
        x0 = max(0, x0 - pad_x)
        y0 = max(0, y0 - pad_y)
        x1 = min(img_w, x1 + pad_x)
        y1 = min(img_h, y1 + pad_y)

        crop = image.crop((x0, y0, x1, y1))
        regions.append(Region(label=det.label, score=det.score, box=(x0, y0, x1, y1), crop=crop))

    return regions
