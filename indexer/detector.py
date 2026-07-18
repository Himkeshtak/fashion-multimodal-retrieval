"""
Garment detection via Grounding DINO (open-vocabulary object detection).

Why an open-vocab detector instead of a trained fashion-segmentation model
(e.g. a Mask-RCNN fine-tuned on Fashionpedia): it needs zero labeled
training data for THIS project, and new garment types can be added by
appending a string to config.GARMENT_VOCABULARY rather than retraining
anything. The tradeoff, documented honestly: it returns boxes, not
pixel-accurate masks, and its recall on unusual poses/occlusion is weaker
than a fashion-specific segmenter would be. That's an acceptable tradeoff
here because the region embedding step below only needs a reasonably tight
crop, not a perfect mask.
"""

from dataclasses import dataclass

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

import config


@dataclass
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]  # (x0, y0, x1, y1) in pixel coords


class GarmentDetector:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(
            config.GROUNDING_DINO_MODEL,
            revision=config.GROUNDING_DINO_REVISION,
            cache_dir=config.MODEL_CACHE_DIR,
        )
        self.processor.image_processor.size = {
            "shortest_edge": config.DETECTOR_SHORTEST_EDGE,
            "longest_edge": config.DETECTOR_LONGEST_EDGE,
        }
        self.model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(
                config.GROUNDING_DINO_MODEL,
                revision=config.GROUNDING_DINO_REVISION,
                cache_dir=config.MODEL_CACHE_DIR,
            )
            .to(self.device)
            .eval()
        )
        # Grounding DINO expects a period-separated prompt string, e.g. "shirt. jacket. tie."
        self._prompt = ". ".join(config.GARMENT_VOCABULARY) + "."

    @torch.no_grad()
    def detect(self, image: Image.Image) -> list[Detection]:
        return self.detect_batch([image])[0]

    @torch.no_grad()
    def detect_batch(self, images: list[Image.Image]) -> list[list[Detection]]:
        """Batch garment detection to amortize the Grounding DINO forward pass."""
        if not images:
            return []
        inputs = self.processor(
            images=images,
            text=[self._prompt] * len(images),
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        outputs = self.model(**inputs)

        batch_results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=config.DETECTOR_BOX_THRESHOLD,
            text_threshold=config.DETECTOR_TEXT_THRESHOLD,
            target_sizes=[image.size[::-1] for image in images],
        )

        detections_by_image = []
        for results in batch_results:
            label_key = "text_labels" if "text_labels" in results else "labels"
            detections = [
                Detection(label=label.strip(), score=float(score), box=tuple(box.tolist()))
                for label, score, box in zip(
                    results[label_key], results["scores"], results["boxes"]
                )
                if label.strip()
            ]
            detections_by_image.append(detections)
        return detections_by_image
