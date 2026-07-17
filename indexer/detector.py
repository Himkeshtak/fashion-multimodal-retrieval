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
        self.processor = AutoProcessor.from_pretrained(config.GROUNDING_DINO_MODEL)
        self.model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(config.GROUNDING_DINO_MODEL)
            .to(self.device)
            .eval()
        )
        # Grounding DINO expects a period-separated prompt string, e.g. "shirt. jacket. tie."
        self._prompt = ". ".join(config.GARMENT_VOCABULARY) + "."

    @torch.no_grad()
    def detect(self, image: Image.Image) -> list[Detection]:
        inputs = self.processor(images=image, text=self._prompt, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)

        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            box_threshold=config.DETECTOR_BOX_THRESHOLD,
            text_threshold=config.DETECTOR_TEXT_THRESHOLD,
            target_sizes=[image.size[::-1]],  # (height, width)
        )[0]

        detections = [
            Detection(label=label.strip(), score=float(score), box=tuple(box.tolist()))
            for label, score, box in zip(results["labels"], results["scores"], results["boxes"])
            if label.strip()  # occasionally returns an empty string match — drop it
        ]
        return detections
