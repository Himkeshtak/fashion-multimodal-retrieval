"""
Scene / context classification via zero-shot CLIP.

Deliberately uses vanilla CLIP rather than FashionCLIP — see config.py for
the reasoning. This module returns both a discrete label (for human-readable
metadata and debugging) AND the continuous embedding (what the retriever
actually scores scene-phrases against). Returning only the label would
throw away information: "a park bench" and "an urban street" might both be
outdoor scenes with graded similarity that a hard label collapses.
"""

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

import config


@dataclass
class SceneResult:
    label: str
    embedding: np.ndarray  # L2-normalized, shape (D,)
    scores: dict[str, float]  # all prompt scores, useful for debugging/logging


class SceneClassifier:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(config.SCENE_CLIP_MODEL).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(config.SCENE_CLIP_MODEL)

        # Pre-encode the scene prompts once at startup, not per image —
        # this is a fixed vocabulary, so re-encoding it every call would be
        # pure waste at indexing scale.
        with torch.no_grad():
            text_inputs = self.processor(
                text=config.SCENE_PROMPTS, return_tensors="pt", padding=True
            ).to(self.device)
            text_features = self.model.get_text_features(**text_inputs)
            self._prompt_embeddings = torch.nn.functional.normalize(text_features, dim=-1)

    @torch.no_grad()
    def classify(self, image: Image.Image) -> SceneResult:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        image_features = self.model.get_image_features(**inputs)
        image_embedding = torch.nn.functional.normalize(image_features, dim=-1)

        similarities = (image_embedding @ self._prompt_embeddings.T).squeeze(0)  # (num_prompts,)
        probs = similarities.softmax(dim=-1)

        scores = {
            prompt: float(probs[i])
            for i, prompt in enumerate(config.SCENE_PROMPTS)
        }
        best_idx = int(similarities.argmax())

        return SceneResult(
            label=config.SCENE_PROMPTS[best_idx],
            embedding=image_embedding.squeeze(0).cpu().numpy(),
            scores=scores,
        )
