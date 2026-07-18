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
        self.model = CLIPModel.from_pretrained(
            config.SCENE_CLIP_MODEL,
            revision=config.SCENE_CLIP_REVISION,
            cache_dir=config.MODEL_CACHE_DIR,
        ).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(
            config.SCENE_CLIP_MODEL,
            revision=config.SCENE_CLIP_REVISION,
            cache_dir=config.MODEL_CACHE_DIR,
            use_fast=False,
        )

        # Pre-encode the scene prompts once at startup, not per image —
        # this is a fixed vocabulary, so re-encoding it every call would be
        # pure waste at indexing scale.
        with torch.no_grad():
            text_inputs = self.processor(
                text=config.SCENE_PROMPTS,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.model.config.text_config.max_position_embeddings,
            ).to(self.device)
            text_features = self.model.get_text_features(**text_inputs)
            self._prompt_embeddings = torch.nn.functional.normalize(text_features, dim=-1)

    @torch.no_grad()
    def encode_text(self, text: str) -> np.ndarray:
        """Encode free text in the same vanilla-CLIP space as scene images."""
        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.model.config.text_config.max_position_embeddings,
        ).to(self.device)
        features = self.model.get_text_features(**inputs)
        return torch.nn.functional.normalize(features, dim=-1).squeeze(0).cpu().numpy()

    @torch.no_grad()
    def classify(self, image: Image.Image) -> SceneResult:
        return self.classify_batch([image])[0]

    @torch.no_grad()
    def classify_batch(self, images: list[Image.Image]) -> list[SceneResult]:
        """Batch scene classification to amortize model overhead."""
        if not images:
            return []
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        image_features = self.model.get_image_features(**inputs)
        image_embeddings = torch.nn.functional.normalize(image_features, dim=-1)

        similarities = image_embeddings @ self._prompt_embeddings.T
        probs = similarities.softmax(dim=-1)

        results = []
        for row_index in range(len(images)):
            row_similarities = similarities[row_index]
            row_probs = probs[row_index]
            scores = {
                prompt: float(row_probs[prompt_index])
                for prompt_index, prompt in enumerate(config.SCENE_PROMPTS)
            }
            best_idx = int(row_similarities.argmax())
            results.append(SceneResult(
                label=config.SCENE_PROMPTS[best_idx],
                embedding=image_embeddings[row_index].cpu().numpy(),
                scores=scores,
            ))
        return results
