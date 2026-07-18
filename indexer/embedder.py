"""
FashionCLIP wrapper — the single embedding model shared by three call sites:

  1. indexer: one call per detected garment region (region embeddings)
  2. indexer: one call per full image (global embedding, for Stage-1 recall)
  3. retriever: one call per query / per parsed garment phrase (text embeddings)

Loading it once and exposing encode_image / encode_text keeps all three
call sites guaranteed to be in the same embedding space — a common bug in
retrieval systems is accidentally using two different model versions or
checkpoints for the indexed vectors versus the query vectors, which
silently degrades every similarity score. Centralizing the model here
makes that class of bug structurally harder to introduce.
"""

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

import config


class FashionClipEmbedder:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(
            config.FASHION_CLIP_MODEL,
            revision=config.FASHION_CLIP_REVISION,
            cache_dir=config.MODEL_CACHE_DIR,
        ).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(
            config.FASHION_CLIP_MODEL,
            revision=config.FASHION_CLIP_REVISION,
            cache_dir=config.MODEL_CACHE_DIR,
            use_fast=False,
        )

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        features = self.model.get_image_features(**inputs)
        return torch.nn.functional.normalize(features, dim=-1).squeeze(0).cpu().numpy()

    @torch.no_grad()
    def encode_images_batch(self, images: list[Image.Image]) -> np.ndarray:
        """Batched version — used when a single image yields multiple region crops."""
        if not images:
            return np.empty((0, self.model.config.projection_dim))
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        features = self.model.get_image_features(**inputs)
        return torch.nn.functional.normalize(features, dim=-1).cpu().numpy()

    @torch.no_grad()
    def encode_text(self, text: str) -> np.ndarray:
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
    def encode_texts_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.model.config.projection_dim))
        inputs = self.processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.model.config.text_config.max_position_embeddings,
        ).to(self.device)
        features = self.model.get_text_features(**inputs)
        return torch.nn.functional.normalize(features, dim=-1).cpu().numpy()
