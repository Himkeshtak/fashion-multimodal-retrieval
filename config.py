"""
Central configuration for the indexer and retriever pipelines.

Everything that is a "tunable decision" rather than "core logic" lives here,
so swapping a model or vocabulary never means hunting through pipeline code.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_IMAGES_DIR = DATA_DIR / "raw"
METADATA_DIR = DATA_DIR / "metadata"
VECTOR_DB_DIR = DATA_DIR / "vector_store"

for _dir in (RAW_IMAGES_DIR, METADATA_DIR, VECTOR_DB_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
# FashionCLIP: domain-adapted CLIP (ViT-B/32 backbone) fine-tuned on fashion
# image-text pairs. Used for BOTH the global (whole-image) embedding and the
# per-region (cropped garment) embedding — same weights, different crops.
# Why: it understands garment-specific vocabulary (fabric, silhouette,
# fine-grained color/pattern terms) far better than vanilla CLIP.
FASHION_CLIP_MODEL = "patrickjohncyh/fashion-clip"

# Vanilla CLIP: used ONLY for scene/context classification, deliberately
# NOT FashionCLIP. Reasoning: FashionCLIP was fine-tuned on garment product
# photography, which narrows its general world/scene knowledge. Scene
# understanding ("office interior" vs "park") is a general-vision task, so
# the broader, un-fine-tuned CLIP is the better fit here.
SCENE_CLIP_MODEL = "openai/clip-vit-base-patch32"

# Open-vocabulary detector for garment localization. Grounding DINO's image
# backbone is a Swin Transformer (NOT a ViT) — worth being precise about,
# since it's easy to assume every transformer-based vision component here
# is a ViT. Swin's windowed, hierarchical attention is what makes it suited
# to dense detection tasks, which is why detectors use it over plain ViT.
GROUNDING_DINO_MODEL = "IDEA-Research/grounding-dino-tiny"

# Claude models used for query understanding and optional verification.
# Model strings per Anthropic's current lineup.
PHRASE_PARSER_MODEL = "claude-haiku-4-5-20251001"  # cheap, fast, structured JSON out
VLM_VERIFY_MODEL = "claude-sonnet-5"               # stronger vision reasoning for the precision pass

# ---------------------------------------------------------------------------
# Vocabularies
# ---------------------------------------------------------------------------
# Garment vocabulary used to prompt the open-vocab detector. Kept as a flat
# list (not a fixed trained class head) precisely so new garment types can be
# added by editing this list — this is what keeps the detector zero-shot.
GARMENT_VOCABULARY = [
    "shirt", "t-shirt", "blouse", "sweater", "cardigan", "hoodie",
    "jacket", "blazer", "coat", "raincoat", "vest",
    "dress", "skirt", "pants", "jeans", "shorts", "jumpsuit",
    "tie", "scarf", "hat", "glove", "belt", "bag", "shoe", "watch",
]

# Scene/context prompts for zero-shot classification. Phrased as full
# sentences because CLIP's text tower was trained on captions, not bare
# nouns — full-sentence prompts consistently score better than single words.
SCENE_PROMPTS = [
    "a photo of a person indoors in an office",
    "a photo of a person on an urban city street",
    "a photo of a person in a park",
    "a photo of a person at home indoors",
]

# ---------------------------------------------------------------------------
# Retrieval parameters
# ---------------------------------------------------------------------------
STAGE1_RECALL_TOP_N = 200      # candidates pulled from the full corpus via ANN search
FINAL_TOP_K = 10               # results returned to the user
DETECTOR_BOX_THRESHOLD = 0.30  # Grounding DINO box confidence threshold
DETECTOR_TEXT_THRESHOLD = 0.25 # Grounding DINO text-match threshold
MAX_IMAGE_DIMENSION = 1024     # preprocessing resize cap, keeps embedding cost bounded

# ---------------------------------------------------------------------------
# API keys (loaded from .env — see .env.example)
# ---------------------------------------------------------------------------
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
