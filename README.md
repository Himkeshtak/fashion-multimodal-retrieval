# Multimodal Fashion & Context Retrieval

An image search engine that retrieves fashion images from natural language
descriptions — covering garment attributes, scene/context, and overall
style — built for the Glance ML Internship assignment.

This README explains not just *what* each component does, but *why* it's
built that way. Every design decision below is a direct response to a
specific failure mode the assignment is testing for.

---

## 1. The problem this architecture is solving

The assignment's hint calls out the core challenge directly: architectures
like CLIP provide a strong zero-shot baseline but struggle with
**compositionality** — distinguishing "red shirt with blue pants" from
"blue shirt with red pants." This isn't an implementation detail to patch
around; it's a structural property of how CLIP-style models work.

CLIP encodes an image by splitting it into patches, running them through a
Vision Transformer, and **pooling everything into one vector** (the `[CLS]`
token). That pooling step is where the problem originates: once "red,"
"shirt," "blue," and "pants" are all blended into a single vector, there is
no way to recover which color belonged to which garment. A query for "a
red tie and a white shirt" can score highly against an image with a white
tie and a red shirt, because the pooled representation treats attributes
and objects as an unordered bag, not a structured scene.

Every architectural choice in this repository exists to keep that
structure intact instead of collapsing it.

---

## 2. Architecture overview

Two independent pipelines, communicating only through a shared vector
store — this is deliberate, and is what the assignment's "is your logic
separated from your data" criterion is asking about.

```
Indexer (offline, run once)          Retriever (run per query)
─────────────────────────            ──────────────────────────
raw image                            query text
  │                                    │
  ├─ preprocess & dedupe               ├─ LLM phrase parser
  ├─ scene classifier (CLIP)           │    → garment phrases
  ├─ garment detector (Grounding DINO) │    → scene phrases
  │    → crop regions                  │
  ├─ FashionCLIP: region embeddings    ├─ Stage 1: ANN recall (global)
  ├─ FashionCLIP: global embedding     ├─ Stage 2: sum-of-max rerank
  └─ write to vector store             │    (region + scene phrases)
                                       └─ Stage 3 (optional): VLM verify
```

---

## 3. Indexer — step by step, with reasoning

### 3.1 `indexer/preprocess.py` — validate, dedupe, resize

**What:** opens every image, discards unreadable files, removes
near-duplicates via perceptual hashing, resizes so the longer side is
capped at 1024px.

**Why perceptual hashing, not exact byte hashing:** fashion datasets
aggregated from multiple sources commonly contain the same photo re-saved
at different resolutions or compression levels — different bytes, same
image. Perceptual hashing (`imagehash.average_hash`) catches this; exact
hashing wouldn't.

**Why resize before anything else:** every downstream model (FashionCLIP,
Grounding DINO) internally resizes to a fixed input size anyway. Feeding
them full-resolution source photos costs I/O and memory for zero accuracy
benefit, and at dataset scale that cost compounds. Capping it up front
keeps indexing throughput predictable regardless of how the source images
were originally shot.

### 3.2 `indexer/scene_classifier.py` — zero-shot scene tagging

**What:** classifies each image against a fixed set of scene prompts
("an office," "an urban street," "a park," "at home") using **vanilla
CLIP**, not FashionCLIP.

**Why vanilla CLIP specifically:** FashionCLIP was fine-tuned on garment
product photography (Farfetch listings), which narrows its general scene
and world knowledge in exchange for sharper fashion vocabulary. Scene
classification is a general-vision task, unrelated to that fine-tuning, so
the broader, un-specialized CLIP checkpoint is the better tool for this
one job. Using two different CLIP variants for two different jobs — rather
than forcing one model to do everything — is a direct application of "use
the right tool per sub-task" rather than "one model must do it all."

**Why both a label AND an embedding are stored:** a discrete label like
`"a park"` is useful for debugging and human-readable metadata, but the
retriever needs the continuous embedding to score scene *phrases* like "a
park bench" or "city walk," which won't exactly match any of the four
fixed prompts. Storing only the label would throw away exactly the
information needed for graded, fine-grained scene matching.

### 3.3 `indexer/detector.py` — open-vocabulary garment detection

**What:** runs Grounding DINO with a fixed garment vocabulary
(`config.GARMENT_VOCABULARY`) to get bounding boxes for every detected
garment in the image.

**Why an open-vocabulary detector instead of a trained segmentation model
(e.g., a Fashionpedia-trained Mask R-CNN):** zero labeled training data is
required for this project, and new garment types can be added by
appending a string to a config list rather than retraining a model. This
directly satisfies the "zero-shot capability" criterion the assignment
evaluates on.

**Why Grounding DINO's image backbone is a Swin Transformer, not a ViT —
and why that's the correct choice, not an inconsistency:** Swin's
windowed, hierarchical attention is specifically suited to dense,
multi-scale detection tasks, which is why detectors use it over a plain
ViT (which produces a single fixed-resolution patch grid, better suited to
whole-image classification/embedding than to localizing many small
objects at different scales). ViT still appears elsewhere in this
pipeline — see §3.5 — just not here.

**Honest limitation:** this returns boxes, not pixel-accurate masks, and
its recall on unusual poses or heavy occlusion is weaker than a
fashion-specific trained segmenter would be. That's an accepted tradeoff:
the region-embedding step only needs a reasonably tight crop, not a
perfect mask.

### 3.4 `indexer/region_cropper.py` — turning boxes into crops

**What:** crops each detected box out of the source image, with a small
padding margin so tight boxes don't clip garment edges, and discards boxes
below a minimum pixel size.

**Why this is its own module, not folded into the detector:** the crop
strategy (padding amount, minimum size) is a tunable decision independent
of *how* boxes were produced. Keeping it separate means the padding logic
can be adjusted without touching detection code, and vice versa.

### 3.5 `indexer/embedder.py` — FashionCLIP, used three ways

**What:** wraps a single FashionCLIP model (`patrickjohncyh/fashion-clip`,
built on a ViT-B/32 backbone) and exposes `encode_image` / `encode_text`.
This is the module where ViT actually appears in this pipeline — used for:

1. **Region embeddings** — one call per cropped garment (§3.3 → §3.4 → here).
2. **Global embeddings** — one call per full image, for Stage 1 recall.
3. **Query/phrase text embeddings** — reused by the retriever (§4).

**Why one shared class for all three, rather than three separate model
instances:** if the indexed vectors and the query vectors ever came from
different model checkpoints, similarity scores would silently degrade —
this is a common, hard-to-notice bug in retrieval systems. Centralizing
the model in one class makes that class of bug structurally harder to
introduce, since there's only one place the model is ever loaded.

### 3.6 `indexer/vector_store.py` — three Chroma collections

**What:** wraps a persistent Chroma client with three collections:

| Collection | Contents | Access pattern |
|---|---|---|
| `global_embeddings` | one vector per image | ANN-searched (Stage 1) |
| `region_embeddings` | multiple vectors per image | fetched by `image_id` only (Stage 2) |
| `scene_embeddings` | one vanilla-CLIP vector per image | fetched by ID for Stage 2; ANN-searched only for the vanilla-CLIP evaluation baseline |

**Why Chroma specifically:** the assignment explicitly instructs picking
the easiest, most convenient vector DB rather than spending engineering
effort reinventing one — the ML logic is what's being assessed, not
database engineering.

**Why Stage 2 only looks regions/scenes up by ID:** this is the detail that
makes the enhanced system scale. Stage 2 only operates on the few hundred
candidates Stage 1 already found. The evaluation harness separately ANN-searches
`scene_embeddings` to produce a fair vanilla-CLIP global baseline.

### 3.7 `indexer/build_index.py` — orchestration

Wires the above into one CLI entrypoint. IDs are deterministic hashes of
corpus-relative paths; global records are written last as completion markers;
and partial/stale rows are cleared before replacement. This makes interrupted
runs restartable without duplicates. The command also supports bounded CPU
microbatches and writes a JSON audit log for debugging.

---

## 4. Retriever — step by step, with reasoning

### 4.1 `retriever/phrase_parser.py` — decomposing the query

**What:** sends the query through OpenRouter with a fixed JSON schema, asking it to
split the query into `garment_phrases` (e.g. `"red tie"`, `"white shirt"`),
`scene_phrases` for place/action/pose (e.g. `"formal setting"`, `"sitting"`),
and `global_phrases` for whole-outfit style (e.g. `"casual weekend outfit"`).
Each phrase keeps its own modifiers rather than letting them float free.

**Why this step exists at all:** this is what keeps the query's
compositional structure alive long enough to reach scoring. If the query
were embedded as one pooled sentence vector immediately, we'd reintroduce
exactly the CLIP binding problem from §1 — just moved from the image side
to the query side.

**Why an LLM and not a hand-written parser:** handles negation, compound
colors, and unusual phrasing better than a rule-based chunker would, and
is far cheaper to build correctly than a bespoke NLP pipeline.

**Why there's a heuristic fallback (`_heuristic_fallback`):** the
retriever needs to keep working if no API key is configured or a call
fails — a hard dependency on external API availability would make local
development and testing painful. The fallback splits on conjunctions and
scene-introducing prepositions and buckets each chunk by whether it
contains a known garment noun. It's deliberately conservative: it will
under-split unusual sentences, but degrades to *less compositional
precision*, never a crash. This tradeoff is unit-tested in
`tests/test_smoke.py`.

### 4.2 `retriever/recall.py` — Stage 1

**What:** embeds the full query with FashionCLIP, does a single ANN
search against `global_embeddings`, returns the top-N (default 200)
candidates.

**Why this stage is deliberately "dumb":** its only job is to not miss the
right answer's neighborhood. Precision is Stage 2's responsibility. Trying
to make Stage 1 precise as well would mean either doing expensive
computation over the full corpus (killing scalability) or duplicating
Stage 2's logic for no benefit.

### 4.3 `retriever/scoring_utils.py` + `retriever/rerank.py` — Stage 2

**What:** this is the module that actually solves the problem from §1.
For each garment phrase, only regions whose detector label appears in the
phrase are compared (a cheap symbolic pre-filter — this is what
structurally prevents "red" from ever being able to match a "pants"
region when the query said "red tie"). The best-matching region's
similarity is kept. Scene/action phrases are scored against the vanilla-CLIP
whole-image embedding. Overall-style phrases bypass detector-label gating and
are scored against the FashionCLIP whole-image embedding. **All per-phrase
best-matches are then summed** into one composite score per candidate.

**Why sum-of-max, and not averaging the phrase embeddings together
first:** averaging would blend "red tie" and "white shirt" back into one
vector *before* comparison — exactly the bag-of-words collapse this whole
design exists to avoid. Scoring each phrase independently, and only
combining the *results* of scoring, keeps every phrase's binding intact
all the way to the final number. This aggregation rule is not invented for
this project — it's the same principle behind ColBERT's MaxSim (text
retrieval) and FILIP's token-wise late interaction (vision-language
retrieval), applied here at region/phrase granularity, which is a natural
fit since garments are inherently region-sized objects.

**Why the pure math lives in `scoring_utils.py`, separate from
`rerank.py`:** `rerank.py` needs FashionCLIP, the scene classifier, and
the vector store to actually run — all model/IO concerns. The scoring
*logic* (cosine similarity, normalization, label matching) has zero
model dependencies and can be unit-tested in milliseconds. This split is
what makes `tests/test_smoke.py` runnable without downloading any model
weights.

**Missing-phrase behavior:** if a garment phrase has no detector-matched
region, the candidate receives an explicit penalty rather than comparing that
phrase against an unrelated garment. A query with no parsed phrases falls back
to Stage 1, and a small Stage-1 tie-break remains in normal reranking.

### 4.4 `retriever/vlm_verify.py` — optional Stage 3

**What:** sends each top-k candidate and the original query to an OpenRouter
vision model. A strict JSON schema records both the boolean decision and a
short reason, with every observable query constraint required for a match.

**Why this is optional and bounded to top-k, never top-N or the full
corpus:** it's the most accurate stage and also the most expensive — a
model call per candidate. Running it on hundreds or thousands of
candidates would break the scalability story from §5; running it on a
small, already-reranked top-k keeps the cost bounded regardless of corpus
size.

**Why a failed verification call doesn't drop the candidate:** the
verifier can only reorder results, never make one disappear outright — a
transient API failure shouldn't silently reduce recall.

### 4.5 `retriever/search.py` — orchestration

The `SearchEngine` class loads every model once and exposes a single
`run_query` method — both the CLI and `eval/evaluate.py` call this same
class, so the two entrypoints can never drift out of sync with each other.
Normal CLI requests run only the target production path: FashionCLIP recall,
compositional reranking, and optional VLM verification. The independent
vanilla-CLIP comparison branch is enabled explicitly by the evaluation harness
and never contributes to the production ranking.

---

## 5. Why this scales to 1 million images

- **Storage:** roughly 4 region vectors per image × 512 dimensions × 4
  bytes ≈ 8KB/image → ~8GB for 1M images. Comfortably within FAISS/Chroma
  with metadata filtering.
- **Stage 1 (recall):** a standard ANN lookup, logarithmic in corpus size
  — unaffected by growth from 1K to 1M images.
- **Stage 2 (rerank):** cost depends only on the candidate count N (a
  fixed, small number — default 200), never on total corpus size. This is
  the direct payoff of never scanning region/scene collections during the
  enhanced Stage 2 — its cost is flat as the dataset grows.
- **Stage 3 (verify):** the only stage with real per-query cost growth
  risk, which is exactly why it's optional and explicitly bounded to
  top-k (§4.4).

---

## 6. Repository structure

```
fashion-multimodal-retrieval/
├── config.py                  # every tunable decision — models, vocab, thresholds
├── requirements.txt
├── .env.example
├── indexer/
│   ├── preprocess.py          # validate, dedupe, resize
│   ├── scene_classifier.py    # zero-shot CLIP scene tagging
│   ├── detector.py            # Grounding DINO garment detection
│   ├── region_cropper.py      # box -> crop
│   ├── embedder.py            # FashionCLIP (region + global + text)
│   ├── vector_store.py        # Chroma wrapper, 3 collections
│   └── build_index.py         # CLI entrypoint
├── retriever/
│   ├── phrase_parser.py       # query -> garment/scene phrases
│   ├── openrouter_client.py    # provider-specific chat/vision adapter
│   ├── recall.py              # Stage 1: ANN recall
│   ├── scoring_utils.py       # pure math — cosine, normalize, label matching
│   ├── rerank.py              # Stage 2: sum-of-max late interaction
│   ├── vlm_verify.py          # Stage 3 (optional): VLM verification
│   └── search.py              # CLI entrypoint + SearchEngine class
├── eval/
│   ├── eval_queries.json      # the 5 assignment evaluation queries
│   ├── evaluate.py            # three-system rankings, parses, timings, JSON output
│   ├── evaluate_annotations.py # partial official-label diagnostics
│   └── score_manual_judgments.py # strict pooled top-k metrics
├── scripts/
│   ├── download_dataset.sh    # matches the assignment's dataset link exactly
│   └── prepare_eval_subset.py # deterministic validated 1,000-image corpus
├── tests/
│   └── test_smoke.py          # pure-logic tests, no model downloads required
└── data/                      # gitignored — raw images, metadata, vector store
```

`indexer/` and `retriever/` share no state except through `config.py` and
the vector store — this is the "logic separated from data" split.

---

## 7. Setup and execution

```bash
git clone <this-repo-url>
cd fashion-multimodal-retrieval
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env   # then fill in OPENROUTER_API_KEY
```

`OPENROUTER_BASE_URL` defaults to `https://openrouter.ai/api/v1`; normally leave
it unchanged, or override it in `.env` when using an OpenRouter-compatible proxy.

**Download the dataset** (exact link from the assignment PDF):

```bash
bash scripts/download_dataset.sh
```

**Freeze the deterministic 1,000-image evaluation corpus:**

```bash
python -m scripts.prepare_eval_subset \
  --annotations data/raw/instances_attributes_val2020.json \
  --source data/raw/val_test2020/test \
  --output data/raw/eval_1000 \
  --manifest data/metadata/eval_manifest_1000.json \
  --count 1000
```

**Build the index (restart-safe):**

```bash
python -m indexer.build_index \
  --images data/raw/eval_1000 \
  --out data/metadata/eval_run \
  --persist-dir data/vector_store \
  --batch-size 1 --crop-batch-size 16
```

**Query it:**

```bash
python -m retriever.search --query "A person in a bright yellow raincoat." --k 10
python -m retriever.search --query "A red tie and a white shirt in a formal setting." --k 10 --verify
```

**Run the assignment's 5 evaluation queries:**

```bash
python -m eval.evaluate --verify --output data/metadata/evaluation_results.json
```

This writes vanilla CLIP, global FashionCLIP, enhanced reranker, and
OpenRouter-verified rankings. The shipped queries intentionally have no
fabricated relevance IDs; full-query precision is reported only after pooled
visual judgments. `eval/evaluate_annotations.py` provides separately labeled
partial Fashionpedia diagnostics.

**Run the (fast, no-model-download) unit tests:**

```bash
python -m pytest tests/ -v
```

---

## 8. Known limitations and future work

- **Detector error propagation:** a missed or mislabeled garment region is
  unfindable by that attribute at query time, regardless of retrieval
  quality downstream. Precision is capped by detection quality.
- **CPU detector resolution:** the checked-in evaluation setting resizes
  Grounding DINO to a 384px shortest edge (672px longest edge), versus the
  checkpoint default of 800/1333. This materially reduces CPU indexing time
  but can miss small garments such as ties; raise the two config values when
  a GPU or a larger latency budget is available.
- **Ground-truth coverage:** Fashionpedia labels garment categories and many
  attributes, but not colors, scenes, actions, or overall style. The five
  natural-language queries therefore require pooled visual judgments for
  full-query accuracy; annotation-derived metrics are partial diagnostics.
- **Query parser brittleness:** the heuristic fallback under-splits
  unusual phrasing (tested and documented in `tests/test_smoke.py`); the
  primary LLM path is more robust but adds an external dependency.
- **Extending to locations/weather:** add them as additional scene-phrase
  axes — new zero-shot prompts in `config.SCENE_PROMPTS` (or a broader
  prompt bank for cities/weather conditions) scored exactly the way scene
  phrases already are. No architectural change required.
- **Improving precision further:** hard-negative fine-tuning
  (NegCLIP-style) on the region embedder; a lightweight linear alignment
  layer on the text encoder; increasing the Stage 3 verification budget
  for queries flagged as highly compositional.

---

## 9. Full write-up

The complete assignment write-up — approaches considered, chosen approach
rationale, and future work — is in `docs/submission.pdf` .
