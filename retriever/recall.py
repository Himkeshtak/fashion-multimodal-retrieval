"""
Stage 1: recall.

The only stage that touches the full corpus. Embeds the whole query
sentence once with FashionCLIP and does a single ANN search against the
global_embeddings collection. Deliberately dumb and fast — precision is
Stage 2's job, this stage's only job is to not miss the right answer's
neighborhood.
"""

from indexer.embedder import FashionClipEmbedder
from indexer.vector_store import VectorStore
import config


def recall_candidates(
    query: str,
    embedder: FashionClipEmbedder,
    store: VectorStore,
    top_n: int = config.STAGE1_RECALL_TOP_N,
) -> list[dict]:
    query_embedding = embedder.encode_text(query)
    return store.search_global(query_embedding, top_n=top_n)
