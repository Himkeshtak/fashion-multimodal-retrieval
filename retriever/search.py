"""
Retriever CLI — orchestrates the full query pipeline:

  query -> phrase_parser.parse
         -> recall.recall_candidates        (Stage 1: ANN over full corpus)
         -> rerank.score_candidates          (Stage 2: sum-of-max over top-N)
         -> vlm_verify.verify_candidates      (Stage 3: optional, top-k only)
         -> results

Usage:
    python -m retriever.search --query "A person in a bright yellow raincoat." --k 10
    python -m retriever.search --query "..." --k 10 --verify
"""

import argparse
import logging

import config
from indexer.embedder import FashionClipEmbedder
from indexer.scene_classifier import SceneClassifier
from indexer.vector_store import VectorStore
from retriever.phrase_parser import PhraseParser
from retriever.recall import recall_candidates
from retriever.rerank import ScoredCandidate, score_candidates
from retriever.vlm_verify import verify_candidates

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


class SearchEngine:
    """
    Loads every model once and exposes a single `run_query` method — this
    is the class both the CLI below and eval/evaluate.py call, so the two
    entrypoints never risk drifting out of sync with each other.
    """

    def __init__(self):
        self.phrase_parser = PhraseParser()
        self.fashion_embedder = FashionClipEmbedder()
        self.scene_classifier = SceneClassifier()
        self.store = VectorStore()

    def run_query(self, query: str, k: int = config.FINAL_TOP_K, verify: bool = False) -> list[ScoredCandidate]:
        parsed = self.phrase_parser.parse(query)
        logger.info("Parsed query -> garment_phrases=%s scene_phrases=%s", parsed.garment_phrases, parsed.scene_phrases)

        candidates = recall_candidates(query, self.fashion_embedder, self.store)
        logger.info("Stage 1 recall returned %d candidates", len(candidates))

        scored = score_candidates(parsed, candidates, self.fashion_embedder, self.scene_classifier, self.store)
        top_k = scored[:k]

        if verify:
            verified = verify_candidates(query, top_k)
            top_k = [v.candidate for v in verified]

        return top_k


def main():
    parser = argparse.ArgumentParser(description="Query the fashion image search index.")
    parser.add_argument("--query", type=str, required=True, help="Natural language search query.")
    parser.add_argument("--k", type=int, default=config.FINAL_TOP_K, help="Number of results to return.")
    parser.add_argument("--verify", action="store_true", help="Run the optional Stage 3 VLM verification pass.")
    args = parser.parse_args()

    engine = SearchEngine()
    results = engine.run_query(args.query, k=args.k, verify=args.verify)

    print(f"\nTop {len(results)} results for: \"{args.query}\"\n")
    for rank, result in enumerate(results, start=1):
        print(f"{rank}. score={result.score:.4f}  scene={result.scene_label!r}  {result.source_path}")
        if result.phrase_matches:
            matches = ", ".join(f"{phrase!r}: {score:.3f}" for phrase, score in result.phrase_matches.items())
            print(f"   phrase matches: {matches}")


if __name__ == "__main__":
    main()
