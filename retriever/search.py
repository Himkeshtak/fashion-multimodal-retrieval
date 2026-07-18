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
import time
from dataclasses import dataclass

import config
from indexer.embedder import FashionClipEmbedder
from indexer.scene_classifier import SceneClassifier
from indexer.vector_store import VectorStore
from retriever.phrase_parser import ParsedQuery, PhraseParser
from retriever.recall import recall_candidates
from retriever.rerank import ScoredCandidate, score_candidates
from retriever.vlm_verify import verify_candidates

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class SearchRun:
    parsed_query: ParsedQuery
    vanilla_clip_results: list[ScoredCandidate]
    fashion_clip_results: list[ScoredCandidate]
    reranked_results: list[ScoredCandidate]
    final_results: list[ScoredCandidate]
    verification: dict[str, dict]
    timings: dict[str, float]


def _recall_as_scored(candidates: list[dict], k: int) -> list[ScoredCandidate]:
    return [
        ScoredCandidate(
            image_id=candidate["image_id"],
            score=1.0 - candidate["distance"],
            source_path=candidate["metadata"].get("source_path", ""),
            scene_label=candidate["metadata"].get("scene_label", ""),
        )
        for candidate in candidates[:k]
    ]


class SearchEngine:
    """
    Loads every model once and exposes a single `run_query` method — this
    is the class both the CLI below and eval/evaluate.py call, so the two
    entrypoints never risk drifting out of sync with each other.
    """

    def __init__(self, persist_dir: str | None = None):
        self.phrase_parser = PhraseParser()
        self.fashion_embedder = FashionClipEmbedder()
        self.scene_classifier = SceneClassifier()
        self.store = VectorStore(persist_dir=persist_dir)

    def run_query(self, query: str, k: int = config.FINAL_TOP_K, verify: bool = False) -> list[ScoredCandidate]:
        return self.run_query_detailed(query, k=k, verify=verify).final_results

    def run_query_detailed(
        self,
        query: str,
        k: int = config.FINAL_TOP_K,
        verify: bool = False,
        *,
        include_baselines: bool = False,
    ) -> SearchRun:
        """Run the target retrieval architecture and optionally collect eval baselines.

        Normal retrieval follows the production path only:

            parse -> FashionCLIP ANN -> compositional rerank -> optional VLM

        The vanilla-CLIP full-query search is an independent evaluation
        baseline, not an input to Stage 2.  Keeping it behind an explicit flag
        avoids an unnecessary model pass and ANN query on every CLI request.
        """
        started = time.perf_counter()
        parsed = self.phrase_parser.parse(query)
        parsed_at = time.perf_counter()
        logger.info(
            "Parsed query -> garment_phrases=%s scene_phrases=%s global_phrases=%s",
            parsed.garment_phrases,
            parsed.scene_phrases,
            parsed.global_phrases,
        )

        candidates = recall_candidates(query, self.fashion_embedder, self.store)
        fashion_recalled_at = time.perf_counter()
        logger.info("Stage 1 recall returned %d candidates", len(candidates))

        vanilla_candidates = []
        vanilla_recalled_at = fashion_recalled_at
        if include_baselines:
            vanilla_embedding = self.scene_classifier.encode_text(query)
            vanilla_candidates = self.store.search_scene_global(vanilla_embedding, top_n=k)
            vanilla_recalled_at = time.perf_counter()

        scored = score_candidates(parsed, candidates, self.fashion_embedder, self.scene_classifier, self.store)
        reranked_at = time.perf_counter()
        reranked_top_k = scored[:k]
        final_results = reranked_top_k
        verification = {}

        if verify:
            verified = verify_candidates(query, reranked_top_k)
            final_results = [item.candidate for item in verified]
            verification = {
                item.candidate.image_id: {
                    "verified": item.verified,
                    "reason": item.reason,
                }
                for item in verified
            }
        finished = time.perf_counter()

        return SearchRun(
            parsed_query=parsed,
            vanilla_clip_results=(
                _recall_as_scored(vanilla_candidates, k) if include_baselines else []
            ),
            fashion_clip_results=(
                _recall_as_scored(candidates, k) if include_baselines else []
            ),
            reranked_results=reranked_top_k,
            final_results=final_results,
            verification=verification,
            timings={
                "parse_seconds": parsed_at - started,
                "fashion_recall_seconds": fashion_recalled_at - parsed_at,
                "vanilla_recall_seconds": vanilla_recalled_at - fashion_recalled_at,
                "rerank_seconds": reranked_at - vanilla_recalled_at,
                "verify_seconds": finished - reranked_at,
                "total_seconds": finished - started,
            },
        )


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
