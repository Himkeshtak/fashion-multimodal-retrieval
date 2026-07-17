"""
Runs eval/eval_queries.json against the built index.

Precision@k is only computed for queries that have `relevant_image_ids`
filled in — this file ships with that field empty, since ground truth
requires a human to look at the indexed dataset and mark which images
actually match each of the 5 assignment queries. Until that's filled in,
this script still prints ranked results for manual inspection, which is
the more important sanity check during development anyway.

Usage:
    python -m eval.evaluate
    python -m eval.evaluate --verify   # include the Stage 3 VLM pass
"""

import argparse
import json
from pathlib import Path

import config
from retriever.search import SearchEngine

EVAL_QUERIES_PATH = Path(__file__).parent / "eval_queries.json"


def precision_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float | None:
    if not relevant_ids:
        return None  # no ground truth labeled for this query yet
    top_k = retrieved_ids[:k]
    hits = sum(1 for image_id in top_k if image_id in relevant_ids)
    return hits / min(k, len(top_k)) if top_k else 0.0


def run_evaluation(k: int = config.FINAL_TOP_K, verify: bool = False) -> None:
    with open(EVAL_QUERIES_PATH) as f:
        eval_queries = json.load(f)

    engine = SearchEngine()

    print(f"Running {len(eval_queries)} evaluation queries (k={k}, verify={verify})\n")
    print("=" * 80)

    for entry in eval_queries:
        results = engine.run_query(entry["query"], k=k, verify=verify)
        retrieved_ids = [r.image_id for r in results]

        print(f"\n[{entry['type']}] {entry['query']}")
        for rank, result in enumerate(results, start=1):
            print(f"  {rank}. score={result.score:.4f}  {result.source_path}")

        p_at_k = precision_at_k(retrieved_ids, entry["relevant_image_ids"], k)
        if p_at_k is not None:
            print(f"  precision@{k}: {p_at_k:.2f}")
        else:
            print(f"  precision@{k}: not computed (no relevant_image_ids labeled for this query yet)")
        print("-" * 80)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the retriever against the assignment's fixed query set.")
    parser.add_argument("--k", type=int, default=config.FINAL_TOP_K)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run_evaluation(k=args.k, verify=args.verify)


if __name__ == "__main__":
    main()
