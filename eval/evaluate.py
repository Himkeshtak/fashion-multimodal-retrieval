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
from typing import Any

import config
from retriever.search import SearchEngine

EVAL_QUERIES_PATH = Path(__file__).parent / "eval_queries.json"
DEFAULT_MANIFEST_PATH = config.METADATA_DIR / "eval_manifest_1000.json"
DEFAULT_EXPECTED_INDEX_SIZE = 1000


def precision_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float | None:
    if not relevant_ids:
        return None  # no ground truth labeled for this query yet
    top_k = retrieved_ids[:k]
    hits = sum(1 for image_id in top_k if image_id in relevant_ids)
    return hits / min(k, len(top_k)) if top_k else 0.0


def _serialize_results(
    results,
    *,
    verification: dict[str, dict[str, Any]] | None = None,
    final_order: bool = False,
) -> list[dict]:
    verification = verification or {}
    return [
        {
            "rank": rank,
            "final_rank": rank if final_order else None,
            "image_id": result.image_id,
            # This score always comes from the system that produced `results`.
            # For the VLM system it remains the Stage-2 score; final_rank is the
            # authoritative order after verification.
            "score": result.score,
            "score_semantics": "stage2_region_scene_score" if final_order else "system_score",
            "source_path": result.source_path,
            "scene_label": result.scene_label,
            "phrase_matches": result.phrase_matches,
            "vlm_verification": verification.get(result.image_id) if final_order else None,
        }
        for rank, result in enumerate(results, start=1)
    ]


def _load_expected_manifest(manifest_path: Path | None) -> tuple[int, set[str] | None]:
    """Return expected corpus size and filenames from the frozen manifest."""
    if manifest_path is None or not manifest_path.exists():
        return DEFAULT_EXPECTED_INDEX_SIZE, None

    manifest = json.loads(manifest_path.read_text())
    images = manifest.get("images")
    count = manifest.get("count")
    if not isinstance(images, list) or not isinstance(count, int) or count < 1:
        raise ValueError(f"Invalid evaluation manifest structure: {manifest_path}")
    if len(images) != count:
        raise ValueError(
            f"Manifest count mismatch at {manifest_path}: count={count}, images={len(images)}"
        )
    filenames = {Path(entry["file_name"]).name for entry in images}
    if len(filenames) != count:
        raise ValueError(f"Manifest contains duplicate filenames: {manifest_path}")
    return count, filenames


def _validate_index(
    store,
    *,
    expected_index_size: int | None,
    manifest_path: Path | None,
) -> dict[str, Any]:
    """Fail before evaluation unless global and scene collections are complete."""
    manifest_count, expected_files = _load_expected_manifest(manifest_path)
    expected = expected_index_size if expected_index_size is not None else manifest_count
    if expected < 1:
        raise ValueError("expected_index_size must be positive")
    if expected_files is not None and expected != manifest_count:
        raise ValueError(
            f"Expected size {expected} disagrees with manifest count {manifest_count}"
        )

    global_count = store.global_collection.count()
    scene_count = store.scene_collection.count()
    if global_count != expected or scene_count != expected:
        raise RuntimeError(
            "Evaluation index is incomplete: "
            f"expected={expected}, global={global_count}, scene={scene_count}"
        )

    global_rows = store.global_collection.get(include=["metadatas"])
    scene_rows = store.scene_collection.get(include=["metadatas"])
    global_ids = set(global_rows["ids"])
    scene_ids = set(scene_rows["ids"])
    if len(global_ids) != expected or global_ids != scene_ids:
        raise RuntimeError(
            "Evaluation index collections do not contain the same unique image IDs"
        )

    if expected_files is not None:
        indexed_files = {
            Path(metadata.get("source_path", "")).name
            for metadata in global_rows["metadatas"]
        }
        if indexed_files != expected_files:
            missing = sorted(expected_files - indexed_files)
            extra = sorted(indexed_files - expected_files)
            raise RuntimeError(
                "Evaluation index does not match the frozen manifest: "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )

    return {
        "expected": expected,
        "global": global_count,
        "scene": scene_count,
        "manifest": str(manifest_path) if manifest_path is not None else None,
        "complete": True,
    }


def _verification_summary(verification: dict[str, dict[str, Any]], expected: int) -> dict[str, int]:
    """Summarize provider outcomes without treating API errors as matches."""
    attempted = succeeded = errors = matched = rejected = 0
    for item in verification.values():
        reason = str(item.get("reason", ""))
        status = str(item.get("status", "")).lower()
        decision = item.get("verified")
        is_skipped = status == "skipped" or reason.lower() == "verification skipped"
        is_error = (
            status == "error"
            or bool(item.get("error"))
            or reason.lower().startswith("verification error")
            or type(decision) is not bool
        )
        if is_skipped:
            errors += 1
            continue
        attempted += 1
        if is_error:
            errors += 1
            continue
        succeeded += 1
        if decision is True:
            matched += 1
        elif decision is False:
            rejected += 1

    # Missing outcomes are unresolved verification errors, not successes.
    missing = max(0, expected - len(verification))
    errors += missing
    attempted += missing
    return {
        "expected": expected,
        "attempted": attempted,
        "succeeded": succeeded,
        "errors": errors,
        "matched": matched,
        "rejected": rejected,
    }


def run_evaluation(
    k: int = config.FINAL_TOP_K,
    verify: bool = False,
    output_path: Path | None = None,
    expected_index_size: int | None = None,
    manifest_path: Path | None = DEFAULT_MANIFEST_PATH,
) -> dict:
    if verify and not config.OPENROUTER_API_KEY:
        raise RuntimeError(
            "--verify requires OPENROUTER_API_KEY; refusing to label an unverified run as verified"
        )

    with open(EVAL_QUERIES_PATH) as f:
        eval_queries = json.load(f)

    engine = SearchEngine()
    index_status = _validate_index(
        engine.store,
        expected_index_size=expected_index_size,
        manifest_path=manifest_path,
    )

    print(f"Running {len(eval_queries)} evaluation queries (k={k}, verify={verify})\n")
    print("=" * 80)

    evaluation_output = {
        "k": k,
        "verify": verify,
        "index_size": index_status["global"],
        "index": index_status,
        "evaluation_status": "running",
        "verification_summary": {
            "expected": 0,
            "attempted": 0,
            "succeeded": 0,
            "errors": 0,
            "matched": 0,
            "rejected": 0,
        },
        "queries": [],
    }

    for entry in eval_queries:
        run = engine.run_query_detailed(
            entry["query"],
            k=k,
            verify=verify,
            include_baselines=True,
        )
        results = run.final_results
        retrieved_ids = [r.image_id for r in results]
        verification_summary = (
            _verification_summary(run.verification, len(run.reranked_results))
            if verify
            else {
                "expected": 0,
                "attempted": 0,
                "succeeded": 0,
                "errors": 0,
                "matched": 0,
                "rejected": 0,
            }
        )
        for key, value in verification_summary.items():
            evaluation_output["verification_summary"][key] += value

        print(f"\n[{entry['type']}] {entry['query']}")
        for rank, result in enumerate(results, start=1):
            print(f"  {rank}. score={result.score:.4f}  {result.source_path}")

        p_at_k = precision_at_k(retrieved_ids, entry["relevant_image_ids"], k)
        if p_at_k is not None:
            print(f"  precision@{k}: {p_at_k:.2f}")
        else:
            print(f"  precision@{k}: not computed (no relevant_image_ids labeled for this query yet)")
        print(f"  timings: {json.dumps({key: round(value, 3) for key, value in run.timings.items()})}")
        print("-" * 80)

        systems = {
            "vanilla_clip": _serialize_results(run.vanilla_clip_results),
            "fashion_clip": _serialize_results(run.fashion_clip_results),
            "region_scene_rerank": _serialize_results(run.reranked_results),
        }
        if verify:
            systems["region_scene_openrouter_verify"] = _serialize_results(
                run.final_results,
                verification=run.verification,
                final_order=True,
            )

        evaluation_output["queries"].append({
            "id": entry["id"],
            "type": entry["type"],
            "query": entry["query"],
            "parsed_query": {
                "garment_phrases": run.parsed_query.garment_phrases,
                "scene_phrases": run.parsed_query.scene_phrases,
                "global_phrases": run.parsed_query.global_phrases,
            },
            "timings": run.timings,
            "verification": run.verification,
            "verification_summary": verification_summary,
            "systems": systems,
            "precision_at_k": p_at_k,
        })

    unresolved_errors = evaluation_output["verification_summary"]["errors"]
    evaluation_output["evaluation_status"] = (
        "invalid_verification_errors" if unresolved_errors else "complete"
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(evaluation_output, indent=2))
        print(f"\nDetailed evaluation output: {output_path}")
    if verify and unresolved_errors:
        raise RuntimeError(
            f"OpenRouter verification had {unresolved_errors} unresolved errors; "
            "the output is marked invalid and must not be reported as a verified evaluation"
        )
    return evaluation_output


def main():
    parser = argparse.ArgumentParser(description="Evaluate the retriever against the assignment's fixed query set.")
    parser.add_argument("--k", type=int, default=config.FINAL_TOP_K)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--expected-index-size",
        type=int,
        default=None,
        help="Expected number of indexed images (defaults to the manifest count, or 1000).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Frozen corpus manifest used to validate index membership.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.METADATA_DIR / "evaluation_results.json",
        help="Write all baseline/reranker rankings and timings as JSON.",
    )
    args = parser.parse_args()
    run_evaluation(
        k=args.k,
        verify=args.verify,
        output_path=args.output,
        expected_index_size=args.expected_index_size,
        manifest_path=args.manifest,
    )


if __name__ == "__main__":
    main()
