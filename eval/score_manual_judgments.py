"""Score independently recorded top-k visual relevance judgments.

Judgments are pooled by query and image ID so every system is evaluated with
the same decision. nDCG is explicitly named ``pooled_ndcg_at_10`` because only
the retrieved pool—not all 1,000 corpus images—is judged.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def _dcg(grades: list[int]) -> float:
    return sum((2 ** grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(grades, start=1))


def _validate_judgment(query_id: str, image_id: str, judgment: dict) -> None:
    if not isinstance(judgment, dict):
        raise ValueError(f"Judgment {query_id}/{image_id} must be an object")

    relevant = judgment.get("relevant")
    grade = judgment.get("grade")
    constraints = judgment.get("constraints")
    if type(relevant) is not bool:
        raise ValueError(f"Judgment {query_id}/{image_id} has incomplete relevant value")
    if type(grade) is not int or grade not in {0, 1, 2}:
        raise ValueError(f"Judgment {query_id}/{image_id} grade must be one of 0, 1, 2")
    if not isinstance(constraints, dict) or not constraints:
        raise ValueError(f"Judgment {query_id}/{image_id} must contain required constraints")
    incomplete_constraints = [name for name, value in constraints.items() if type(value) is not bool]
    if incomplete_constraints:
        raise ValueError(
            f"Judgment {query_id}/{image_id} has incomplete constraints: {incomplete_constraints}"
        )

    all_constraints_satisfied = all(constraints.values())
    if relevant != all_constraints_satisfied:
        raise ValueError(
            f"Judgment {query_id}/{image_id} relevant must equal all(required constraints)"
        )
    if (grade == 2) != relevant:
        raise ValueError(
            f"Judgment {query_id}/{image_id} grade 2 must be used exactly for strict relevance"
        )


def _validate_inputs(retrieval: dict, judgment_data: dict) -> None:
    """Ensure the judgment file is complete, consistent, and for this exact pool."""
    queries = retrieval.get("queries")
    judgment_queries = judgment_data.get("queries")
    if not isinstance(queries, list) or not queries:
        raise ValueError("Retrieval must contain a non-empty queries list")
    if not isinstance(judgment_queries, dict):
        raise ValueError("Judgments must contain a queries object")
    if retrieval.get("evaluation_status") != "complete":
        raise ValueError(
            "Retrieval evaluation must have status 'complete' before judgments can be scored"
        )
    if retrieval.get("k", 0) < 10:
        raise ValueError("P@10/nDCG@10 require retrieval k >= 10")

    query_ids = [query.get("id") for query in queries]
    if any(not isinstance(query_id, str) or not query_id for query_id in query_ids):
        raise ValueError("Every retrieval query must have a non-empty string id")
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("Retrieval contains duplicate query ids")
    if set(judgment_queries) != set(query_ids):
        raise ValueError(
            "Judgment query IDs do not exactly match retrieval query IDs: "
            f"retrieval={sorted(query_ids)}, judgments={sorted(judgment_queries)}"
        )

    for query in queries:
        query_id = query["id"]
        systems = query.get("systems")
        judgments = judgment_queries[query_id]
        if not isinstance(systems, dict) or not systems:
            raise ValueError(f"Retrieval query {query_id} has no systems")
        if not isinstance(judgments, dict):
            raise ValueError(f"Judgments for {query_id} must be an object")

        pooled_paths: dict[str, str] = {}
        for system_name, results in systems.items():
            if not isinstance(results, list) or len(results) < 10:
                raise ValueError(f"{query_id}/{system_name} must contain at least 10 results")
            top = results[:10]
            top_ids = [result.get("image_id") for result in top]
            if any(not isinstance(image_id, str) or not image_id for image_id in top_ids):
                raise ValueError(f"{query_id}/{system_name} contains an invalid image_id")
            if len(set(top_ids)) != len(top_ids):
                raise ValueError(f"{query_id}/{system_name} contains duplicate top-10 image IDs")
            for rank, result in enumerate(top, start=1):
                if result.get("rank") != rank:
                    raise ValueError(
                        f"{query_id}/{system_name} rank metadata does not match list order at {rank}"
                    )
                if system_name == "region_scene_openrouter_verify" and result.get("final_rank") != rank:
                    raise ValueError(
                        f"{query_id}/{system_name} final_rank does not match VLM list order at {rank}"
                    )
                image_id = result["image_id"]
                source_path = result.get("source_path", "")
                previous_path = pooled_paths.setdefault(image_id, source_path)
                if previous_path != source_path:
                    raise ValueError(
                        f"{query_id}/{image_id} has inconsistent source paths across systems"
                    )

        expected_pool = set(pooled_paths)
        if set(judgments) != expected_pool:
            missing = sorted(expected_pool - set(judgments))
            extra = sorted(set(judgments) - expected_pool)
            raise ValueError(
                f"Judgment pool for {query_id} is stale or incomplete: "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )
        for image_id, judgment in judgments.items():
            _validate_judgment(query_id, image_id, judgment)
            if judgment.get("source_path") != pooled_paths[image_id]:
                raise ValueError(f"Judgment {query_id}/{image_id} source_path does not match retrieval")


def _score_ranking(results: list[dict], judgments: dict[str, dict]) -> dict:
    top = results[:10]
    missing = [result["image_id"] for result in top if result["image_id"] not in judgments]
    if missing:
        raise ValueError(f"Missing judgments for {len(missing)} retrieved image IDs")

    relevance = [bool(judgments[result["image_id"]]["relevant"]) for result in top]
    grades = [int(judgments[result["image_id"]].get("grade", int(is_relevant))) for result, is_relevant in zip(top, relevance)]
    first_relevant_rank = next((rank for rank, value in enumerate(relevance, start=1) if value), None)
    ideal_grades = sorted((int(item.get("grade", int(item["relevant"]))) for item in judgments.values()), reverse=True)[:10]
    ideal_dcg = _dcg(ideal_grades)

    def precision(depth: int) -> float:
        observed = relevance[:depth]
        return sum(observed) / len(observed) if observed else 0.0

    return {
        "precision_at_1": precision(1),
        "precision_at_5": precision(5),
        "precision_at_10": precision(10),
        "success_at_10": float(any(relevance)),
        "mrr_at_10": 1.0 / first_relevant_rank if first_relevant_rank else 0.0,
        "pooled_ndcg_at_10": _dcg(grades) / ideal_dcg if ideal_dcg else None,
        "relevant_retrieved_at_10": sum(relevance),
    }


def _score_openrouter_verifier(retrieval: dict, judgment_data: dict) -> dict | None:
    """Score VLM decisions on the Stage-2 candidates it actually inspected."""
    if not retrieval.get("verify"):
        return None

    aggregate = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    per_query = {}
    for query in retrieval["queries"]:
        query_id = query["id"]
        verification = query.get("verification")
        if not isinstance(verification, dict) or len(verification) != 10:
            raise ValueError(f"{query_id} must contain exactly 10 VLM verification outcomes")
        counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
        judgments = judgment_data["queries"][query_id]
        for image_id, outcome in verification.items():
            if image_id not in judgments or not isinstance(outcome, dict):
                raise ValueError(f"Invalid VLM outcome for {query_id}/{image_id}")
            predicted = outcome.get("verified")
            if type(predicted) is not bool:
                raise ValueError(f"Unresolved VLM outcome for {query_id}/{image_id}")
            relevant = judgments[image_id]["relevant"]
            key = (
                "tp" if predicted and relevant
                else "fp" if predicted
                else "fn" if relevant
                else "tn"
            )
            counts[key] += 1
            aggregate[key] += 1
        per_query[query_id] = counts

    tp, fp, tn, fn = (aggregate[key] for key in ("tp", "fp", "tn", "fn"))
    total = tp + fp + tn + fn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {
        "scope": "Stage-2 top-10 candidates only; this is not full-corpus classifier accuracy.",
        "per_query": per_query,
        "aggregate": {
            **aggregate,
            "total": total,
            "accuracy": (tp + tn) / total if total else None,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        },
    }


def score(retrieval: dict, judgment_data: dict) -> dict:
    _validate_inputs(retrieval, judgment_data)
    per_query = {}
    macro_values = defaultdict(lambda: defaultdict(list))
    for query in retrieval["queries"]:
        query_id = query["id"]
        judgments = judgment_data["queries"][query_id]
        per_query[query_id] = {}
        for system_name, results in query["systems"].items():
            metrics = _score_ranking(results, judgments)
            per_query[query_id][system_name] = metrics
            for metric_name, value in metrics.items():
                if isinstance(value, (int, float)) and value is not None:
                    macro_values[system_name][metric_name].append(float(value))

    macro = {
        system: {
            metric: sum(values) / len(values)
            for metric, values in metrics.items()
        }
        for system, metrics in macro_values.items()
    }
    output = {
        "judgment_protocol": judgment_data.get("protocol", "unspecified"),
        "per_query": per_query,
        "macro_average": macro,
    }
    verifier_metrics = _score_openrouter_verifier(retrieval, judgment_data)
    if verifier_metrics is not None:
        output["openrouter_verifier"] = verifier_metrics
    return output


def main():
    parser = argparse.ArgumentParser(description="Score manual pooled top-k judgments.")
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = score(
        json.loads(args.retrieval.read_text()),
        json.loads(args.judgments.read_text()),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
