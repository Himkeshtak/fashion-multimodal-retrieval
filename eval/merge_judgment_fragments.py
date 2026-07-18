"""Merge independently reviewed query fragments into a judgment template."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def merge_fragments(template: dict, fragments: list[dict]) -> dict:
    queries = template.get("queries")
    if not isinstance(queries, dict):
        raise ValueError("template must contain a queries object")

    seen_queries: set[str] = set()
    for fragment in fragments:
        query_id = fragment.get("query_id")
        judgments = fragment.get("judgments")
        if query_id in seen_queries:
            raise ValueError(f"duplicate fragment for query {query_id}")
        if query_id not in queries or not isinstance(judgments, dict):
            raise ValueError(f"invalid fragment for query {query_id}")

        expected_ids = set(queries[query_id])
        supplied_ids = set(judgments)
        if supplied_ids != expected_ids:
            missing = sorted(expected_ids - supplied_ids)
            extra = sorted(supplied_ids - expected_ids)
            raise ValueError(
                f"fragment {query_id} ID mismatch: missing={missing[:5]}, extra={extra[:5]}"
            )

        for image_id, judgment in judgments.items():
            if not isinstance(judgment, dict):
                raise ValueError(f"{query_id}/{image_id} judgment must be an object")
            allowed_keys = {"relevant", "grade", "constraints", "notes"}
            if set(judgment) != allowed_keys:
                raise ValueError(
                    f"{query_id}/{image_id} must contain exactly {sorted(allowed_keys)}"
                )
            expected_constraints = set(queries[query_id][image_id]["constraints"])
            supplied_constraints = judgment.get("constraints")
            if (
                not isinstance(supplied_constraints, dict)
                or set(supplied_constraints) != expected_constraints
            ):
                raise ValueError(f"{query_id}/{image_id} constraint keys do not match")
            queries[query_id][image_id].update(judgment)
        seen_queries.add(query_id)
    return template


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--fragments", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    template = json.loads(args.template.read_text())
    fragments = [json.loads(path.read_text()) for path in args.fragments]
    merged = merge_fragments(template, fragments)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(merged, indent=2))
    print(f"Merged {len(fragments)} fragments into {args.output}")


if __name__ == "__main__":
    main()
