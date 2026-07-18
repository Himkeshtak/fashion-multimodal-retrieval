"""Carry completed labels from an older retrieval pool into a new template."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


JUDGMENT_FIELDS = ("relevant", "grade", "constraints", "notes")


def carry_forward(source: dict, target: dict) -> tuple[dict, int]:
    source_queries = source.get("queries", {})
    target_queries = target.get("queries", {})
    copied = 0
    for query_id, target_items in target_queries.items():
        source_items = source_queries.get(query_id, {})
        for image_id, target_item in target_items.items():
            source_item = source_items.get(image_id)
            if source_item is None:
                continue
            if set(source_item.get("constraints", {})) != set(target_item["constraints"]):
                raise ValueError(f"constraint mismatch for {query_id}/{image_id}")
            for field in JUDGMENT_FIELDS:
                target_item[field] = source_item[field]
            copied += 1
    return target, copied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = json.loads(args.source.read_text())
    target = json.loads(args.target.read_text())
    merged, copied = carry_forward(source, target)
    args.output.write_text(json.dumps(merged, indent=2))
    print(f"Carried forward {copied} judgments into {args.output}")


if __name__ == "__main__":
    main()
