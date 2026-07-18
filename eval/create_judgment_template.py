"""Create a pooled, system-agnostic visual judgment template."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


QUERY_CONSTRAINTS = {
    "attribute_specific": ["person_present", "raincoat_worn", "bright_yellow"],
    "contextual_place": ["professional_business_attire", "modern_office_visible"],
    "complex_semantic": ["person_present", "blue_shirt", "sitting", "bench", "park_setting"],
    "style_inference": ["casual_weekend_outfit", "urban_city_walk_context"],
    "compositional": ["person_present", "red_tie", "white_shirt", "formal_setting", "correct_attribute_binding"],
}


def create_template(retrieval: dict) -> dict:
    output = {
        "protocol": (
            "Pooled union of every system's top-10. Judge observable atomic constraints; "
            "strict relevance is true only when all required constraints are satisfied. "
            "Grade: 2=all constraints, 1=plausible/one missing, 0=wrong."
        ),
        "queries": {},
    }
    for query in retrieval["queries"]:
        pooled = {}
        for system_name, results in query["systems"].items():
            for result in results[:10]:
                item = pooled.setdefault(result["image_id"], {
                    "source_path": result["source_path"],
                    "relevant": None,
                    "grade": None,
                    "constraints": {
                        constraint: None for constraint in QUERY_CONSTRAINTS[query["id"]]
                    },
                    "notes": "",
                    "retrieved_by": {},
                })
                item["retrieved_by"][system_name] = result["rank"]
        output["queries"][query["id"]] = pooled
    return output


def main():
    parser = argparse.ArgumentParser(description="Create pooled visual judgment template.")
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    template = create_template(json.loads(args.retrieval.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(template, indent=2))
    print(f"Judgment template: {args.output}")
    print(f"Pooled images: {sum(len(items) for items in template['queries'].values())}")


if __name__ == "__main__":
    main()
