"""Annotation-backed diagnostics for the frozen Fashionpedia evaluation set.

Fashionpedia does not label color, place, pose/action, or overall style, so it
cannot provide full relevance judgments for the five assignment queries. This
module reports only clearly named partial garment predicates and detector
category recall. It must not be presented as full-query retrieval accuracy.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import config
from retriever.scoring_utils import label_matches_phrase


def _validate_complete_corpus(manifest: dict, index_log: list[dict], retrieval: dict) -> set[str]:
    """Reject diagnostics built from a partial or different evaluation corpus."""
    images = manifest.get("images")
    manifest_count = manifest.get("count")
    if not isinstance(images, list) or not isinstance(manifest_count, int) or manifest_count < 1:
        raise ValueError("Manifest must contain a positive count and an images list")

    selected_files = {Path(entry["file_name"]).name for entry in images}
    if len(images) != manifest_count or len(selected_files) != manifest_count:
        raise ValueError(
            "Manifest count, image rows, and unique filenames must agree: "
            f"count={manifest_count}, rows={len(images)}, unique={len(selected_files)}"
        )

    if not isinstance(index_log, list):
        raise ValueError("Index log must be a list")
    indexed_files = {Path(entry["source_path"]).name for entry in index_log}
    indexed_ids = {entry["image_id"] for entry in index_log}
    if (
        len(index_log) != manifest_count
        or len(indexed_ids) != manifest_count
        or indexed_files != selected_files
    ):
        missing = sorted(selected_files - indexed_files)
        extra = sorted(indexed_files - selected_files)
        raise RuntimeError(
            "Index log is incomplete or does not match the frozen manifest: "
            f"expected={manifest_count}, rows={len(index_log)}, unique_ids={len(indexed_ids)}, "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )

    if retrieval.get("evaluation_status") != "complete":
        raise RuntimeError(
            "Retrieval evaluation is not complete; refusing to compute annotation diagnostics "
            f"(status={retrieval.get('evaluation_status')!r})"
        )
    if retrieval.get("index_size") != manifest_count:
        raise RuntimeError(
            "Retrieval index size does not match the manifest: "
            f"retrieval={retrieval.get('index_size')}, manifest={manifest_count}"
        )

    for query in retrieval.get("queries", []):
        for system_name, results in query.get("systems", {}).items():
            outside_corpus = [
                result.get("source_path", "")
                for result in results
                if Path(result.get("source_path", "")).name not in selected_files
            ]
            if outside_corpus:
                raise RuntimeError(
                    f"{query.get('id')}/{system_name} contains results outside the frozen corpus: "
                    f"{outside_corpus[:5]}"
                )
    return selected_files


def _load_ground_truth(annotation_path: Path, selected_files: set[str]):
    data = json.loads(annotation_path.read_text())
    file_by_image_id = {
        image["id"]: image["file_name"]
        for image in data["images"]
        if image["file_name"] in selected_files
    }
    category_name = {category["id"]: category["name"] for category in data["categories"]}
    attribute_name = {attribute["id"]: attribute["name"] for attribute in data["attributes"]}

    categories_by_file = defaultdict(set)
    attributes_by_file = defaultdict(set)
    for annotation in data["annotations"]:
        filename = file_by_image_id.get(annotation["image_id"])
        if filename is None:
            continue
        categories_by_file[filename].add(annotation["category_id"])
        attributes_by_file[filename].update(annotation.get("attribute_ids", []))
    return category_name, attribute_name, categories_by_file, attributes_by_file


def _detector_recall(index_log, category_name, categories_by_file):
    supported_categories = {
        category_id
        for category_id, name in category_name.items()
        if category_id <= 26
        and any(label_matches_phrase(vocabulary_item, name) for vocabulary_item in config.GARMENT_VOCABULARY)
    }
    totals = defaultdict(int)
    hits = defaultdict(int)
    images_with_detections = 0

    for entry in index_log:
        filename = Path(entry["source_path"]).name
        predictions = entry.get("region_labels", [])
        images_with_detections += bool(predictions)
        for category_id in categories_by_file.get(filename, set()) & supported_categories:
            totals[category_id] += 1
            if any(label_matches_phrase(prediction, category_name[category_id]) for prediction in predictions):
                hits[category_id] += 1

    total_instances = sum(totals.values())
    total_hits = sum(hits.values())
    return {
        "metric": "image-category recall over detector-supported Fashionpedia garment classes",
        "micro_recall": total_hits / total_instances if total_instances else None,
        "hits": total_hits,
        "ground_truth_image_categories": total_instances,
        "images_with_any_detection": images_with_detections,
        "indexed_images": len(index_log),
        "per_category": {
            category_name[category_id]: {
                "recall": hits[category_id] / total if total else None,
                "hits": hits[category_id],
                "total": total,
            }
            for category_id, total in sorted(totals.items())
        },
    }


def _partial_relevance_sets(
    selected_files,
    category_name,
    attribute_name,
    categories_by_file,
    attributes_by_file,
):
    raincoat_attributes = {
        attribute_id for attribute_id, name in attribute_name.items() if name.lower() == "raincoat"
    }
    shirt_categories = {
        category_id
        for category_id, name in category_name.items()
        if category_id <= 26 and ("shirt" in name.lower() or "blouse" in name.lower())
    }
    tie_categories = {
        category_id for category_id, name in category_name.items() if name.lower() == "tie"
    }
    return {
        "attribute_specific": {
            filename
            for filename in selected_files
            if attributes_by_file.get(filename, set()) & raincoat_attributes
        },
        "complex_semantic": {
            filename
            for filename in selected_files
            if categories_by_file.get(filename, set()) & shirt_categories
        },
        "compositional": {
            filename
            for filename in selected_files
            if categories_by_file.get(filename, set()) & shirt_categories
            and categories_by_file.get(filename, set()) & tie_categories
        },
    }


def evaluate(annotation_path, manifest_path, index_log_path, retrieval_path):
    manifest = json.loads(manifest_path.read_text())
    index_log = json.loads(index_log_path.read_text())
    retrieval = json.loads(retrieval_path.read_text())
    selected_files = _validate_complete_corpus(manifest, index_log, retrieval)
    category_name, attribute_name, categories_by_file, attributes_by_file = _load_ground_truth(
        annotation_path, selected_files
    )
    partial_sets = _partial_relevance_sets(
        selected_files,
        category_name,
        attribute_name,
        categories_by_file,
        attributes_by_file,
    )

    partial_metrics = {}
    for query in retrieval["queries"]:
        relevant = partial_sets.get(query["id"])
        if relevant is None:
            continue
        system_metrics = {}
        for system_name, results in query["systems"].items():
            retrieved_files = [Path(result["source_path"]).name for result in results]
            hits = sum(filename in relevant for filename in retrieved_files)
            system_metrics[system_name] = {
                "partial_precision_at_k": hits / len(retrieved_files) if retrieved_files else 0.0,
                "partial_recall_at_k": hits / len(relevant) if relevant else None,
                "hits": hits,
                "retrieved": len(retrieved_files),
            }
        partial_metrics[query["id"]] = {
            "warning": "Partial garment predicate only; not full-query relevance.",
            "relevant_in_corpus": len(relevant),
            "systems": system_metrics,
        }

    return {
        "warning": (
            "Fashionpedia lacks color, scene, action, and style labels. "
            "These diagnostics are not full-query precision/recall."
        ),
        "corpus_size": len(selected_files),
        "detector": _detector_recall(index_log, category_name, categories_by_file),
        "partial_query_metrics": partial_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="Compute annotation-backed partial diagnostics.")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--index-log", type=Path, required=True)
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.annotations, args.manifest, args.index_log, args.retrieval)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
