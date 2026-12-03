"""Strict detection evaluation at a fixed IoU threshold (not COCO mAP)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any
import math

from .io import read_jsonl
from .schema import validate_objects, validate_record


def load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for raw in read_jsonl(path):
        record = validate_record(raw)
        if record["id"] in records:
            raise ValueError(f"Duplicate manifest ID: {record['id']}")
        records[record["id"]] = record
    if not records:
        raise ValueError("Manifest contains no images")
    return records


def load_predictions(
    path: Path, records: dict[str, dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    for raw in read_jsonl(path):
        if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
            raise ValueError("Prediction requires a string id")
        image_id = raw["id"]
        if image_id not in records:
            raise ValueError(f"Unknown prediction ID: {image_id}")
        if image_id in predictions:
            raise ValueError(f"Duplicate prediction ID: {image_id}")
        if "objects" not in raw:
            raise ValueError(f"Missing prediction objects for {image_id}")
        record = records[image_id]
        predictions[image_id] = validate_objects(
            raw["objects"], record["width"], record["height"]
        )
    return predictions


def box_iou(left: list[float], right: list[float]) -> float:
    intersection = max(0.0, min(left[2], right[2]) - max(left[0], right[0])) * max(
        0.0, min(left[3], right[3]) - max(left[1], right[1])
    )
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def _counts() -> dict[str, int]:
    return {"tp": 0, "fp": 0, "fn": 0}


def _metrics(counts: dict[str, int]) -> dict[str, Any]:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    return {
        **counts,
        "ground_truth_objects": tp + fn,
        "predicted_objects": tp + fp,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def _match(
    truth: list[dict[str, Any]], predictions: list[dict[str, Any]], threshold: float
) -> dict[str, dict[str, int]]:
    classes = sorted({obj["label"] for obj in truth + predictions})
    result: dict[str, dict[str, int]] = {}
    for label in classes:
        targets = [obj for obj in truth if obj["label"] == label]
        proposals = [obj for obj in predictions if obj["label"] == label]
        # Actual scored detections precede unscored proposals. Stable sorting
        # preserves original order for ties and for unscored VLM annotations.
        proposals = sorted(
            proposals,
            key=lambda obj: ("score" in obj, obj.get("score", 0.0)),
            reverse=True,
        )
        used: set[int] = set()
        counts = _counts()
        for proposal in proposals:
            available = [
                (box_iou(proposal["bbox"], target["bbox"]), index)
                for index, target in enumerate(targets)
                if index not in used
            ]
            # Low index wins an exact tie for deterministic matching.
            best = max(available, key=lambda pair: (pair[0], -pair[1]), default=None)
            if best is not None and best[0] >= threshold:
                counts["tp"] += 1
                used.add(best[1])
            else:
                counts["fp"] += 1
        counts["fn"] = len(targets) - len(used)
        result[label] = counts
    return result


def evaluate(
    manifest_path: Path, predictions_path: Path, iou_threshold: float = 0.5
) -> dict[str, Any]:
    """Evaluate every manifest image; a missing prediction counts as empty.

    Scores are used only to order detections within a class. A VLM proposal
    without a score is never assigned a made-up probability.
    """
    if isinstance(iou_threshold, bool) or not math.isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be finite and in (0, 1]")
    records = load_manifest(manifest_path)
    predictions = load_predictions(predictions_path, records)
    overall = _counts()
    per_class: dict[str, dict[str, int]] = defaultdict(_counts)
    groups: dict[str, dict[str, dict[str, Any]]] = {"weather": {}, "timeofday": {}}
    for image_id, record in records.items():
        matched = _match(record["objects"], predictions.get(image_id, []), iou_threshold)
        image_counts = _counts()
        for label, counts in matched.items():
            for key, value in counts.items():
                per_class[label][key] += value
                overall[key] += value
                image_counts[key] += value
        for attribute in groups:
            value = record.get("attributes", {}).get(attribute)
            group_name = "unknown" if value is None else str(value)
            group = groups[attribute].setdefault(group_name, {"images": 0, **_counts()})
            group["images"] += 1
            for key, count in image_counts.items():
                group[key] += count
    missing = sorted(set(records) - set(predictions))
    return {
        "metric": "greedy_detection_at_fixed_iou",
        "iou_threshold": iou_threshold,
        "matching": "per-image, per-class, one-to-one; scored first descending; unscored stable input order",
        "coverage": {
            "manifest_images": len(records),
            "prediction_images": len(predictions),
            "fraction": len(predictions) / len(records),
            "missing_prediction_ids": missing,
        },
        "overall": _metrics(overall),
        "per_class": {label: _metrics(counts) for label, counts in sorted(per_class.items())},
        "by_attribute": {
            attribute: {
                value: {"images": counts["images"], **_metrics({k: counts[k] for k in ("tp", "fp", "fn")})}
                for value, counts in sorted(values.items())
            }
            for attribute, values in groups.items()
        },
        "limitations": [
            "This is fixed-IoU precision/recall/F1, not COCO mAP or confidence calibration.",
            "Missing prediction records count as no detections; inspect coverage before comparing runs.",
            "Reference annotations may be incomplete; unmatched proposals need human inspection.",
            "Predictions on training images are not evidence of held-out generalization.",
        ],
    }
