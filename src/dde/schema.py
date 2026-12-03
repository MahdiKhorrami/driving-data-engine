"""One strict coordinate and class contract across data, models and review."""
from __future__ import annotations

import math
import re
from pathlib import Path, PurePosixPath, PureWindowsPath

LABELS = (
    "pedestrian", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle", "traffic light", "traffic sign",
)
SPLITS = ("train", "validation", "test")


def safe_image_path(images_root: Path, relative: str) -> Path:
    """Resolve a manifest path under its root, including symlink protection."""
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError("image_path must be a non-empty relative POSIX path")
    path = PurePosixPath(relative)
    if path.is_absolute() or PureWindowsPath(relative).drive or ".." in path.parts:
        raise ValueError("image_path must stay inside images_root")
    root = Path(images_root).resolve()
    result = (root / relative).resolve()
    if not result.is_relative_to(root):
        raise ValueError("image_path escapes images_root")
    return result


def validate_objects(objects: list, width: int, height: int) -> list[dict]:
    if not isinstance(objects, list):
        raise ValueError("objects must be a list")
    normalized = []
    for obj in objects:
        if not isinstance(obj, dict) or obj.get("label") not in LABELS:
            raise ValueError("object label must belong to the canonical taxonomy")
        box = obj.get("bbox")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError("bbox must contain four absolute xyxy coordinates")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
            raise ValueError("bbox coordinates must be finite numbers")
        x1, y1, x2, y2 = map(float, box)
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("bbox must have positive area and stay inside the image")
        item = {"label": obj["label"], "bbox": [x1, y1, x2, y2]}
        if "score" in obj:
            score = obj["score"]
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("score must be a finite number in [0, 1]")
            item["score"] = float(score)
        normalized.append(item)
    return normalized


def validate_record(record: dict) -> dict:
    if not isinstance(record, dict):
        raise ValueError("manifest record must be an object")
    for key in ("id", "source_id"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    relative = record.get("image_path")
    # Pure lexical check; actual filesystem containment is checked at read time.
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError("image_path must be a relative POSIX path")
    path = PurePosixPath(relative)
    if path.is_absolute() or PureWindowsPath(relative).drive or ".." in path.parts:
        raise ValueError("invalid image_path")
    for key in ("width", "height"):
        if type(record.get(key)) is not int or record[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if record.get("split") not in SPLITS:
        raise ValueError("split must be train, validation or test")
    if not isinstance(record.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"]):
        raise ValueError("sha256 must be 64 lowercase hexadecimal characters")
    if not isinstance(record.get("attributes", {}), dict):
        raise ValueError("attributes must be an object")
    result = dict(record)
    result["attributes"] = dict(record.get("attributes", {}))
    result["objects"] = validate_objects(record.get("objects"), record["width"], record["height"])
    return result
