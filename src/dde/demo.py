"""Explicit synthetic integration fixture. Never represents a model benchmark."""
from __future__ import annotations

from pathlib import Path

from dde.io import sha256_file, write_json, write_jsonl


def create_demo(output_dir: Path) -> dict:
    from PIL import Image, ImageDraw

    root = Path(output_dir)
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    records, predictions = [], []
    for index, (weather, timeofday) in enumerate([
        ("clear", "daytime"), ("rainy", "night"), ("clear", "night"),
    ]):
        image = Image.new("RGB", (320, 180), (35 + index * 20, 45, 70))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 100, 319, 179), fill=(60, 60, 60))
        draw.rectangle((30, 95, 140, 155), fill=(90, 160, 220))
        draw.rectangle((220, 65, 245, 140), fill=(240, 170, 90))
        draw.text((8, 8), "SYNTHETIC FIXTURE - not model output", fill="white")
        path = images / f"fixture-{index}.png"
        image.save(path)
        objects = [{"label": "car", "bbox": [30, 95, 140, 155]},
                   {"label": "pedestrian", "bbox": [220, 65, 245, 140]}]
        records.append({"id": f"fixture-{index}", "image_path": path.name,
                        "sha256": sha256_file(path), "width": 320, "height": 180,
                        "split": "train", "source_id": f"synthetic-{index}",
                        "attributes": {"weather": weather, "timeofday": timeofday},
                        "objects": objects, "synthetic": True})
        # Deliberately prewritten errors exercise FP/FN and subgroup evaluation.
        proposed = [dict(objects[0])]
        if index != 1:
            proposed.append(dict(objects[1]))
        if index == 2:
            proposed.append({"label": "truck", "bbox": [160, 100, 210, 160]})
        predictions.append({"id": f"fixture-{index}", "objects": proposed,
                            "provenance": {"backend": "synthetic-fixture", "not_model_output": True}})
    write_jsonl(root / "manifest.jsonl", records)
    write_jsonl(root / "predictions.jsonl", predictions)
    note = {"synthetic": True, "purpose": "Integration checks only. These are authored boxes, not inference or accuracy evidence.",
            "images": len(records), "expected_tp": 5, "expected_fp": 1, "expected_fn": 1}
    write_json(root / "FIXTURE-NOTICE.json", note)
    return note
