"""CVAT image XML interchange with explicit review attestation."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from .evaluation import load_manifest, load_predictions
from .io import write_jsonl
from .schema import LABELS, validate_objects, validate_record


def _ensure_distinct_output(output_path: Path, *input_paths: Path) -> None:
    output = Path(output_path)
    for input_path in input_paths:
        source = Path(input_path)
        if output.resolve() == source.resolve() or (
            output.exists() and source.exists() and output.samefile(source)
        ):
            raise ValueError("output must not overwrite an input")


def _by_name(records: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_name: dict[str, dict[str, Any]] = {}
    for record in records.values():
        name = record["image_path"]
        if name in by_name:
            raise ValueError(f"Ambiguous duplicate image_path: {name}")
        by_name[name] = record
    return by_name


def export_cvat(manifest_path: Path, predictions_path: Path, output_path: Path) -> dict[str, Any]:
    """Write box proposals in CVAT for images XML 1.1; does not bundle images."""
    _ensure_distinct_output(output_path, manifest_path, predictions_path)
    records = load_manifest(manifest_path)
    _by_name(records)
    predictions = load_predictions(predictions_path, records)
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = "driving-data-engine proposals"
    ET.SubElement(task, "size").text = str(len(records))
    ET.SubElement(task, "mode").text = "annotation"
    ET.SubElement(task, "flipped").text = "False"
    labels = ET.SubElement(task, "labels")
    for name in sorted(LABELS):
        label = ET.SubElement(labels, "label")
        ET.SubElement(label, "name").text = name
        ET.SubElement(label, "attributes")
    box_count = 0
    for index, record in enumerate(sorted(records.values(), key=lambda record: record["image_path"])):
        image = ET.SubElement(root, "image", {
            "id": str(index), "name": record["image_path"],
            "width": str(record["width"]), "height": str(record["height"]),
        })
        for obj in predictions.get(record["id"], []):
            x1, y1, x2, y2 = obj["bbox"]
            ET.SubElement(image, "box", {
                "label": obj["label"], "xtl": repr(float(x1)), "ytl": repr(float(y1)),
                "xbr": repr(float(x2)), "ybr": repr(float(y2)),
                "occluded": "0", "z_order": "0", "source": "auto",
            })
            box_count += 1
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(output_path, encoding="utf-8", xml_declaration=True)
    return {"images": len(records), "boxes": box_count, "format": "CVAT for images 1.1", "output": str(output_path)}


def import_cvat(
    manifest_path: Path, xml_path: Path, output_path: Path, reviewed_ids: set[str]
) -> dict[str, Any]:
    """Import only explicitly attested, reviewed train images.

    The caller supplies canonical manifest IDs after completing human review.
    XML presence alone is insufficient evidence of human review. Empty reviewed
    frames are included, allowing a reviewer to remove every proposed box.
    """
    _ensure_distinct_output(output_path, manifest_path, xml_path)
    records = load_manifest(manifest_path)
    by_name = _by_name(records)
    reviewed_ids = set(reviewed_ids)
    if not reviewed_ids:
        raise ValueError("reviewed_ids must explicitly identify at least one reviewed image")
    unknown = reviewed_ids - set(records)
    if unknown:
        raise ValueError(f"Unknown reviewed IDs: {sorted(unknown)}")
    for image_id in reviewed_ids:
        if records[image_id]["split"] != "train":
            raise ValueError(f"Only train images can enter corrected training data: {image_id}")
    xml_bytes = Path(xml_path).read_bytes()
    # ElementTree does not resolve external entities. Reject DTD declarations
    # nevertheless so interchange cannot expand internal XML entities either.
    if b"<!DOCTYPE" in xml_bytes.upper() or b"<!ENTITY" in xml_bytes.upper():
        raise ValueError("DTD/entity declarations are not supported")
    root = ET.fromstring(xml_bytes)
    if root.tag != "annotations":
        raise ValueError("Expected CVAT annotations XML root")
    if root.findall("track"):
        raise ValueError("Video tracks are not supported; export CVAT for images")
    source_hash = hashlib.sha256(xml_bytes).hexdigest()
    corrected: dict[str, dict[str, Any]] = {}
    seen_names: set[str] = set()
    unsupported = {"polygon", "polyline", "points", "mask", "skeleton", "ellipse", "cuboid"}
    for image in root.findall("image"):
        name = image.get("name")
        if name not in by_name:
            raise ValueError(f"Unknown CVAT image name: {name}")
        if name in seen_names:
            raise ValueError(f"Duplicate CVAT image name: {name}")
        seen_names.add(name)
        record = by_name[name]
        try:
            width, height = int(image.attrib["width"]), int(image.attrib["height"])
        except (KeyError, ValueError) as error:
            raise ValueError(f"CVAT image requires integer width/height: {name}") from error
        if (width, height) != (record["width"], record["height"]):
            raise ValueError(f"CVAT dimensions differ from manifest: {name}")
        if any(child.tag in unsupported for child in image):
            raise ValueError(f"Only rectangle annotations are supported: {name}")
        objects = []
        for box in image.findall("box"):
            try:
                if float(box.get("rotation", "0")) != 0:
                    raise ValueError("Rotated boxes are not supported")
                objects.append({
                    "label": box.attrib["label"],
                    "bbox": [float(box.attrib[key]) for key in ("xtl", "ytl", "xbr", "ybr")],
                })
            except (KeyError, ValueError) as error:
                raise ValueError(f"Invalid CVAT box for {name}: {error}") from error
        objects = validate_objects(objects, width, height)
        if record["id"] in reviewed_ids:
            updated = copy.deepcopy(record)
            updated["objects"] = objects
            updated["reviewed"] = True
            updated["provenance"] = {
                "kind": "human_review", "source_format": "cvat_xml",
                "source_sha256": source_hash,
                "review_attestation": "explicit_reviewed_ids",
            }
            corrected[record["id"]] = validate_record(updated)
    missing = reviewed_ids - set(corrected)
    if missing:
        raise ValueError(f"Reviewed IDs missing from CVAT XML: {sorted(missing)}")
    write_jsonl(Path(output_path), [corrected[key] for key in sorted(corrected)])
    return {
        "reviewed_images": len(corrected),
        "unreviewed_images_excluded": len(records) - len(corrected),
        "boxes": sum(len(record["objects"]) for record in corrected.values()),
        "source_sha256": source_hash,
        "output": str(output_path),
    }
