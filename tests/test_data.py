"""Dataset integrity tests; all images are generated locally, not BDD100K data."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from dde.data import audit_manifests, prepare_bdd


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.images = self.root / "images"
        self.images.mkdir()
        self.labels = self.root / "labels.json"
        self.manifest = self.root / "manifest.jsonl"

    def image(self, name="a.png", color="red", orientation=None):
        path = self.images / name
        path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (40, 30), color)
        if orientation is None:
            image.save(path)
        else:
            exif = Image.Exif()
            exif[274] = orientation
            image.save(path, exif=exif)
        return path

    @staticmethod
    def annotation(name="a.png", category="car", bbox=(1, 2, 20, 25), **extra):
        return {
            "name": name,
            "attributes": {"weather": "clear", "timeofday": "daytime"},
            "labels": [{"category": category, "box2d": dict(zip(
                ("x1", "y1", "x2", "y2"), bbox))}],
            **extra,
        }

    def prepare(self, entries, split="train", limit=None):
        self.labels.write_text(json.dumps(entries), encoding="utf-8")
        return prepare_bdd(self.labels, self.images, self.manifest, split, limit)

    def read(self):
        return [json.loads(line) for line in self.manifest.read_text().splitlines()]

    def write_manifest(self, name, records):
        path = self.root / name
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        return path

    def record(self, name="a.png", **changes):
        image = self.image(name)
        return {
            "id": Path(name).stem, "image_path": name,
            "sha256": sha256(image.read_bytes()).hexdigest(),
            "width": 40, "height": 30, "split": "train", "source_id": Path(name).stem,
            "attributes": {}, "objects": [{"label": "car", "bbox": [1, 2, 20, 25]}],
            **changes,
        }

    def test_ingestion_maps_aliases_and_preserves_native_split(self):
        self.image()
        annotation = self.annotation(category="person")
        annotation["labels"].extend([
            self.annotation(category="bike")["labels"][0],
            self.annotation(category="motor")["labels"][0],
        ])
        report = self.prepare([annotation], split="val")
        record = self.read()[0]
        self.assertEqual(report["written_records"], 1)
        self.assertEqual(record["split"], "validation")
        self.assertEqual([obj["label"] for obj in record["objects"]],
                         ["pedestrian", "bicycle", "motorcycle"])
        self.assertTrue(audit_manifests([self.manifest], self.images)["ok"])

    def test_content_dedup_and_order_are_deterministic(self):
        self.image("a.png")
        self.image("b.png")  # Equal bytes under a different filename.
        self.image("c.png", "blue")
        entries = [self.annotation("c.png"), self.annotation("b.png"), self.annotation("a.png")]
        report = self.prepare(entries)
        first = self.manifest.read_bytes()
        self.prepare(list(reversed(entries)))
        self.assertEqual(first, self.manifest.read_bytes())
        self.assertEqual([r["id"] for r in self.read()], ["a", "c"])
        self.assertEqual(report["duplicates_removed"], 1)
        self.assertEqual(report["skipped_reasons"], {"duplicate_content": 1})

    def test_limit_is_applied_before_filtering_in_filename_order(self):
        self.image("b.png")
        report = self.prepare([self.annotation("b.png"), self.annotation("a.png")], limit=1)
        self.assertEqual(report["considered_records"], 1)
        self.assertEqual(report["written_records"], 0)
        self.assertEqual(report["skipped_reasons"], {"missing_image": 1})

    def test_invalid_boxes_and_unsupported_labels_reject_whole_image(self):
        self.image("a.png")
        self.image("b.png", "blue")
        self.image("c.png", "green")
        valid_then_invalid = self.annotation("a.png")
        valid_then_invalid["labels"].append(self.annotation(bbox=(1, 1, 41, 20))["labels"][0])
        report = self.prepare([
            valid_then_invalid,
            self.annotation("b.png", category="unknown"),
            self.annotation("c.png", bbox=(1, float("nan"), 20, 25)),
        ])
        self.assertEqual(report["written_records"], 0)
        self.assertEqual(report["skipped_reasons"], {"invalid_box": 2, "unsupported_label": 1})

    def test_explicit_empty_labels_allowed_but_missing_labels_rejected(self):
        self.image("a.png")
        self.image("b.png", "blue")
        empty = self.annotation("a.png")
        empty["labels"] = []
        missing = self.annotation("b.png")
        del missing["labels"]
        report = self.prepare([empty, missing])
        self.assertEqual(report["written_records"], 1)
        self.assertEqual(self.read()[0]["objects"], [])
        self.assertEqual(report["skipped_reasons"], {"missing_labels": 1})

    def test_rotated_exif_is_rejected_without_transforming_labels(self):
        self.image("a.jpg", orientation=6)
        report = self.prepare([self.annotation("a.jpg")])
        self.assertEqual(report["skipped_reasons"], {"exif_orientation": 1})

    def test_unreadable_images_have_counted_rejection(self):
        (self.images / "a.png").write_bytes(b"not an image")
        self.assertEqual(self.prepare([self.annotation()])["skipped_reasons"],
                         {"unreadable_image": 1})

    def test_path_escape_and_duplicate_ids_are_fatal_even_beyond_limit(self):
        self.image()
        self.manifest.write_text("existing output", encoding="utf-8")
        for unsafe in ("../outside.png", "/absolute.png", "C:/outside.png", "..\\outside.png"):
            with self.subTest(path=unsafe), self.assertRaises(ValueError):
                self.prepare([self.annotation(), self.annotation(unsafe)], limit=1)
        with self.assertRaisesRegex(ValueError, "duplicate image ID"):
            self.prepare([self.annotation(), self.annotation()])
        self.assertEqual(self.manifest.read_text(), "existing output")

    def test_declared_split_cannot_be_reassigned(self):
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.prepare([self.annotation(split="test")], split="train")

    def test_prefixed_native_splits_share_one_root_and_pass_combined_audit(self):
        self.image("train/a.png")
        self.image("val/b.png", "blue")
        self.labels.write_text(json.dumps([self.annotation("a.png")]), encoding="utf-8")
        train_manifest = self.root / "train.jsonl"
        prepare_bdd(self.labels, self.images, train_manifest, "train", image_prefix="train")
        self.labels.write_text(json.dumps([self.annotation("b.png")]), encoding="utf-8")
        val_manifest = self.root / "val.jsonl"
        prepare_bdd(self.labels, self.images, val_manifest, "val", image_prefix="val")
        record = json.loads(train_manifest.read_text().strip())
        self.assertEqual((record["id"], record["source_id"], record["image_path"]),
                         ("a", "a", "train/a.png"))
        self.assertTrue(audit_manifests([train_manifest, val_manifest], self.images)["ok"])
        for unsafe in ("../train", "/train", "C:/train"):
            with self.subTest(prefix=unsafe), self.assertRaises(ValueError):
                prepare_bdd(self.labels, self.images, self.manifest, "train", image_prefix=unsafe)

    def test_output_cannot_overwrite_source_labels(self):
        self.labels.write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "overwrite"):
            prepare_bdd(self.labels, self.images, self.labels, "train")
        self.assertEqual(self.labels.read_text(), "[]")

    def test_audit_detects_hash_id_and_source_leakage(self):
        train = self.record()
        validation = deepcopy(train)
        validation["split"] = "validation"
        paths = [self.write_manifest("train.jsonl", [train]),
                 self.write_manifest("val.jsonl", [validation])]
        report = audit_manifests(paths)
        self.assertFalse(report["ok"])
        self.assertEqual(report["leakage"], {"id": 1, "sha256": 1, "source_id": 1})

    def test_audit_detects_same_source_across_different_frames(self):
        train = self.record(source_id="video-1")
        validation = self.record("b.png", split="validation", source_id="video-1", sha256="b" * 64)
        report = audit_manifests([self.write_manifest("both.jsonl", [train, validation])])
        self.assertEqual(report["leakage"], {"id": 0, "sha256": 0, "source_id": 1})
        self.assertFalse(report["ok"])

    def test_same_source_within_train_allowed_and_duplicates_fail(self):
        first = self.record(source_id="video-1")
        second = self.record("b.png", source_id="video-1", sha256="b" * 64)
        manifest = self.write_manifest("valid.jsonl", [first, second])
        self.assertTrue(audit_manifests([manifest])["ok"])
        second["sha256"] = first["sha256"]
        manifest = self.write_manifest("invalid.jsonl", [first, second])
        report = audit_manifests([manifest])
        self.assertFalse(report["ok"])
        self.assertEqual(report["duplicate_content_within_split"], 1)

    def test_file_tampering_is_detected(self):
        record = self.record()
        manifest = self.write_manifest("train.jsonl", [record])
        self.assertTrue(audit_manifests([manifest], self.images)["ok"])
        self.image(color="blue")
        report = audit_manifests([manifest], self.images)
        self.assertFalse(report["ok"])
        self.assertIn("hash_mismatch", [issue["code"] for issue in report["errors"]])

    def test_malformed_records_are_reported_without_crashing(self):
        record = self.record()
        record["split"] = []
        record["objects"][0]["label"] = {}
        manifest = self.write_manifest("bad.jsonl", [record, None])
        with manifest.open("a", encoding="utf-8") as target:
            target.write("{broken json\n")
        report = audit_manifests([manifest])
        self.assertFalse(report["ok"])
        self.assertEqual(len(report["errors"]), 3)
        self.assertEqual(report["valid_records"], 0)

    def test_empty_dataset_fails_audit(self):
        manifest = self.write_manifest("empty.jsonl", [])
        self.assertFalse(audit_manifests([manifest])["ok"])


if __name__ == "__main__":
    unittest.main()
