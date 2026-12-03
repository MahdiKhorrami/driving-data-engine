import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from dde.review import export_cvat, import_cvat


def record(image_id="a", **changes):
    value = {
        "id": image_id, "image_path": f"train/{image_id}.jpg", "sha256": "a" * 64,
        "width": 100, "height": 100, "split": "train", "source_id": image_id,
        "attributes": {}, "objects": [{"label": "car", "bbox": [0, 0, 10, 10]}],
    }
    value.update(changes)
    return value


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / "manifest.jsonl"
        self.predictions = self.root / "predictions.jsonl"
        self.xml = self.root / "proposals.xml"
        self.corrected = self.root / "reviewed.jsonl"

    def prepare(self, records=None):
        records = records or [record(), record("b")]
        self.manifest.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
        self.predictions.write_text("".join(json.dumps({"id": row["id"], "objects": row["objects"]}) + "\n" for row in records), encoding="utf-8")
        return export_cvat(self.manifest, self.predictions, self.xml)

    def change_xml(self, mutate):
        tree = ET.parse(self.xml)
        mutate(tree.getroot())
        tree.write(self.xml, encoding="utf-8", xml_declaration=True)

    def test_roundtrip_only_attested_image_has_human_provenance(self):
        report = self.prepare()
        self.assertEqual(report["images"], 2)
        result = import_cvat(self.manifest, self.xml, self.corrected, {"a"})
        rows = [json.loads(line) for line in self.corrected.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["id"] for row in rows], ["a"])
        self.assertTrue(rows[0]["reviewed"])
        self.assertEqual(rows[0]["provenance"]["kind"], "human_review")
        self.assertEqual(len(rows[0]["provenance"]["source_sha256"]), 64)
        self.assertEqual(result["unreviewed_images_excluded"], 1)

    def test_review_can_remove_every_box(self):
        self.prepare()
        self.change_xml(lambda root: root.find("image").remove(root.find("image/box")))
        import_cvat(self.manifest, self.xml, self.corrected, {"a"})
        row = json.loads(self.corrected.read_text(encoding="utf-8"))
        self.assertEqual(row["objects"], [])

    def test_no_review_attestation_rejected(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "explicitly"):
            import_cvat(self.manifest, self.xml, self.corrected, set())

    def test_unknown_reviewed_id_rejected(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "Unknown"):
            import_cvat(self.manifest, self.xml, self.corrected, {"missing"})

    def test_validation_image_cannot_enter_reviewed_training_data(self):
        self.prepare([record(split="validation")])
        with self.assertRaisesRegex(ValueError, "Only train"):
            import_cvat(self.manifest, self.xml, self.corrected, {"a"})

    def test_duplicate_and_unknown_names_rejected(self):
        for name in ("train/a.jpg", "../outside.jpg"):
            with self.subTest(name=name):
                self.prepare()
                self.change_xml(lambda root: root.findall("image")[1].set("name", name))
                with self.assertRaises(ValueError):
                    import_cvat(self.manifest, self.xml, self.corrected, {"a"})

    def test_dimension_changes_rejected(self):
        self.prepare()
        self.change_xml(lambda root: root.find("image").set("width", "200"))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            import_cvat(self.manifest, self.xml, self.corrected, {"a"})

    def test_invalid_box_not_silently_clipped(self):
        self.prepare()
        self.change_xml(lambda root: root.find("image/box").set("xbr", "120"))
        with self.assertRaises(ValueError):
            import_cvat(self.manifest, self.xml, self.corrected, {"a"})

    def test_missing_reviewed_image_rejected(self):
        self.prepare()
        self.change_xml(lambda root: root.remove(root.findall("image")[1]))
        with self.assertRaisesRegex(ValueError, "missing from CVAT"):
            import_cvat(self.manifest, self.xml, self.corrected, {"b"})

    def test_unsupported_geometry_rejected(self):
        self.prepare()
        self.change_xml(lambda root: ET.SubElement(root.find("image"), "polygon", {"label": "car", "points": "0,0;1,1;2,2"}))
        with self.assertRaisesRegex(ValueError, "rectangle"):
            import_cvat(self.manifest, self.xml, self.corrected, {"a"})

    def test_ambiguous_manifest_filenames_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate image_path"):
            self.prepare([record(), record("b", image_path="train/a.jpg")])

    def test_dtd_is_rejected(self):
        self.prepare()
        self.xml.write_text('<!DOCTYPE annotations [<!ENTITY x "hello">]><annotations/>', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "DTD"):
            import_cvat(self.manifest, self.xml, self.corrected, {"a"})

    def test_export_cannot_overwrite_manifest_or_predictions(self):
        self.prepare()
        for path in (self.manifest, self.predictions):
            original = path.read_bytes()
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "overwrite"):
                export_cvat(self.manifest, self.predictions, path)
            self.assertEqual(path.read_bytes(), original)

    def test_import_cannot_overwrite_manifest_or_xml(self):
        self.prepare()
        for path in (self.manifest, self.xml):
            original = path.read_bytes()
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "overwrite"):
                import_cvat(self.manifest, self.xml, path, {"a"})
            self.assertEqual(path.read_bytes(), original)

    def test_export_rejects_hard_link_to_input(self):
        import os
        self.prepare()
        alias = self.root / "manifest-alias.xml"
        try:
            os.link(self.manifest, alias)
        except OSError:
            self.skipTest("filesystem does not permit hard links")
        original = self.manifest.read_bytes()
        with self.assertRaisesRegex(ValueError, "overwrite"):
            export_cvat(self.manifest, self.predictions, alias)
        self.assertEqual(self.manifest.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
