import json
from pathlib import Path
import tempfile
import unittest

from dde.evaluation import box_iou, evaluate


def record(image_id="a", objects=None, **changes):
    value = {
        "id": image_id, "image_path": f"{image_id}.jpg", "sha256": "a" * 64,
        "width": 100, "height": 100, "split": "validation", "source_id": image_id,
        "attributes": {"weather": "clear", "timeofday": "night"},
        "objects": objects if objects is not None else [{"label": "car", "bbox": [0, 0, 10, 10]}],
    }
    value.update(changes)
    return value


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / "manifest.jsonl"
        self.predictions = self.root / "predictions.jsonl"

    def write(self, records, predictions):
        for path, rows in ((self.manifest, records), (self.predictions, predictions)):
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def evaluate(self, records, predictions, threshold=0.5):
        self.write(records, predictions)
        return evaluate(self.manifest, self.predictions, threshold)

    def test_exact_match_and_scene_group(self):
        report = self.evaluate([record()], [{"id": "a", "objects": record()["objects"]}])
        self.assertEqual(report["overall"]["tp"], 1)
        self.assertEqual(report["overall"]["f1"], 1)
        self.assertEqual(report["by_attribute"]["timeofday"]["night"]["recall"], 1)

    def test_duplicate_detection_cannot_match_same_ground_truth_twice(self):
        proposal = record()["objects"][0]
        report = self.evaluate([record()], [{"id": "a", "objects": [proposal, proposal]}])
        self.assertEqual(report["overall"]["tp"], 1)
        self.assertEqual(report["overall"]["fp"], 1)
        self.assertEqual(report["overall"]["precision"], 0.5)

    def test_wrong_class_is_false_positive_and_false_negative(self):
        report = self.evaluate([record()], [{"id": "a", "objects": [{"label": "bus", "bbox": [0, 0, 10, 10]}]}])
        self.assertEqual(report["overall"]["tp"], 0)
        self.assertEqual(report["per_class"]["car"]["fn"], 1)
        self.assertEqual(report["per_class"]["bus"]["fp"], 1)

    def test_missing_predictions_count_as_empty_and_report_coverage(self):
        report = self.evaluate([record(), record("b")], [{"id": "a", "objects": record()["objects"]}])
        self.assertEqual(report["coverage"]["missing_prediction_ids"], ["b"])
        self.assertEqual(report["coverage"]["fraction"], 0.5)
        self.assertEqual(report["overall"]["recall"], 0.5)

    def test_empty_images_have_undefined_metrics(self):
        report = self.evaluate([record(objects=[])], [{"id": "a", "objects": []}])
        self.assertIsNone(report["overall"]["precision"])
        self.assertIsNone(report["overall"]["recall"])
        self.assertIsNone(report["overall"]["f1"])

    def test_empty_manifest_is_rejected(self):
        with self.assertRaises(ValueError):
            self.evaluate([], [])

    def test_unknown_prediction_id_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            self.evaluate([record()], [{"id": "unknown", "objects": []}])

    def test_duplicate_prediction_id_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.evaluate([record()], [{"id": "a", "objects": []}] * 2)

    def test_duplicate_manifest_id_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.evaluate([record()] * 2, [])

    def test_missing_objects_not_silently_an_empty_prediction(self):
        with self.assertRaises(ValueError):
            self.evaluate([record()], [{"id": "a"}])

    def test_bad_box_and_nonfinite_score_rejected(self):
        for obj in [
            {"label": "car", "bbox": [0, 0, 101, 10]},
            {"label": "car", "bbox": [0, 0, 10, 10], "score": float("nan")},
            {"label": "car", "bbox": [0, 0, 10, 10], "score": -0.1},
        ]:
            with self.subTest(obj=obj), self.assertRaises(ValueError):
                self.evaluate([record()], [{"id": "a", "objects": [obj]}])

    def test_undefined_attributes_group_is_explicit(self):
        report = self.evaluate([record(attributes={})], [])
        self.assertEqual(report["by_attribute"]["weather"]["unknown"]["images"], 1)

    def test_scored_order_and_stable_unscored_order(self):
        truth = [{"label": "car", "bbox": [0, 0, 10, 10]}, {"label": "car", "bbox": [6, 0, 16, 10]}]
        broad = {"label": "car", "bbox": [3, 0, 13, 10]}
        exact = {"label": "car", "bbox": [0, 0, 10, 10]}
        report = self.evaluate([record(objects=truth)], [{"id": "a", "objects": [exact, broad]}])
        self.assertEqual(report["overall"]["tp"], 2)
        scored = [{**exact, "score": 0.5}, {**broad, "score": 0.9}]
        report = self.evaluate([record(objects=truth)], [{"id": "a", "objects": scored}])
        self.assertEqual(report["overall"]["tp"], 1)

    def test_threshold_validation(self):
        for threshold in (0, -0.1, 1.1, float("nan"), True):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                self.evaluate([record()], [], threshold)

    def test_iou_geometry(self):
        self.assertEqual(box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1)
        self.assertEqual(box_iou([0, 0, 10, 10], [10, 0, 20, 10]), 0)
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)


if __name__ == "__main__":
    unittest.main()
