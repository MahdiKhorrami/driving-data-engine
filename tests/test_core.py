import json
import tempfile
import unittest
from pathlib import Path

from dde.demo import create_demo
from dde.io import read_jsonl, write_jsonl
from dde.jobs import annotate_manifest
from dde.schema import safe_image_path, validate_objects, validate_record


class CoreTests(unittest.TestCase):
    def test_bad_geometry_is_rejected(self):
        for box in ([1, 1, 0, 3], [0, 0, float('nan'), 2], [-1, 0, 2, 2], [0, 0, 101, 2]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                validate_objects([{"label": "car", "bbox": box}], 100, 100)

    def test_paths_reject_both_platforms_traversal(self):
        for path in ("../secret", "/etc/passwd", "C:/secret", "..\\secret", "\\\\server\\file"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                safe_image_path(Path('.'), path)

    def test_nonfinite_json_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.jsonl"
            path.write_text('{"score": NaN}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                list(read_jsonl(path))

    def test_atomic_output_keeps_previous_file_after_generator_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "output.jsonl"
            path.write_text('previous', encoding="utf-8")
            def failing():
                yield {"id": "first"}
                raise ValueError("failure")
            with self.assertRaises(ValueError):
                write_jsonl(path, failing())
            self.assertEqual(path.read_text(encoding="utf-8"), 'previous')

    def test_demo_records_follow_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            create_demo(root)
            records = [validate_record(r) for r in read_jsonl(root / "manifest.jsonl")]
            self.assertEqual(len(records), 3)
            self.assertTrue(all(r["synthetic"] for r in records))

    def test_cache_survives_failed_images_and_tracks_provider_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            create_demo(root)
            class Provider:
                revision = "revision-a"
                calls = 0
                fail = True
                def cache_identity(self):
                    return {"backend": "test-fixture", "revision": self.revision}
                def annotate(self, record, images_root):
                    self.calls += 1
                    if record["id"] == "fixture-1" and self.fail:
                        raise RuntimeError("credential-must-not-leak")
                    return {"id": record["id"], "objects": []}
            provider = Provider()
            kwargs = dict(manifest_path=root / "manifest.jsonl", images_root=root / "images",
                          output_path=root / "pred.jsonl", provider=provider, cache_path=root / "cache.sqlite", max_attempts=1)
            first = annotate_manifest(**kwargs)
            self.assertFalse(first["ok"])
            self.assertEqual(first["completed"], 2)
            self.assertNotIn("credential", json.dumps(first))
            provider.fail = False
            second = annotate_manifest(**kwargs)
            self.assertTrue(second["ok"])
            self.assertEqual(second["cached"], 2)
            self.assertEqual(second["requests"], 1)
            provider.revision = "revision-b"
            third = annotate_manifest(**kwargs)
            self.assertEqual(third["cached"], 0)
            self.assertEqual(third["requests"], 3)

    def test_cache_does_not_hide_changed_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            create_demo(root)
            (root / "images" / "fixture-0.png").write_bytes(b"corrupt")
            class Provider:
                def cache_identity(self): return {"backend": "fixture"}
                def annotate(self, *args): raise AssertionError("must not run")
            with self.assertRaisesRegex(ValueError, "content changed"):
                annotate_manifest(root / "manifest.jsonl", root / "images", root / "p.jsonl", Provider(), root / "cache.sqlite")


if __name__ == "__main__":
    unittest.main()
