import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from dde.cli import build_parser, main


class CLITests(unittest.TestCase):
    def run_cli(self, arguments):
        output, error = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(error):
            code = main(arguments)
        return code, output.getvalue(), error.getvalue()

    def test_synthetic_workflow_and_audit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            code, output, _ = self.run_cli(["demo", "--output", str(root)])
            self.assertEqual(code, 0)
            report = json.loads(output)
            self.assertTrue(report["synthetic"])
            self.assertEqual(report["evaluation"]["overall"]["tp"], 5)
            code, output, _ = self.run_cli(["audit", "--manifests", str(root / "manifest.jsonl"), "--images-root", str(root / "images")])
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(output)["ok"])

    def test_evaluate_refuses_source_overwrite_before_reading(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.jsonl"
            source.write_text("original", encoding="utf-8")
            code, _, error = self.run_cli(["evaluate", "--manifest", str(source), "--predictions", "other.jsonl", "--output", str(source)])
            self.assertEqual(code, 2)
            self.assertIn("distinct", error)
            self.assertEqual(source.read_text(), "original")

    def test_annotation_sidecar_and_cache_collisions_are_rejected(self):
        parser = build_parser()
        for manifest, output, cache in [("same.job.json", "same.jsonl", "cache.sqlite"),
                                         ("source.jsonl", "same.jsonl", "same.jsonl"),
                                         ("source.jsonl", "same.jsonl", "same.job.json")]:
            with self.subTest(manifest=manifest, output=output, cache=cache):
                arguments = ["annotate", "--manifest", manifest, "--images-root", "images",
                             "--output", output, "--cache", cache, "--model-revision", "test",
                             "--deployment-id", "test"]
                code, _, error = self.run_cli(arguments)
                self.assertEqual(code, 2)
                self.assertIn("distinct", error)

    def test_invalid_audit_has_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "bad.jsonl"
            source.write_text('{}\n', encoding="utf-8")
            code, output, _ = self.run_cli(["audit", "--manifests", str(source)])
            self.assertEqual(code, 1)
            self.assertFalse(json.loads(output)["ok"])

    def test_predict_command_exposes_frozen_checkpoint_workflow(self):
        parsed = build_parser().parse_args(["predict", "--checkpoint", "last.pt", "--manifest", "final.jsonl",
                                            "--images-root", "images", "--output", "predictions.jsonl"])
        self.assertEqual(parsed.score_threshold, 0.5)


if __name__ == "__main__":
    unittest.main()
