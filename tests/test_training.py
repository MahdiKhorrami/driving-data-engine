"""Training protocol tests; optional detector smoke uses no external weights."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dde.io import read_jsonl, sha256_file, write_jsonl
from dde.training import (
    _build_detector,
    _assert_holdout_disjoint,
    _check_resume_config,
    _filter_detector_output,
    _training_identity,
    _validate_hyperparameters,
    _validate_prediction_settings,
    load_training_records,
    predict_detector,
    pseudo_label_manifest,
    train_detector,
)


class TrainingProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.manifest = self.root / "manifest.jsonl"
        self.predictions = self.root / "predictions.jsonl"
        self.output = self.root / "generated.jsonl"

    def record(self, image_id="image-a", split="train", **changes):
        content = image_id.encode()
        (self.root / f"{image_id}.png").write_bytes(content)
        return {
            "id": image_id, "image_path": f"{image_id}.png",
            "sha256": sha256(content).hexdigest(), "width": 100, "height": 80,
            "split": split, "source_id": image_id, "attributes": {},
            "objects": [{"label": "car", "bbox": [1, 2, 30, 40]}], **changes,
        }

    @staticmethod
    def prediction(image_id="image-a", objects=None, **changes):
        return {"id": image_id,
                "objects": objects if objects is not None else [{"label": "pedestrian", "bbox": [5, 6, 20, 50]}],
                "provenance": {"model": "pinned-model", "revision": "abc123"}, **changes}

    def write(self, records=None, predictions=None):
        write_jsonl(self.manifest, records if records is not None else [self.record()])
        write_jsonl(self.predictions, predictions if predictions is not None else [self.prediction()])

    def test_pseudo_labels_preserve_inputs_and_attest_generated_source(self):
        self.write(records=[self.record(reviewed=True, provenance={"kind": "human_review"})])
        original = self.manifest.read_bytes()
        report = pseudo_label_manifest(self.manifest, self.predictions, self.output)
        generated = list(read_jsonl(self.output))[0]
        self.assertEqual(self.manifest.read_bytes(), original)
        self.assertEqual(generated["objects"][0]["label"], "pedestrian")
        self.assertFalse(generated["reviewed"])
        self.assertEqual(generated["provenance"]["kind"], "model_generated")
        self.assertFalse(generated["provenance"]["reviewed"])
        self.assertEqual(generated["provenance"]["predictions_sha256"], sha256_file(self.predictions))
        self.assertEqual(generated["provenance"]["source_manifest_sha256"], sha256_file(self.manifest))
        self.assertEqual(generated["provenance"]["proposal_provenance"]["revision"], "abc123")
        self.assertEqual(report["records"], 1)

    def test_empty_proposals_are_valid_negative_training_examples(self):
        self.write(predictions=[self.prediction(objects=[])])
        pseudo_label_manifest(self.manifest, self.predictions, self.output)
        self.assertEqual(list(read_jsonl(self.output))[0]["objects"], [])

    def test_pseudo_output_cannot_overwrite_either_input(self):
        self.write()
        for path in (self.manifest, self.predictions):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "overwrite"):
                pseudo_label_manifest(self.manifest, self.predictions, path)

    def test_pseudo_labels_reject_empty_nontrain_and_duplicate_manifests(self):
        for records in ([], [self.record(split="validation")], [self.record(), self.record()]):
            with self.subTest(records=records):
                self.write(records=records)
                with self.assertRaises(ValueError):
                    pseudo_label_manifest(self.manifest, self.predictions, self.output)
                self.assertFalse(self.output.exists())

    def test_predictions_must_cover_manifest_exactly_and_have_unique_ids(self):
        for proposals in ([], [self.prediction("unknown")],
                          [self.prediction(), self.prediction()],
                          [self.prediction(), self.prediction("extra")],
                          [{"objects": []}]):
            with self.subTest(proposals=proposals):
                self.write(predictions=proposals)
                with self.assertRaises(ValueError):
                    pseudo_label_manifest(self.manifest, self.predictions, self.output)

    def test_invalid_or_failed_proposals_cannot_become_negative_labels(self):
        invalid = [self.prediction(status="failed", objects=[]),
                   self.prediction(objects=[{"label": "car", "bbox": [0, 0, 101, 20]}]),
                   self.prediction(provenance="unstructured"),
                   {"id": "image-a"}]
        for proposal in invalid:
            with self.subTest(proposal=proposal):
                self.write(predictions=[proposal])
                with self.assertRaises(ValueError):
                    pseudo_label_manifest(self.manifest, self.predictions, self.output)

    def test_generated_labels_need_explicit_opt_in_for_train(self):
        self.write()
        pseudo_label_manifest(self.manifest, self.predictions, self.output)
        with self.assertRaisesRegex(ValueError, "allow-pseudo-labels"):
            load_training_records(self.output, "train")
        self.assertEqual(len(load_training_records(self.output, "train", True)), 1)

    def test_generated_validation_is_forbidden_even_with_opt_in(self):
        self.write(records=[self.record(split="validation", provenance={"kind": "model_generated"})])
        with self.assertRaisesRegex(ValueError, "validation must use reference"):
            load_training_records(self.manifest, "validation", True)

    def test_loader_rejects_split_mismatch_duplicates_and_invalid_provenance(self):
        for records in ([self.record(split="test")], [self.record(), self.record()],
                        [self.record(provenance=[])], []):
            with self.subTest(records=records):
                self.write(records=records)
                with self.assertRaises(ValueError):
                    load_training_records(self.manifest, "train")

    def test_shared_source_video_across_train_and_validation_fails_before_torch(self):
        train = self.record(source_id="shared-video")
        validation = self.record("image-b", "validation", source_id="shared-video")
        write_jsonl(self.manifest, [train])
        validation_path = self.root / "validation.jsonl"
        write_jsonl(validation_path, [validation])
        with self.assertRaisesRegex(ValueError, "integrity/leakage"):
            train_detector(self.manifest, validation_path, self.root, self.root / "run", pretrained=False)

    def test_hyperparameter_types_and_bounds_are_checked_before_imports(self):
        valid = dict(epochs=1, batch_size=1, learning_rate=0.0001, device="cpu",
                     seed=42, workers=0, pretrained=False, allow_pseudo_labels=False)
        _validate_hyperparameters(**valid)
        invalid = {"epochs": [True, 1.5, 0], "batch_size": [False, -1],
                   "learning_rate": [True, float("nan"), float("inf"), 0, -0.1, "0.1"],
                   "workers": [-1, 1.5], "seed": [-1, True, 2**64],
                   "device": ["mystery", "cuda:-1", None],
                   "pretrained": [1], "allow_pseudo_labels": ["yes"]}
        for field, values in invalid.items():
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    _validate_hyperparameters(**{**valid, field: value})

    def test_resume_rejects_changed_protocol_but_allows_more_epochs_and_device_move(self):
        config = {"model": "detector", "architecture": "frozen-bn-v1", "taxonomy": ["car"],
                  "train_sha256": "a" * 64, "validation_sha256": "b" * 64,
                  "seed": 42, "batch_size": 2, "learning_rate": 0.0001,
                  "pretrained": False, "allow_pseudo_labels": False,
                  "torch": "2.4.1", "torchvision": "0.19.1", "epochs": 2, "device": "cpu"}
        resumed = {**config, "epochs": 4, "device": "cuda:0"}
        _check_resume_config(config, resumed)
        for key in ("model", "architecture", "taxonomy", "train_sha256", "validation_sha256",
                    "seed", "batch_size", "learning_rate", "pretrained", "allow_pseudo_labels",
                    "torch", "torchvision"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                _check_resume_config(config, {**resumed, key: "changed"})
        missing_architecture = deepcopy(config)
        del missing_architecture["architecture"]
        with self.assertRaisesRegex(ValueError, "architecture"):
            _check_resume_config(missing_architecture, resumed)

    def test_training_identity_blocks_each_form_of_heldout_overlap(self):
        train = self.record()
        identity = _training_identity([train, self.record("image-b", source_id=train["source_id"])])
        self.assertEqual(len(identity["source_ids"]), 1)
        heldout = self.record("heldout", "validation")
        _assert_holdout_disjoint([heldout], identity)
        for field in ("id", "sha256", "source_id"):
            leaked = {**heldout, field: train[field]}
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "overlap"):
                _assert_holdout_disjoint([leaked], identity)
        # Training-set predictions are explicitly allowed for diagnosis.
        _assert_holdout_disjoint([train], identity)

    def test_heldout_prediction_rejects_absent_or_invalid_training_ledger(self):
        heldout = self.record("heldout", "test")
        for identity in (None, {}, {"ids": [], "sha256": [], "source_ids": []},
                         {"ids": ["training"], "sha256": [None], "source_ids": ["video"]}):
            with self.subTest(identity=identity), self.assertRaises(ValueError):
                _assert_holdout_disjoint([heldout], identity)

    def test_detector_output_is_validated_before_score_filtering(self):
        boxes, labels = [[1, 2, 30, 40]], [1]
        self.assertEqual(_filter_detector_output(boxes, labels, [0.4], 100, 80, 0.5), [])
        valid = _filter_detector_output(boxes, labels, [0.8], 100, 80, 0.5)
        self.assertEqual(valid[0]["label"], "pedestrian")
        for bad_boxes, bad_labels, bad_scores in (
            (boxes, labels, [float("nan")]), (boxes, labels, [-0.1]),
            ([[1, 2, 101, 40]], labels, [0.1]), (boxes, [0], [0.8]),
            (boxes, [True], [0.8]), (boxes, [], [0.8]),
        ):
            with self.subTest(scores=bad_scores, labels=bad_labels), self.assertRaises(ValueError):
                _filter_detector_output(bad_boxes, bad_labels, bad_scores, 100, 80, 0.5)

    def test_prediction_settings_reject_nonfinite_and_non_numeric_thresholds(self):
        for threshold in (float("nan"), float("inf"), -0.1, 1.1, True, "0.5"):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                _validate_prediction_settings("cpu", threshold)
        for threshold in (0, 0.5, 1):
            _validate_prediction_settings("cpu", threshold)

    def test_prediction_preflight_rejects_input_overwrite_and_file_tampering(self):
        self.write()
        checkpoint = self.root / "last.pt"
        checkpoint.write_bytes(b"not loaded by these preflight checks")
        for output in (self.manifest, checkpoint, self.root / "image-a.png"):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "overwrite"):
                predict_detector(checkpoint, self.manifest, self.root, output, "cpu")
        (self.root / "image-a.png").write_bytes(b"tampered image")
        with self.assertRaisesRegex(ValueError, "integrity audit"):
            predict_detector(checkpoint, self.manifest, self.root, self.output, "cpu")


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"),
                     "optional torch/torchvision training extra is not installed")
class DetectorSmokeTests(unittest.TestCase):
    def test_full_train_resume_and_frozen_holdout_prediction_without_downloads(self):
        import torch
        from PIL import Image, ImageDraw

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)

        def compact_detector(pretrained):
            self.assertFalse(pretrained, "integration smoke must never download weights")
            detector = _build_detector(pretrained=False)
            # Keep the actual architecture and checkpoint format, but reduce
            # proposal counts for this software integration check on CPU.
            detector.rpn._pre_nms_top_n.update(training=64, testing=64)
            detector.rpn._post_nms_top_n.update(training=32, testing=32)
            detector.roi_heads.fg_bg_sampler.batch_size_per_image = 16
            detector.roi_heads.detections_per_img = 10
            return detector

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifests = {}
            for name, split, background in (("training", "train", "darkblue"),
                                             ("development", "validation", "darkgreen"),
                                             ("holdout", "test", "darkred")):
                path = root / f"{name}.png"
                image = Image.new("RGB", (96, 96), background)
                ImageDraw.Draw(image).rectangle((12, 16, 70, 75), fill="orange")
                image.save(path)
                manifest = root / f"{name}.jsonl"
                write_jsonl(manifest, [{"id": name, "image_path": path.name,
                    "sha256": sha256_file(path), "width": 96, "height": 96,
                    "split": split, "source_id": f"authored-{name}",
                    "attributes": {"synthetic": True}, "synthetic": True,
                    "objects": [{"label": "car", "bbox": [12, 16, 70, 75]}]}])
                manifests[name] = manifest

            run = root / "run"
            with patch("dde.training._build_detector", side_effect=compact_detector):
                first = train_detector(manifests["training"], manifests["development"], root,
                    run, epochs=1, batch_size=1, device="cpu", workers=0, pretrained=False)
                self.assertEqual(first["epochs_completed_this_run"], 1)
                self.assertEqual(first["last_epoch"]["epoch"], 1)
                self.assertGreater(first["last_epoch"]["mean_batch_loss"], 0)
                epoch_one = (run / "epoch-1.json").read_bytes()
                checkpoint = run / "last.pt"
                first_state = torch.load(checkpoint, weights_only=True)
                self.assertEqual(first_state["epoch"], 0)
                self.assertEqual(first_state["training_identity"]["ids"], ["training"])
                self.assertFalse(first_state["config"]["pretrained"])
                del first_state

                resumed = train_detector(manifests["training"], manifests["development"], root,
                    run, epochs=2, batch_size=1, device="cpu", workers=0,
                    resume=checkpoint, pretrained=False)
                self.assertEqual(resumed["epochs_completed_this_run"], 1)
                self.assertEqual(resumed["last_epoch"]["epoch"], 2)
                self.assertGreater(resumed["last_epoch"]["mean_batch_loss"], 0)
                self.assertEqual((run / "epoch-1.json").read_bytes(), epoch_one)
                self.assertTrue((run / "epoch-2.json").is_file())
                self.assertTrue((run / "validation-epoch-1.jsonl").is_file())
                self.assertTrue((run / "validation-epoch-2.jsonl").is_file())
                state = torch.load(checkpoint, weights_only=True)
                self.assertEqual(state["epoch"], 1)
                self.assertEqual(state["config"]["epochs"], 2)
                self.assertEqual(state["config"]["train_sha256"], sha256_file(manifests["training"]))
                self.assertEqual(state["training_identity"]["source_ids"], ["authored-training"])
                optimizer_steps = [entry["step"].item() for entry in state["optimizer"]["state"].values()]
                self.assertTrue(optimizer_steps)
                self.assertTrue(all(step == 2 for step in optimizer_steps))
                del state

                predictions = root / "frozen-holdout-predictions.jsonl"
                result = predict_detector(checkpoint, manifests["holdout"], root, predictions,
                                          device="cpu", score_threshold=1.0)
                self.assertEqual(result["checkpoint_epoch"], 1)
                self.assertTrue(result["training_overlap_checked"])
                output = list(read_jsonl(predictions))
                self.assertEqual([record["id"] for record in output], ["holdout"])
                self.assertEqual(output[0]["provenance"]["checkpoint_sha256"], sha256_file(checkpoint))
                self.assertEqual(output[0]["objects"], [])

    def test_cpu_forward_backward_and_checkpoint_reload_without_downloads(self):
        import torch

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.manual_seed(42)
        model = _build_detector(pretrained=False)
        self.assertFalse(any(isinstance(module, torch.nn.BatchNorm2d) for module in model.backbone.modules()))
        self.assertTrue(all(parameter.requires_grad for parameter in model.backbone.parameters()))
        # Reduce proposal counts for this software smoke test, not a benchmark.
        model.rpn._pre_nms_top_n["training"] = 64
        model.rpn._post_nms_top_n["training"] = 32
        model.roi_heads.fg_bg_sampler.batch_size_per_image = 16
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
        before = model.roi_heads.box_predictor.cls_score.weight.detach().clone()
        losses = model([torch.rand(3, 320, 320)], [{
            "boxes": torch.tensor([[30.0, 40.0, 150.0, 200.0]]),
            "labels": torch.tensor([1], dtype=torch.int64),
        }])
        total_loss = sum(losses.values())
        self.assertTrue(torch.isfinite(total_loss).item())
        self.assertGreater(total_loss.item(), 0)
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, model.roi_heads.box_predictor.cls_score.weight))
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "smoke.pt"
            from PIL import Image
            from dde.schema import LABELS

            root = Path(temporary)
            image_path = root / "heldout.png"
            Image.new("RGB", (320, 320), "blue").save(image_path)
            manifest = root / "heldout.jsonl"
            write_jsonl(manifest, [{"id": "heldout", "image_path": "heldout.png",
                "sha256": sha256_file(image_path), "width": 320, "height": 320,
                "split": "validation", "source_id": "heldout-video", "attributes": {}, "objects": []}])
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": 0, "config": {"model": "fasterrcnn_mobilenet_v3_large_320_fpn",
                    "architecture": "frozen_batchnorm_all_backbone_stages_trainable_v1", "taxonomy": list(LABELS)},
                "training_identity": {"ids": ["training-image"], "sha256": ["a" * 64],
                    "source_ids": ["training-video"]}}, checkpoint)
            restored = _build_detector(pretrained=False)
            state = torch.load(checkpoint, weights_only=True)
            restored.load_state_dict(state["model"], strict=True)
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.0001)
            restored_optimizer.load_state_dict(state["optimizer"])
            self.assertTrue(torch.equal(model.roi_heads.box_predictor.cls_score.weight,
                                        restored.roi_heads.box_predictor.cls_score.weight))
            predictions = root / "predictions.jsonl"
            report = predict_detector(checkpoint, manifest, root, predictions,
                                      device="cpu", score_threshold=1.0)
            self.assertTrue(report["training_overlap_checked"])
            self.assertEqual(report["heldout_records"], 1)
            output = list(read_jsonl(predictions))[0]
            self.assertEqual(output["id"], "heldout")
            self.assertEqual(output["objects"], [])
            self.assertEqual(output["provenance"]["checkpoint_sha256"], sha256_file(checkpoint))


if __name__ == "__main__":
    unittest.main()
