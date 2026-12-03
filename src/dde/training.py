"""Optional PyTorch detector training. Imports stay lazy for CPU tooling."""
from __future__ import annotations

import json
import math
import os
import random
import re
import time
from pathlib import Path

from dde.io import read_jsonl, sha256_file, write_json, write_jsonl
from dde.schema import LABELS, safe_image_path, validate_objects, validate_record

_MODEL = "fasterrcnn_mobilenet_v3_large_320_fpn"
_ARCHITECTURE = "frozen_batchnorm_all_backbone_stages_trainable_v1"


def pseudo_label_manifest(manifest_path: Path, predictions_path: Path, output_path: Path) -> dict:
    """Materialize generated training labels with explicit provenance."""
    if Path(output_path).resolve() in {Path(manifest_path).resolve(), Path(predictions_path).resolve()}:
        raise ValueError("output must not overwrite an input")
    records = [validate_record(r) for r in read_jsonl(manifest_path)]
    if not records:
        raise ValueError("training manifest must not be empty")
    if any(r["split"] != "train" for r in records):
        raise ValueError("pseudo-label materialization accepts only training data")
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("duplicate manifest IDs")
    proposals = {}
    for prediction in read_jsonl(predictions_path):
        if not isinstance(prediction, dict) or not isinstance(prediction.get("id"), str) or not prediction["id"].strip():
            raise ValueError("each prediction requires a nonempty string ID")
        if prediction["id"] in proposals:
            raise ValueError("duplicate prediction IDs")
        if prediction.get("status", "succeeded") not in ("succeeded", "success", "completed"):
            raise ValueError("failed predictions cannot become training labels")
        if not isinstance(prediction.get("provenance", {}), dict):
            raise ValueError("prediction provenance must be an object")
        proposals[prediction["id"]] = prediction
    if set(proposals) != {r["id"] for r in records}:
        raise ValueError("predictions must exactly cover the training manifest")
    # Hash once, not once per image in a potentially large prediction file.
    predictions_hash = sha256_file(predictions_path)
    manifest_hash = sha256_file(manifest_path)
    for record in records:
        record["objects"] = validate_objects(proposals[record["id"]].get("objects"), record["width"], record["height"])
        record["reviewed"] = False
        record["provenance"] = {"kind": "model_generated", "reviewed": False,
                                "predictions_sha256": predictions_hash,
                                "source_manifest_sha256": manifest_hash,
                                "proposal_provenance": proposals[record["id"]].get("provenance", {})}
    write_jsonl(output_path, records)
    return {"records": len(records), "label_source": "model_generated", "reviewed": False}


def load_training_records(manifest_path: Path, expected_split: str, allow_pseudo_labels: bool = False) -> list[dict]:
    if expected_split not in ("train", "validation", "test"):
        raise ValueError("expected_split must be train, validation, or test")
    if type(allow_pseudo_labels) is not bool:
        raise ValueError("allow_pseudo_labels must be boolean")
    records = [validate_record(r) for r in read_jsonl(manifest_path)]
    if not records:
        raise ValueError("training/evaluation manifest must not be empty")
    if any(r["split"] != expected_split for r in records):
        raise ValueError(f"expected only {expected_split} records")
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("duplicate image IDs")
    if any(not isinstance(r.get("provenance", {}), dict) for r in records):
        raise ValueError("record provenance must be an object")
    generated = any(r.get("provenance", {}).get("kind") == "model_generated" for r in records)
    if generated and (expected_split != "train" or not allow_pseudo_labels):
        raise ValueError("generated labels require explicit --allow-pseudo-labels; validation must use reference labels")
    return records


def _validate_hyperparameters(epochs, batch_size, learning_rate, device, seed, workers,
                              pretrained, allow_pseudo_labels):
    for key, value, minimum in (("epochs", epochs, 1), ("batch_size", batch_size, 1),
                                ("workers", workers, 0), ("seed", seed, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if seed > 2**63 - 1:
        raise ValueError("seed must fit a signed 64-bit integer")
    if (isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float))
            or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("learning_rate must be finite and positive")
    if not isinstance(device, str) or not re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?", device):
        raise ValueError("device must be auto, cpu, cuda, or cuda:N")
    if type(pretrained) is not bool or type(allow_pseudo_labels) is not bool:
        raise ValueError("pretrained and allow_pseudo_labels must be boolean")


def _check_resume_config(checkpoint_config: dict, config: dict) -> None:
    """Reject experiments that reuse a checkpoint under a different protocol."""
    if not isinstance(checkpoint_config, dict):
        raise ValueError("checkpoint config must be an object")
    keys = ("model", "architecture", "taxonomy", "train_sha256", "validation_sha256",
            "seed", "batch_size", "learning_rate", "pretrained", "allow_pseudo_labels",
            "torch", "torchvision")
    for key in keys:
        if key not in checkpoint_config or checkpoint_config[key] != config.get(key):
            raise ValueError(f"resume configuration mismatch: {key}")


def _training_identity(records: list[dict]) -> dict:
    """Store compact training-set membership, independent of annotation content."""
    return {"ids": sorted({record["id"] for record in records}),
            "sha256": sorted({record["sha256"] for record in records}),
            "source_ids": sorted({record["source_id"] for record in records})}


def _assert_holdout_disjoint(records: list[dict], training_identity: dict | None) -> None:
    heldout = [record for record in records if record["split"] in {"validation", "test"}]
    if not heldout:
        return
    keys = {"ids": "id", "sha256": "sha256", "source_ids": "source_id"}
    if not isinstance(training_identity, dict):
        raise ValueError("checkpoint lacks training identity; heldout disjointness cannot be verified")
    for key, field in keys.items():
        values = training_identity.get(key)
        if not isinstance(values, list) or not values or any(not isinstance(value, str) or not value for value in values):
            raise ValueError(f"checkpoint training identity requires a nonempty string list: {key}")
        overlap = set(values) & {record[field] for record in heldout}
        if overlap:
            raise ValueError(f"heldout/training {field} overlap: {len(overlap)} shared values")


def _filter_detector_output(boxes: list, labels: list, scores: list,
                            width: int, height: int, score_threshold: float) -> list[dict]:
    if not len(boxes) == len(labels) == len(scores):
        raise ValueError("detector box, label, and score counts differ")
    objects = []
    for box, label, score in zip(boxes, labels, scores):
        if type(label) is not int or not 1 <= label <= len(LABELS):
            raise ValueError("detector produced an invalid class index")
        objects.append({"label": LABELS[label - 1], "bbox": box, "score": score})
    # Validate before thresholding: NaN scores must cause failure, not silently
    # disappear as if a model confidently predicted an empty image.
    validated = validate_objects(objects, width, height)
    return [obj for obj in validated if obj["score"] >= score_threshold]


def _validate_prediction_settings(device: str, score_threshold: float) -> None:
    if not isinstance(device, str) or not re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?", device):
        raise ValueError("device must be auto, cpu, cuda, or cuda:N")
    if (isinstance(score_threshold, bool) or not isinstance(score_threshold, (int, float))
            or not math.isfinite(score_threshold) or not 0 <= score_threshold <= 1):
        raise ValueError("score_threshold must be a finite number in [0, 1]")


def predict_detector(checkpoint_path: Path, manifest_path: Path, images_root: Path,
                     output_path: Path, device: str = "auto", score_threshold: float = 0.5) -> dict:
    """Infer with a trusted local detector checkpoint, without using target boxes.

    Validation/test records must be disjoint from the checkpoint's training IDs,
    image bytes, and source videos. Inference on train records is allowed for
    diagnosis, but is not evidence of heldout performance. The output is atomic:
    a failed image never leaves behind a partial replacement prediction file.
    """
    from dde.data import audit_manifests

    checkpoint_path, manifest_path, images_root, output_path = map(
        Path, (checkpoint_path, manifest_path, images_root, output_path))
    _validate_prediction_settings(device, score_threshold)
    if output_path.resolve() in {checkpoint_path.resolve(), manifest_path.resolve()}:
        raise ValueError("predictions must not overwrite an input")
    records = [validate_record(record) for record in read_jsonl(manifest_path)]
    if not records:
        raise ValueError("prediction manifest must not be empty")
    if output_path.resolve() in {safe_image_path(images_root, record["image_path"]) for record in records}:
        raise ValueError("predictions must not overwrite an input image")
    audit = audit_manifests([manifest_path], images_root)
    if not audit["ok"]:
        raise ValueError("prediction dataset integrity audit failed; run dde audit for details")
    try:
        import torch
        import torchvision
        from PIL import Image
        from torchvision.transforms.functional import pil_to_tensor
    except ImportError as exc:
        raise RuntimeError("install the train extra: pip install '.[train]'") from exc

    chosen_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if chosen_device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    # Loading on CPU first avoids allocating optimizer state on the inference GPU.
    # weights_only reduces pickle exposure; only use trusted local checkpoints.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    if not isinstance(config, dict):
        raise ValueError("checkpoint requires model configuration")
    if (config.get("model") != _MODEL or config.get("architecture") != _ARCHITECTURE
            or config.get("taxonomy") != list(LABELS)):
        raise ValueError("checkpoint model architecture or taxonomy is incompatible")
    if "model" not in checkpoint:
        raise ValueError("checkpoint has no model weights")
    _assert_holdout_disjoint(records, checkpoint.get("training_identity"))
    model = _build_detector(pretrained=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    # Release the checkpoint's optimizer tensors before moving the model to GPU.
    epoch = checkpoint.get("epoch")
    del checkpoint
    model.to(chosen_device).eval()
    checkpoint_hash = sha256_file(checkpoint_path)
    started = time.perf_counter()

    def predictions():
        with torch.inference_mode():
            for record in records:
                path = safe_image_path(images_root, record["image_path"])
                # Check immediately before use as well as in the initial audit.
                if sha256_file(path) != record["sha256"]:
                    raise ValueError(f"image bytes changed: {record['id']}")
                with Image.open(path) as source:
                    if source.size != (record["width"], record["height"]):
                        raise ValueError(f"image dimensions changed: {record['id']}")
                    if source.getexif().get(274, 1) not in (1, None):
                        raise ValueError(f"unsupported EXIF orientation: {record['id']}")
                    image = pil_to_tensor(source.convert("RGB")).float() / 255.0
                result = model([image.to(chosen_device)])[0]
                objects = _filter_detector_output(
                    result["boxes"].cpu().tolist(), result["labels"].cpu().tolist(),
                    result["scores"].cpu().tolist(), record["width"], record["height"], score_threshold)
                yield {"id": record["id"], "objects": objects, "provenance": {
                    "backend": "trained_detector", "model": _MODEL,
                    "checkpoint_sha256": checkpoint_hash, "checkpoint_epoch": epoch,
                    "score_threshold": score_threshold}}

    write_jsonl(output_path, predictions())
    return {"records": len(records), "output_path": str(output_path), "device": chosen_device,
            "checkpoint_sha256": checkpoint_hash, "checkpoint_epoch": epoch,
            "score_threshold": score_threshold,
            "heldout_records": sum(record["split"] in {"validation", "test"} for record in records),
            "training_overlap_checked": any(record["split"] in {"validation", "test"} for record in records),
            "elapsed_seconds": time.perf_counter() - started,
            "torch": str(torch.__version__), "torchvision": str(torchvision.__version__)}


def _build_detector(pretrained: bool):
    """One stable topology for fresh, scratch, and resumed detector runs.

    TorchVision changes BatchNorm and backbone freezing based on whether weights
    were requested. Explicitly use frozen BatchNorm and train all backbone stages
    in every case so a resume can reconstruct the exact model without downloads.
    """
    import torch
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
        fasterrcnn_mobilenet_v3_large_320_fpn,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.ops.misc import FrozenBatchNorm2d

    weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT if pretrained else None
    kwargs = {"trainable_backbone_layers": 6} if pretrained else {}
    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=weights, weights_backbone=None, **kwargs)

    def freeze_batch_norm(module):
        for name, child in list(module.named_children()):
            if isinstance(child, torch.nn.BatchNorm2d):
                frozen = FrozenBatchNorm2d(child.num_features, eps=child.eps)
                with torch.no_grad():
                    frozen.weight.copy_(child.weight)
                    frozen.bias.copy_(child.bias)
                    frozen.running_mean.copy_(child.running_mean)
                    frozen.running_var.copy_(child.running_var)
                setattr(module, name, frozen)
            else:
                freeze_batch_norm(child)

    freeze_batch_norm(model.backbone)
    model.roi_heads.box_predictor = FastRCNNPredictor(
        model.roi_heads.box_predictor.cls_score.in_features, len(LABELS) + 1)
    return model


def train_detector(manifest_path: Path, validation_path: Path, images_root: Path,
                   output_dir: Path, epochs: int = 5, batch_size: int = 2,
                   learning_rate: float = 0.0001, device: str = "auto",
                   seed: int = 42, workers: int = 0, resume: Path | None = None,
                   pretrained: bool = True, allow_pseudo_labels: bool = False) -> dict:
    from dde.data import audit_manifests
    from dde.evaluation import evaluate

    _validate_hyperparameters(epochs, batch_size, learning_rate, device, seed, workers,
                              pretrained, allow_pseudo_labels)
    # The local dataset class uses fork workers on Linux, not spawn on Windows.
    if os.name == "nt" and workers:
        raise ValueError("use --workers 0 on Windows")
    train_records = load_training_records(manifest_path, "train", allow_pseudo_labels)
    val_records = load_training_records(validation_path, "validation")
    audit = audit_manifests([manifest_path, validation_path], images_root)
    if not audit["ok"]:
        raise ValueError("dataset integrity/leakage audit failed; run dde audit for details")
    try:
        import torch
        import torchvision
        from PIL import Image
        from torchvision.transforms.functional import pil_to_tensor
    except ImportError as exc:
        raise RuntimeError("install the train extra in a separate environment: pip install '.[train]'") from exc

    chosen_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if chosen_device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    class Dataset(torch.utils.data.Dataset):
        def __init__(self, records):
            self.records = records

        def __len__(self):
            return len(self.records)

        def __getitem__(self, index):
            record = self.records[index]
            with Image.open(safe_image_path(images_root, record["image_path"])) as source:
                if source.size != (record["width"], record["height"]):
                    raise ValueError("image dimensions changed")
                if source.getexif().get(274, 1) not in (1, None):
                    raise ValueError("unsupported EXIF orientation in training image")
                image = pil_to_tensor(source.convert("RGB")).float() / 255.0
            boxes = torch.tensor([o["bbox"] for o in record["objects"]], dtype=torch.float32).reshape(-1, 4)
            labels = torch.tensor([LABELS.index(o["label"]) + 1 for o in record["objects"]], dtype=torch.int64)
            return image, {"boxes": boxes, "labels": labels}

    model = _build_detector(pretrained and resume is None)
    model.to(chosen_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {"model": _MODEL,
              "architecture": _ARCHITECTURE, "taxonomy": list(LABELS),
              "train_sha256": sha256_file(manifest_path), "validation_sha256": sha256_file(validation_path),
              "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
              "device": chosen_device, "seed": seed, "pretrained": pretrained,
              "allow_pseudo_labels": allow_pseudo_labels, "torch": torch.__version__,
              "torchvision": torchvision.__version__, "score_threshold": 0.5, "workers": workers,
              "gpu_name": torch.cuda.get_device_name(chosen_device) if chosen_device.startswith("cuda") else None}
    start_epoch = 0
    training_identity = _training_identity(train_records)
    if resume:
        # Only load trusted local checkpoints. weights_only restricts pickle objects.
        checkpoint = torch.load(resume, map_location=chosen_device, weights_only=True)
        _check_resume_config(checkpoint["config"], config)
        if checkpoint.get("training_identity", training_identity) != training_identity:
            raise ValueError("checkpoint training identity differs from the training manifest")
        if type(checkpoint.get("epoch")) is not int or checkpoint["epoch"] < 0:
            raise ValueError("checkpoint epoch must be a nonnegative integer")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1
    elif (output_dir / "last.pt").exists():
        raise ValueError("run already has a checkpoint; choose another output directory or --resume")
    if start_epoch >= epochs:
        raise ValueError("epochs must exceed the completed checkpoint epoch")
    write_json(output_dir / "config.json", config)
    dataset = Dataset(train_records)
    history = []
    val_dataset = Dataset(val_records)
    for epoch in range(start_epoch, epochs):
        # Epoch-level seeds make interrupted epoch-boundary resumes repeatable.
        torch.manual_seed(seed + epoch)
        random.seed(seed + epoch)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True,
                    num_workers=workers, collate_fn=_collate, generator=torch.Generator().manual_seed(seed + epoch))
        model.train()
        losses = []
        for images, targets in loader:
            images = [image.to(chosen_device) for image in images]
            targets = [{key: value.to(chosen_device) for key, value in target.items()} for target in targets]
            components = model(images, targets)
            loss = sum(components.values())
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite training loss; checkpoint not advanced")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        predictions = []
        with torch.inference_mode():
            for index, record in enumerate(val_records):
                image, _ = val_dataset[index]
                result = model([image.to(chosen_device)])[0]
                objects = []
                for box, label, score in zip(result["boxes"].cpu().tolist(), result["labels"].cpu().tolist(), result["scores"].cpu().tolist()):
                    if score >= 0.5:
                        objects.append({"label": LABELS[label - 1], "bbox": box, "score": score})
                predictions.append({"id": record["id"], "objects": objects})
        pred_path = output_dir / f"validation-epoch-{epoch + 1}.jsonl"
        write_jsonl(pred_path, predictions)
        metrics = evaluate(validation_path, pred_path)
        row = {"epoch": epoch + 1, "mean_batch_loss": sum(losses) / len(losses), "validation": metrics}
        write_json(output_dir / f"epoch-{epoch + 1}.json", row)
        history.append(row)
        temporary = output_dir / ".checkpoint.tmp"
        # Version strings are converted to plain strings for weights_only loading.
        serializable_config = json.loads(json.dumps(config))
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "config": serializable_config, "training_identity": training_identity}, temporary)
        os.replace(temporary, output_dir / "last.pt")
    return {"epochs_completed_this_run": len(history), "output_dir": str(output_dir),
            "last_checkpoint": str(output_dir / "last.pt"), "last_epoch": history[-1]}


def _collate(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)
