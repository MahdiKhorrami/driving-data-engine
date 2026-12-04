"""Compare full-frame and overlapping-tile SSDLite on labeled BDD100K frames."""

import csv
import hashlib
import json
import platform
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.ops import box_iou, nms


HEIGHT_BANDS = ("<32 px", "32–63 px", "64–127 px", "128+ px")
THRESHOLDS = (0.25, 0.50, 0.75)
MODES = ("full_frame", "tiles_2x2")


def match_references(boxes, scores, truth, iou_threshold=0.5):
    """Return one Boolean per reference after greedy matching in score order."""
    overlaps = box_iou(boxes[scores.argsort(descending=True, stable=True)], truth)
    matched = torch.zeros(len(truth), dtype=torch.bool)
    for row in overlaps:
        for index in row.argsort(descending=True, stable=True).tolist():
            if row[index] < iou_threshold:
                break
            if not matched[index]:
                matched[index] = True
                break
    return matched


def tile_windows(width, height):
    """Four crops, each covering 60% of each frame dimension."""
    crop_w, crop_h = (width * 3 + 4) // 5, (height * 3 + 4) // 5
    return [
        (x, y, x + crop_w, y + crop_h)
        for y in (0, height - crop_h) for x in (0, width - crop_w)
    ]


def predict(image, model, transform, person_id, mode):
    boxes, scores = [], []
    windows = ([(0, 0, *image.size)] if mode == "full_frame"
               else tile_windows(*image.size))
    for x1, y1, x2, y2 in windows:
        patch = image if mode == "full_frame" else image.crop((x1, y1, x2, y2))
        prediction = model([transform(patch)])[0]
        keep = (prediction["labels"] == person_id) & (prediction["scores"] >= min(THRESHOLDS))
        boxes.append(prediction["boxes"][keep] + torch.tensor([x1, y1, x1, y1]))
        scores.append(prediction["scores"][keep])
    boxes, scores = torch.cat(boxes), torch.cat(scores)
    if mode == "tiles_2x2":
        keep = nms(boxes, scores, 0.5)
        boxes, scores = boxes[keep], scores[keep]
    return boxes, scores


def _scene(sample):
    return getattr(sample.timeofday, "label", None) or "unknown"


def _select(samples, per_condition):
    names = set()
    groups = defaultdict(list)
    for sample in samples:
        name = Path(sample.filepath).name
        if name in names:
            raise ValueError(f"Duplicate image filename: {name}")
        names.add(name)
        groups[_scene(sample)].append(sample)
    selected = []
    for scene, group in sorted(groups.items()):
        group.sort(key=lambda s: hashlib.sha256(Path(s.filepath).name.encode()).digest())
        if per_condition is None:
            selected.extend(group)
        elif scene in {"daytime", "night", "dawn/dusk"}:
            selected.extend(group[:per_condition])
    selected.sort(key=lambda s: hashlib.sha256(Path(s.filepath).name.encode()).digest())
    return selected


def _truth(sample, width, height):
    boxes = []
    for det in sample.detections.detections:
        if det.label.strip().lower() in {"person", "pedestrian"}:
            x, y, w, h = det.bounding_box
            if w > 0 and h > 0:
                boxes.append([x * width, y * height, (x + w) * width, (y + h) * height])
    return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)


def _height_groups(truth):
    heights = truth[:, 3] - truth[:, 1]
    return (heights < 32, (heights >= 32) & (heights < 64),
            (heights >= 64) & (heights < 128), heights >= 128)


def run_size_experiment(labeled, output_dir, *, per_condition=100,
                        dataset_revision=None, threads=None):
    """Run on a FiftyOne view with detections and time-of-day fields."""
    if per_condition is not None and per_condition < 1:
        raise ValueError("per_condition must be positive or None")
    selected = _select(labeled, per_condition)
    if not selected:
        raise ValueError("No matching BDD100K samples")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "selected_frames.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "timeofday"])
        writer.writerows((Path(s.filepath).name, _scene(s)) for s in selected)

    if threads is not None:
        torch.set_num_threads(threads)
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).cpu().eval()
    transform = weights.transforms()
    person = weights.meta["categories"].index("person")
    latency = defaultdict(list)
    totals = defaultdict(lambda: [0, 0, 0])
    size_counts = defaultdict(lambda: [0, 0])

    with Image.open(selected[0].filepath) as img:
        warmup = img.convert("RGB")
    with torch.inference_mode():
        for mode in MODES:
            predict(warmup, model, transform, person, mode)

    started = perf_counter()
    with (output / "per_image.csv").open("w", newline="", encoding="utf-8") as file, torch.inference_mode():
        writer = csv.writer(file)
        writer.writerow(["image", "timeofday", "mode", "threshold", "tp", "fp", "fn",
                         "inference_ms", *[f"matched_{b}" for b in HEIGHT_BANDS],
                         *[f"references_{b}" for b in HEIGHT_BANDS]])
        for number, sample in enumerate(selected, 1):
            name, scene = Path(sample.filepath).name, _scene(sample)
            with Image.open(sample.filepath) as img:
                image = img.convert("RGB")
            truth = _truth(sample, *image.size)
            height_groups = _height_groups(truth)
            supports = [int(group.sum()) for group in height_groups]
            for mode in MODES if number % 2 else MODES[::-1]:
                tick = perf_counter()
                boxes, scores = predict(image, model, transform, person, mode)
                duration = (perf_counter() - tick) * 1000
                latency[mode].append(duration)
                for threshold in THRESHOLDS:
                    keep = scores >= threshold
                    matched = match_references(boxes[keep], scores[keep], truth)
                    tp = int(matched.sum())
                    fp, fn = int(keep.sum()) - tp, len(truth) - tp
                    matches = [int((matched & group).sum()) for group in height_groups]
                    writer.writerow([name, scene, mode, threshold, tp, fp, fn, duration,
                                     *matches, *supports])
                    for group in ("overall", scene):
                        counts = totals[mode, group, threshold]
                        for i, n in enumerate((tp, fp, fn)):
                            counts[i] += n
                        for band, hit, support in zip(HEIGHT_BANDS, matches, supports):
                            counts = size_counts[mode, group, threshold, band]
                            counts[0] += hit
                            counts[1] += support
            if number % 25 == 0 or number == len(selected):
                file.flush()
                print(f"{number:,}/{len(selected):,} frames | "
                      f"{(perf_counter() - started) / 60:.1f} min", flush=True)

    summary = {
        "dataset": "dgural/bdd100k", "revision": dataset_revision,
        "frames": len(selected), "per_condition_cap": per_condition, "iou": 0.5,
        "model": "SSDLite320 MobileNetV3 Large COCO_V1",
        "device": "cpu", "threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "tile_nms_iou": 0.5, "wall_time_seconds": perf_counter() - started,
        "latency_scope": "Prepared PIL image to person boxes; excludes image decoding and scoring",
        "latency_ms": {mode: {f"p{q}": float(np.percentile(values, q)) for q in (50, 95)}
                       for mode, values in latency.items()},
        "metrics": [
            {"mode": mode, "timeofday": group, "threshold": threshold,
             "tp": tp, "fp": fp, "fn": fn,
             "precision": tp / (tp + fp) if tp + fp else None,
             "recall": tp / (tp + fn) if tp + fn else None}
            for (mode, group, threshold), (tp, fp, fn) in sorted(totals.items())
        ],
        "recall_by_height": [
            {"mode": mode, "timeofday": group, "threshold": threshold, "height": band,
             "matched": hit, "reference_boxes": support,
             "recall": hit / support if support else None}
            for (mode, group, threshold, band), (hit, support) in sorted(size_counts.items())
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _plot(size_counts, output)
    for row in summary["metrics"]:
        if row["timeofday"] == "overall" and row["threshold"] == 0.25:
            print(row)
    print("Latency (ms):", summary["latency_ms"])
    print("Saved to:", output.resolve())
    return summary


def plot_saved_results(output_dir):
    """Rebuild the figure from summary.json without running inference again."""
    output = Path(output_dir)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    counts = {
        (row["mode"], row["timeofday"], row["threshold"], row["height"]):
        [row["matched"], row["reference_boxes"]]
        for row in summary["recall_by_height"]
    }
    _plot(counts, output)
    return output / "recall_by_height.png"


def _plot(counts, output):
    figure, ax = plt.subplots(figsize=(8, 4.5))
    positions = np.arange(len(HEIGHT_BANDS))
    for offset, mode in zip((-0.18, 0.18), MODES):
        values = [counts[mode, "overall", 0.25, band] for band in HEIGHT_BANDS]
        percentages = [100 * hit / n if n else np.nan for hit, n in values]
        ax.bar(positions + offset, percentages, width=0.35, label=mode.replace("_", " "))
    supports = [counts["full_frame", "overall", 0.25, band][1] for band in HEIGHT_BANDS]
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{band}\nn={n:,}" for band, n in zip(HEIGHT_BANDS, supports)])
    ax.set(xlabel="Reference box height in original frame", ylabel="Recall (%)",
           title="BDD100K paired evaluation · score ≥ 0.25 · IoU ≥ 0.50", ylim=(0, 100))
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(output / "recall_by_height.png", dpi=160)
    plt.close(figure)

