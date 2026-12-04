# BDD100K pedestrian detection on CPU

Pretrained TorchVision SSDLite320 MobileNetV3 Large (COCO_V1) was evaluated on 10,000 labeled BDD100K validation images. The evaluation loop took **18.9 minutes**. Single-image CPU model-call latency was **71.8 ms p50** and **82.7 ms p95**, excluding image decoding and tensor conversion. The run used PyTorch 2.4.1+cpu, TorchVision 0.19.1+cpu, and 32 PyTorch threads. The source was [dgural/bdd100k](https://huggingface.co/datasets/dgural/bdd100k/tree/c2e7f266756bcd07b87f1a45a35937c8eac20241).

## Results

Detection matches were one-to-one at IoU 0.50. Per-image counts agreed with the aggregate summary.

| Score threshold | Precision | Recall | TP | FP | FN |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 45.05% | 4.71% | 632 | 771 | 12,793 |
| 0.50 | 68.50% | 1.77% | 237 | 109 | 13,188 |
| 0.75 | 81.76% | 0.97% | 130 | 29 | 13,295 |

At 0.25, recall was 5.03% in daytime (477/9,476), 3.78% at night (109/2,882), and 4.25% at dawn/dusk (45/1,060). The undefined group had one match out of seven reference boxes.

## Spot check

The four images were selected because the benchmark recorded zero matches at 0.25 and at least two missed pedestrians. The overlays include person predictions from 0.10 upward.

| Frame | Observation |
| --- | --- |
| b1d0a191-03dcecc2.jpg | Several predictions appear near pedestrians, with loose or overlapping boxes. |
| b1d22ed6-f1cac061.jpg | No person prediction is visible at the overlay cutoff; several reference boxes cover small or partly obscured pedestrians. |
| b1ca2e5d-84cf9134.jpg | Several predictions cluster around the sidewalk crowd, with loose or overlapping boxes. |
| b1ceb32e-3f481b43.jpg | Two small, distant reference boxes have no visible person prediction at the overlay cutoff. |

Reference boxes appeared aligned in these four selected misses. The inspection shows examples of failure modes. Their frequency across the dataset remains unmeasured.

[Run summary and exact counts](summary.json)

![Recall by time of day and confidence threshold](recall_by_timeofday.svg)

The chart uses a 0–6% axis to make the main groups readable. The seven-reference undefined group remains in the summary.

## Full frame vs. overlapping tiles

Both modes use the same SSDLite weights and validation frames. The tiled mode runs four overlapping crops, maps boxes into full-frame coordinates, and merges duplicates with NMS at IoU 0.50. Recall is measured by pedestrian box height at the same score thresholds and matching IoU as the baseline. CPU latency includes crop preparation, inference, and box merging.

The full paired run processed 10,000 frames in 61.8 minutes. The recall and per-mode latency comparison is pending verification. [Experiment script](../../experiments/bdd100k_size_ablation.py)
