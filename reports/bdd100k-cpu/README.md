# BDD100K pedestrian detection on CPU

Mahdi Khorrami evaluated pretrained TorchVision SSDLite320 MobileNetV3 Large (COCO_V1) on 10,000 labeled images from the BDD100K validation export on RWTH Jupyter. The evaluation loop took **18.9 minutes**. Single-image CPU model-call latency was **71.8 ms p50** and **82.7 ms p95**, excluding image decoding and tensor conversion. The run used PyTorch 2.4.1+cpu, TorchVision 0.19.1+cpu, and 32 PyTorch threads. The source was [dgural/bdd100k](https://huggingface.co/datasets/dgural/bdd100k/tree/c2e7f266756bcd07b87f1a45a35937c8eac20241).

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

Reference boxes appeared aligned in these examples. This targeted check found no obvious systematic coordinate shift in the four frames. It does not validate every annotation or quantify which failure mode dominates. The published recall applies to this detector, matching procedure, and score thresholds.

A follow-up experiment can report recall by reference-box height and time of day, then compare the same frozen images with a higher-resolution detector. Holding the images and matching rule fixed allows a direct comparison of recall and CPU latency.
