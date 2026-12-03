# Penn-Fudan pedestrian detection benchmark

Mahdi Khorrami ran pretrained TorchVision SSDLite320 MobileNetV3 Large (COCO weights) on 170 Penn-Fudan images in RWTH Jupyter using PyTorch 2.4.1+cpu and TorchVision 0.19.1+cpu. The notebook did not record the CPU model or thread count.

| Score threshold | Precision | Recall | Matched | Unmatched predictions | Missed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 76.4% | 96.5% | 408 | 126 | 15 |
| 0.50 | 88.3% | 89.4% | 378 | 50 | 45 |
| 0.75 | 94.3% | 78.0% | 330 | 20 | 93 |

![Pedestrian recall at three score thresholds](recall_by_threshold.png)

At threshold 0.50, the model matched 378 of 423 mask-derived reference boxes. Lowering the threshold to 0.25 recovered 30 more boxes and added 76 unmatched predictions. That trade-off makes 0.25 a candidate for human review when missed pedestrians matter more than extra boxes to check.

CPU model-call latency was **71.9 ms p50** and **80.8 ms p95** over 170 single-image calls, following one warmup. Timing starts after decoding and conversion to a tensor. It includes TorchVision's internal preprocessing and detection postprocessing.

The notebook converted each nonzero mask ID into a bounding rectangle and matched person predictions in descending score order, one-to-one at IoU 0.50. The 423 boxes are the count produced by that procedure on the downloaded files. The [dataset page](https://www.cis.upenn.edu/~jshi/ped_html/) separately describes 345 labeled pedestrians. Treat this as a benchmark of the supplied masks and document or reconcile that count difference before comparing with published Penn-Fudan results.

[Per-image measurements](per_image.csv) include three score thresholds per image. Latency is repeated across those three rows because they use the same forward pass. GPU serving and BDD100K evaluation remain future experiments.
