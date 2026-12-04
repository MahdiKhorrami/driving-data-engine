# Driving Data Engine

Automotive perception experiments and tooling for dataset validation, model-assisted labeling, and detector evaluation.

| Experiment | Result |
| --- | --- |
| [BDD100K CPU benchmark](reports/bdd100k-cpu) | 10,000 frames in 18.9 min. SSDLite matched 632 of 13,425 pedestrians at score 0.25 and IoU 0.50 (4.71% recall, 45.05% precision). Model latency was 71.8 ms p50 and 82.7 ms p95. |
| [BDD100K error analysis](reports/bdd100k-cpu#spot-check) | Four selected misses showed loose boxes and missed small or distant pedestrians. Reference boxes appeared aligned in those frames. |
| [Full frame vs. overlapping tiles](reports/bdd100k-cpu#full-frame-vs-overlapping-tiles) | Both methods ran on 10,000 frames in 61.8 min total. The recall and latency comparison is pending verification. |
| [Penn-Fudan pilot](reports/penn-fudan-cpu) | 89.4% recall and 88.3% precision on 170 images at score 0.50 and IoU 0.50. |

![BDD100K pedestrian recall by confidence threshold and time of day](reports/bdd100k-cpu/recall_by_timeofday.svg)

At score 0.25, recall was **5.03% in daytime** and **3.78% at night**. The box inspection motivated the paired tiling experiment, which tests whether crops recover small pedestrians at an acceptable latency cost.

[Experiment code](experiments/bdd100k_size_ablation.py) · [Architecture](docs/ARCHITECTURE.md) · [Reproduction protocol](docs/EXPERIMENTS.md) · [Validation](docs/VALIDATION.md)
