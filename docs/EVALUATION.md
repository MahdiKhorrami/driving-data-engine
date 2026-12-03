# Evaluation and human review

## What this implementation measures

`dde.evaluation.evaluate(manifest_path, predictions_path, iou_threshold=0.5)`
compares proposed bounding boxes against the canonical manifest's reference
objects. Coordinates are absolute original-image pixels in `[x1, y1, x2, y2]`
order, with positive area. Labels must match the canonical dataset vocabulary.
Boxes with invalid, nonfinite, reversed, or out-of-image coordinates are errors;
the evaluator never clips them into looking valid.

Matching is independent for every image and class. Actual scored detections
are ordered by decreasing score; ties preserve input order. Unscored proposals
follow scored detections in their original order. Each proposal matches the
highest-IoU unmatched reference of its own class if that IoU meets the threshold.
The reference can be used once. Exact IoU ties prefer the earlier reference.
An extra detection of an already matched object is a false positive, while a
class error produces both a false positive and a false negative.

The report contains TP, FP, FN, precision, recall and F1 overall, for each
observed class, and for each `weather` and `timeofday` value. Scene groups are
image-level: they include all objects in the matching images. Missing scene
attributes appear under `unknown`. A zero denominator yields JSON `null`,
because no detections is different from measured zero precision.

These are **fixed-IoU metrics**, not COCO mAP. There is no AP computation,
crowd/ignore handling, COCO area range protocol, or calibrated VLM confidence.
The purpose is transparent annotation-quality measurement. Use a standard
COCO evaluator if reporting mAP in a paper, benchmark, or resume.

All manifest images are evaluated. A missing prediction record counts as no
detections and therefore contributes missed reference objects. The coverage
section lists missing image IDs; it must be inspected alongside quality metrics.
Duplicate manifest IDs, duplicate prediction IDs and unknown prediction IDs
are errors rather than silently overwritten records. An empty manifest is an
error; an empty prediction file is a valid all-missed evaluation.

## A fair initial experiment

Use the native training split for labeling experiments. Preserve a validation
holdout that is not used to select prompts, thresholds, or training images.
If the native validation split is used to tune settings, reserve a separate
portion for the final measurement and document the partition. Audit IDs,
content hashes, and source-video IDs before any training.

Choose a fixed, reproducible sample that includes day and night scenes. First
measure a deployed VLM's proposed boxes against the existing annotations.
Report task quality separately from request success and JSON-schema validity:
valid JSON can still describe objects that are absent, misplaced, or missed.
VLM self-reported scores are not calibrated detector probabilities and should
not be inserted as such. Unscored output is fully supported.

For the correction experiment, use the same training images in both arms:

1. Generated labels as originally validated.
2. The labels after human review and correction.

Keep detector initialization, training steps, augmentations, image resolution,
and random seed policy identical. Run multiple seeds when the compute budget
permits and publish variation. Evaluate both checkpoints on the same untouched,
human-labeled holdout. Existing BDD100K training annotations can also supply a
separate reference-label control arm, explicitly identified as such.

Do not treat reference annotations as perfectly exhaustive: an unmatched
proposal might identify a real unlabeled object. Inspect a reproducible sample
of false positives and false negatives. Record correction effort through actual
review sessions; do not infer time savings from the number of proposed boxes.

Batch size, image resolution, concurrency and model quantization can change
both serving performance and annotation quality. Benchmark one change at a
time, record hardware and model revision, retain raw measurements, and report
failed requests and GPU out-of-memory events as well as successful throughput.
Repeated requests to one image are load tests, not independent quality samples.

## CVAT interchange

`dde.review.export_cvat(manifest_path, predictions_path, output_path)` creates
[CVAT for images XML 1.1](https://docs.cvat.ai/docs/dataset_management/formats/format-cvat/)
with image names, dimensions, and proposed rectangles. It includes a label
catalog but does not upload data, create a CVAT task, or bundle image bytes.
Create an image annotation task with the canonical labels and the exact image
paths, then import the XML using CVAT for images. Image names must remain
identical to `image_path` in the manifest, including subdirectories.

Missing prediction records export as empty image elements. The XML marks boxes
as automatically proposed. **An exported proposal is not evidence that a human
reviewed it.** After correcting the annotations in CVAT, export CVAT for images
and separately record the canonical manifest IDs of the images actually
reviewed, one per line. Include images confirmed to contain no target objects.
This attestation is an explicit human action, not an automatic detection of
review completion from XML.

The Python import interface is:

```python
from pathlib import Path
from dde.review import import_cvat

reviewed_ids = {
    line.strip()
    for line in Path("reviewed-ids.txt").read_text(encoding="utf-8").splitlines()
    if line.strip()
}
report = import_cvat(
    Path("data/train.jsonl"),
    Path("annotations.xml"),
    Path("data/train-reviewed.jsonl"),
    reviewed_ids,
)
```

Import includes **only explicitly attested train images**. It preserves empty
reviewed frames, replaces all boxes for each included image, removes model
scores, and records the XML SHA-256 and the explicit attestation provenance.
Other images are excluded, not relabeled as human-reviewed. Validation or test
images cannot enter the corrected training manifest. The program can enforce
the presence of an attestation; it cannot prove the human review was thorough.

Unknown or duplicate image names, changed dimensions, invalid labels or boxes,
missing attested images, rotated rectangles, unsupported geometry, and video
tracks are rejected. DTD/entity declarations are also rejected. Existing image
dimensions and image hashes are preserved; run dataset audit against image
bytes before training. Source hashes provide lineage, not cryptographic proof
of annotation quality or reviewer identity.

When importing several correction batches, combine the resulting manifests
with an explicit duplicate-ID check. Avoid concatenating a generated-label
record and a reviewed-label record for the same training image.
