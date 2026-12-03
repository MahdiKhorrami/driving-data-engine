# Dataset preparation and integrity

The repository's software license does not license BDD100K images, annotations,
or pretrained weights. Obtain BDD100K from the publisher, read its dataset terms,
and cite the dataset. Do not commit the downloaded dataset to Git.

- Dataset toolkit: <https://github.com/bdd100k/bdd100k>
- Publisher download instructions: <https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst>
- Dataset terms: <https://doc.bdd100k.com/license.html>

Use the **2D object detection image annotations**, not lane polygons or tracking
annotations. The converter expects the original BDD detection JSON array. For
example, a record contains `name`, `attributes`, and a `labels` list with
`category` and `box2d` fields. The current converter reads that JSON array into
memory once; image hashing and verification process one image at a time.

## Native splits and development subsets

Keep BDD's train/validation/test assignment. Never randomly redistribute frames
across these splits. BDD's held-out test images may not have public annotations;
this project does not fabricate labels or claim official test-set performance.
Use the public validation annotations as a final evaluation holdout, and select
prompts and deployment settings using a source-disjoint development subset of
the training split. Record that subset assignment before experimenting.

`prepare_bdd(labels_path, images_root, output_path, split, limit=None,
image_prefix="")` converts one split. Use a common `images_root` for the whole
experiment, for example `data/bdd100k/images/100k`, and pass `image_prefix="train"`
or `image_prefix="val"`. The converter prepends that directory to source
filenames in `image_path`, while preserving native image and source-video IDs.
All manifests can then be audited, annotated, and trained using the same image
root. Output paths are relative to this explicit root, **not to the manifest's directory**.
`val` is normalized to `validation`; other split names are rejected. An optional
`split` field in a source record must agree with the requested split.

For example, prepare both splits with the shared root:

```python
from pathlib import Path
from dde.data import prepare_bdd, audit_manifests

images = Path("data/bdd100k/images/100k")
train = Path("data/manifests/train.jsonl")
validation = Path("data/manifests/validation.jsonl")
prepare_bdd(Path("data/bdd100k/labels/det_20/det_train.json"),
            images, train, "train", image_prefix="train")
prepare_bdd(Path("data/bdd100k/labels/det_20/det_val.json"),
            images, validation, "validation", image_prefix="val")
report = audit_manifests([train, validation], images)
assert report["ok"], report["errors"]
```

Adapt annotation filenames to your downloaded dataset version. With an empty
prefix, the root can point directly at one split directory, but those manifests
cannot be passed together to training with one root unless you first regenerate
them with the shared-root convention above.

The optional limit selects the first N annotation records in filename order,
before filtering. This is a deterministic engineering subset, not a random or
representative statistical sample. Store its manifest and report which scene
attributes it contains. The output may contain fewer than N records if images
are rejected. For meaningful comparisons, reuse the exact same manifest and
evaluation image IDs across all model configurations.

## Canonical manifest

One JSON object per line:

```json
{"id":"video-a", "image_path":"video-a.jpg", "sha256":"64-lowercase-hex-characters", "width":1280, "height":720, "split":"train", "source_id":"video-a", "attributes":{"weather":"clear", "timeofday":"daytime"}, "objects":[{"label":"pedestrian", "bbox":[100.0,120.0,160.0,300.0]}]}
```

The hash above is a placeholder for illustration; generated manifests contain
the actual SHA-256 of image bytes. Bounding boxes are absolute pixel coordinates
in `[x1, y1, x2, y2]` order. Width and height describe the original encoded image,
with no resize or EXIF rotation applied. Coordinates satisfy
`0 <= x1 < x2 <= width` and `0 <= y1 < y2 <= height`; NaN and infinity are invalid.

The label vocabulary is:

```text
pedestrian, rider, car, truck, bus, train, motorcycle, bicycle,
traffic light, traffic sign
```

Legacy BDD aliases are mapped explicitly: `person → pedestrian`,
`bike → bicycle`, and `motor → motorcycle`. Source attributes such as weather,
scene, and time of day are preserved. `source_id` is the supplied `videoName` or
`video_name` when present; otherwise it is the image filename stem, matching the
single-frame-per-video detection dataset convention. If you ingest several
frames per video, provide the real shared video ID rather than relying on that
fallback.

## Rejection policy

Preparation sorts images by relative filename and emits deterministic JSONL.
Identical image bytes within that split retain only the first accepted image.
Files are validated with Pillow before hashing. The report counts accepted and
rejected records, reports each rejection reason, and includes up to 20 rejected
examples for inspection.

The following reject an image with a counted reason:

- Missing or unreadable image, or non-identity EXIF orientation.
- Missing annotation list, malformed annotation, or unknown label.
- Any bounding box outside image bounds, with reversed corners, or with
  nonfinite coordinates.
- Invalid attributes or source ID, or duplicate image content.

A record with an explicitly empty `labels` list is a valid negative image.
A missing list is not. Any malformed/unknown annotation rejects the **whole
image**, so a positive example is not silently treated as a negative example.
This conservative policy can bias the retained set; inspect rejection counts
before drawing conclusions, and implement new label mappings explicitly when
adding datasets.

Path traversal (including in image prefixes), absolute paths, symlink escapes, duplicate image IDs, and a
conflicting source split are fatal input errors. They are checked for the whole
input, including records beyond `limit`. Preparation writes atomically, leaving
an existing manifest untouched on a fatal error. The output cannot overwrite the
source annotation file. A run that filters every image
can emit an empty manifest; the subsequent audit fails it.

## Auditing

`audit_manifests(paths, images_root=None)` performs schema checks, rejects empty
datasets, and detects:

- Reused IDs or image hashes across splits.
- Shared source-video IDs across splits.
- Duplicate IDs or image content inside a split.
- Optional missing images, unsafe paths, and changed file hashes.

Multiple frames from one source are allowed **within** a split. The same source
across splits is leakage. The result contains `ok`, structured `errors`, split
counts, and leakage counters; the command-line caller must exit unsuccessfully
when `ok` is false.

If the manifests use separate image roots, first audit all of them together
without `images_root` for cross-split leakage. Then audit each manifest with its
own split root to verify image bytes. A single `images_root` argument is valid
only when every image_path in all input manifests resolves from that same root.

## Annotation provenance and experiments

Reference annotations, model proposals, and human-reviewed annotations are
different artifacts. Keep the original manifest immutable, preserve each model
run's settings and generated proposals, and create a separately versioned
training manifest after review. Do not overwrite reference objects with model
output. Never use final holdout references to repair training labels or select
prompts.

Synthetic fixtures and unit-test images in this project verify software
behavior. They are not automotive accuracy results and should not be presented
as measurements on BDD100K.
