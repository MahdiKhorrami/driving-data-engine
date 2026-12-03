# Reproducible experiment protocol

**Status: real BDD100K/GPU experiments have not been run.** Commands below define
the proposed protocol. Synthetic fixture scores are software checks and must
not appear in an automotive results table.

The questions are: How accurate are a deployed VLM's proposed boxes? Does human
correction improve a detector trained on the same images? Which serving
configuration meets an acceptable quality, memory and throughput tradeoff?

## 1. Freeze data and settings before measuring

Use Python 3.11 or 3.12 in a fresh core environment and a separate training
environment. From the repository root on Linux:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e .
python3.11 -m venv .venv-train
.venv-train/bin/python -m pip install -e '.[train]'
```

Use the official PyTorch installation instructions if a specific CUDA wheel
index is needed. Verify GPU availability and the TorchVision NMS operator in
`.venv-train` before a training run. The core tools do not require PyTorch.

Obtain the native BDD100K **2D detection** images/annotations using the publisher's
instructions and dataset terms. With `train/` and `val/` under one image root:

```bash
.venv/bin/dde prepare-bdd \
  --labels data/bdd/labels/bdd100k_labels_images_train.json \
  --images-root data/bdd/images/100k --image-prefix train \
  --split train --limit 2000 --output data/manifests/train.reference.jsonl
.venv/bin/dde prepare-bdd \
  --labels data/bdd/labels/bdd100k_labels_images_val.json \
  --images-root data/bdd/images/100k --image-prefix val \
  --split validation --limit 1000 --output data/manifests/val.reference.jsonl
.venv/bin/dde audit \
  --manifests data/manifests/train.reference.jsonl data/manifests/val.reference.jsonl \
  --images-root data/bdd/images/100k --output runs/data-audit.json
```

Replace the label filenames if your publisher download uses another layout.
Limits select deterministic filename-ordered engineering subsets before
filtering; these are not claimed representative samples. Inspect preparation
rejections and scene/class counts. Choose a feasible human-review budget and
freeze the image IDs before comparing results. Scale the same pipeline after a
small pilot verifies contracts, without presenting the pilot as a final result.

Preserve native BDD splits. Partition the selected native validation sources
once into development and final subsets, both retaining `split="validation"`:

```python
from hashlib import sha256
from pathlib import Path
from dde.io import read_jsonl, write_jsonl
from dde.schema import validate_record

rows = [validate_record(r) for r in read_jsonl(Path("data/manifests/val.reference.jsonl"))]
sources = sorted({r["source_id"] for r in rows}, key=lambda s: sha256(s.encode()).hexdigest())
if len(sources) < 2:
    raise ValueError("Need at least two validation sources")
cut = max(1, min(len(sources) - 1, round(0.7 * len(sources))))
dev_sources = set(sources[:cut])
dev = [r for r in rows if r["source_id"] in dev_sources]
final = [r for r in rows if r["source_id"] not in dev_sources]
assert {r["source_id"] for r in dev}.isdisjoint(r["source_id"] for r in final)
assert {r["sha256"] for r in dev}.isdisjoint(r["sha256"] for r in final)
write_jsonl(Path("data/manifests/val.dev.jsonl"), dev)
write_jsonl(Path("data/manifests/val.final.jsonl"), final)
```

Run this with the core environment, record the resulting SHA-256 hashes, and
freeze the assignment. Do not repartition after seeing model scores. Report
slice counts because rare night/weather classes may have too little support.
Use `val.dev` for prompt, deployment and hyperparameter decisions. Do not use
`val.final` during training or checkpoint selection. The native test split is
not an official test benchmark here; its reference labels may be unavailable.

## 2. Measure model-proposed annotation quality

Start the pinned VLM server as described in [SERVING.md](SERVING.md). Record the
actual immutable model commit, container digest, GPU and serving arguments.
The following variables are examples of operator-supplied identifiers, not
verified remote configuration:

```bash
export MODEL_REVISION="<full model commit actually deployed>"
export DEPLOYMENT_ID="qwen7b-vllm011-fp16-p602112-l4096-seqs2"
.venv/bin/dde annotate \
  --manifest data/manifests/val.dev.jsonl --images-root data/bdd/images/100k \
  --model-revision "$MODEL_REVISION" --deployment-id "$DEPLOYMENT_ID" \
  --output runs/vlm-dev/predictions.jsonl --cache runs/cache/annotations.sqlite
.venv/bin/dde evaluate \
  --manifest data/manifests/val.dev.jsonl --predictions runs/vlm-dev/predictions.jsonl \
  --iou 0.5 --output runs/vlm-dev/quality.json
```

Do not continue as though labeling succeeded when the annotation command exits
unsuccessfully. Inspect its `.job.json` report, correct the cause and resume.
The evaluator includes missing predictions as empty detections, and reports
coverage. Publish fixed-IoU precision, recall and F1, per class and scene, with
TP/FP/FN counts. This implementation does **not** compute COCO mAP.

Retain a reproducible sample of missed pedestrians, duplicate boxes, wrong
classes and unmatched proposals. Existing reference labels can be incomplete,
so inspect an unmatched proposal before describing it as an invented object.
Never convert a VLM's narrative confidence into a calibrated probability.

## 3. Compare generated and corrected labels on the same training images

Annotate `train.reference.jsonl` into `runs/vlm-train/predictions.jsonl` using
the selected deployment and the same annotation command. Export proposals:

```bash
.venv/bin/dde export-cvat \
  --manifest data/manifests/train.reference.jsonl \
  --predictions runs/vlm-train/predictions.jsonl --output runs/review/proposals.xml
```

Create the CVAT image task with matching labels and exact relative image paths.
Import the proposals, correct the selected images, and export CVAT for images
XML. Record **only actually completed reviews** in `runs/review/reviewed-ids.txt`,
one canonical manifest ID per line. Include reviewed images where every box was
removed. See [EVALUATION.md](EVALUATION.md) for attestation and import rules.

```bash
.venv/bin/dde import-cvat \
  --manifest data/manifests/train.reference.jsonl \
  --xml runs/review/annotations.xml --reviewed-ids runs/review/reviewed-ids.txt \
  --output data/manifests/train.reviewed.jsonl
```

Match the generated-label arm to **exactly those reviewed images**:

```python
from pathlib import Path
from dde.io import read_jsonl, write_jsonl
from dde.schema import validate_record

reviewed = [validate_record(r) for r in read_jsonl(Path("data/manifests/train.reviewed.jsonl"))]
ids = {r["id"] for r in reviewed}
reference = sorted(
    (validate_record(r) for r in read_jsonl(Path("data/manifests/train.reference.jsonl")) if r["id"] in ids),
    key=lambda r: r["id"],
)
proposals = sorted(
    (r for r in read_jsonl(Path("runs/vlm-train/predictions.jsonl")) if r["id"] in ids),
    key=lambda r: r["id"],
)
assert ids and len(ids) == len(reviewed) == len(reference) == len(proposals)
assert ids == {r["id"] for r in reference} == {r["id"] for r in proposals}
assert [r["id"] for r in reviewed] == [r["id"] for r in reference]
reference_by_id = {r["id"]: r for r in reference}
assert all(r["sha256"] == reference_by_id[r["id"]]["sha256"] for r in reviewed)
write_jsonl(Path("data/manifests/train.matched-reference.jsonl"), reference)
write_jsonl(Path("runs/review/matched-proposals.jsonl"), proposals)
```

```bash
.venv/bin/dde pseudo-label \
  --manifest data/manifests/train.matched-reference.jsonl \
  --predictions runs/review/matched-proposals.jsonl \
  --output data/manifests/train.generated.jsonl
```

The paired arms are now `train.generated` and `train.reviewed`. Use identical
image IDs, byte hashes, initialization, seed, epochs, batch size, learning rate
and validation data. Train in a fresh output directory for each arm/seed:

```bash
.venv-train/bin/dde train \
  --manifest data/manifests/train.generated.jsonl \
  --validation data/manifests/val.dev.jsonl --images-root data/bdd/images/100k \
  --epochs 5 --batch-size 2 --learning-rate 0.0001 --seed 42 --device cuda \
  --allow-pseudo-labels --output runs/detector-generated-seed42
.venv-train/bin/dde train \
  --manifest data/manifests/train.reviewed.jsonl \
  --validation data/manifests/val.dev.jsonl --images-root data/bdd/images/100k \
  --epochs 5 --batch-size 2 --learning-rate 0.0001 --seed 42 --device cuda \
  --output runs/detector-reviewed-seed42
```

Use `train.matched-reference` as an optional third, existing-reference control
on the same image set. Do not compare a small reviewed set against a larger
generated set and attribute the difference solely to annotation quality.
Choose the epoch policy using development data, then freeze it for both arms.
Run additional matched seeds when feasible and report spread, not just the
best run. Reproducible seeds do not guarantee bit-identical GPU computation.

Final evaluation must load the frozen checkpoints and infer on `val.final`
without further training or selection. Apply the same detector score threshold
and fixed-IoU evaluation protocol to both arms. Never pass the final holdout as
`train --validation`: that command evaluates its validation input every epoch.

```bash
.venv-train/bin/dde predict \
  --checkpoint runs/detector-generated-seed42/last.pt \
  --manifest data/manifests/val.final.jsonl --images-root data/bdd/images/100k \
  --device cuda --score-threshold 0.5 --output runs/final/generated-seed42.jsonl
.venv-train/bin/dde predict \
  --checkpoint runs/detector-reviewed-seed42/last.pt \
  --manifest data/manifests/val.final.jsonl --images-root data/bdd/images/100k \
  --device cuda --score-threshold 0.5 --output runs/final/reviewed-seed42.jsonl
.venv/bin/dde evaluate \
  --manifest data/manifests/val.final.jsonl --predictions runs/final/generated-seed42.jsonl \
  --iou 0.5 --output runs/final/generated-seed42-quality.json
.venv/bin/dde evaluate \
  --manifest data/manifests/val.final.jsonl --predictions runs/final/reviewed-seed42.jsonl \
  --iou 0.5 --output runs/final/reviewed-seed42-quality.json
```

For the VLM itself, run the frozen selected deployment once on `val.final`
using the annotation/evaluation commands with separate final output files.
Report these results without selecting a new prompt or configuration from them.

If review effort is reported, record actual review-session start/stop times,
image IDs and pauses. A comparison with manual labeling from scratch needs its
own measured, comparable review assignment. Box counts alone do not measure
time saved, and estimated annotation costs are not measured results.

## 4. Benchmark serving settings without annotation-cache hits

Hold the GPU, image order, model revision, processor settings and prompt fixed
when comparing concurrency. Run the sampler on the **GPU server host** if GPU
telemetry is wanted:

```bash
.venv/bin/dde benchmark \
  --manifest data/manifests/val.dev.jsonl --images-root data/bdd/images/100k \
  --model-revision "$MODEL_REVISION" --deployment-id "$DEPLOYMENT_ID" \
  --concurrency 1 --warmup 2 --repeat 3 --limit 20 --sample-gpu \
  --output runs/benchmarks/concurrency-1.json
```

Repeat at concurrency 2 and 4 with distinct output filenames. Repeated images
are explicitly a load-test design, not additional independent quality samples.
Measure several runs when feasible. Report successful requests per total wall
time, successful-request p50/p95 latency, failures and sample count. Latency
includes disk I/O, hashing, encoding, network and output validation as well as
model generation. Warmup and job retries/cache are excluded.

Change processor pixel cap, quantization or dtype in separate experiments,
give each configuration a new deployment ID, and regenerate quality predictions
for the same development image IDs. Do not assume lower memory means equal
annotation quality. Device-wide sampled memory is not isolated process memory
or an exact allocator peak; short peaks can be missed. A remote client's local
telemetry cannot establish server GPU consumption.

## Publish evidence

Publish compact result tables with run IDs, configuration hashes, sample counts,
quality/coverage, serving measurements and hardware. Keep raw logs, prediction
JSONL, correction lineage and manifest hashes as reproducible experiment
artifacts; respect dataset terms when sharing images or annotations. Publish
failures and limitations alongside improvements. Until real runs finish, leave
result cells marked **not run**, without invented accuracy, speedups or costs.
