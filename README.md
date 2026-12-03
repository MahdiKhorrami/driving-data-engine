# Driving Data Engine

An automotive ML engineering project for deploying a vision-language model,
generating proposed bounding-box labels, reviewing them, training a smaller
detector, and measuring annotation quality alongside serving performance.

**Engineering question:** Can open-model annotations become useful training data
after human review, and how do serving settings trade quality for GPU resources?

**Current status:** The data, HTTP integration, evaluation, review, caching and
benchmark-accounting code has local automated checks. The included demo is
explicitly synthetic. Real BDD100K inference, detector experiments and GPU
benchmarks are pending; no model accuracy, speedup or labeling-time saving is
claimed. See [validation status](docs/VALIDATION.md).

## The workflow

```mermaid
flowchart LR
    A[BDD100K native splits] --> B[Validate, hash and audit]
    B --> C[Resumable VLM annotation jobs]
    C --> D[Fixed-IoU quality evaluation]
    C --> E[CVAT human review]
    E --> F[Versioned reviewed training manifest]
    F --> G[PyTorch detector training]
    G --> H[Untouched reference evaluation]
    C --> I[Serving benchmark and GPU telemetry]
```

This repository implements the integration and experiments around existing
models. It does not claim to invent Qwen, Faster R-CNN, CVAT or BDD100K.

## Run the CPU integration demo

Use **Python 3.11 or 3.12**. The original Python 3.9 university kernel needs to
be replaced with one of those profiles. A GPU is not needed for this step.

```bash
python -m pip install -e .
python -m dde doctor
python -m unittest discover -s tests -v
python -m dde demo --output runs/synthetic-demo
```

The demo writes three authored images, a manifest, prewritten proposals, CVAT XML
and an evaluation report. Expected counts are **5 TP, 1 FP, 1 FN**; these prove
the integration mechanics, not model capability. No inference is performed.

## Prepare real data

Obtain BDD100K images and detection annotations through the
[publisher's instructions](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst).
Review the **dataset** terms separately from the toolkit's code license.
Keep images, original annotations and weights out of Git.

Example layout (downloaded filenames may vary):

```text
data/
  bdd100k/images/100k/train/*.jpg
  bdd100k/images/100k/val/*.jpg
  labels/bdd100k_labels_images_train.json
  labels/bdd100k_labels_images_val.json
  manifests/
```

```bash
python -m dde prepare-bdd --labels data/labels/bdd100k_labels_images_train.json --images-root data/bdd100k/images/100k --image-prefix train --split train --limit 1000 --output data/manifests/train.jsonl
python -m dde prepare-bdd --labels data/labels/bdd100k_labels_images_val.json --images-root data/bdd100k/images/100k --image-prefix val --split validation --limit 200 --output data/manifests/validation.jsonl
python -m dde audit --manifests data/manifests/train.jsonl data/manifests/validation.jsonl --images-root data/bdd100k/images/100k --output runs/data-audit.json
```

Limits select deterministic filenames before filtering; they do not create a
representative benchmark. Inspect scene coverage before choosing a frozen
experiment subset. Dataset manifests record absolute-pixel XYXY boxes and
image SHA256 hashes. Native train/validation boundaries are preserved.
See [data contract and filtering](docs/DATA.md).

## Deploy and annotate

Launch an explicitly configured GPU VLM service as described in
[serving instructions](docs/SERVING.md). The starting candidate is
[Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct).
Pin the actual model commit and deployment settings. The following arguments
must describe the server you launched; the client cannot prove remote weights.

```bash
python -m dde annotate --manifest data/manifests/train.jsonl --images-root data/bdd100k/images/100k --base-url http://127.0.0.1:8000/v1 --model-revision YOUR_MODEL_COMMIT --deployment-id YOUR_SERVING_CONFIG_ID --output runs/qwen/train-proposals.jsonl
python -m dde evaluate --manifest data/manifests/train.jsonl --predictions runs/qwen/train-proposals.jsonl --output runs/qwen/train-label-quality.json
```

The second command is a label-quality comparison against existing training
annotations, not held-out generalization. Reference boxes are **never sent to
the VLM**. Generated scores are rejected rather than presented as calibrated
confidence. Failed generations are counted; successful images survive restarts
in a content-addressed SQLite cache. Changed model/prompt/deployment identities
invalidate that cache.

## Review and train

```bash
python -m dde export-cvat --manifest data/manifests/train.jsonl --predictions runs/qwen/train-proposals.jsonl --output runs/review/proposals.xml
```

Create a CVAT image task with matching filenames/classes, import the proposals,
correct the boxes, and export CVAT images XML. Write the canonical IDs of only
the images you actually reviewed into `runs/review/reviewed-ids.txt`, one per line.
Importing an unreviewed export is not human correction.

```bash
python -m dde import-cvat --manifest data/manifests/train.jsonl --xml runs/review/corrected.xml --reviewed-ids runs/review/reviewed-ids.txt --output data/manifests/reviewed-train.jsonl
```

Use a **separate training environment** with the matching PyTorch/TorchVision
pair from `.[train]`. On a GPU machine, install the appropriate CUDA wheels
following the [official instructions](https://pytorch.org/get-started/previous-versions/#v241).

```bash
python -m pip install -e '.[train]'
python -m dde train --manifest data/manifests/reviewed-train.jsonl --validation data/manifests/validation.jsonl --images-root data/bdd100k/images/100k --output runs/detector-reviewed --epochs 5 --device cuda
```

Training supports checkpoints and resume. To compare reviewed versus generated
labels, use exactly the same image IDs, initialization, seeds and hyperparameters.
The `pseudo-label` command builds explicitly marked generated-label manifests;
training them requires `--allow-pseudo-labels`. Validation rejects generated labels.
See the [controlled experiment protocol](docs/EXPERIMENTS.md).

Metrics are **precision, recall and F1 at a fixed IoU**, with per-class and
weather/time-of-day slices. These are not COCO mAP. See
[evaluation and review details](docs/EVALUATION.md).

## Benchmark the deployed service

```bash
python -m dde benchmark --manifest data/manifests/validation.jsonl --images-root data/bdd100k/images/100k --model-revision YOUR_MODEL_COMMIT --deployment-id YOUR_SERVING_CONFIG_ID --concurrency 2 --limit 20 --repeat 3 --warmup 2 --sample-gpu --output runs/benchmarks/concurrency-2.json
```

This measures successful-request p50/p95 latency, throughput over total wall
time, and failure rate. It bypasses the job cache. Latency includes input
processing, HTTP and output validation; it is not isolated model inference time.
GPU telemetry is device-wide and sampled **on the host running this command**.
For a remote GPU, run telemetry there. Unavailable telemetry remains unavailable.

## API, containers and CI

The optional FastAPI facade accepts manifest records referring to images under a
configured server-side root. `GET /health` checks liveness; it does not assert
GPU readiness. Instructions and environment variables are in
[SERVING.md](docs/SERVING.md).

```bash
docker build -t driving-data-engine:local .
docker run --rm driving-data-engine:local doctor
```

The project container is the CPU orchestrator/API. The GPU VLM is a separate
service; their dependencies are deliberately isolated. CI runs unit/integration
checks, an offline detector training smoke check, and a container smoke check.
Workflow presence is not a claim that remote GitHub Actions has passed.

## Evidence and next experiments

- [Architecture and design decisions](docs/ARCHITECTURE.md)
- [Controlled experiments](docs/EXPERIMENTS.md)
- [Current verification and results status](docs/VALIDATION.md)
- [RWTH environment setup](docs/RWTH.md)
- [GitHub publishing](docs/GITHUB.md)
- [Third-party resources and attribution](THIRD_PARTY.md)

Code is MIT licensed. Dataset and model terms remain their publishers' own.
