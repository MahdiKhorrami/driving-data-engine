# Architecture and engineering boundaries

Driving Data Engine connects a deployed vision-language model to an automotive
annotation, correction and detector-training workflow. Its scientific question
is whether the proposed annotations are useful after accounting for human
corrections and serving cost. The repository does not implement a driving
controller or claim vehicle safety certification.

```mermaid
flowchart LR
    BDD[BDD100K images and reference labels] --> PREP[Prepare and audit]
    PREP --> MAN[Versioned manifest]
    MAN -->|Image bytes and dimensions only| JOB[Resumable annotation jobs]
    JOB --> CACHE[(SQLite annotation cache)]
    JOB --> VLM[OpenAI-compatible VLM server]
    VLM --> OUT[Validated machine proposals]
    OUT --> EVAL[Reference-label evaluation]
    MAN -->|Reference objects| EVAL
    OUT --> CVAT[CVAT image XML]
    CVAT --> HUMAN[Human correction and explicit reviewed IDs]
    HUMAN --> REVIEWED[Reviewed training manifest]
    OUT --> PSEUDO[Generated-label training manifest]
    REVIEWED --> TRAIN[Paired detector experiments]
    PSEUDO --> TRAIN
    TRAIN --> CKPT[Checkpoints and held-out predictions]
    VLM --> BENCH[Uncached serving benchmark]
    BENCH --> REPORT[Latency, errors, throughput and optional GPU telemetry]
```

## Modules and contracts

| Module | Responsibility |
|---|---|
| `schema.py` | Canonical classes, positive-area absolute-pixel boxes, manifest validation, safe image paths |
| `io.py` | Strict JSONL, finite JSON values, hashes, atomic result writes |
| `data.py` | Native BDD detection conversion, rejection accounting, deduplication and leakage audit |
| `providers.py` | Image encoding, HTTP calls, strict VLM response validation and safe provenance |
| `jobs.py` | Per-image retry policy, persisted successful work and content-addressed cache |
| `review.py` | CVAT proposal export and explicit, train-only reviewed-label import |
| `evaluation.py` | One-to-one fixed-IoU detection metrics, scene slices and coverage |
| `training.py` | Generated-label materialization and optional PyTorch detector training |
| `benchmark.py` | Concurrent uncached client requests, warmup exclusion and failure accounting |
| `monitoring.py` | Optional real NVIDIA device telemetry on the command's host |
| `api.py` | Optional FastAPI facade using a fixed server-side image root |
| `cli.py` | Workflow commands, output-path guards and nonzero failure exit codes |

A manifest row identifies image bytes by SHA-256, preserves the native split and
source-video ID, and carries image dimensions, scene attributes and reference
objects. All boxes use `[x1, y1, x2, y2]` in the original encoded image's pixels.
Images are not silently rotated or resized while retaining old boxes.

Model requests contain image bytes, the original dimensions and a fixed class
vocabulary. **Reference objects and scene attributes are not inserted into the
prompt.** Reference annotations are used by evaluation and the optional
reference-label training control. Machine proposals remain separate until an
explicit training-manifest conversion. A successful JSON response is evidence
of schema compliance, not of annotation accuracy.

## Repeatability and recovery

Record the Git commit, image and manifest hashes, model commit, deployment ID,
container digest, effective prompt hash and training configuration. The
deployment ID must change when serving settings such as processor pixel cap,
quantization, dtype or engine build change. Model revision and deployment ID are
operator assertions; the HTTP client cannot independently inspect remote weights.

Successful image annotations are committed to SQLite individually. Repeating
the same job can reuse those validated outputs. Input bytes are rehashed before
cache reuse. Annotation retry attempts and failed image IDs appear in the job
report; an incomplete run returns an unsuccessful exit status. Predictions
contain successful records only, and evaluation counts missing image records as
empty detections while exposing coverage.

Output JSON/JSONL is written to a temporary file before replacement, so a failed
generator does not leave a half-written final file. Input/output aliases are
rejected for supported commands. Training stores per-epoch reports and a local
checkpoint, with configuration checks on resume. The cache and checkpoints are
local run artifacts, not items to publish blindly to GitHub.

The serving benchmark deliberately bypasses the job cache and job retries.
Its latency includes file read, hashing, verification, encoding, network,
generation and output validation. It does not isolate GPU kernel time. GPU
telemetry is device-wide on the machine running the sampler, can include other
processes, and is absent when unavailable. A remote client's local CPU/GPU data
does not describe the remote inference server.

## Environments and deployment

Use a fresh Python **3.11 or 3.12** environment for core/API tools. The user's
existing Python 3.9 notebook cannot install this package; switch to an available
Python 3.11 profile or create a separate environment. Keep detector training in
`.venv-train`, with the pinned Torch 2.4.1 / TorchVision 0.19.1 pair and NumPy
below 2. The VLM server has its own Linux GPU container and dependency stack;
do not install vLLM into the training or university notebook environment.

The optional API accepts a canonical image record and reads images only from
`DDE_IMAGES_ROOT`. It does not accept arbitrary remote image URLs. API access
and upstream model access use separate tokens. Credentials come from the
environment and are excluded from cache identities and HTTP error reports.
The API health route reports process liveness, not model readiness. See
[serving instructions](SERVING.md) for the actual launch configuration and
trusted-network scope.

## Evidence boundary

Unit tests and authored synthetic fixtures verify contracts, failure behavior,
matching, recovery and accounting. They do not establish automotive detection
accuracy. Real BDD100K labeling quality, human review effort, detector results,
GPU memory fit and serving performance remain unmeasured until those stages run
on the dataset and GPU host. Publish those measurements with their raw logs and
limitations; keep software test evidence separate from ML experiment results.
