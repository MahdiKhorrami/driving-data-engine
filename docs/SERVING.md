# VLM annotation service and serving measurements

The provider uses a real OpenAI-compatible multimodal `/v1/chat/completions`
endpoint. It sends a local image as a base64 data URL. It never uses reference
boxes as part of the prompt. No model is downloaded or launched implicitly.

The proposed starting model is
[Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct).
Its model card lists Apache 2.0 weights. Its usefulness for driving annotation
must be established by this project's held-out evaluation, including missed
objects and false positive boxes. A vision-language model's self-reported score
is not a calibrated detection confidence; this adapter rejects such scores.

## Start the upstream GPU server

Use a separate Linux GPU environment. The project requires Python 3.11 or newer.
The user's existing Python 3.9 notebook cannot install this package; select a
Python 3.11/3.12 university profile or create a fresh environment. A compatible
CPU environment supports the core data workflow and tests, but is not the
target for this 7B serving run.
Choose a GPU and image-token budget after measuring memory; no hardware fit or
throughput is claimed before that measurement.

The following is a version-pinned **starting configuration, not a GPU-tested
result**. It follows the official
[vLLM Docker workflow](https://docs.vllm.ai/en/latest/deployment/docker.html).
The [v0.11.0 release](https://github.com/vllm-project/vllm/releases/tag/v0.11.0)
includes Qwen2.5-VL improvements. A version pin enables reproduction; it is not
a claim that this is the newest release. Record and pin the resolved image
digest and the model commit in the actual experiment.

```bash
export MODEL_REVISION="<full model commit from the model's Files and versions>"
export DDE_DEPLOYMENT_ID="<hash or immutable ID of this complete serving configuration>"
docker run --rm --gpus all --ipc=host \
  -p 127.0.0.1:8000:8000 \
  -v hf-cache:/root/.cache/huggingface \
  vllm/vllm-openai:v0.11.0 \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --revision "$MODEL_REVISION" \
  --served-model-name Qwen/Qwen2.5-VL-7B-Instruct \
  --dtype half \
  --max-model-len 4096 \
  --max-num-seqs 2 \
  --gpu-memory-utilization 0.85 \
  --limit-mm-per-prompt '{"image":1}' \
  --mm-processor-kwargs '{"max_pixels":602112}'
```

The 602112-pixel processor cap is an experimental setting. Increasing it may
help small objects and increases memory/compute requirements. The prompt asks
for coordinates in the original image, whose width and height are explicit.
Do not silently guess coordinate systems or rescale plausible-looking model
boxes. Measure whether the model follows this protocol against reference labels.
Class or coordinate violations become failed annotation jobs.

Do not expose an unauthenticated server publicly. For a remote GPU, keep it
bound to loopback and use an SSH tunnel, or configure authentication/TLS through
your deployment infrastructure. The client refuses HTTP redirects so its
Authorization header cannot be forwarded by this adapter to another endpoint.

## Make a real annotation request

After preparing a manifest and checking that the upstream model is ready:

```python
import json
import os
from pathlib import Path
from dde.providers import OpenAIAnnotationProvider

record = json.loads(Path("data/manifests/validation.jsonl").read_text().splitlines()[0])
provider = OpenAIAnnotationProvider(
    base_url="http://127.0.0.1:8000/v1",
    model="Qwen/Qwen2.5-VL-7B-Instruct",
    api_key=os.environ.get("DDE_UPSTREAM_API_KEY"),
    model_revision=os.environ.get("MODEL_REVISION"),
    deployment_id=os.environ["DDE_DEPLOYMENT_ID"],
)
prediction = provider.annotate(record, Path("data/images"))
print(json.dumps(prediction, indent=2))
```

Input images must be PNG or JPEG files under the configured image root. The
provider checks their bytes against the manifest SHA256 and verifies actual
dimensions before sending them. EXIF-oriented files are rejected because a
rotation without corresponding label transformation invalidates boxes.

Only a JSON object with `objects` is accepted (one surrounding JSON markdown
fence is tolerated). Each item must have exactly `label` and `bbox`, with a
canonical class and finite, in-bounds positive-area XYXY coordinates. Truncated
generations are rejected. The output is marked `machine_proposed_unreviewed`;
it must not be presented as human ground truth. The effective prompt hash,
input hash, model name and requested model revision are attached as provenance.

`model_revision` and `deployment_id` are operator assertions. They cannot prove
the identity of remote server weights or settings. Pin the server and keep its
launch configuration. The deployment ID must change when any serving behavior
changes, including processor `max_pixels`, dtype, quantization, model length or
server build. It enters the cache identity so an old output cannot silently be
reused in a new deployment comparison. The API reads `DDE_DEPLOYMENT_ID`; the
bulk CLI requires the corresponding deployment argument. Never reuse an ID for
different serving settings.
The embedded default prompt is mirrored in `configs/vlm-prompt.txt`; changing
the file alone does not change the provider's embedded prompt. The tests keep
these copies equal.

## Optional annotation API

Install the project's serving extra and configure a server-side image root:

```bash
python -m pip install -e '.[api]'
export DDE_IMAGES_ROOT="$PWD/data/images"
export DDE_BASE_URL="http://127.0.0.1:8000/v1"
export DDE_MODEL="Qwen/Qwen2.5-VL-7B-Instruct"
export DDE_MODEL_REVISION="$MODEL_REVISION"
export DDE_DEPLOYMENT_ID="<hash or immutable ID of the actual serving configuration>"
export DDE_API_TOKEN="<provide a private token through your secret manager>"
uvicorn dde.api:create_app --factory --host 127.0.0.1 --port 8080
```

`POST /annotate` accepts one canonical manifest record as JSON and returns one
prediction. Supply `Authorization: Bearer ...` when `DDE_API_TOKEN` is configured.
`DDE_UPSTREAM_API_KEY` authenticates to the upstream model separately. Callers
cannot supply an arbitrary image root or remote image URL. `GET /health` checks
only process liveness and explicitly returns `upstream_readiness: not_checked`;
it does not assert GPU readiness or model quality.

The facade runs synchronous annotation in FastAPI's worker pool. It is an
integration service for a trusted environment. Use the job runner for bounded,
resumable bulk work, and an external gateway for production request limits.

## Benchmark without hiding failures

```python
from dde.benchmark import run_benchmark
from dde.io import read_jsonl

records = list(read_jsonl(Path("data/manifests/validation.jsonl")))[:100]
report = run_benchmark(provider, records, Path("data/images"), concurrency=2, warmup=2)
Path("runs/serving-concurrency-2.json").parent.mkdir(parents=True, exist_ok=True)
Path("runs/serving-concurrency-2.json").write_text(json.dumps(report, indent=2))
```

Each supplied record is requested once. Repeat the input list explicitly for
repeated requests and record that design. Warmup is excluded; a warmup failure
aborts instead of quietly producing a partially warmed-up run. No job-cache
hits or retries enter measured results. Reports include successful-request
p50/p95/mean latency, successful requests divided by total wall time, error
rate, and every request's duration and status. Errors are categorized without
recording sensitive server messages. Latency includes disk read, input hashing,
image verification, base64 encoding, network, generation and output validation;
it is not isolated model inference time or token-generation throughput.

Hold model revision, GPU, input ordering, image resolution and prompt constant
when comparing concurrency. Record processor settings and model length alongside
the report. Collect GPU telemetry on the GPU host during the same time interval;
the benchmark reports `gpu_metrics: null` rather than inventing measurements.
Use the separate evaluation command for annotation precision/recall. JSON
validity and serving speed are not evidence of annotation quality.

## Verified scope

Provider tests use an in-process HTTP server with deliberately
controlled responses. They verify encoding, failures, timeouts, path/hash
checks and strict output validation. Benchmark tests use a controlled provider
to verify statistical accounting. FastAPI TestClient tests exercise token
authentication, malformed requests, path and hash rejection, error sanitization,
server-side root selection and liveness semantics. Run those optional checks
with `.[api]` plus `httpx` installed; otherwise they are explicitly skipped.
These tests do not prove that Qwen produces accurate labels or that the Docker
command fits a particular GPU. Record those results only after running the real
GPU stages.
