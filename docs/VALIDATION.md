# Verification and experimental status

This file separates software checks from evidence of model usefulness.
The first implementation is ready for environment setup and real experiments;
it is not a completed automotive model benchmark.

| Check | Current evidence |
| --- | --- |
| BDD annotation conversion, deduplication and leakage audit | Automated tests with authored images and annotations |
| Real HTTP protocol, base64 images, output schema, timeouts and sanitized errors | In-process HTTP-server integration tests; not actual Qwen inference |
| Resumable annotation cache | Tests for partial failures, recovery, changed inputs and configuration |
| Fixed-IoU metrics and human-review import/export | Automated positive and negative cases, including empty reviewed images |
| FastAPI facade | Local TestClient checks; not a production deployment |
| Detector training and checkpoint prediction | Local CPU smoke checks; see local validation record for execution status |
| BDD100K SSDLite CPU benchmark | [10,000-image run](../reports/bdd100k-cpu) |
| BDD100K VLM annotation quality | Pending |
| Generated vs reviewed detector experiment | **Not run** |
| GPU serving, memory, utilization and concurrency measurements | **Not run** |
| Docker image build/run | **Not run locally:** Docker daemon is unavailable |
| GitHub Actions | Workflow prepared; no remote run claimed |

The synthetic integration demo deliberately contains 5 true-positive boxes,
1 false positive and 1 false negative. These are authored fixture counts and
must never be reported as achieved detector/VLM accuracy.

`local-validation.json` records actual local checks performed during initial
development. It does not substitute for GPU/model results. Software tests can
pass while a VLM still makes poor annotations.

## Real result record

For every future experiment, retain:

- Code commit and exact environment/package versions.
- Original input, selected manifest and prediction file hashes.
- Model commit and immutable server configuration, including pixel cap,
  precision, quantization, engine version and launch settings.
- GPU model/driver, warmup, sample count, request order and concurrency.
- Annotation precision/recall/F1 and failures by class and scene.
- Successful-request p50/p95 latency, throughput over total wall time, error
  rate and the scope/source of GPU telemetry.
- For training: same image ordering, initialization, seeds, hyperparameters,
  checkpoints, development-set use and frozen final evaluation protocol.

Summarize actual findings in a new results report after those runs. Include
failures and negative findings rather than selecting only good-looking images.
