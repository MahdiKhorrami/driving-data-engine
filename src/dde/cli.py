"""Command-line workflow. Real inference always requires an explicit model server."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

from dde.io import read_jsonl, write_json


def _provider_arguments(parser):
    parser.add_argument("--base-url", default=os.environ.get("DDE_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model", default=os.environ.get("DDE_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct"))
    parser.add_argument("--model-revision", required=True, help="Immutable model revision deployed by the server; recorded, not independently verified")
    parser.add_argument("--deployment-id", required=True, help="Immutable serving configuration identifier (pixel cap, dtype, quantization, engine version)")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--max-tokens", type=int, default=2048)


def _provider(args):
    from dde.providers import OpenAIAnnotationProvider
    return OpenAIAnnotationProvider(args.base_url, args.model, os.environ.get("DDE_API_KEY"), args.timeout,
                                    model_revision=args.model_revision, deployment_id=args.deployment_id, max_tokens=args.max_tokens)


def build_parser():
    parser = argparse.ArgumentParser(prog="dde", description="Driving data annotation, human review and model evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Inspect the current environment without changing it")
    demo = sub.add_parser("demo", help="Generate and evaluate authored synthetic fixtures; no model inference")
    demo.add_argument("--output", type=Path, default=Path("runs/synthetic-demo"))
    prep = sub.add_parser("prepare-bdd", help="Convert native BDD detection JSON to a validated manifest")
    prep.add_argument("--labels", type=Path, required=True)
    prep.add_argument("--images-root", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--split", choices=["train", "val", "validation", "test"], required=True)
    prep.add_argument("--limit", type=int)
    prep.add_argument("--image-prefix", default="", help="Split subdirectory relative to the common image root, e.g. train or val")
    audit = sub.add_parser("audit", help="Check data integrity and cross-split leakage")
    audit.add_argument("--manifests", nargs="+", type=Path, required=True)
    audit.add_argument("--images-root", type=Path)
    audit.add_argument("--output", type=Path)
    annotate = sub.add_parser("annotate", help="Run a real VLM with crash-resumable per-image caching")
    annotate.add_argument("--manifest", type=Path, required=True)
    annotate.add_argument("--images-root", type=Path, required=True)
    annotate.add_argument("--output", type=Path, required=True)
    annotate.add_argument("--cache", type=Path, default=Path("runs/cache/annotations.sqlite"))
    annotate.add_argument("--max-attempts", type=int, default=3)
    _provider_arguments(annotate)
    evaluate = sub.add_parser("evaluate", help="Precision/recall/F1 at fixed box IoU, including scene slices")
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--iou", type=float, default=0.5)
    export = sub.add_parser("export-cvat", help="Export proposed boxes to a CVAT image annotation XML")
    export.add_argument("--manifest", type=Path, required=True)
    export.add_argument("--predictions", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    review = sub.add_parser("import-cvat", help="Import only explicitly attested human-reviewed training images")
    review.add_argument("--manifest", type=Path, required=True)
    review.add_argument("--xml", type=Path, required=True)
    review.add_argument("--reviewed-ids", type=Path, required=True)
    review.add_argument("--output", type=Path, required=True)
    pseudo = sub.add_parser("pseudo-label", help="Materialize generated training labels with explicit provenance")
    pseudo.add_argument("--manifest", type=Path, required=True)
    pseudo.add_argument("--predictions", type=Path, required=True)
    pseudo.add_argument("--output", type=Path, required=True)
    benchmark = sub.add_parser("benchmark", help="Measure real HTTP annotation requests; never uses cache")
    benchmark.add_argument("--manifest", type=Path, required=True)
    benchmark.add_argument("--images-root", type=Path, required=True)
    benchmark.add_argument("--output", type=Path, required=True)
    benchmark.add_argument("--concurrency", type=int, default=1)
    benchmark.add_argument("--warmup", type=int, default=1)
    benchmark.add_argument("--repeat", type=int, default=3)
    benchmark.add_argument("--limit", type=int, default=20)
    benchmark.add_argument("--sample-gpu", action="store_true", help="Sample local device-wide GPUs; run on the server host for relevance")
    _provider_arguments(benchmark)
    train = sub.add_parser("train", help="Fine-tune a small Faster R-CNN detector (optional train dependencies)")
    train.add_argument("--manifest", type=Path, required=True)
    train.add_argument("--validation", type=Path, required=True)
    train.add_argument("--images-root", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=5)
    train.add_argument("--batch-size", type=int, default=2)
    train.add_argument("--learning-rate", type=float, default=0.0001)
    train.add_argument("--device", default="auto")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--workers", type=int, default=0)
    train.add_argument("--resume", type=Path)
    train.add_argument("--no-pretrained", action="store_true", help="For offline smoke checks only; experiments should share initialization")
    train.add_argument("--allow-pseudo-labels", action="store_true")
    predict = sub.add_parser("predict", help="Run a trained detector checkpoint on a frozen manifest")
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--manifest", type=Path, required=True)
    predict.add_argument("--images-root", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--device", default="auto")
    predict.add_argument("--score-threshold", type=float, default=0.5)
    return parser


def _guard_output_paths(args):
    inputs = []
    for key in ("manifest", "validation", "labels", "predictions", "xml", "reviewed_ids", "resume", "checkpoint"):
        value = getattr(args, key, None)
        if value is not None:
            inputs.append(Path(value))
    inputs.extend(getattr(args, "manifests", []))
    output = getattr(args, "output", None)
    if output is None:
        return
    output = Path(output)
    outputs = [output]
    if args.command == "annotate":
        outputs.extend([output.with_suffix(".job.json"), args.cache])
    elif args.command == "prepare-bdd":
        outputs.append(output.with_suffix(".preparation.json"))
    for index, target in enumerate(outputs):
        for other in inputs + outputs[:index]:
            aliases = target.resolve() == other.resolve()
            if target.exists() and other.exists():
                aliases = aliases or target.samefile(other)
            if aliases:
                raise ValueError("output, sidecar and cache paths must be distinct from inputs and one another")


def execute(args) -> tuple[dict, int]:
    _guard_output_paths(args)
    if args.command == "doctor":
        packages = {}
        for package in ("Pillow", "torch", "torchvision", "fastapi", "uvicorn"):
            try:
                packages[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                packages[package] = None
        return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages,
                "note": "Package metadata only; GPU access and native operators require runtime verification."}, 0
    if args.command == "demo":
        from dde.demo import create_demo
        from dde.evaluation import evaluate
        from dde.review import export_cvat
        report = create_demo(args.output)
        evaluation = evaluate(args.output / "manifest.jsonl", args.output / "predictions.jsonl")
        evaluation["synthetic_fixture_only"] = True
        write_json(args.output / "evaluation.json", evaluation)
        export_cvat(args.output / "manifest.jsonl", args.output / "predictions.jsonl", args.output / "proposals.xml")
        return {**report, "output": str(args.output), "evaluation": evaluation}, 0
    if args.command == "prepare-bdd":
        from dde.data import prepare_bdd
        report = prepare_bdd(args.labels, args.images_root, args.output, args.split, args.limit, image_prefix=args.image_prefix)
        write_json(args.output.with_suffix(".preparation.json"), report)
        return report, 0 if report["written_records"] else 1
    if args.command == "audit":
        from dde.data import audit_manifests
        report = audit_manifests(args.manifests, args.images_root)
        if args.output:
            write_json(args.output, report)
        return report, 0 if report["ok"] else 1
    if args.command == "annotate":
        from dde.jobs import annotate_manifest
        report = annotate_manifest(args.manifest, args.images_root, args.output, _provider(args), args.cache, args.max_attempts)
        write_json(args.output.with_suffix(".job.json"), report)
        return report, 0 if report["ok"] else 1
    if args.command == "evaluate":
        from dde.evaluation import evaluate
        report = evaluate(args.manifest, args.predictions, args.iou)
        write_json(args.output, report)
        return report, 0
    if args.command == "export-cvat":
        from dde.review import export_cvat
        return export_cvat(args.manifest, args.predictions, args.output), 0
    if args.command == "import-cvat":
        from dde.review import import_cvat
        reviewed = {line.strip() for line in args.reviewed_ids.read_text(encoding="utf-8-sig").splitlines() if line.strip()}
        return import_cvat(args.manifest, args.xml, args.output, reviewed), 0
    if args.command == "pseudo-label":
        from dde.training import pseudo_label_manifest
        return pseudo_label_manifest(args.manifest, args.predictions, args.output), 0
    if args.command == "benchmark":
        from dde.benchmark import run_benchmark
        from dde.monitoring import GPUSampler
        from dde.schema import validate_record
        if args.repeat < 1 or args.limit < 1:
            raise ValueError("repeat and limit must be positive")
        from itertools import islice
        records = [validate_record(r) for r in islice(read_jsonl(args.manifest), args.limit)]
        provider = _provider(args)
        if args.sample_gpu:
            with GPUSampler() as sampler:
                report = run_benchmark(provider, records * args.repeat, args.images_root, args.concurrency, args.warmup)
            report["gpu_telemetry"] = sampler.report()
        else:
            report = run_benchmark(provider, records * args.repeat, args.images_root, args.concurrency, args.warmup)
        report["provider"] = provider.cache_identity()
        report["unique_images"] = len(records)
        report["repeat"] = args.repeat
        report["cache_used"] = False
        write_json(args.output, report)
        return report, 0 if report.get("failed_requests", report.get("failures", 0)) == 0 else 1
    if args.command == "train":
        from dde.training import train_detector
        report = train_detector(args.manifest, args.validation, args.images_root, args.output,
            epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
            device=args.device, seed=args.seed, workers=args.workers, resume=args.resume,
            pretrained=not args.no_pretrained, allow_pseudo_labels=args.allow_pseudo_labels)
        return report, 0
    if args.command == "predict":
        from dde.training import predict_detector
        return predict_detector(args.checkpoint, args.manifest, args.images_root, args.output,
                                device=args.device, score_threshold=args.score_threshold), 0
    raise ValueError("unknown command")


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        report, code = execute(args)
        print(json.dumps(report, indent=2, allow_nan=False, sort_keys=True))
        return code
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"dde: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
