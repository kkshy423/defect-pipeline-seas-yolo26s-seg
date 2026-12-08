"""Dispatch the commands declared by one FAC-DET image."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import traceback
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "source" / "src"))

from contract_io import (Cancelled, Job, JobError, TrainingRun, install_cancel_handlers,
                         package_schema, read_json, validate)


def inspect_assets(package: Path) -> None:
    from detected_pipeline.util import sha256_file

    lock = read_json(package / "assets.lock.json")
    for relative, identity in lock["runtime_checks"].items():
        path = package / relative
        if not path.is_file() or path.stat().st_size != identity["size"]:
            raise RuntimeError(f"Asset missing or wrong size: {relative}")
        if identity.get("sha256") and sha256_file(path) != identity["sha256"]:
            raise RuntimeError(f"Asset checksum mismatch: {relative}")


def selfcheck(manifest: dict, backend) -> int:
    report = {"status": "ok", "contract_version": manifest["contract_version"],
              "algorithm": {name: manifest["algorithm"][name] for name in ("id", "version")}}
    try:
        inspect_assets(PACKAGE)
        report["device"] = backend.check_runtime(PACKAGE)
        report["checks"] = [{"asset_lock": "ok", "dependencies": "ok"}]
    except Exception as exc:
        report.update(status="failed", checks=[{"error": str(exc)}])
    validate(report, package_schema(PACKAGE, "selfcheck"), "selfcheck")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if report["status"] == "ok" else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("describe", "selfcheck", "train", "evaluate",
                                           "calibrate", "predict", "export"))
    parser.add_argument("--job", type=Path)
    args = parser.parse_args()
    manifest = read_json(PACKAGE / "algorithm.json")
    validate(manifest, package_schema(PACKAGE, "algorithm-manifest"), "algorithm")
    if not manifest["commands"].get(args.command, False):
        return 5
    if args.command == "describe":
        print((PACKAGE / "algorithm.json").read_text(encoding="utf-8").strip())
        return 0

    variant = read_json(PACKAGE / "adapter.json")["variant"]
    backend = importlib.import_module({"adpretrain": "ad_adapter", "seas-yolo": "seas_yolo"}[variant])
    if args.command == "selfcheck":
        return selfcheck(manifest, backend)
    install_cancel_handlers()
    run = None
    started = False
    try:
        if args.job is None:
            raise JobError("--job is required")
        job = Job.load(PACKAGE, manifest, args.command, args.job)
        # Keep framework caches in the job directory, never in the mounted input or image layers.
        if args.command == "train":
            run = TrainingRun(job, job.params(), job.augment())
            run.start()
            started = True
            # The platform observes state.json while initialization is still in progress.
        else:
            job.output.mkdir(parents=True, exist_ok=True)
        cache = job.output / ".cache"
        for name, path in {"YOLO_CONFIG_DIR": cache / "ultralytics", "MPLCONFIGDIR": cache / "matplotlib",
                           "XDG_CACHE_HOME": cache, "HF_HOME": cache / "huggingface",
                           "TORCH_HOME": cache / "torch"}.items():
            os.environ[name] = str(path)
        if run is not None:
            run.checkpoint = backend.train(job, run)
            run.finish("succeeded")
        else:
            getattr(backend, args.command)(job)
    except Cancelled as exc:
        if started:
            run.finish("cancelled", {"type": "Cancelled", "message": str(exc)})
        return exc.code
    except Exception as exc:
        if started:
            run.finish("failed", {"type": type(exc).__name__, "message": str(exc)})
        if isinstance(exc, JobError):
            print(str(exc), file=sys.stderr)
            return exc.code
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except JobError as error:
        print(str(error), file=sys.stderr)
        sys.exit(error.code)

