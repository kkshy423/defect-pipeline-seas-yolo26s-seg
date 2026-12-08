"""File-based FAC-DET 1.0 protocol helpers shared by the two images."""
from __future__ import annotations

import json
import math
import os
import signal
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from detected_pipeline.util import sha256_file, utc_now


class JobError(Exception):
    def __init__(self, message: str, code: int = 2) -> None:
        super().__init__(message)
        self.code = code


class Cancelled(BaseException):
    def __init__(self, signum: int) -> None:
        self.code = 128 + signum
        super().__init__(f"Received signal {signum}")


def install_cancel_handlers() -> None:
    def cancel(signum, _frame):
        raise Cancelled(signum)

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise JobError(f"Cannot read JSON {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise JobError(f"{path.name} must contain a JSON object")
    return value


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def validate(instance: Any, schema: dict, label: str) -> None:
    error = next(Draft202012Validator(schema).iter_errors(instance), None)
    if error is not None:
        field = ".".join(map(str, error.absolute_path))
        raise JobError(f"{label}{'.' + field if field else ''}: {error.message}")


def package_schema(package: Path, name: str) -> dict:
    return read_json(package / "schemas" / f"{name}.schema.json")


def inside(root: Path, path: Path, label: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise JobError(f"{label} is outside its allowed directory")
    return resolved


def require_file(path: Path, label: str) -> Path:
    if not path.is_file() or path.stat().st_size == 0:
        raise JobError(f"{label} is missing or empty: {path.name}", 3)
    return path


def checked_metrics(values: dict) -> dict[str, float]:
    metrics = {key: float(value) for key, value in values.items()}
    if not metrics or not all(math.isfinite(value) for value in metrics.values()):
        raise JobError("Non-finite or missing metrics", 1)
    return metrics


@dataclass(frozen=True)
class Sample:
    id: str
    image: Path
    mask: Path
    split: str
    label: str


@dataclass
class Job:
    package: Path
    manifest: dict
    spec: dict
    workspace: Path
    output: Path

    @classmethod
    def load(cls, package: Path, manifest: dict, command: str, path: Path) -> Job:
        spec = read_json(path)
        validate(spec, package_schema(package, "job"), "job")
        if spec["command"] != command or spec["contract_version"] != manifest["contract_version"]:
            raise JobError("Command or contract_version does not match the image")
        if spec.get("task_type") not in manifest["task_types"] or spec.get("class_mode", "binary") != "binary":
            raise JobError("This image requires its declared task type in binary class mode")
        classes = spec.get("classes", [])
        if [row["id"] for row in classes] != [0, 1] or len({row["name"] for row in classes}) != 2:
            raise JobError("Expected distinct background (0) and defect (1) classes")
        workspace = Path(os.environ.get("FD_WORKSPACE", str(path.resolve().parent))).resolve()
        output_arg = (spec.get("output") or {}).get("dir")
        if not output_arg or not Path(output_arg).is_absolute():
            raise JobError("An absolute output.dir is required")
        output = inside(workspace, Path(output_arg), "output.dir")
        if output == workspace or output.is_relative_to(workspace / "data"):
            raise JobError("output.dir must be writable and separate from the dataset")
        return cls(package, manifest, spec, workspace, output)

    @property
    def class_names(self) -> dict[str, str]:
        return {str(row["id"]): row["name"] for row in self.spec["classes"]}

    @property
    def device(self) -> str:
        number = self.spec.get("device", "cpu")
        return "cpu" if number == "cpu" else f"cuda:{number}"

    def input_file(self, value: str | None, label: str) -> Path:
        if not value:
            raise JobError(f"{label} is required")
        return require_file(inside(self.workspace, Path(value), label), label)

    def params(self) -> dict:
        schema = self.manifest["hyperparameters"]["schema"]
        supplied = self.spec.get("train", {})
        validate(supplied, schema, "train")
        values = {name: rule["default"] for name, rule in schema["properties"].items()}
        values.update(supplied)
        return values

    def augment(self) -> dict:
        ops = self.spec.get("augment", {}).get("ops", {})
        allowed = self.manifest["augmentation"]["ops"]
        values = {}
        for key, options in ops.items():
            if key not in allowed or not allowed[key]["supported"]:
                raise JobError(f"Unsupported augmentation: {key}")
            rules = dict(allowed[key]["params"], enabled={"type": "boolean"})
            validate(options, {"type": "object", "properties": rules, "additionalProperties": False},
                     f"augment.ops.{key}")
            if options.get("enabled", False):
                values[key] = {name: options.get(name, rule["default"])
                               for name, rule in allowed[key]["params"].items()}
        return values

    def dataset(self, splits: set[str]) -> tuple[dict, list[Sample]]:
        info = self.spec.get("data") or {}
        if info.get("format") != "fd-manifest-v1":
            raise JobError("data.format must be fd-manifest-v1")
        if not info.get("root") or not info.get("manifest"):
            raise JobError("data.root and data.manifest are required")
        root = Path(info["root"]).resolve()
        path = require_file(inside(root, Path(info["manifest"]), "data.manifest"), "data manifest")
        raw = read_json(path)
        validate(raw, package_schema(self.package, "dataset-manifest"), "data.manifest")
        if raw["class_names"] != list(self.class_names.values()):
            raise JobError("Manifest class names do not match the job")
        ids = [row["id"] for row in raw["samples"]]
        if len(ids) != len(set(ids)):
            raise JobError("Dataset sample IDs must be unique", 3)
        selected = []
        for row in raw["samples"]:
            if row["split"] not in splits:
                continue
            image = inside(root, path.parent / row["image"], "sample image")
            mask = inside(root, path.parent / row["mask"], "sample mask")
            selected.append(Sample(row["id"], require_file(image, "sample image"), mask,
                                   row["split"], row["label"]))
        for split in sorted(splits):
            if not any(sample.split == split for sample in selected):
                raise JobError(f"Dataset has no {split} samples", 3)
        return raw, selected

    def threshold_values(self, expected_imgsz: int | None = None) -> dict[str, float]:
        path = self.spec.get("thresholds")
        if not path:
            return {}
        document = read_json(self.input_file(path, "thresholds"))
        validate(document, package_schema(self.package, "thresholds"), "thresholds")
        if document["status"] != "succeeded":
            raise JobError("Threshold artifact is not successful", 3)
        if expected_imgsz is not None and document["imgsz"] != expected_imgsz:
            raise JobError("Threshold artifact input size does not match the checkpoint", 3)
        return checked_metrics(document["thresholds"])

    def prediction_inputs(self):
        roots = [self.workspace]
        data = self.spec.get("data") or {}
        if data.get("root"):
            roots.append(Path(data["root"]).resolve())
        for row in self.spec.get("images", []):
            path = Path(row["path"]).resolve()
            if not any(path.is_relative_to(root) for root in roots):
                raise JobError("Prediction image is outside its allowed input directories")
            yield row, path

    def predictions(self, items: list[dict]) -> None:
        value = {"schema_version": 1, "items": items}
        validate(value, package_schema(self.package, "predictions"), "predictions")
        write_json(self.output / "predictions.json", value)

    def evaluation(self, count: int, metrics: dict) -> None:
        value = {"schema_version": 1, "status": "succeeded", "split": "test",
                 "sample_count": count, "metrics": checked_metrics(metrics)}
        validate(value, package_schema(self.package, "evaluation"), "evaluation")
        write_json(self.output / "evaluation.json", value)

    def thresholds(self, count: int, imgsz: int, thresholds: dict) -> None:
        value = {"schema_version": 1, "status": "succeeded", "imgsz": imgsz,
                 "sample_count": count, "thresholds": checked_metrics(thresholds)}
        validate(value, package_schema(self.package, "thresholds"), "thresholds")
        write_json(self.output / "thresholds.json", value)


class TrainingRun:
    def __init__(self, job: Job, params: dict, augment: dict) -> None:
        self.job = job
        self.params = params
        self.augment = augment
        self.epoch = 0
        self.best_epoch = None
        self.best_loss = math.inf
        self.metrics: dict[str, float] = {}
        self.checkpoint: Path | None = None

    def start(self) -> None:
        self.job.output.mkdir(parents=True, exist_ok=True)
        if any(self.job.output.iterdir()):
            raise JobError("Training output directory must be empty")
        write_json(self.job.output / "resolved_config.json", {"train": self.params, "augment": self.augment})
        self.state("running")

    def state(self, status: str, error: dict | None = None) -> None:
        doc = {"schema_version": 1, "status": status, "epoch": self.epoch,
               "epochs": self.params["epochs"], "updated_at": utc_now()}
        if error:
            doc["error"] = error
        write_json(self.job.output / "state.json", doc)

    def epoch_end(self, epoch: int, metrics: dict) -> None:
        if epoch == self.epoch:  # Ultralytics post-fit evaluation can replay the last callback.
            return
        if epoch != self.epoch + 1 or epoch > self.params["epochs"]:
            raise JobError(f"Unexpected training epoch: {epoch}", 1)
        metrics = checked_metrics(metrics)
        if not {"train/loss", "val/loss"} <= metrics.keys():
            raise JobError("Training did not report both required losses", 1)
        with (self.job.output / "metrics.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"event": "epoch_end", "epoch": epoch, "metrics": metrics},
                                 allow_nan=False) + "\n")
        self.epoch, self.metrics = epoch, metrics
        if metrics["val/loss"] < self.best_loss:
            self.best_loss, self.best_epoch = metrics["val/loss"], epoch
        self.state("running")

    def finish(self, status: str, error: dict | None = None) -> None:
        if status == "succeeded" and (not self.epoch or self.checkpoint is None):
            raise JobError("Training ended without metrics and a checkpoint", 1)
        path = None
        if self.checkpoint is not None and self.checkpoint.is_file():
            path = inside(self.job.output, self.checkpoint, "checkpoint")
        result = {"schema_version": 1, "status": status, "checkpoint": path.as_posix() if path else None,
                  "checkpoint_sha256": sha256_file(path) if path else None, "best_epoch": self.best_epoch,
                  "epochs_completed": self.epoch, "metrics": self.metrics, "class_names": self.job.class_names,
                  "imgsz": self.params["imgsz"], "augment_applied": self.augment}
        if error:
            result["error"] = error
        validate(result, package_schema(self.job.package, "result"), "result")
        write_json(self.job.output / "result.json", result)
        self.state(status, error)

