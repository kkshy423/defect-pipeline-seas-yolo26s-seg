"""Instance-segmentation train/evaluate/calibrate/predict commands for FAC-DET."""
from __future__ import annotations

import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from contract_io import JobError, require_file, write_json


def check_runtime(package: Path) -> dict:
    import torch
    import ultralytics
    from seas_event import seas_runtime_env

    python = package / "assets" / "seas-reuse" / "env" / "bin" / "python"
    require_file(python, "SeaS Python")
    check = subprocess.run([str(python), "-c", "import torch, cv2, accelerate, transformers, bitsandbytes"],
                           env=seas_runtime_env(package), timeout=30, capture_output=True, text=True)
    if check.returncode:
        raise RuntimeError("SeaS runtime import failed: " + check.stderr[-800:])
    return {"cuda": torch.cuda.is_available(), "torch": torch.__version__,
            "ultralytics": ultralytics.__version__}


def binary_mask(sample, root: Path) -> Path:
    import cv2
    import numpy as np
    from PIL import Image

    require_file(sample.mask, "dataset mask")
    with Image.open(sample.mask) as source:
        values = np.asarray(source)
    with Image.open(sample.image) as image:
        width, height = image.size
    if values.shape != (height, width) or not np.isin(values, [0, 1, 255]).all():
        raise JobError(f"{sample.id}: expected a class-ID PNG matching the image size", 3)
    if (values == 255).any():
        raise JobError(f"{sample.id}: YOLO polygon labels cannot represent class-ID ignore pixels (255)", 3)
    positive = values == 1
    if bool(positive.any()) != (sample.label == "NG"):
        raise JobError(f"{sample.id}: image label and class-ID mask disagree", 3)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{sample.id}.png"
    ok, encoded = cv2.imencode(".png", positive.astype(np.uint8) * 255)
    if not ok:
        raise JobError(f"{sample.id}: failed to encode the training mask", 3)
    target.write_bytes(encoded.tobytes())
    return target


def write_dataset(root: Path, rows: list[tuple[str, str, Path, Path]], class_name: str,
                  evaluation_only: bool = False) -> Path:
    import cv2
    import yaml
    from detected_pipeline.roi import read_image
    from detected_pipeline.training.seg_lifecycle import polygons

    for split, name, image, mask in rows:
        images, labels = root / "images" / split, root / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        destination = images / f"{name}{image.suffix.lower()}"
        # Keep the image encoding. YOLO only writes label caches in this working copy.
        shutil.copyfile(image, destination)
        lines = polygons(read_image(mask, cv2.IMREAD_GRAYSCALE) > 0)
        (labels / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    yml = root / "data.yaml"
    train, val = ("images/test", "images/test") if evaluation_only else ("images/train", "images/val")
    yml.write_text(yaml.safe_dump({"path": str(root), "train": train, "val": val, "names": {0: class_name}}),
                   encoding="utf-8")
    return yml


def torch_device(device: str):
    import torch

    if device == "cpu":
        return device
    index = int(device.split(":")[1])
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise JobError(f"Device {device} is unavailable", 4)
    return index


def prepare_local_fonts() -> None:
    # Ultralytics checks these font aliases even with plots disabled.
    import os
    from matplotlib import get_data_path

    directory = Path(os.environ["YOLO_CONFIG_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    font = Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
    for alias in ("Arial.ttf", "Arial.Unicode.ttf"):
        if not (directory / alias).exists():
            shutil.copyfile(font, directory / alias)


def transform_options(run) -> dict:
    augment = run.augment
    scale = augment.get("scale", {"min": 1.0, "max": 1.0})
    gain = 1.0 - scale["min"]
    if not math.isclose(gain, scale["max"] - 1.0, abs_tol=1e-9):
        raise JobError("YOLO scale requires min and max symmetric about 1")
    return {"degrees": 0.0, "translate": 0.0, "shear": 0.0, "perspective": 0.0, "flipud": 0.0,
            "fliplr": augment.get("hflip", {}).get("p", 0.0),
            "scale": gain,
            "hsv_h": augment.get("hsv", {}).get("h", 0.0),
            "hsv_s": augment.get("hsv", {}).get("s", 0.0),
            "hsv_v": augment.get("hsv", {}).get("v", 0.0),
            "mixup": 0.0, "cutmix": 0.0,
            "lr0": run.params["lr0"], "optimizer": run.params["optimizer"]}


def train(job, run) -> Path:
    from detected_pipeline.training.runner import run_yolo_seg_training
    from detected_pipeline.util import sha256_file
    from seas_event import generate

    prepare_local_fonts()
    device = torch_device(job.device)
    manifest, samples = job.dataset({"train", "val"})
    train = [row for row in samples if row.split == "train"]
    val = [row for row in samples if row.split == "val"]
    if not any(row.label == "NG" for row in train):
        raise JobError("YOLO training needs a train image with a defect annotation", 3)
    model = job.spec.get("model") or {}
    if model.get("from_scratch"):
        raise JobError("This adapter trains from bundled YOLO26s-seg weights or an init checkpoint", 5)
    if model.get("init_checkpoint"):
        weights = job.input_file(model["init_checkpoint"], "init checkpoint")
    else:
        weights = require_file(job.package / "assets/models/yolo26s-seg.pt", "YOLO base weights")
    masks = {row.id: binary_mask(row, job.output / "normalized_masks") for row in samples}
    selected, generation = generate(job, run, manifest, train, val, masks)
    rows = [(row.split, row.id, row.image, masks[row.id]) for row in samples]
    record = [{"id": row.id, "split": row.split, "label": row.label,
               "origin": "real", "image_sha256": sha256_file(row.image)}
              for row in samples]
    for index, item in enumerate(selected, start=1):
        name = f"facdet-synthetic-{index:04d}"
        if name in masks:
            raise JobError("A real sample uses a generated sample ID", 3)
        rows.append(("train", name, Path(item["image"]), Path(item["mask"])))
        record.append({"id": name, "split": "train", "label": "NG", "origin": "synthetic_ng",
                       "image_sha256": item["image_sha256"], "mask_sha256": item["mask_sha256"]})
    yml = write_dataset(job.output / "yolo_dataset", rows, job.class_names["1"])
    write_json(job.output / "training_manifest.json",
               {"dataset_id": manifest["dataset_id"], "generation": generation, "items": record})

    def epoch_end(trainer):
        epoch = trainer.epoch + 1
        if epoch <= run.epoch or run.epoch == run.params["epochs"]:
            # The framework calls this again after the final model-only evaluation.
            return
        train_losses = trainer.label_loss_items(trainer.tloss, prefix="train")
        val_losses = {key: value for key, value in trainer.metrics.items()
                      if re.fullmatch(r"val/[^/]+_loss", key)}
        if not train_losses or not val_losses:
            raise JobError("Ultralytics did not provide train/val loss components", 1)
        metrics = {"train/loss": sum(float(value) for value in train_losses.values()),
                   "val/loss": sum(float(value) for value in val_losses.values())}
        for source, target in (("metrics/mAP50(M)", "mAP50"), ("metrics/mAP50-95(M)", "mAP50-95")):
            if source in trainer.metrics:
                metrics[target] = trainer.metrics[source]
        if Path(trainer.last).is_file():
            run.checkpoint = Path(trainer.last)
        run.epoch_end(epoch, metrics)

    params = run.params
    mosaic = run.augment.get("mosaic", {}).get("p", 0.0)
    settings = dict(params, base_checkpoint=str(weights), device=device, amp=False,
                    patience=0, mosaic=mosaic, copy_paste=params["copy_paste"])
    return run_yolo_seg_training(yml, job.output / "fit", settings,
                                 on_epoch_end=epoch_end, training_options=transform_options(run))


def detector_for(job):
    from detected_pipeline.plugins.yolo_supervised import YoloSegDetector

    prepare_local_fonts()
    checkpoint = job.input_file(job.spec.get("checkpoint"), "checkpoint")
    detector = YoloSegDetector(checkpoint, {"device": torch_device(job.device)})
    size = detector.model.overrides.get("imgsz", 640)
    if isinstance(size, (list, tuple)):
        size = size[0]
    detector.imgsz = int(size)
    return detector


def evaluate(job) -> None:
    _, rows = job.dataset({"test"})
    detector = detector_for(job)
    if not any(row.label == "NG" for row in rows):
        scores = [detector.score(row.image) for row in rows]
        job.evaluation(len(rows), {"score/mean": sum(scores) / len(scores)})
        return
    masks = {row.id: binary_mask(row, job.output / "normalized_masks") for row in rows}
    cases = [("test", row.id, row.image, masks[row.id]) for row in rows]
    yml = write_dataset(job.output / "yolo_evaluation", cases, job.class_names["1"], evaluation_only=True)
    result = detector.model.val(data=str(yml), split="val", imgsz=detector.imgsz, batch=1,
                                workers=0, plots=False, device=detector.device,
                                project=str(job.output), name="validation", verbose=False)
    metrics = {"mAP50": result.seg.map50, "mAP50-95": result.seg.map,
               "precision": result.seg.mp, "recall": result.seg.mr}
    job.evaluation(len(rows), metrics)


def calibrate(job) -> None:
    from detected_pipeline.training.seg_lifecycle import calibrate_seg
    from seas_event import CATEGORY

    _, rows = job.dataset({"calibration"})
    if len({row.label for row in rows}) != 2:
        raise JobError("Calibration needs both OK and NG", 3)
    detector = detector_for(job)
    items = [(row.image, binary_mask(row, job.output / "normalized_masks") if row.label == "NG" else None)
             for row in rows]
    result = calibrate_seg(detector, items, {"target_recall": 0.95, "max_fpr": 0.2}, CATEGORY)
    job.thresholds(len(rows), detector.imgsz,
                   {"image": result["image_threshold"], "pixel": result["mask_conf_threshold"]})


def predict(job) -> None:
    import cv2
    import numpy as np
    from detected_pipeline.roi import read_image

    detector = detector_for(job)
    thresholds = job.threshold_values(detector.imgsz)
    if not {"image", "pixel"} <= thresholds.keys():
        raise JobError("YOLO prediction requires calibrated image and mask confidence thresholds", 3)
    records = []
    for row, path in job.prediction_inputs():
        try:
            start = time.perf_counter()
            score, confidence, _, masks = detector.infer(read_image(path))
            is_ng = score >= thresholds["image"]
            objects = []
            if is_ng:
                for mask, conf in zip(masks, confidence):
                    if conf < thresholds["pixel"]:
                        continue
                    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                                  cv2.CHAIN_APPROX_SIMPLE)
                    for contour in contours:
                        points = contour.reshape(-1, 2).tolist()
                        if len(points) >= 3:
                            objects.append({"class_id": 1, "label": job.class_names["1"],
                                            "confidence": float(conf), "geometry_type": "polygon",
                                            "geometry": {"points": points}})
            records.append({"image": row["id"], "decision": "ng" if is_ng else "ok",
                            "processing_ms": (time.perf_counter() - start) * 1000,
                            "score": score, "objects": objects})
        except (OSError, ValueError, cv2.error) as error:
            print(f"{row['id']}: {error}", file=sys.stderr)
    if not records:
        raise JobError("No valid images were predicted", 3)
    job.predictions(records)

