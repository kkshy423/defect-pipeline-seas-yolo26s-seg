"""Run one bounded SeaS event against a frozen FAC-DET training snapshot."""
from __future__ import annotations

import json
import os
import signal
import subprocess
from pathlib import Path

from contract_io import JobError, write_json
from detected_pipeline.augmentation.bounded import coverage, pixel_digest, quota, select_by_area
from detected_pipeline.augmentation.seas_contract import validate_generated
from detected_pipeline.util import sha256_file

CATEGORY = "di_mian_detection"
POLICY = {"min_real_train_ng": 20, "min_true_ok": 20, "max_support_ng": 40, "max_support_ok": 60,
          "max_train_synthetic": 20, "max_synthetic_per_real_ng": 0.10, "max_synthetic_fraction": 0.03,
          "max_positive_fraction_increase": 0.02, "area_match_factor": 2.0}


def seas_runtime_env(package: Path) -> dict:
    env = dict(os.environ)
    runtime = package / "assets/seas-reuse/env/lib"
    libraries = sorted(runtime.glob("python*/site-packages/nvidia/*/lib"))
    if libraries:
        previous = [env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []
        env["LD_LIBRARY_PATH"] = os.pathsep.join([str(path) for path in libraries] + previous)
    return env


def run_backend(job, request_path: Path, event: Path) -> None:
    package = job.package
    reuse = package / "assets" / "seas-reuse"
    python = package / "assets" / "seas-reuse" / "env" / "bin" / "python"
    service = package / "assets" / "seas-backend" / "service.py"
    if not python.is_file() or not service.is_file():
        raise JobError("SeaS runtime or backend is missing from the image", 3)
    env = dict(seas_runtime_env(package), FD_COMMAND="train", FACDET_SEAS_RUN_ID=job.spec["run_id"],
               FACDET_SEAS_OUTPUT_ROOT=str(job.output))
    command = [str(python), str(service), "--request", str(request_path), "--output", str(event),
               "--reuse-root", str(reuse)]
    with (event.parent / "seas.log").open("x", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=os.name == "posix")
        try:
            code = process.wait()
        except BaseException:
            if os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            process.wait(timeout=5)
            raise
    if code != 0:
        raise JobError(f"SeaS generation failed (exit {code}). See augmentation/seas.log", 1)


def generate(job, run, manifest: dict, train: list, val: list, masks: dict[str, Path]) -> tuple[list, dict]:
    import numpy as np

    mode = run.params["seas_mode"]
    if mode == "disabled":
        return [], {"enabled": False, "selected_count": 0}
    if not run.params["seas_reviewed_snapshot"]:
        raise JobError("SeaS requires a confirmed snapshot of reviewed, real train images")
    if not job.device.startswith("cuda:"):
        raise JobError("SeaS generation requires a CUDA device", 4)
    heldout = {sha256_file(row.image) for row in val}
    # The train mount cannot read calib/test images. Use their published hashes when present.
    heldout.update(row["image_sha256"] for row in manifest["samples"]
                   if row["split"] in {"calibration", "test"} and row.get("image_sha256"))
    heldout_pixels = {pixel_digest(row.image) for row in val}
    unique, train_pixels = {}, set()
    for row in train:
        digest, pixels = sha256_file(row.image), pixel_digest(row.image)
        if digest in heldout or pixels in heldout_pixels:
            raise JobError("The training snapshot has an image duplicated in a held-out split", 3)
        if pixels not in train_pixels:
            unique[digest] = row
            train_pixels.add(pixels)
    normals = sorted((digest, row) for digest, row in unique.items() if row.label == "OK")
    defects = sorted((coverage(row.image, masks[row.id], None), digest, row)
                     for digest, row in unique.items() if row.label == "NG")
    defects = [item for item in defects if item[0] > 0]
    if len(defects) < POLICY["min_real_train_ng"] or len(normals) < POLICY["min_true_ok"]:
        raise JobError("SeaS requires at least 20 unique train NG with masks and 20 unique real train OK", 3)
    budget = quota(len(defects), len(normals), POLICY)
    if not budget:
        raise JobError("The bounded SeaS quota is zero for this snapshot", 3)
    indices = np.linspace(0, len(defects) - 1, min(len(defects), POLICY["max_support_ng"]), dtype=int)
    support_ng = [(defects[index][1], defects[index][2]) for index in indices]
    support_ok = normals[:POLICY["max_support_ok"]]
    support_ok = support_ok[:len(support_ok) // 2 * 2]
    order = {row.id: index for index, row in enumerate(train, start=1)}

    def support_row(pair):
        digest, row = pair
        record = {"sample_id": row.id, "category": CATEGORY, "coordinate_space": "full_frame",
                  "image": str(row.image), "image_sha256": digest, "origin": "real", "split": "train",
                  "label": row.label, "label_source": "human_confirmed", "confirmed_review_batch": 0,
                  "observed_stream_position": order[row.id]}
        if row.label == "NG":
            mask = masks[row.id]
            record.update(mask=str(mask), mask_sha256=sha256_file(mask), mask_convention="white_defect")
        return record

    event_root = job.output / "augmentation"
    request_path = event_root / "request.json"
    event = event_root / "event001"
    request = {"schema_version": 1, "mode": mode, "category": CATEGORY, "event_id": "event001",
               "observed_batch": 0, "observed_stream_position": len(train),
               "train_version": manifest["dataset_id"], "seed": run.params["seed"],
               "generation_config": {}, "forbidden_image_sha256": sorted(heldout),
               "support_ng": [support_row(pair) for pair in support_ng],
               "support_ok": [support_row(pair) for pair in support_ok]}
    # Batch zero here denotes a frozen, operator-confirmed snapshot, not a live review event.
    write_json(request_path, request)
    run_backend(job, request_path, event)

    result, items = validate_generated(event / "manifest.json", request_path,
                                       heldout | set(unique), allow_unreviewed=True)
    cap, pairs = (120, 40) if mode == "formal" else (6, 2)
    if result.get("candidate_count", 0) > cap or len(result.get("items", [])) != pairs:
        raise JobError("SeaS backend returned an unexpected generation budget", 1)
    seen = set(train_pixels) | heldout_pixels
    filtered = []
    for item in items:
        pixel = pixel_digest(item["image"])
        if pixel not in seen:
            seen.add(pixel)
            filtered.append(item)
    chosen = select_by_area(filtered, [area for area, _, _ in defects], budget,
                            POLICY["area_match_factor"], None)
    summary = {"enabled": True, "mode": mode, "dataset_id": manifest["dataset_id"], "quota": budget,
               "actual_candidates": len(items), "selected_count": len(chosen),
               "selected": [{key: row[key] for key in ("image_sha256", "mask_sha256",
                                                       "area_fraction", "target_area_fraction")} for row in chosen],
               "reason": "selected" if chosen else "no candidate passed the quality/area gate",
               "mask_review_status": "synthetic_pseudo_mask",
               "heldout_hashes_available": len(heldout)}
    write_json(event_root / "selection.json", summary)
    return chosen, summary

