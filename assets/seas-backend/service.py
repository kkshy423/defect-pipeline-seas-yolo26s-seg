"""Frozen-prefix SeaS generation service; never schedules jobs or changes a pipeline.

Preparation copies only explicitly confirmed real training support. Execution
requires an existing PBS GPU allocation and reuses old code/env/base assets read
only. Every event trains from the SD base; old supports/checkpoints/outputs are
not inputs. See README.md for the request and result contract.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

CATEGORIES = {"qiumian_fupai", "qiumian_xiepai", "di_mian_detection", "wa_yuan_detection"}
COMMIT = "4645d3bda982855388bfc46fd1ceebc66b48c3f7"
DEFAULT_REUSE_ROOT = "/gdata1/huangjd/pipeline_experiments/seas_fewshot_20260926"
SOURCE_HASHES = {
    "datasets/seas_dataset.py": "f9be31356c003a9bf50510eee144823b35a1e6a773d63ef2c1dfbc7412d9527e",
    "models/seas.py": "b22b27f89b8d63d110ea68078db997ad0332ac473486b4e5c6b8ec26beddd796",
    "models/seas_mask.py": "3e77a0b64fea993469abdedd180acdcac14f24419450daa4d80cdf2351299d89",
    "models/seas_infer.py": "870a55949bf457105269daf0abd0744b9f1350e08c5f811122d207cd91581d6a",
}
DEFAULT_CONFIG = {
    "min_ng": 5, "min_ok": 20, "max_ok": 60,
    "output_count": 40, "max_output_count": 40,
    "gen_steps": 800, "mask_steps": 800, "batch_size": 2,
    "threshold": 0.2, "inference_steps": 25, "guidance_scale": 8,
}
LABEL_SOURCES = {"human_confirmed", "explicit_ground_truth_review", "trusted_initialization_ok"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def integer(value, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def require_sha(value, name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{name} must be a lowercase SHA256")
    return value


def within(root: Path, path: Path) -> Path:
    path = path.resolve(strict=True)
    if root.resolve() not in path.parents:
        raise ValueError(f"Path escaped event directory: {path}")
    return path


def validate_roi(request: dict, verify_files: bool) -> dict | None:
    roi = request.get("roi")
    if request["category"] != "wa_yuan_detection":
        if roi is not None:
            raise ValueError("Only wa_yuan_detection has a configured ROI")
        return None
    if not isinstance(roi, dict):
        raise ValueError("wa_yuan_detection requires its frozen full-frame ROI")
    expected = {"convention": "white_is_selected", "fill_outside": 255, "coordinate_space": "full_frame"}
    if any(roi.get(key) != value for key, value in expected.items()):
        raise ValueError("Unsupported ROI convention, fill or coordinate space")
    path = Path(roi.get("path", ""))
    if not path.is_absolute():
        raise ValueError("ROI path must be absolute")
    require_sha(roi.get("sha256"), "ROI hash")
    if verify_files and digest(path.resolve(strict=True)) != roi["sha256"]:
        raise ValueError("Frozen ROI source hash changed")
    return copy.deepcopy(roi)


def roi_at(path: Path, size: tuple[int, int]):
    """Same grayscale threshold and traditional nearest-neighbor map as pipeline."""
    import cv2
    import numpy as np
    from PIL import Image
    with Image.open(path) as image:
        raw = np.asarray(image.convert("L"))
    if (raw.shape[1], raw.shape[0]) != tuple(size):
        raw = cv2.resize(raw, tuple(size), interpolation=cv2.INTER_NEAREST)
    selected = raw >= 128
    if not selected.any():
        raise ValueError("Inspection ROI is empty")
    return selected


def validate_request(request: dict, *, verify_files: bool = True) -> dict:
    """Validate declared snapshot provenance; the caller must supply true review evidence."""
    if request.get("schema_version") != 1 or request.get("category") not in CATEGORIES:
        raise ValueError("Expected schema_version=1 and one of the four configured categories")
    roi = validate_roi(request, verify_files)
    if not isinstance(request.get("event_id"), str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", request["event_id"]):
        raise ValueError("Invalid event_id")
    batch = integer(request.get("observed_batch"), "observed_batch")
    position = integer(request.get("observed_stream_position"), "observed_stream_position")
    integer(request.get("seed"), "seed")
    if request["seed"] >= 2**32:
        raise ValueError("seed must be below 2**32")
    if not isinstance(request.get("train_version"), str) or not request["train_version"]:
        raise ValueError("train_version is required")
    mode = request.get("mode", "formal")
    if mode not in {"formal", "smoke"}:
        raise ValueError("mode must be formal or smoke")
    forbidden = request.get("forbidden_image_sha256")
    if not isinstance(forbidden, list):
        raise ValueError("forbidden_image_sha256 is required, even when empty")
    forbidden = {require_sha(x, "forbidden image hash") for x in forbidden}
    config = copy.deepcopy(DEFAULT_CONFIG)
    if mode == "smoke":
        config.update(gen_steps=2, mask_steps=2, output_count=2, max_output_count=2)
    overrides = request.get("generation_config", {})
    if not isinstance(overrides, dict) or set(overrides) - set(config):
        raise ValueError("Unknown generation_config option")
    config.update(overrides)
    for field in ("min_ng", "min_ok", "max_ok", "output_count", "max_output_count",
                  "gen_steps", "mask_steps", "batch_size", "inference_steps"):
        integer(config[field], field, 1)
    if config["min_ng"] < 5 or config["min_ok"] < 20:
        raise ValueError("Protocol requires at least 5 NG and 20 true OK")
    if config["max_ok"] < config["min_ok"] or config["max_ok"] > 60:
        raise ValueError("max_ok must be between min_ok and 60")
    if config["batch_size"] != 2 or config["max_ok"] % 2:
        raise ValueError("Audited SeaS protocol requires batch_size=2 and an even max_ok")
    expected_steps, expected_pairs = (2, 2) if mode == "smoke" else (800, 40)
    if config["gen_steps"] != expected_steps or config["mask_steps"] != expected_steps:
        raise ValueError(f"{mode} events require exactly {expected_steps}+{expected_steps} fresh steps")
    if config["output_count"] != expected_pairs or config["max_output_count"] != expected_pairs:
        raise ValueError(f"{mode} events require exactly {expected_pairs} generated pairs")
    if config["output_count"] % 2:
        raise ValueError("output_count must be divisible by batch_size=2")
    if not isinstance(config["threshold"], (int, float)) or not 0 < config["threshold"] < 1:
        raise ValueError("threshold must be within (0,1)")
    if not isinstance(config["guidance_scale"], (int, float)) or not 0 < config["guidance_scale"] <= 20:
        raise ValueError("guidance_scale must be within (0,20]")
    ids, hashes = set(), set()
    normalized = {}
    for field, label in (("support_ng", "NG"), ("support_ok", "OK")):
        items = request.get(field)
        if not isinstance(items, list):
            raise ValueError(f"{field} must be a list")
        normalized[field] = []
        for source in items:
            if not isinstance(source, dict):
                raise ValueError(f"{field} items must be objects")
            row = copy.deepcopy(source)
            name = row.get("sample_id")
            if not isinstance(name, str) or not name or name in ids:
                raise ValueError("Missing or duplicate source sample_id")
            ids.add(name)
            if row.get("category") != request["category"] or row.get("coordinate_space") != "full_frame":
                raise ValueError(f"{name}: category/full-frame coordinate contract mismatch")
            if row.get("origin") != "real" or row.get("split") != "train" or row.get("label") != label:
                raise ValueError(f"{name}: only correctly labeled real train samples are support")
            if row.get("label_source") not in LABEL_SOURCES:
                raise ValueError(f"{name}: label source is unconfirmed or pseudo")
            if row["label_source"] == "trusted_initialization_ok" and label != "OK":
                raise ValueError(f"{name}: initialization trust applies only to OK")
            confirmed = integer(row.get("confirmed_review_batch"), name + " confirmation batch")
            observed = integer(row.get("observed_stream_position"), name + " observation position")
            if confirmed > batch or observed > position:
                raise ValueError(f"{name}: future information crosses frozen event boundary")
            if row["label_source"] == "trusted_initialization_ok" and (confirmed != 0 or observed != 0):
                raise ValueError(f"{name}: initialization OK must be available at batch/position zero")
            image_sha = require_sha(row.get("image_sha256"), name + " image hash")
            if image_sha in forbidden or image_sha in hashes:
                raise ValueError(f"{name}: forbidden/held-out or duplicate image hash")
            hashes.add(image_sha)
            for path_key in ("image", "mask") if label == "NG" else ("image",):
                path = Path(row.get(path_key, ""))
                if not path.is_absolute():
                    raise ValueError(f"{name}: {path_key} must be absolute")
                expected = require_sha(row.get(path_key + "_sha256"), name + " " + path_key + " hash")
                if verify_files:
                    path = path.resolve(strict=True)
                    if not path.is_file() or digest(path) != expected:
                        raise ValueError(f"{name}: source {path_key} hash changed")
                row[path_key] = str(path)
            if label == "NG" and row.get("mask_convention") not in {"white_defect", "black_defect"}:
                raise ValueError(f"{name}: explicit binary mask convention required")
            normalized[field].append(row)
        normalized[field].sort(key=lambda x: (x["observed_stream_position"], x["confirmed_review_batch"], x["sample_id"]))
    if len(normalized["support_ng"]) < config["min_ng"] or len(normalized["support_ok"]) < config["min_ok"]:
        raise ValueError("Insufficient confirmed training support for generation")
    selected_ok_count = min(len(normalized["support_ok"]), config["max_ok"])
    selected_ok_count -= selected_ok_count % 2
    if selected_ok_count < config["min_ok"]:
        raise ValueError("Too few true OK after making reference batch count even")
    normalized["available_ok_count"] = len(normalized["support_ok"])
    normalized["support_ok"] = normalized["support_ok"][:selected_ok_count]
    normalized["generation_config"] = config
    normalized["roi"] = roi
    return normalized


def prepare(request_path: Path, output: Path, reuse_root: Path) -> dict:
    from PIL import Image, ImageOps
    import cv2
    import numpy as np

    request_bytes = request_path.read_bytes()
    request = json.loads(request_bytes.decode("utf-8"))
    support = validate_request(request)
    output = output.resolve()
    reuse_root = reuse_root.resolve()
    if output == reuse_root or reuse_root in output.parents or output in reuse_root.parents:
        raise ValueError("Event output must be separate from the reusable old experiment")
    if any(x in str(output / "support/anomalies") for x in ("visa", "3d")):
        raise ValueError("SeaS path heuristics forbid lowercase 'visa' or '3d' in event path")
    if output.exists():
        raise ValueError("Event directory already exists; refusing overwrite/reuse")
    for row in support["support_ng"] + support["support_ok"]:
        for key in ("image", "mask") if row["label"] == "NG" else ("image",):
            p = Path(row[key]).resolve()
            if reuse_root in p.parents:
                raise ValueError("Old SeaS support/checkpoints/outputs cannot be event training inputs")
            if output in p.parents:
                raise ValueError("Source cannot be inside new event directory")
    output.mkdir(parents=True, exist_ok=False)
    (output / "request.json").write_bytes(request_bytes)
    records, excluded = [], []
    for name in ("support/anomalies/defect", "support/masks/defect", "support/normal", "support/originals"):
        (output / name).mkdir(parents=True)
    try:
        roi_copy, roi_size = None, None
        if support["roi"]:
            roi_copy = output / "support/roi.png"
            shutil.copyfile(support["roi"]["path"], roi_copy)
            if digest(roi_copy) != support["roi"]["sha256"]:
                raise ValueError("ROI changed while freezing")
            with Image.open(roi_copy) as raw:
                roi_size = raw.size
        for field, image_subdir in (("support_ng", "anomalies/defect"), ("support_ok", "normal")):
            effective_index = 0
            for index, row in enumerate(support[field]):
                row = copy.deepcopy(row)
                original_paths = {}
                for kind in ("image", "mask") if row["label"] == "NG" else ("image",):
                    source = Path(row[kind])
                    target = output / "support/originals" / f"{row['label']}_{index:04d}_{kind}{source.suffix.lower()}"
                    shutil.copyfile(source, target)
                    if digest(target) != row[kind + "_sha256"]:
                        raise ValueError(f"{row['sample_id']}: source changed while freezing")
                    original_paths[kind] = target
                with Image.open(original_paths["image"]) as raw:
                    if getattr(raw, "n_frames", 1) != 1:
                        raise ValueError("Multi-frame source unsupported")
                    image = raw.convert("RGB")
                original_size = image.size
                if not roi_copy and original_size[0] != original_size[1]:
                    raise ValueError(f"{row['sample_id']}: non-ROI cameras require square support; implicit cropping is forbidden")
                if roi_size and original_size[0] * roi_size[1] != original_size[1] * roi_size[0]:
                    raise ValueError(f"{row['sample_id']}: source aspect ratio is incompatible with full-frame ROI")
                pixels = np.asarray(image).copy()
                selected_roi = roi_at(roi_copy, original_size) if roi_copy else None
                if selected_roi is not None:
                    pixels[~selected_roi] = 255
                record = {"source": row, "frozen_original_image": str(original_paths["image"].relative_to(output)),
                          "original_size": list(original_size), "width": original_size[0], "height": original_size[1],
                          "geometry": {"coordinate_space": "full_frame", "transform": "whole_frame_warp" if roi_copy else "upstream_square_resize",
                                       "from_size": list(original_size), "to_size": [512, 512],
                                       "prepared_size": [512, 512] if roi_copy else list(original_size),
                                       "image_interpolation": "cv2.INTER_LINEAR" if roi_copy else "upstream_torchvision_BILINEAR",
                                       "mask_interpolation": "cv2.INTER_NEAREST" if roi_copy else "upstream_torchvision_BILINEAR",
                                       "crop": None, "outside_roi_fill": 255 if roi_copy else None}}
                if row["label"] == "NG":
                    with Image.open(original_paths["mask"]) as raw:
                        if raw.mode not in ("1", "L"):
                            raise ValueError(f"{row['sample_id']}: mask must be single-channel binary")
                        mask = raw.convert("L")
                    values = {i for i, count in enumerate(mask.histogram()) if count}
                    if not values.issubset({0, 255}) or mask.size != image.size:
                        raise ValueError(f"{row['sample_id']}: binary mask/image size mismatch")
                    if row["mask_convention"] == "black_defect":
                        mask = ImageOps.invert(mask)
                    if not 0 < mask.histogram()[255] < image.width * image.height:
                        raise ValueError(f"{row['sample_id']}: empty or full source defect mask")
                    target = np.asarray(mask) >= 128
                    record.update(frozen_original_mask=str(original_paths["mask"].relative_to(output)),
                                  source_defect_pixels=int(target.sum()), mask_convention="white_defect")
                    if selected_roi is not None:
                        target &= selected_roi
                    record["inside_roi_defect_pixels"] = int(target.sum())
                    if not target.any():
                        record["exclusion_reason"] = "source_defect_entirely_outside_roi"
                        excluded.append(record)
                        continue
                    if roi_copy:
                        target = cv2.resize(target.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
                        target &= roi_at(roi_copy, (512, 512))
                    if not target.any():
                        raise ValueError(f"{row['sample_id']}: defect vanished in explicit 512 full-frame warp")
                    mask_path = output / "support/masks/defect" / f"{effective_index:03d}_mask.png"
                    Image.fromarray(target.astype(np.uint8) * 255).save(mask_path)
                    record.update(mask=str(mask_path.relative_to(output)), mask_sha256=digest(mask_path),
                                  defect_pixels=int(target.sum()))
                if roi_copy:
                    pixels = cv2.resize(pixels, (512, 512), interpolation=cv2.INTER_LINEAR)
                    pixels[~roi_at(roi_copy, (512, 512))] = 255
                image_path = output / "support" / image_subdir / f"{effective_index:03d}.png"
                Image.fromarray(pixels).save(image_path)
                record.update(image=str(image_path.relative_to(output)), image_sha256=digest(image_path))
                records.append(record)
                effective_index += 1
        effective_ng = sum(r["source"]["label"] == "NG" for r in records)
        dump(output / "support_exclusions.json", {"excluded": excluded, "raw_ng": len(support["support_ng"]), "effective_ng": effective_ng})
        if effective_ng < support["generation_config"]["min_ng"]:
            raise ValueError("Too few effective NG after ROI filtering")
        support_counts = {"raw_ng": len(support["support_ng"]), "effective_ng": effective_ng,
                          "excluded_ng": len(excluded), "ok": len(support["support_ok"])}
        manifest = {"schema_version": 1, "status": "frozen", "event_id": request["event_id"],
                    "category": request["category"], "mode": request.get("mode", "formal"), "request_sha256": digest(output / "request.json"),
                    "observed_batch": request["observed_batch"], "observed_stream_position": request["observed_stream_position"],
                    "train_version": request["train_version"], "seed": request["seed"],
                    "selection": {"ng_count": effective_ng, "ok_count": len(support["support_ok"]),
                                  "available_ok_count": support["available_ok_count"],
                                  "ok_policy": "earliest confirmed positions then sample_id; cap and make even",
                                  "all_candidate_train_ng": True, "pseudo_ok_allowed": False},
                    "generation_config": support["generation_config"], "records": records, "excluded": excluded,
                    "roi": support["roi"], "roi_copy": str(roi_copy.relative_to(output)) if roi_copy else None,
                    "support_counts": support_counts,
                    "frozen_at_unix": time.time()}
        dump(output / "support_manifest.json", manifest)
        dump(output / "manifest.json", {"schema_version": 1, "status": "prepared", "event_id": request["event_id"],
             "mode": request.get("mode", "formal"), "request_sha256": digest(output / "request.json"), "support_manifest_sha256": digest(output / "support_manifest.json"),
             "items": [], "roi": support["roi"], "support_counts": support_counts, "approved_for_training": False})
        return manifest
    except BaseException as exc:
        dump(output / "manifest.json", {"schema_version": 1, "status": "preparation_failed", "error": str(exc),
                                       "approved_for_training": False, "items": []})
        raise


def verify_frozen(output: Path) -> tuple[dict, dict]:
    state = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if state.get("status") != "prepared":
        raise ValueError("Execution requires a fresh prepared event; completed/failed events cannot be reused")
    if digest(output / "request.json") != state["request_sha256"]:
        raise ValueError("Frozen request hash changed")
    if digest(output / "support_manifest.json") != state["support_manifest_sha256"]:
        raise ValueError("Frozen support manifest hash changed")
    request = json.loads((output / "request.json").read_text(encoding="utf-8"))
    checked = validate_request(request, verify_files=False)
    support = json.loads((output / "support_manifest.json").read_text(encoding="utf-8"))
    expected = checked["support_ng"] + checked["support_ok"]
    complete_records = support["records"] + support.get("excluded", [])
    if {r["source"]["sample_id"]: r["source"] for r in complete_records} != {r["sample_id"]: r for r in expected}:
        raise ValueError("Frozen source records differ from the validated request")
    if support["generation_config"] != checked["generation_config"]:
        raise ValueError("Frozen generation config differs from request")
    if support["mode"] != request.get("mode", "formal"):
        raise ValueError("Frozen mode differs from request")
    if support["category"] != request["category"] or support["roi"] != request.get("roi"):
        raise ValueError("Frozen category/ROI differs from request")
    if support["roi"] and digest(within(output, output / support["roi_copy"])) != support["roi"]["sha256"]:
        raise ValueError("Frozen ROI hash changed")
    for row in complete_records:
        for kind in ("image", "mask") if row["source"]["label"] == "NG" else ("image",):
            if kind in row and digest(within(output, output / row[kind])) != row[kind + "_sha256"]:
                raise ValueError("Frozen prepared file hash changed")
            original = within(output, output / row["frozen_original_" + kind])
            if digest(original) != row["source"][kind + "_sha256"]:
                raise ValueError("Frozen original file hash changed")
    return request, support


def check_runtime(root: Path) -> dict:
    source = (root / "vendor/SeaS").resolve(strict=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    if commit != COMMIT:
        raise ValueError("Reusable source commit changed")
    for relative, expected in SOURCE_HASHES.items():
        if digest(source / relative) != expected:
            raise ValueError("Reusable patched source changed: " + relative)
    changed = set(subprocess.check_output(["git", "diff", "HEAD", "--name-only"], cwd=source, text=True).splitlines())
    if changed - set(SOURCE_HASHES):
        raise ValueError("Unexpected modifications outside audited SeaS patches: " + str(sorted(changed)))
    source_files = {p.relative_to(source).as_posix(): digest(p) for p in sorted(source.rglob("*"))
                    if p.is_file() and ".git" not in p.relative_to(source).parts
                    and "__pycache__" not in p.parts and p.suffix in {".py", ".yaml", ".yml", ".json"}}
    asset_root = root / "assets/stable-diffusion-v1-4"
    asset_manifest_path = asset_root / "asset_manifest.json"
    assets = json.loads(asset_manifest_path.read_text(encoding="utf-8"))
    if assets.get("status") != "ready":
        raise ValueError("Reusable base assets are not ready")
    for row in assets["files"]:
        path = within(asset_root, asset_root / row["path"])
        if path.stat().st_size != row["size"] or digest(path) != row["sha256"]:
            raise ValueError("Base model asset integrity mismatch: " + row["path"])
    return {"source_commit": commit, "patched_source_sha256": SOURCE_HASHES, "source_files_sha256": source_files,
            "asset_manifest_sha256": digest(asset_manifest_path),
            "runtime_tool_sha256": {name: digest(root / "tools" / name) for name in
                                   ("seeded_entry.py", "patch_small_masks.py", "patch_seas.py", "audit_generated.py")},
            "base_model": str(asset_root), "reuse_root": str(root), "checkpoints_reused": False,
            "service_sha256": digest(Path(__file__))}


def write_config(root: Path, output: Path, support: dict) -> Path:
    import yaml
    config = yaml.safe_load((root / "vendor/SeaS/configs/seas.yaml").read_text(encoding="utf-8"))
    chosen = support["generation_config"]
    training, inference = config["training"], config["inference"]
    training["datasets"].update(resolution=512, num_normal_images=support["selection"]["ok_count"],
                                rotation=True, dataloader_num_workers=0)
    training["datasets"]["batch_size"].update(gen_train_batch_size=2, mask_train_batch_size=2)
    training["models"]["pretrained_model_name_or_path"] = str(root / "assets/stable-diffusion-v1-4")
    training["models"]["prompt"].update(normal_token_num=1, anomaly_token_num=4, initializer_token="defect")
    training.update(train_text_encoder=True, with_Ni_Alignment=True, mixed_precision="no", offset_noise=False)
    training["optimizer"].update(gen_learning_rate=4e-6, rmp_learning_rate=5e-4, encoder_learning_rate=4e-5,
                                  gradient_accumulation_steps=2, use_8bit_adam=True)
    inference["datasets"].update(batch_size=2, add_noise_step=1500)
    inference["models"].update(stable_diffusion_model_path=str(root / "assets/stable-diffusion-v1-4"),
                               num_inference_steps=chosen["inference_steps"], guidance_scale=chosen["guidance_scale"])
    inference.update(seed_start=support["seed"], threshold=chosen["threshold"], onlyfinal=True, gen_mask=True, device="cuda:0")
    path = output / "config.yaml"
    with path.open("x", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return path


def collect_items(output: Path, support: dict, audit: dict) -> list[dict]:
    """Mark structure only; no code path marks generated annotations human-approved."""
    errors = {}
    for error in audit["errors"]:
        errors.setdefault(error.get("pair"), []).append(error["code"])
    duplicate_later = {pair for group in audit["exact_pixel_duplicates"]["images"] for pair in group[1:]}
    ng = [r for r in support["records"] if r["source"]["label"] == "NG"]
    ok = [r for r in support["records"] if r["source"]["label"] == "OK"]
    result = []
    geometry = json.loads((output / "effective_manifest.json").read_text(encoding="utf-8")) if (output / "effective_manifest.json").is_file() else {}
    for index, row in enumerate(sorted(audit["items"], key=lambda r: r["pair"])):
        image = within(output, Path(row["image"]))
        mask = within(output, Path(row["mask"]))
        reasons = list(errors.get(row["pair"], [])) + list(errors.get(None, []))
        if row["pair"] in duplicate_later:
            reasons.append("exact_duplicate_generated_image")
        detail = geometry.get(row["pair"], {})
        if row.get("image_size_wh") != detail.get("effective_size", [512, 512]):
            reasons.append("unexpected_output_resolution")
        result.append({"sample_id": f"{support['event_id']}:{row['pair']}", "image": str(image), "mask": str(mask),
                       "image_sha256": digest(image), "mask_sha256": digest(mask), "label": "NG", "origin": "synthetic",
                       "mask_convention": "white_defect", "annotation_status": "unreviewed_experimental",
                       "selection_status": "rejected_structure" if reasons else "structurally_valid_unreviewed",
                       "selection_reasons": reasons, "approved_for_training": False,
                       "source_event_id": support["event_id"], "observed_batch": support["observed_batch"],
                       "category": support["category"], "coordinate_space": "full_frame", "roi": support.get("roi"),
                       "source_ng_sample_ids": [r["source"]["sample_id"] for r in ng],
                       "reference_ok_sample_id": ok[index % len(ok)]["source"]["sample_id"],
                       "seed": support["seed"] + index, "mask_probability_threshold": support["generation_config"]["threshold"],
                       "foreground_pixels": row.get("foreground_pixels"), "foreground_ratio": row.get("foreground_ratio"), **detail})
    return result


def project_outputs(output: Path, support: dict, *, source_output=None, allow_empty=False, candidate_offset=0) -> dict:
    """Keep raw 512 outputs, restore rectangular full frames, then apply fixed ROI."""
    import cv2
    import numpy as np
    from PIL import Image
    ok = [r for r in support["records"] if r["source"]["label"] == "OK"]
    images = sorted((output / "generated/image").glob("*.png"))
    expected = support["generation_config"]["output_count"]
    if len(images) != expected or len(list((output / "generated/mask").glob("*.png"))) != expected:
        raise ValueError("Unexpected raw pair count")
    (output / "effective/image").mkdir(parents=True, exist_ok=False)
    (output / "effective/mask").mkdir(parents=True, exist_ok=False)
    records = {}
    for index, image_path in enumerate(images):
        mask_path = output / "generated/mask" / image_path.name
        reference = ok[(candidate_offset + index) % len(ok)]
        original_size = reference["original_size"]
        # Square cameras retain native 512 generation; rectangular cameras undo the warp.
        size = tuple(original_size) if original_size[0] != original_size[1] else (512, 512)
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            if image.size != (512, 512) or mask.size != (512, 512) or mask.mode not in ("L", "1"):
                raise ValueError("SeaS raw output geometry/mask mode differs from 512 protocol")
            pixels = np.asarray(image.convert("RGB"))
            raw_mask = np.asarray(mask.convert("L"))
        if not np.isin(raw_mask, [0, 255]).all():
            raise ValueError("SeaS raw mask is not binary")
        pixels = cv2.resize(pixels, size, interpolation=cv2.INTER_LINEAR)
        restored_mask = cv2.resize(raw_mask, size, interpolation=cv2.INTER_NEAREST) >= 128
        target = restored_mask.copy()
        if support.get("roi"):
            roi_root = Path(source_output) if source_output else output
            selected = roi_at(within(roi_root, roi_root / support["roi_copy"]), size)
            target &= selected
            pixels[~selected] = 255
        image_out = output / "effective/image" / image_path.name
        mask_out = output / "effective/mask" / mask_path.name
        Image.fromarray(pixels).save(image_out)
        Image.fromarray(target.astype(np.uint8) * 255).save(mask_out)
        detail = {"raw_image": str(image_path), "raw_mask": str(mask_path),
                  "raw_image_sha256": digest(image_path), "raw_mask_sha256": digest(mask_path),
                  "raw_size": [512, 512], "original_size": original_size, "effective_size": list(size),
                  "raw_foreground_pixels": int((raw_mask >= 128).sum()),
                  "restored_foreground_pixels": int(restored_mask.sum()), "effective_foreground_pixels": int(target.sum()),
                  "removed_outside_roi_pixels": int((restored_mask & ~target).sum()),
                  "reference_ok_sample_id": reference["source"]["sample_id"],
                  "geometry": {"forward": reference["geometry"]["transform"], "inverse": "full_frame_resize_to_reference_original_size" if size != (512,512) else "square_full_frame_512",
                               "image_interpolation": "cv2.INTER_LINEAR", "mask_interpolation": "cv2.INTER_NEAREST", "crop": None}}
        records[image_path.stem] = detail
        dump(output / "effective_manifest.json", records)
        if not allow_empty and (not target.any() or target.all()):
            raise ValueError(f"{image_path.name}: empty/full effective mask after inverse geometry/ROI; no budget reduction allowed")
    return records


def run_prepared(output: Path, root: Path, recovery_source: Path | None = None) -> dict:
    output, root = output.resolve(strict=True), root.resolve(strict=True)
    if root == output or root in output.parents or output in root.parents:
        raise ValueError("Event must remain separate from old reusable experiment")
    job_id = os.environ.get("PBS_JOBID")
    if not job_id:
        job_id = os.environ.get("FACDET_SEAS_RUN_ID")
        output_root = os.environ.get("FACDET_SEAS_OUTPUT_ROOT")
        if (os.environ.get("FD_COMMAND") != "train" or not job_id or not output_root
                or not output.is_relative_to(Path(output_root).resolve())):
            raise RuntimeError("SeaS execution requires a PBS GPU job or a FAC-DET training workspace")
    request, support = verify_frozen(output)
    if (output/'recovery_request.json').is_file():
        binding=json.loads((output/'recovery_request.json').read_text())
        if recovery_source and Path(recovery_source).resolve()!=Path(binding['source']).resolve():
            raise ValueError('Prepared recovery source cannot change')
        recovery_source=Path(binding['source'])
        if digest(recovery_source/'manifest.json')!=binding['manifest_sha256']:
            raise ValueError('Prepared old recovery manifest changed')
    py = root / "env/bin/python"
    source = root / "vendor/SeaS"
    state = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    state.update(status="running", phase="runtime_preflight", started_at_unix=time.time(),
                 job_id=job_id, category=support["category"], observed_batch=support["observed_batch"],
                 observed_stream_position=support["observed_stream_position"], train_version=support["train_version"],
                 seed=support["seed"], commands=[], stages=[], items=[], approved_for_training=False)
    # Exclusive claim prevents two callers from executing the same prepared event.
    with (output / "execution_claim.json").open("x", encoding="utf-8") as handle:
        json.dump({"pid": os.getpid(), "job_id": job_id, "started_at": time.time()}, handle)
    dump(output / "manifest.json", state)
    env = os.environ.copy()
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               PYTHONPATH=str(source), PYTHONHASHSEED=str(support["seed"]), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               HF_HOME=str(output / "cache/huggingface"), TORCH_HOME=str(output / "cache/torch"))

    def execute(phase, command, allowed_codes=(0,)):
        state["phase"] = phase
        state["commands"].append(command)
        dump(output / "manifest.json", state)
        log = output / (phase + ".log")
        started = time.time()
        with log.open("x", encoding="utf-8") as handle:
            handle.write("COMMAND " + json.dumps(command) + "\n")
            handle.flush()
            process = subprocess.run(command, cwd=source, env=env, stdout=handle, stderr=subprocess.STDOUT)
        state["stages"].append({"phase": phase, "seconds": time.time()-started, "returncode": process.returncode,
                                "log": str(log), "log_sha256": digest(log)})
        dump(output / "manifest.json", state)
        if process.returncode not in allowed_codes:
            raise RuntimeError(f"{phase} failed: see {log}")
        if phase in ("generation", "mask") and re.search(r"(?:loss|mse)[^\n\r]{0,80}\b(?:nan|inf)\b", log.read_text(errors="replace"), re.I):
            raise RuntimeError(f"{phase} reported non-finite loss")

    try:
        execute("gpu_check", [str(py), "-c", "import torch,json; assert torch.cuda.is_available(), 'PBS CUDA required'; print(json.dumps({'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'memory':torch.cuda.get_device_properties(0).total_memory}))"])
        execute("environment", [str(py), "-c", "import importlib.metadata as m,json,sys; print(json.dumps({'python':sys.version,'packages':dict(sorted((d.metadata['Name'],d.version) for d in m.distributions()))}))"])
        state["runtime"] = check_runtime(root)
        outer_fix = True  # This new method version uses the guarded policy for every class.
        if outer_fix:
            from outer_runtime import create_runtime
            source, runtime_audit = create_runtime(source, output, support["category"])
            state["isolated_runtime"] = runtime_audit
            env["PYTHONPATH"] = str(source)
            env["SEAS_COVERAGE_AUDIT"] = str(output / "coverage_fallbacks.jsonl")
            env["SEAS_RUNTIME_IMPORT_AUDIT"] = str(output / "runtime_imports.jsonl")
        config = write_config(root, output, support)
        state["config_sha256"] = digest(config)
        state["generation_config"] = support["generation_config"]
        state["support_counts"] = support["support_counts"]
        state["roi"] = support["roi"]
        from recovery_policy import METHOD, MAX_ROUNDS, recovery_plan, copy_old_candidates, append_candidates
        state['method_version'] = METHOD
        plan = recovery_plan(recovery_source, output, request, support) if recovery_source else None
        if plan:
            dump(output/'recovery_plan.json',plan); state['recovery_plan_sha256']=digest(output/'recovery_plan.json')
            state['recovery']=plan
        state['candidate_policy']={'required':support['generation_config']['output_count'], 'max_rounds':MAX_ROUNDS,
                                   'round_size':support['generation_config']['output_count'],
                                   'max_candidates':MAX_ROUNDS*support['generation_config']['output_count'],
                                   'selection':'first structurally valid unique pairs in fixed candidate order',
                                   'threshold':support['generation_config']['threshold'], 'uses_test_metrics':False}
        dump(output / "manifest.json", state)
        data = output / "support"
        preflight_entry = ([str(py), str(Path(__file__).with_name("coverage_preflight.py")), "--reuse-root", str(root),
                           "--runtime", str(source)] if outer_fix else
                          [str(py), str(root / "tools/patch_small_masks.py"), "--preflight-only"])
        execute("mask_preflight", preflight_entry + [
                "--instance-data-dir", str(data / "anomalies"), "--mask-dir", str(data / "masks"),
                "--normal-data-dir", str(data / "normal"), "--expected-ng", str(support["selection"]["ng_count"]),
                "--expected-ok", str(support["selection"]["ok_count"]), "--audit-json", str(output / "mask_preflight.json")])
        entry = [str(py), str(source / "outer_entry.py") if outer_fix else str(root / "tools/seeded_entry.py"),
                 "--source-dir", str(source), "--seed", str(support["seed"])]
        common = ["--config", str(config), "--instance_data_dir", str(data / "anomalies"), "--mask_dir", str(data / "masks"),
                  "--normal_data_dir", str(data / "normal"), "--output_dir", str(output)]
        generation_steps = str(support["generation_config"]["gen_steps"])
        mask_steps = str(support["generation_config"]["mask_steps"])
        generator_path = Path(plan['generation_checkpoint']['path']) if plan else output/'generation-checkpoint'
        if not plan:
            execute("generation", entry + ["examples/SeaS_main.py"] + common + ["--gen_train_steps", generation_steps, "--checkpointing_steps", generation_steps])
        mask_path = output/'mask-checkpoint/rmp'
        if not plan or plan['mask_retrain']:
            execute("mask", entry + ["examples/SeaS_mask_main.py"] + common + ["--seas_trained_model_path", str(generator_path),
                    "--mask_train_steps", mask_steps, "--checkpointing_steps", mask_steps])
        else: mask_path = Path(plan['mask_checkpoint']['path'])/'rmp'
        expected = support["generation_config"]["output_count"]
        if support['seed']+MAX_ROUNDS*expected >= 2**32: raise ValueError('Seed budget exceeds uint32 range')
        ledger, pixel_hashes = [], set()
        ok = [r for r in support['records'] if r['source']['label']=='OK']
        for round_index in range(MAX_ROUNDS):
            import yaml
            from PIL import Image
            import numpy as np
            start=round_index*expected; batch=output/'candidates'/f'round_{round_index:02}'
            batch.mkdir(parents=True)
            references=batch/'normal'; references.mkdir()
            for index in range(len(ok)):
                shutil.copyfile(output/ok[(start+index)%len(ok)]['image'],references/f'{index:03}.png')
            round_config=yaml.safe_load(config.read_text()); round_config['inference']['seed_start']=support['seed']+start
            config_path=batch/'config.yaml'; config_path.write_text(yaml.safe_dump(round_config,sort_keys=False))
            if plan and not plan['mask_retrain'] and round_index==0:
                copied=copy_old_candidates(recovery_source,batch/'generated',expected)
                dump(batch/'reused_raw_manifest.json',{'files':copied,'old_inference_cost_in_recovery_plan':True})
            else:
                round_entry=list(entry); round_entry[round_entry.index('--seed')+1]=str(support['seed']+start)
                execute(f'inference_round_{round_index:02}',round_entry+['examples/SeaS_infer.py','--config',str(config_path),
                        '--ref_data_dir',str(references),'--gen_model_path',str(generator_path),'--rmp_model_path',str(mask_path),
                        '--prompt','a ob1 with sks1 sks2 sks3 sks4','--total_infer_num',str(expected),'--output_dir',str(batch/'generated')])
            project_outputs(batch,support,source_output=output,allow_empty=True,candidate_offset=start)
            execute(f'quality_audit_round_{round_index:02}',[str(py),str(root/'tools/audit_generated.py'),'--images-dir',str(batch/'effective/image'),
                    '--masks-dir',str(batch/'effective/mask'),'--output',str(batch/'quality_audit')],allowed_codes=(0,1))
            audit=json.loads((batch/'quality_audit/audit.json').read_text())
            if any(audit['counts'][key]!=expected for key in ('images','masks','paired_stems')): raise ValueError('Unexpected candidate count')
            batch_support=copy.deepcopy(support); batch_support['seed']+=start
            items=collect_items(batch,batch_support,audit)
            for item in items:
                if item.get('raw_foreground_pixels')==512*512:
                    item['selection_status']='rejected_structure'
                    item['selection_reasons'].append('full_raw_mask')
                with Image.open(item['image']) as image: array=np.asarray(image.convert('RGB'))
                item['_decoded_image_sha256']=hashlib.sha256(str(array.shape).encode()+b'\n'+array.tobytes()).hexdigest()
                item['candidate_round']=round_index; item['candidate_origin']='reused_old_raw' if plan and not plan['mask_retrain'] and round_index==0 else 'new_inference'
                item['round_global_seed']=support['seed']+start
                item['round_config_sha256']=digest(config_path)
            selected=append_candidates(ledger,items,start,pixel_hashes,expected)
            state['items']=selected; state['candidate_count']=len(ledger)
            dump(output/'candidate_manifest.json',{'method_version':METHOD,'policy':state['candidate_policy'],'items':ledger,
                                                   'selected_count':len(selected),'candidate_count':len(ledger)})
            dump(output/'manifest.json',state)
            if len(selected)==expected: break
        if len(state['items'])!=expected: raise ValueError(f'Fixed candidate budget exhausted before {expected} valid pairs; no empty mask accepted')
        state['candidate_selection_counts']={'generated_or_reused':len(ledger),'selected':len(state['items']),
                                             'rejected_structure':sum(r['selection_status']=='rejected_structure' for r in ledger),
                                             'valid_beyond_required_budget':sum(r['candidate_disposition']=='valid_beyond_required_budget' for r in ledger)}
        state['candidate_manifest_sha256']=digest(output/'candidate_manifest.json')
        state['quality_audit_sha256']=state['candidate_manifest_sha256']
        checkpoint_files = [p for directory in ("generation-checkpoint", "mask-checkpoint")
                            for p in sorted((output / directory).rglob("*")) if p.is_file()]
        if not mask_path.is_file() or (not checkpoint_files and not plan):
            raise ValueError("Training checkpoint missing")
        checkpoint_manifest = {str(p.relative_to(output)): digest(p) for p in checkpoint_files}
        dump(output / "checkpoint_manifest.json", checkpoint_manifest)
        state.update(status="completed", phase="complete", completed_at_unix=time.time(),
                     checkpoint_manifest_sha256=digest(output / "checkpoint_manifest.json"),
                     generated_count=len(state["items"]),
                     structurally_valid_count=sum(x["selection_status"] == "structurally_valid_unreviewed" for x in state["items"]),
                     annotation_status="unreviewed_experimental", approved_for_training=False)
        if outer_fix:
            fallback_path = output / "coverage_fallbacks.jsonl"
            events = [json.loads(line) for line in fallback_path.read_text().splitlines()] if fallback_path.exists() else []
            counts = {}
            for event in events:
                counts[event["stage"]] = counts.get(event["stage"], 0) + len(event["fallback_samples"])
            state["coverage_fallback_audit"] = {"path": str(fallback_path), "sha256": digest(fallback_path) if fallback_path.exists() else None,
                                               "counts_per_sample_occurrence": counts,
                                               "full_resolution_gt_modified": False, "rmp_coarse_supervision_changed": True}
            state["runtime_import_audit_sha256"] = digest(output / "runtime_imports.jsonl")
    except BaseException as exc:
        state.update(status="failed", error=str(exc), failed_at_unix=time.time())
        raise
    finally:
        state["elapsed_seconds"] = time.time() - state["started_at_unix"]
        state["cost"] = {"elapsed_gpu_allocation_hours": state["elapsed_seconds"] / 3600,
                         "currency_amount": None, "note": "Elapsed allocated wall time; not measured GPU utilization or a billed price"}
        dump(output / "manifest.json", state)
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, help="New event's frozen-prefix request JSON")
    parser.add_argument("--output", type=Path, required=True, help="New, unique event directory")
    parser.add_argument("--reuse-root", type=Path, default=Path(DEFAULT_REUSE_ROOT))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--run-prepared", action="store_true")
    parser.add_argument("--recover-from",type=Path,help="Immutable failed event with exactly matching request and successful training stages")
    args = parser.parse_args()
    if args.prepare_only and args.run_prepared:
        parser.error("Choose preparation or execution")
    if args.run_prepared:
        if args.request:
            parser.error("Prepared execution uses only the already frozen request")
    elif not args.request:
        parser.error("--request is required for a new event")
    else:
        prepare(args.request.resolve(strict=True), args.output, args.reuse_root)
        if args.recover_from:
            prior=args.recover_from.resolve(strict=True)
            dump(args.output/'recovery_request.json',{'source':str(prior),'manifest_sha256':digest(prior/'manifest.json')})
    if not args.prepare_only:
        run_prepared(args.output, args.reuse_root,args.recover_from)
    print(json.dumps({"manifest": str((args.output / "manifest.json").resolve()),
                      "status": json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))["status"]}))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
