#!/usr/bin/env python3
"""Read-only audit of SeaS image/mask exports; never certifies mask correctness.

Official schema: output/image/000.png paired with output/mask/000.png.
SeaS thresholds RMP probabilities before export: saved masks must be 0/255,
with white denoting anomaly. A PNG pair is generated supervision, not truth.
Requires Python 3.9+, Pillow and numpy. Exit 0: structure passed; 1: audit
failed; 2: invalid invocation. The output directory must not already exist.
"""

import argparse
import hashlib
import html
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SOURCE = "https://github.com/HUST-SLOW/SeaS/blob/main/models/seas_infer.py"


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pixel_hash(array):
    digest = hashlib.sha256(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def collect(directory, errors, label):
    result = {}
    files = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    for path in files:
        key = path.relative_to(directory).with_suffix("").as_posix()
        if key in result:
            errors.append({"code": "ambiguous_stem", "kind": label, "pair": key,
                           "files": [str(result[key]), str(path)]})
        else:
            result[key] = path
    return result, len(files)


def preview(image, foreground, output):
    mask = Image.fromarray(foreground.astype(np.uint8) * 255).convert("RGB")
    image_array = np.asarray(image).copy()
    image_array[foreground] = (0.55 * image_array[foreground] + 0.45 * np.array([255, 40, 40])).astype(np.uint8)
    panels = [image, mask, Image.fromarray(image_array)]
    sheet = Image.new("RGB", (768, 280), "#ededed")
    draw = ImageDraw.Draw(sheet)
    for index, (panel, title) in enumerate(zip(panels, ["Generated image", "Generated mask", "Overlay (not ground truth)"])):
        panel = panel.copy()
        panel.thumbnail((256, 256), Image.Resampling.NEAREST if index == 1 else Image.Resampling.LANCZOS)
        sheet.paste(panel, (index * 256 + (256 - panel.width) // 2, 24 + (256 - panel.height) // 2))
        draw.text((index * 256 + 5, 5), title, fill="black")
    sheet.save(output)


def run(args):
    image_dir, mask_dir, output = [Path(p).resolve() for p in (args.images_dir, args.masks_dir, args.output)]
    for directory in (image_dir, mask_dir):
        if not directory.is_dir():
            raise ValueError("Input directory does not exist: " + str(directory))
        if output == directory or directory in output.parents or output in directory.parents:
            raise ValueError("Output must be separate from input directories")
    if image_dir == mask_dir:
        raise ValueError("Images and masks must use different directories")
    if output.exists():
        raise ValueError("Output already exists; choose a new directory: " + str(output))
    if args.max_previews < 0:
        raise ValueError("--max-previews must be nonnegative")
    if not 0 < args.large_area_ratio <= 1:
        raise ValueError("--large-area-ratio must be in (0, 1]")
    output.mkdir(parents=True, exist_ok=False)
    (output / "previews").mkdir()
    errors, warnings, items = [], [], []
    images, image_count = collect(image_dir, errors, "image")
    masks, mask_count = collect(mask_dir, errors, "mask")
    if not images:
        errors.append({"code": "no_images"})
    for key in sorted(images.keys() - masks.keys()):
        errors.append({"code": "missing_mask", "pair": key})
    for key in sorted(masks.keys() - images.keys()):
        errors.append({"code": "orphan_mask", "pair": key})
    duplicate_images, duplicate_masks = defaultdict(list), defaultdict(list)
    rendered = 0
    for key in sorted(images.keys() & masks.keys()):
        item = {"pair": key, "image": str(images[key]), "mask": str(masks[key]),
                "manual_review": {"status": "unreviewed", "defect_realistic": None,
                                  "mask_aligned": None, "background_preserved": None,
                                  "acceptable_for_training": None, "notes": ""}}
        items.append(item)
        try:
            with Image.open(images[key]) as source:
                if getattr(source, "n_frames", 1) != 1:
                    raise ValueError("Multi-frame images are unsupported")
                rgb = source.convert("RGB")
            with Image.open(masks[key]) as source:
                if getattr(source, "n_frames", 1) != 1:
                    raise ValueError("Multi-frame masks are unsupported")
                # Preserve actual pixel values; do not silently convert a gray/color mask.
                raw = np.asarray(source).copy()
                item["mask_mode"] = source.mode
                mask_size = source.size
                if source.mode == "P":
                    raw = np.asarray(source.convert("RGB"))
            item["image_size_wh"], item["mask_size_wh"] = list(rgb.size), list(mask_size)
            item["image_file_sha256"] = file_hash(images[key])
            item["mask_file_sha256"] = file_hash(masks[key])
            image_digest = pixel_hash(np.asarray(rgb))
            item["image_pixel_sha256"] = image_digest
            duplicate_images[image_digest].append(key)
            if rgb.size != mask_size:
                errors.append({"code": "size_mismatch", "pair": key,
                               "image_size_wh": list(rgb.size), "mask_size_wh": list(mask_size)})
                continue
            if raw.ndim == 3:
                if raw.shape[2] not in (3, 4) or not np.all(raw[..., :3] == raw[..., :1]):
                    errors.append({"code": "color_mask", "pair": key})
                    continue
                if raw.shape[2] == 4 and not np.all(raw[..., 3] == 255):
                    errors.append({"code": "transparent_mask", "pair": key})
                    continue
                raw = raw[..., 0]
            if raw.ndim != 2:
                errors.append({"code": "invalid_mask_dimensions", "pair": key})
                continue
            # Pillow mode 1 stores bool values but represents the same black/white protocol.
            if raw.dtype == np.bool_:
                raw = raw.astype(np.uint8) * 255
            values = np.unique(raw)
            item["mask_value_count"] = len(values)
            item["mask_values_first_16"] = values[:16].tolist()
            if not np.all(np.isin(values, [0, 255])):
                errors.append({"code": "nonbinary_mask", "pair": key,
                               "values_first_16": values[:16].tolist()})
                continue
            foreground = raw >= 128
            area = int(foreground.sum())
            ratio = area / foreground.size
            item["foreground_pixels"], item["foreground_ratio"] = area, ratio
            edges = {"top": bool(foreground[0].any()), "bottom": bool(foreground[-1].any()),
                     "left": bool(foreground[:, 0].any()), "right": bool(foreground[:, -1].any())}
            item["touching_edges"] = [edge for edge, touched in edges.items() if touched]
            item["mask_pixel_sha256"] = pixel_hash(raw.astype(np.uint8))
            duplicate_masks[item["mask_pixel_sha256"]].append(key)
            if area == 0:
                errors.append({"code": "empty_mask", "pair": key})
            elif area == foreground.size:
                errors.append({"code": "full_mask", "pair": key})
            elif ratio >= args.large_area_ratio:
                warnings.append({"code": "large_mask", "pair": key, "foreground_ratio": ratio})
            if item["touching_edges"]:
                warnings.append({"code": "boundary_contact", "pair": key, "edges": item["touching_edges"]})
            if area:
                yy, xx = np.nonzero(foreground)
                item["mask_bbox_xyxy_exclusive"] = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
            if rendered < args.max_previews:
                filename = "previews/{:05d}.png".format(rendered)
                preview(rgb, foreground, output / filename)
                item["preview"] = filename
                rendered += 1
        except Exception as exc:
            errors.append({"code": "read_or_preview_error", "pair": key, "message": str(exc)})
    duplicate_groups = {}
    for name, groups in (("images", duplicate_images), ("masks", duplicate_masks)):
        duplicate_groups[name] = [pairs for pairs in groups.values() if len(pairs) > 1]
        for pairs in duplicate_groups[name]:
            warnings.append({"code": "duplicate_" + name, "pairs": pairs})
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "structural_status": "failed" if errors else "passed",
        "semantic_quality_status": "unreviewed", "approved_for_training": False,
        "caution": "These are generated masks, not verified pixel ground truth. A structural pass is not a quality pass.",
        "images_dir": str(image_dir), "masks_dir": str(mask_dir),
        "protocol": {"pairing": "relative filename stem", "mask_values": [0, 255],
                     "foreground": "white, value >= 128", "source": SOURCE,
                     "rmp_probability_threshold": "Set upstream (SeaS default 0.2); cannot be recovered from saved binary masks."},
        "counts": {"images": image_count, "masks": mask_count, "paired_stems": len(items),
                   "errors": len(errors), "warnings": len(warnings), "previews": rendered},
        "errors": errors, "warnings": warnings, "exact_pixel_duplicates": duplicate_groups, "items": items,
    }
    (output / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    escaped = lambda value: html.escape(str(value), quote=True)
    cards = []
    for item in items:
        image_tag = '<img loading="lazy" src="{}" alt="image, generated mask and overlay">'.format(item["preview"]) if "preview" in item else "<p>No preview (invalid pair or preview limit).</p>"
        cards.append('<article><h2>{}</h2>{}<p>Mask area: {} · Manual review: unreviewed</p></article>'.format(
            escaped(item["pair"]), image_tag, "{:.3%}".format(item["foreground_ratio"]) if "foreground_ratio" in item else "unavailable"))
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><title>SeaS generated-pair audit</title>
<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 16px;background:#fafafa}article{background:white;padding:16px;margin:16px 0;border:1px solid #ddd}img{max-width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere}.notice{padding:16px;background:#fff1ca}h2{font-size:18px}</style>
<h1>SeaS generated-pair audit</h1><p class="notice">Generated masks are NOT verified ground truth. Every pair remains unreviewed; structure checks do not approve training use.</p>
<p>Structural status: <b>STATUS</b>. See <a href="audit.json">audit.json</a> for every checked pair.</p><pre>DETAILS</pre>CARDS</html>'''
    page = page.replace("STATUS", report["structural_status"]).replace("DETAILS", escaped(json.dumps({"counts": report["counts"], "errors": errors, "warnings": warnings}, ensure_ascii=False, indent=2))).replace("CARDS", "\n".join(cards))
    (output / "index.html").write_text(page, encoding="utf-8")
    print(json.dumps({"structural_status": report["structural_status"], "counts": report["counts"], "output": str(output)}, ensure_ascii=False))
    return 1 if errors else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--masks-dir", required=True)
    parser.add_argument("--output", required=True, help="New directory; existing paths are rejected")
    parser.add_argument("--max-previews", type=int, default=100, help="All pairs are checked; limit only preview count")
    parser.add_argument("--large-area-ratio", type=float, default=0.5, help="Warning threshold, not a scientific quality criterion")
    args = parser.parse_args()
    try:
        return run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
