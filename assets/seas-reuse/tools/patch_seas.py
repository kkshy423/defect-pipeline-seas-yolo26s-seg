"""Apply the audited support-set fixes to an isolated, pinned SeaS checkout.

Default: validate and print a diff without changing the checkout.
Use --apply to write the audited changes in the isolated SeaS checkout.
Source patching uses only the Python standard library; mask preflight uses the
experiment's Pillow, PyTorch and torchvision. No operation downloads anything.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import sys

UPSTREAM_COMMIT = "4645d3bda982855388bfc46fd1ceebc66b48c3f7"

# Each pair is required to occur exactly once. The all-support setting is
# intentional: the input directory is an already-selected training support set,
# never a benchmark's full test directory.
REPLACEMENTS = [
    (
        '                self.num_instance_images_list[subfolder.name] = max(int(num_images/3),1)',
        '                # This isolated experiment supplies an explicit training-only support set.\n'
        '                self.num_instance_images_list[subfolder.name] = num_images',
    ),
    (
        '            self.normal_images_path = list(self.normal_data_root.iterdir())',
        '            self.normal_images_path = sorted(\n'
        '                p for p in self.normal_data_root.iterdir()\n'
        '                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}\n'
        '            )',
    ),
    (
        '        index = index % self.total_num_images',
        '        global_index = index\n'
        '        index = global_index % self.total_num_images',
    ),
    (
        '            normal_image = Image.open(self.normal_images_path[index % self.num_normal_images])',
        '            normal_image = Image.open(self.normal_images_path[global_index % self.num_normal_images])',
    ),
    (
        '        self.instance_images_path = list(Path(instance_data_root).iterdir())',
        '        self.instance_images_path = sorted(\n'
        '            p for p in Path(instance_data_root).iterdir()\n'
        '            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}\n'
        '        )',
    ),
]

PATCHES = {
    "datasets/seas_dataset.py": {
        "blob": "aaf1d7e77385ffa9540ad1c78a26e583c51a50c5",
        "replacements": REPLACEMENTS,
    },
    "models/seas.py": {
        "blob": "9003dd6efee7e8c3dee913e8219dd037b3d187ae",
        "replacements": [
            (
                '        # optimizer\n        optimizer_class = bnb.optim.AdamW8bit',
                '        # Keep the optimizer class selected by use_8bit_adam above.',
            ),
            (
                '                    if self.with_Ni_Alignment:\n'
                '                        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (self.train_batch_size * 2,), device=accelerator.device)\n'
                '                    else:\n'
                '                        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (self.train_batch_size,), device=accelerator.device)',
                '                    timesteps = torch.randint(\n'
                '                        0, noise_scheduler.config.num_train_timesteps,\n'
                '                        (batch["pixel_values"].shape[0],), device=accelerator.device\n'
                '                    )',
            ),
        ],
    },
    "models/seas_mask.py": {
        "blob": "ec22747525e0b0e266b5ab34e0879a93a09642ad",
        "replacements": [
            ('        self.train_batch_size = args.gen_train_batch_size',
             '        self.train_batch_size = args.mask_train_batch_size'),
            ('        # optimizer\n        optimizer_class = bnb.optim.AdamW8bit',
             '        # Keep the optimizer class selected by use_8bit_adam above.'),
            ('                    timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (4,), device=accelerator.device)',
             '                    timesteps = torch.randint(\n'
             '                        0, noise_scheduler.config.num_train_timesteps,\n'
             '                        (batch["pixel_values"].shape[0],), device=accelerator.device\n'
             '                    )'),
        ],
    },
    "models/seas_infer.py": {
        "blob": "7b41fa66115030990cbe839413e278a70708a8bd",
        "replacements": [
            ('            self.rmp.load_state_dict(torch.load(args.rmp_model_path))',
             '            self.rmp.load_state_dict(torch.load(args.rmp_model_path, map_location="cpu"))\n'
             '            self.rmp.eval()'),
            ('        for index in range(total_infer_num // num_samples):',
             '        if total_infer_num % num_samples:\n'
             '            raise ValueError("total_infer_num must be divisible by batch_size; no silent truncation")\n'
             '        data = iter(infer_dataloader) if ref_data_dir else None\n'
             '        for index in range(total_infer_num // num_samples):'),
            ('                data = iter(infer_dataloader)\n                first_item = next(data)',
             '                try:\n'
             '                    first_item = next(data)\n'
             '                except StopIteration:\n'
             '                    data = iter(infer_dataloader)\n'
             '                    first_item = next(data)\n'
             '                if first_item["pixel_values"].shape[0] != num_samples:\n'
             '                    raise ValueError("Reference image count must be divisible by batch_size")'),
        ],
    },
}


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def replace_exact(text: str, replacements) -> str:
    for before, after in replacements:
        count = text.count(before)
        if count != 1:
            raise ValueError(f"Expected one exact patch match, found {count}: {before!r}")
        text = text.replace(before, after, 1)
    ast.parse(text)
    return text


def preflight_support(instance_dir: Path, mask_dir: Path, normal_dir: Path,
                      expected_ng: int, expected_ok: int) -> dict:
    """Mirror upstream 512 -> 64 -> pooled 32/16 mask processing on CPU.

    No normalization, threshold adjustment or loss change is applied. Check all
    discrete rotations/flips used by the default training augmentation.
    """
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from torchvision import transforms
    from torchvision.transforms import functional as TF

    transform = transforms.Compose([
        transforms.Resize(512, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(512), transforms.ToTensor(),
    ])
    issues = []
    groups = sorted(p for p in instance_dir.iterdir() if p.is_dir() and p.name != "good")
    normal_paths = sorted(p for p in normal_dir.iterdir() if p.is_file() and p.suffix.lower() in
                          {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})
    records = []
    image_count = 0
    if len(groups) != 1:
        issues.append(f"Expected exactly one anomaly group; found {len(groups)}")
    if len(normal_paths) != expected_ok:
        issues.append(f"Expected {expected_ok} normal images; found {len(normal_paths)}")
    for group in groups:
        image_paths = sorted(p for p in group.iterdir() if p.is_file())
        expected_names = [f"{i:03}.png" for i in range(len(image_paths))]
        if [p.name for p in image_paths] != expected_names:
            issues.append(f"{group.name}: expected contiguous 000.png filenames with no extra files")
        for path in image_paths:
            image_count += 1
            # Keep upstream's MVTec-style spelling for our dimian directory.
            suffix = ".png" if ("visa" in str(instance_dir) or "3d" in str(instance_dir)) else "_mask.png"
            mask_path = mask_dir / group.name / (path.stem + suffix)
            if not mask_path.is_file():
                issues.append(f"{path.name}: missing mask {mask_path}")
                continue
            with Image.open(path) as im:
                image_size = im.size
            with Image.open(mask_path) as raw:
                if raw.mode != "L":
                    issues.append(f"{path.name}: mask mode {raw.mode}, expected L")
                mask = raw.convert("L")
                if mask.size != image_size:
                    issues.append(f"{path.name}: image/mask sizes differ")
                values = {value for value, count in enumerate(mask.histogram()) if count}
                if not values.issubset({0, 255}) or 255 not in values:
                    issues.append(f"{path.name}: expected binary mask, white defect; values={sorted(values)}")
                item = {"image": str(path), "mask": str(mask_path), "input_size": list(mask.size), "variants": []}
                for angle in (0, 90, 180, 270):
                    rotated = TF.rotate(mask, angle)
                    for flip in ("none", "horizontal", "vertical"):
                        variant = rotated
                        if flip == "horizontal":
                            variant = TF.hflip(variant)
                        elif flip == "vertical":
                            variant = TF.vflip(variant)
                        stage512 = transform(variant).unsqueeze(0)
                        stage64 = F.interpolate(stage512, size=(64, 64), mode="bilinear", align_corners=False)
                        stage32 = F.max_pool2d(stage64, kernel_size=2, stride=2)
                        stage16 = F.max_pool2d(stage32, kernel_size=2, stride=2)
                        counts = {
                            str(size): {"equal_one": int((stage == 1).sum()), "positive": int((stage > 0).sum())}
                            for size, stage in [(512, stage512), (64, stage64), (32, stage32), (16, stage16)]
                        }
                        item["variants"].append({"angle": angle, "flip": flip, "counts": counts})
                        if any(counts[str(size)]["equal_one"] == 0 for size in (32, 16)):
                            issues.append(f"{path.name}: empty ==1 loss region at angle={angle}, flip={flip}; {counts}")
                records.append(item)
    if image_count != expected_ng:
        issues.append(f"Expected {expected_ng} anomaly images; found {image_count}")
    return {"passed": not issues, "ng_count": image_count, "ok_count": len(normal_paths),
            "loss_definition_unchanged": True, "masks": records, "issues": issues}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--audit-json", type=Path)
    parser.add_argument("--diff-file", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--instance-data-dir", type=Path)
    parser.add_argument("--mask-dir", type=Path)
    parser.add_argument("--normal-data-dir", type=Path)
    parser.add_argument("--expected-ng", type=int, default=5)
    parser.add_argument("--expected-ok", type=int, default=60)
    args = parser.parse_args()
    if args.preflight_only:
        if not all([args.instance_data_dir, args.mask_dir, args.normal_data_dir]):
            parser.error("--preflight-only requires the three data directory arguments")
        report = preflight_support(args.instance_data_dir, args.mask_dir, args.normal_data_dir,
                                   args.expected_ng, args.expected_ok)
        if args.audit_json:
            args.audit_json.parent.mkdir(parents=True, exist_ok=True)
            args.audit_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["passed"]:
            raise ValueError("Support-set preflight failed: " + "; ".join(report["issues"]))
        return
    if args.source_dir is None:
        parser.error("--source-dir is required for source patching")
    root = args.source_dir.resolve(strict=True)
    if (root / ".git").exists():
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        if commit != UPSTREAM_COMMIT:
            raise ValueError(f"Wrong checkout commit: {commit}; expected {UPSTREAM_COMMIT}")

    prepared = []
    diffs = []
    for relative_path, patch in PATCHES.items():
        target = (root / relative_path).resolve(strict=True)
        if root not in target.parents:
            raise ValueError("Source path resolves outside the supplied checkout")
        current = target.read_bytes()
        current_text = current.decode("utf-8")
        if git_blob_sha1(current) == patch["blob"]:
            original = current
            modified = replace_exact(current_text, patch["replacements"]).encode("utf-8")
            already_applied = False
        else:
            # Accept only our exact prior output, never arbitrary premodifications.
            restored = replace_exact(current_text, [(b, a) for a, b in reversed(patch["replacements"])])
            original = restored.encode("utf-8")
            if git_blob_sha1(original) != patch["blob"]:
                raise ValueError(f"{relative_path} differs from both pinned original and audited patch output")
            modified = replace_exact(restored, patch["replacements"]).encode("utf-8")
            if modified != current:
                raise ValueError("Patched file does not round-trip exactly")
            already_applied = True
        diffs.append("".join(difflib.unified_diff(
            original.decode("utf-8").splitlines(keepends=True),
            modified.decode("utf-8").splitlines(keepends=True),
            fromfile="a/" + relative_path,
            tofile="b/" + relative_path,
        )))
        prepared.append((target, modified, {
            "path": relative_path,
            "original_git_blob_sha1": patch["blob"],
            "original_sha256": hashlib.sha256(original).hexdigest(),
            "modified_sha256": hashlib.sha256(modified).hexdigest(),
            "already_applied": already_applied,
        }))
    diff = "".join(diffs)
    audit = {
        "upstream_commit": UPSTREAM_COMMIT,
        "patch_scope": [
            "Use every image in the preselected anomaly support directory",
            "Sort and filter normal/reference images for stable coverage",
            "Keep global normal-image index separate from cyclic anomaly index",
            "Honor optimizer selection and mask-stage batch size",
            "Sample timesteps for the actual collated batch size",
            "Keep one inference reference iterator and reject truncated batches",
            "Put the trained RMP in evaluation mode during generation",
        ],
        "files": [],
        "mode": "apply" if args.apply else "dry_run",
    }
    # Validate every file first so one mismatch cannot cause a partial patch.
    for target, modified, entry in prepared:
        if args.apply and not entry["already_applied"]:
            target.write_bytes(modified)
        entry["on_disk_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        audit["files"].append(entry)
    if args.audit_json:
        args.audit_json.parent.mkdir(parents=True, exist_ok=True)
        args.audit_json.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.diff_file:
        args.diff_file.parent.mkdir(parents=True, exist_ok=True)
        args.diff_file.write_text(diff, encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print(diff)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"SeaS patch refused: {exc}", file=sys.stderr)
        raise SystemExit(1)
