"""Second, explicit SeaS patch: keep tiny soft masks in attention alignment.

Apply only AFTER patch_seas.py to its exact audited models/seas.py output.
The original engineering patch and strict preflight reports are not changed.
Default source operation is a dry run. No operation downloads anything.
"""
from __future__ import annotations

import argparse
import ast
import copy
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import textwrap

UPSTREAM_COMMIT = "4645d3bda982855388bfc46fd1ceebc66b48c3f7"
ENGINEERING_SHA256 = "425503bd43c34bc88d772f1e034a6872bc304ea1d8b60ad43c6ce82b4013a3ff"
RELATIVE_PATH = "models/seas.py"

BEFORE = '''                        ground_truth_mask = ground_truth==1
                        # We apply this to prevent all zero mask because of the values of tiny anomaly region in VisA and MVTec-3D-AD
                        # in mask which should be 1 but are affected by the interpolation.
                        if "visa" in str(self.instance_data_dir) or "3d" in str(self.instance_data_dir):
                            ground_truth_mask = ground_truth > 0'''

AFTER = BEFORE + '''
                        # Preserve the original selection whenever this sample has selected pixels.
                        # For tiny masks only, keep positive soft support without changing targets.
                        positive_support = ground_truth > 0
                        positive_per_sample = positive_support.flatten(1).any(dim=1)
                        if not bool(positive_per_sample.all()):
                            empty_indices = (~positive_per_sample).nonzero(as_tuple=False).flatten().tolist()
                            raise ValueError(
                                f"Empty positive anomaly mask at attention scale {attn_resolution}; "
                                f"batch sample indices={empty_indices}. Check support-mask preflight."
                            )
                        selected_per_sample = ground_truth_mask.flatten(1).any(dim=1)
                        ground_truth_mask = torch.where(
                            selected_per_sample.reshape(-1, 1, 1, 1),
                            ground_truth_mask, positive_support,
                        )'''


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prepare_patch(current: bytes) -> tuple[bytes, bytes, bool]:
    """Accept only the exact engineering output or this patch's exact result."""
    text = current.decode("utf-8")
    if sha256(current) == ENGINEERING_SHA256:
        original = current
        if text.count(BEFORE) != 1:
            raise ValueError("Expected one exact original selection block")
        modified = text.replace(BEFORE, AFTER, 1).encode("utf-8")
        already_applied = False
    else:
        if text.count(AFTER) != 1:
            raise ValueError("Source is neither audited engineering output nor exact small-mask patch")
        original = text.replace(AFTER, BEFORE, 1).encode("utf-8")
        if sha256(original) != ENGINEERING_SHA256:
            raise ValueError("Source has unrelated modifications; refusing second-stage patch")
        modified = current
        already_applied = True
    ast.parse(modified.decode("utf-8"))
    return original, modified, already_applied


def adapt_preflight(original: dict) -> dict:
    """Retain all strict checks except the now-guarded empty ==1 selection.

    Every 32/16 sample must still have positive support. Original strict report
    is retained by the caller; this returns a separate adapted report.
    """
    report = copy.deepcopy(original)
    strict_issues = list(report.get("issues", []))
    report["original_strict_passed"] = report.get("passed", False)
    report["original_strict_issues"] = strict_issues
    report["issues"] = [issue for issue in strict_issues
                        if ": empty ==1 loss region at angle=" not in issue]
    report["loss_definition_unchanged"] = False
    report["adaptation"] = {
        "policy": "Per sample and scale: keep original ==1 selection if nonempty; otherwise >0",
        "soft_targets_unchanged": True,
        "input_and_output_masks_unchanged": True,
        "scales": [32, 16],
        "zero_positive_support": "error",
        "fallback_count_is_per_image_variant_scale": True,
    }
    fallback_count = 0
    for item in report.get("masks", []):
        for variant in item["variants"]:
            selected = {}
            for scale in ("32", "16"):
                counts = variant["counts"][scale]
                if counts["positive"] == 0:
                    report["issues"].append(
                        f"{item['image']}: empty >0 support at scale={scale}, "
                        f"angle={variant['angle']}, flip={variant['flip']}"
                    )
                    selected[scale] = "invalid_empty_positive"
                elif counts["equal_one"] == 0:
                    selected[scale] = "fallback_positive_soft_support"
                    fallback_count += 1
                else:
                    selected[scale] = "original_equal_one"
            variant["adapted_selection"] = selected
    report["fallback_count"] = fallback_count
    report["passed"] = not report["issues"]
    return report


def run_self_tests() -> dict:
    """Execute the exact inserted selection code using CPU synthetic tensors."""
    import torch
    import torch.nn.functional as F
    from types import SimpleNamespace

    def select(code, gt, scale, path="qiumian_fupai"):
        context = {"ground_truth": gt, "torch": torch,
                   "self": SimpleNamespace(instance_data_dir=path),
                   "attn_resolution": scale}
        exec(compile(textwrap.dedent(code), "<exact_selection_patch>", "exec"), context)
        return context["ground_truth_mask"]

    checks = []
    for size in (32, 16):
        gt = torch.zeros(2, 1, size, size, dtype=torch.float32)
        gt[:, :, 2:4, 2:4] = 1
        gt[:, :, 4, 2:4] = 0.25
        prediction = torch.linspace(0, 1, gt.numel()).reshape_as(gt).requires_grad_(True)
        old_selection = select(BEFORE, gt, str(size))
        new_selection = select(AFTER, gt, str(size))
        assert torch.equal(old_selection, new_selection)
        old_loss = F.mse_loss(prediction[old_selection], (1-gt)[old_selection])
        new_loss = F.mse_loss(prediction[new_selection], (1-gt)[new_selection])
        old_gradient = torch.autograd.grad(old_loss, prediction, retain_graph=True)[0]
        new_gradient = torch.autograd.grad(new_loss, prediction)[0]
        assert torch.equal(old_loss, new_loss)
        assert torch.equal(old_gradient, new_gradient)
        checks.append(f"{size}: original nonempty selection, scalar loss and gradients exactly equal")

        # A mixed batch catches an incorrect fallback based on whole-batch emptiness.
        gt[1] = 0
        gt[1, 0, 3, 3] = 0.125
        gt[1, 0, 4, 3] = 0.375
        unchanged_gt = gt.clone()
        selected = select(AFTER, gt, str(size))
        assert torch.equal(selected[0], old_selection[0])
        assert torch.equal(selected[1], gt[1] > 0)
        assert torch.equal(gt, unchanged_gt)
        # Verify the exact upstream target (1 - soft mask), without binarization.
        zero_prediction = torch.zeros_like(gt, requires_grad=True)
        tiny_loss = F.mse_loss(zero_prediction[1][selected[1]], (1-gt)[1][selected[1]])
        expected = torch.tensor(((1-0.125)**2 + (1-0.375)**2) / 2)
        assert torch.equal(tiny_loss, expected) and torch.isfinite(tiny_loss)
        tiny_loss.backward()
        assert torch.isfinite(zero_prediction.grad).all()
        checks.append(f"{size}: mixed-batch tiny soft-mask loss and gradients finite; soft target preserved")

        # Existing VisA/3D positive-support behavior must also remain identical.
        for path in ("visa/item", "mvtec3d/item"):
            assert torch.equal(select(BEFORE, gt, str(size), path),
                               select(AFTER, gt, str(size), path))
        checks.append(f"{size}: existing visa/3d selection unchanged")

        gt[1] = 0
        try:
            select(AFTER, gt, str(size))
        except ValueError as exc:
            assert f"scale {size}" in str(exc) and "indices=[1]" in str(exc)
        else:
            raise AssertionError("An empty sample must fail even beside a nonempty sample")
        checks.append(f"{size}: all-zero sample fails with scale and sample index")

    fixture = {"passed": False, "issues": ["004.png: empty ==1 loss region at angle=0, flip=none"],
               "masks": [{"image": "004.png", "variants": [{"angle": 0, "flip": "none",
                   "counts": {"32": {"equal_one": 0, "positive": 2},
                              "16": {"equal_one": 0, "positive": 2}}}]}]}
    assert adapt_preflight(fixture)["passed"] and not fixture["passed"]
    fixture["masks"][0]["variants"][0]["counts"]["16"]["positive"] = 0
    assert not adapt_preflight(fixture)["passed"]
    fixture["issues"].append("004.png: image/mask sizes differ")
    fixture["masks"][0]["variants"][0]["counts"]["16"]["positive"] = 2
    assert not adapt_preflight(fixture)["passed"]
    checks.append("adapted preflight permits positive fallback, rejects empty support and preserves other errors")
    return {"passed": True, "device": "cpu", "checks": checks}


def write_json(path: Path | None, data: dict) -> None:
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--audit-json", type=Path)
    parser.add_argument("--diff-file", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--instance-data-dir", type=Path)
    parser.add_argument("--mask-dir", type=Path)
    parser.add_argument("--normal-data-dir", type=Path)
    parser.add_argument("--expected-ng", type=int, default=5)
    parser.add_argument("--expected-ok", type=int, default=60)
    args = parser.parse_args()
    if args.self_test:
        report = run_self_tests()
        write_json(args.audit_json, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if args.preflight_only:
        if not all((args.instance_data_dir, args.mask_dir, args.normal_data_dir)):
            parser.error("--preflight-only requires all three data directories")
        # Import the unchanged strict preflight; compute a new report, never rewrite its old output.
        from patch_seas import preflight_support
        report = adapt_preflight(preflight_support(
            args.instance_data_dir, args.mask_dir, args.normal_data_dir,
            args.expected_ng, args.expected_ok,
        ))
        write_json(args.audit_json, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["passed"]:
            raise ValueError("Adapted preflight failed: " + "; ".join(report["issues"]))
        return
    if args.source_dir is None:
        parser.error("--source-dir is required for source patching")
    root = args.source_dir.resolve(strict=True)
    if (root / ".git").exists():
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        if commit != UPSTREAM_COMMIT:
            raise ValueError(f"Wrong source commit: {commit}")
    target = (root / RELATIVE_PATH).resolve(strict=True)
    if root not in target.parents:
        raise ValueError("Target resolves outside source directory")
    original, modified, already_applied = prepare_patch(target.read_bytes())
    diff = "".join(difflib.unified_diff(
        original.decode("utf-8").splitlines(keepends=True),
        modified.decode("utf-8").splitlines(keepends=True),
        fromfile="a/" + RELATIVE_PATH, tofile="b/" + RELATIVE_PATH,
    ))
    if args.apply and not already_applied:
        target.write_bytes(modified)
    report = {
        "upstream_commit": UPSTREAM_COMMIT,
        "prerequisite": "Exact models/seas.py output from patch_seas.py; do not reapply it after this patch",
        "scope": "Per-sample/per-scale empty-selection fallback only; soft targets and masks unchanged",
        "mode": "apply" if args.apply else "dry_run",
        "files": [{"path": RELATIVE_PATH, "original_sha256": sha256(original),
                   "modified_sha256": sha256(modified), "on_disk_sha256": sha256(target.read_bytes()),
                   "already_applied": already_applied}],
    }
    write_json(args.audit_json, report)
    if args.diff_file:
        args.diff_file.parent.mkdir(parents=True, exist_ok=True)
        args.diff_file.write_text(diff, encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(diff)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"SeaS small-mask patch refused: {exc}", file=sys.stderr)
        raise SystemExit(1)
