"""CPU four-class mask audit, using the exact event-frozen training helpers."""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def preflight(instance_dir, mask_dir, normal_dir, expected_ng, expected_ok, reuse_root, runtime):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms
    from torchvision.transforms import functional as TF
    sys.path.insert(0, str(Path(reuse_root) / "tools"))
    from patch_seas import preflight_support
    strict = preflight_support(instance_dir, mask_dir, normal_dir, expected_ng, expected_ok)
    helper_path = Path(runtime) / "coverage_mask.py"
    spec = importlib.util.spec_from_file_location("event_coverage_mask", helper_path)
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    focal_path = Path(runtime) / "models/modules/_focal_loss.py"
    focal_spec = importlib.util.spec_from_file_location("event_focal_loss", focal_path)
    focal_module = importlib.util.module_from_spec(focal_spec); focal_spec.loader.exec_module(focal_module)
    focal_loss = focal_module.FocalLoss()
    report = copy.deepcopy(strict)
    report["original_strict_passed"] = strict["passed"]
    report["original_strict_issues"] = strict["issues"]
    report["issues"] = [issue for issue in strict["issues"] if ": empty ==1 loss region at angle=" not in issue]
    report["loss_definition_unchanged"] = False
    report["source_and_full_resolution_masks_unchanged"] = True
    report["attention_policy"] = "per NG sample: bilinear64>0 empty -> area soft coverage; then original maxpool32/16 and ==1 else >0 selection"
    report["rmp_policy"] = "per NG sample: bilinear64.long()>0 empty -> area>0 coarse occupancy; normal OK stays0"
    report["helper"] = {"path": str(helper_path.resolve()), "sha256": hashlib.sha256(helper_path.read_bytes()).hexdigest()}
    report["actual_focal_loss"] = {"path": str(focal_path.resolve()), "sha256": hashlib.sha256(focal_path.read_bytes()).hexdigest(),
                                   "finite_loss_and_gradient_tested": True}
    transform = transforms.Compose([transforms.Resize(512, interpolation=transforms.InterpolationMode.BILINEAR),
                                     transforms.CenterCrop(512), transforms.ToTensor()])
    counts = {"attention_area": 0, "rmp_coarse_occupancy": 0, "attention_positive_selection": 0}
    for item in report["masks"]:
        with Image.open(item["mask"]) as raw: mask = raw.convert("L")
        for variant in item["variants"]:
            picture = TF.rotate(mask, variant["angle"])
            if variant["flip"] == "horizontal": picture = TF.hflip(picture)
            elif variant["flip"] == "vertical": picture = TF.vflip(picture)
            stage512 = transform(picture).unsqueeze(0)
            old64 = F.interpolate(stage512, size=(64, 64), mode='bilinear', align_corners=False)
            try:
                stage64 = helper.coverage_resize(stage512, require_positive=True, stage="preflight_attention")
                rmp = helper.focal_coverage_resize(torch.cat((stage512, torch.zeros_like(stage512))), positive_prefix=1,
                                                  stage="preflight_rmp")
                fallback_a = not bool((old64 > 0).any()); fallback_r = not bool((old64.long() > 0).any())
                counts["attention_area"] += int(fallback_a); counts["rmp_coarse_occupancy"] += int(fallback_r)
                stages = {"64": stage64, "32": F.max_pool2d(stage64, 2, 2)}
                stages["16"] = F.max_pool2d(stages["32"], 2, 2)
                variant["adapted_counts"] = {size: {"equal_one": int((stage == 1).sum()), "positive": int((stage > 0).sum()),
                                                        "sum": float(stage.sum()), "max": float(stage.max())} for size, stage in stages.items()}
                variant["attention_area_fallback"] = fallback_a; variant["rmp_occupancy_fallback"] = fallback_r
                variant["rmp_focal_long_positive"] = int((rmp[0].long() > 0).sum())
                variant["rmp_normal_positive"] = int((rmp[1] > 0).sum())
                for size in ("32", "16"):
                    if not variant["adapted_counts"][size]["positive"]: raise ValueError("Empty attention support at " + size)
                    if not variant["adapted_counts"][size]["equal_one"]: counts["attention_positive_selection"] += 1
                if not variant["rmp_focal_long_positive"] or variant["rmp_normal_positive"]:
                    raise ValueError("Wrong RMP class target after actual long conversion")
                prediction = torch.full((2,2,64,64), .5, requires_grad=True)
                loss = focal_loss(prediction, rmp)
                loss.backward()
                if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(prediction.grad).all()):
                    raise ValueError("Actual upstream FocalLoss/gradient nonfinite")
                variant["actual_focal_loss"] = float(loss.detach())
                if not fallback_a and not torch.equal(stage64, old64): raise ValueError("Nonfallback attention values changed")
                if not fallback_r and not torch.equal(rmp[:1], old64): raise ValueError("Nonfallback RMP values changed")
            except ValueError as error:
                report["issues"].append(f"{item['image']}: angle={variant['angle']} flip={variant['flip']}: {error}")
    report["fallback_counts_per_image_variant"] = counts
    report["passed"] = not report["issues"]
    return strict, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("instance-data-dir", "mask-dir", "normal-data-dir", "reuse-root", "runtime", "audit-json"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-ng", type=int, required=True); parser.add_argument("--expected-ok", type=int, required=True)
    args = parser.parse_args()
    strict, report = preflight(args.instance_data_dir, args.mask_dir, args.normal_data_dir, args.expected_ng,
                               args.expected_ok, args.reuse_root, args.runtime)
    strict_path = args.audit_json.with_name("mask_preflight_strict.json")
    for path, value in ((strict_path, strict), (args.audit_json, report)):
        with path.open("x", encoding="utf-8") as handle: json.dump(value, handle, indent=2)
    print(json.dumps({"passed": report["passed"], "fallback_counts": report["fallback_counts_per_image_variant"],
                      "issues": report["issues"]}))
    if not report["passed"]: raise SystemExit(1)


if __name__ == "__main__": main()
