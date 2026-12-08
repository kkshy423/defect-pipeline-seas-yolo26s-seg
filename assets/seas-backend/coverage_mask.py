"""Guarded loss targets: keep unaffected bilinear results exactly.

Area coverage is a soft fraction, never a dilation or binary-mask rewrite.
This file is frozen inside each event's isolated SeaS runtime.
"""
from __future__ import annotations
import json
import os
from pathlib import Path


def coverage_resize(mask, *, size=(64, 64), require_positive=False, stage="unspecified", focal_positive_prefix=None):
    import torch
    import torch.nn.functional as F
    if mask.ndim != 4 or mask.shape[1] != 1 or not torch.is_floating_point(mask):
        raise ValueError("Coverage mask must be floating N1HW")
    if not bool(torch.isfinite(mask).all()) or bool((mask < 0).any()) or bool((mask > 1).any()):
        raise ValueError("Coverage mask must be finite within [0,1]")
    positive_input = (mask > 0).flatten(1).any(1)
    if require_positive and not bool(positive_input.all()):
        raise ValueError("Empty source NG mask before loss-scale resize")
    original = F.interpolate(mask, size=size, mode='bilinear', align_corners=False)
    if focal_positive_prefix is None:
        vanished = positive_input & ~(original > 0).flatten(1).any(1)
        policy = "soft_area_only_if_bilinear_positive_empty"
    else:
        if type(focal_positive_prefix) is not int or not 0 < focal_positive_prefix <= mask.shape[0]:
            raise ValueError("Focal target requires explicit NG prefix count")
        if not bool(positive_input[:focal_positive_prefix].all()) or bool(positive_input[focal_positive_prefix:].any()):
            raise ValueError("RMP batch must have nonempty NG prefix followed by empty OK targets")
        vanished = positive_input & ~(original.long() > 0).flatten(1).any(1)
        policy = "binary_coarse_occupancy_only_if_focal_long_positive_empty"
    if not bool(vanished.any()):
        return original
    coverage = F.interpolate(mask[vanished], size=size, mode='area')
    if not bool((coverage > 0).flatten(1).any(1).all()):
        raise ValueError("Area fallback failed to retain positive source coverage")
    replacement = coverage if focal_positive_prefix is None else (coverage > 0).to(coverage.dtype)
    result = original.clone()
    result[vanished] = replacement
    audit_path = os.environ.get("SEAS_COVERAGE_AUDIT")
    if audit_path:
        indices = vanished.nonzero(as_tuple=False).flatten().tolist()
        records = []
        for local, (index, target) in enumerate(zip(indices, coverage)):
            records.append({"batch_index": index, "source_positive_pixels": int((mask[index] > 0).sum()),
                            "source_sum": float(mask[index].sum()), "bilinear_positive_pixels": int((original[index] > 0).sum()),
                            "bilinear_focal_long_positive_pixels": int((original[index].long() > 0).sum()),
                            "area_positive_pixels": int((target > 0).sum()), "area_sum": float(target.sum()),
                            "area_max": float(target.max()), "replacement_positive_pixels": int((replacement[local] > 0).sum()),
                            "replacement_focal_long_positive_pixels": int((replacement[local].long() > 0).sum())})
        event = {"stage": stage, "input_size": list(mask.shape[-2:]), "target_size": list(size),
                 "policy": policy, "fallback_samples": records, "source_mask_modified": False}
        with Path(audit_path).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
    return result


def focal_coverage_resize(mask_all, *, positive_prefix, size=(64, 64), stage="rmp_low_resolution"):
    """FocalLoss uses target.long(); preserve positive coarse occupancy if lost."""
    return coverage_resize(mask_all, size=size, stage=stage, focal_positive_prefix=positive_prefix)
