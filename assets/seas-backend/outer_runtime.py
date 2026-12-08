"""Build an event-local code snapshot with two exact loss-scale replacements."""
from __future__ import annotations
import ast
import difflib
import hashlib
import json
from pathlib import Path
import shutil

EXPECTED = {"models/seas.py": "b22b27f89b8d63d110ea68078db997ad0332ac473486b4e5c6b8ec26beddd796",
            "models/seas_mask.py": "3e77a0b64fea993469abdedd180acdcac14f24419450daa4d80cdf2351299d89"}
REPLACEMENTS = {
    "models/seas.py": ("                    ground_truth = F.interpolate(ground_truth, size=(64, 64), mode='bilinear', align_corners=False)",
                       "                    from coverage_mask import coverage_resize\n                    ground_truth = coverage_resize(ground_truth, require_positive=True, stage='generation_attention')"),
    "models/seas_mask.py": ("                        mask_64 = F.interpolate(mask_all, size=(64, 64), mode='bilinear', align_corners=False)",
                            "                        from coverage_mask import focal_coverage_resize\n                        mask_64 = focal_coverage_resize(mask_all, positive_prefix=mask.shape[0], stage='rmp_low_resolution')"),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def patch_text(relative, original):
    old, new = REPLACEMENTS[relative]
    if original.count(old) != 1:
        raise ValueError("Expected one exact loss-scale interpolation: " + relative)
    result = original.replace(old, new, 1)
    ast.parse(result)
    return result


def create_runtime(source, output, category="wa_yuan_detection"):
    source, output = Path(source).resolve(strict=True), Path(output).resolve(strict=True)
    target = output / "runtime/SeaS"
    if source == target or source in target.parents or target in source.parents:
        raise ValueError("Runtime copy must be independent from reusable source")
    if target.exists():
        raise ValueError("Runtime snapshot already exists; refusing mutation")
    # Validate all patch prerequisites before creating any snapshot.
    for relative, expected in EXPECTED.items():
        if digest(source / relative) != expected:
            raise ValueError("Unrecognized reusable source: " + relative)
    target.mkdir(parents=True)
    files = {}
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if not path.is_file() or any(part in {".git", "__pycache__"} for part in relative.parts):
            continue
        if path.suffix not in {".py", ".yaml", ".yml", ".json"}:
            continue
        if path.is_symlink() or source not in path.resolve(strict=True).parents:
            raise ValueError("Source snapshot cannot follow symlinks")
        copied = target / relative; copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, copied)
        files[relative.as_posix()] = {"source_sha256": digest(path), "copied_sha256": digest(copied)}
    diffs = []
    for relative, expected in EXPECTED.items():
        copied = target / relative
        if digest(copied) != expected:
            raise ValueError("Source changed during runtime snapshot")
        original = copied.read_text(encoding="utf-8"); modified = patch_text(relative, original)
        copied.write_bytes(modified.encode("utf-8"))
        files[relative]["modified_sha256"] = digest(copied)
        diffs.append("".join(difflib.unified_diff(original.splitlines(True), modified.splitlines(True),
                                                 fromfile="old/" + relative, tofile="event/" + relative)))
    for name in ("coverage_mask.py", "outer_entry.py"):
        helper = Path(__file__).with_name(name)
        shutil.copyfile(helper, target / helper.name)
        files[helper.name] = {"helper_source_sha256": digest(helper), "modified_sha256": digest(target / helper.name)}
    audit = {"category": category, "source": str(source), "runtime": str(target), "files": files,
             "policy": "attention: empty bilinear uses soft area; RMP: empty target.long positives use area>0 coarse occupancy; other samples unchanged",
             "helper_sha256": digest(target / "coverage_mask.py"), "old_runtime_modified": False}
    (output / "runtime_patch.diff").write_text("\n".join(diffs), encoding="utf-8")
    (output / "runtime_manifest.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return target, audit
