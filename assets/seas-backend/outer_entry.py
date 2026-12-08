"""Seeded upstream entry plus evidence of the actual loaded event-local modules."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True); parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("entry"); parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(); source = args.source_dir.resolve(strict=True)
    entry = (source / args.entry).resolve(strict=True)
    if source not in entry.parents: raise ValueError("Entry escaped event runtime")
    os.chdir(source); sys.path.insert(0, str(source)); sys.path.insert(0, str(entry.parent))
    import numpy as np
    import torch
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    sys.argv = [str(entry)] + args.arguments
    try:
        runpy.run_path(str(entry), run_name="__main__")
    finally:
        loaded = {}
        for name in ("coverage_mask", "models.seas", "models.seas_mask", "models.seas_infer", "datasets.seas_dataset"):
            module = sys.modules.get(name)
            if module and getattr(module, "__file__", None):
                path = Path(module.__file__).resolve(strict=True)
                if source not in path.parents: raise RuntimeError("Loaded module escaped event runtime: " + str(path))
                loaded[name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        evidence = {"entry": str(entry), "source": str(source), "seed": args.seed, "loaded_modules": loaded}
        print("EVENT_RUNTIME_IMPORTS " + json.dumps(evidence), flush=True)
        audit = os.environ.get("SEAS_RUNTIME_IMPORT_AUDIT")
        if audit:
            with Path(audit).open("a", encoding="utf-8") as handle: handle.write(json.dumps(evidence) + "\n")


if __name__ == "__main__": main()
