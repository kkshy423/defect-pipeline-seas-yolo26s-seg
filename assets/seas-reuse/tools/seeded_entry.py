"""Run an upstream entry with a fixed global seed and an isolated import root."""
import argparse
import os
from pathlib import Path
import random
import runpy
import sys

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source-dir',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('entry')
    p.add_argument('arguments',nargs=argparse.REMAINDER)
    a=p.parse_args()
    source=a.source_dir.resolve(strict=True)
    entry=(source/a.entry).resolve(strict=True)
    if source not in entry.parents:raise ValueError('Entry must be within pinned SeaS source')
    os.chdir(source)
    sys.path.insert(0,str(source))
    sys.path.insert(0,str(entry.parent))
    import numpy as np
    import torch
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(a.seed)
    print({'entry':str(entry),'seed':a.seed,'python':sys.executable,'torch':torch.__version__},flush=True)
    sys.argv=[str(entry)]+a.arguments
    runpy.run_path(str(entry),run_name='__main__')

if __name__=='__main__':main()
