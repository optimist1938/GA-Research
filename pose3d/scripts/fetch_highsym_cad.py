"""Download the PASCAL3D+ CAD models that the sample table refers to, one file at a time, from the Kaggle dataset.

    python3 scripts/fetch_highsym_cad.py --samples data_cache/highsym/hs_samples.npy --out data_cache/highsym --account account1

Result: <out>/CAD/<class>/<NN>.off. Files that are already there are kept. Kaggle is reached through gpu_pool/kg.py.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

CLASS_NAMES = ('aeroplane', 'bicycle', 'boat', 'bottle', 'bus', 'car', 'chair', 'diningtable', 'motorbike', 'sofa',
               'train', 'tvmonitor')                   # pose3d.datasets.pascal_sym.CLASS_NAMES, without its imports
DATASET = "syfry5suvzovvakmuj/pascal3d"
KG = "/home/bebra/GA-Research/.claude/worktrees/pose-pe/gpu_pool/kg.py"


def needed(samples: np.ndarray) -> list[tuple[str, int]]:
    """The distinct (class name, CAD number) pairs of the table, sorted."""
    pairs = sorted({(int(c), int(k)) for c, k in zip(samples["cls"], samples["cad"])})
    return [(CLASS_NAMES[c], k) for c, k in pairs]


def remote_path(class_name: str, cad: int) -> str:
    return f"PASCAL3D+_release1.1/CAD/{class_name}/{cad:02d}.off"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--account", required=True, help="account directory of gpu_pool/kg.py")
    ap.add_argument("--kg", default=KG)
    a = ap.parse_args(argv)
    models = needed(np.load(a.samples))
    for class_name, cad in models:
        target = a.out / "CAD" / class_name / f"{cad:02d}.off"
        if target.exists() and target.stat().st_size > 0:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):                                  # the connection drops now and then
            r = subprocess.run([sys.executable, a.kg, a.account, "datasets", "download", DATASET, "-f",
                                remote_path(class_name, cad), "-p", str(target.parent)], capture_output=True, text=True)
            packed = target.with_name(target.name + ".zip")       # large files arrive zipped
            if packed.exists():
                subprocess.run(["unzip", "-o", "-q", str(packed), "-d", str(target.parent)], check=True)
                os.remove(packed)
            if target.exists() and target.stat().st_size > 0:
                break
            time.sleep(5 * (attempt + 1))
        if not (target.exists() and target.stat().st_size > 0):
            raise SystemExit(f"{class_name}/{cad:02d}.off was not downloaded: {(r.stdout + r.stderr)[-300:]}")
        print(f"{class_name}/{cad:02d}.off {target.stat().st_size} bytes", flush=True)
    print(f"{len(models)} models in {a.out / 'CAD'}")


if __name__ == "__main__":
    main()
