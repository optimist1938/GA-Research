"""Recompute the engine/ngon_eval.py metrics (with the phase-aware A_n, psi and dominant order) from <run>.ngon.npz files.

usage: python scripts/ngon_posthoc.py --train pyr3,pyr4,pyr5,pyr6,pyr8 RUN.ngon.npz [...]
Prints a Markdown table per metric (rows: runs, columns: test shapes) and the dominant-order histogram per shape.
"""
import argparse
import os
import re

import numpy as np

from pose3d.datasets.ngon import parse_shape
from pose3d.engine.ngon_eval import summarize_shape

KEYS = ("ne_med", "A_n", "psi_med", "R_n", "dom_n", "dom_train")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    train_ns = tuple(sorted(parse_shape(s)[1] for s in a.train.split(",")))
    res = {}
    for f in a.files:
        run = os.path.basename(f).replace(".ngon.npz", "")
        with np.load(f) as z:
            shapes = sorted({k[:-2] for k in z.files if k.endswith("_M")}, key=lambda s: int(re.sub(r"\D", "", s)))
            res[run] = {s: summarize_shape(z[f"{s}_M"].astype(np.float64), parse_shape(s)[1],
                                           train_ns=train_ns) for s in shapes}
    shapes = list(next(iter(res.values())))
    for key in KEYS:
        print(f"**{key}**\n\n| run | " + " | ".join(shapes) + " |\n|---" * 1 + "|---" * len(shapes) + "|")
        for run, r in res.items():
            print(f"| {run} | " + " | ".join(f"{r[s][key]:.2f}" for s in shapes) + " |")
        print()
    print("**dominant order per image (share of images, top 3)**\n")
    for run, r in res.items():
        print(f"- {run}: " + "; ".join(
            f"{s}: " + ", ".join(f"k={k} {v:.2f}" for k, v in sorted(r[s]['dom_hist'].items(), key=lambda kv: -kv[1])[:3])
            for s in shapes))


if __name__ == "__main__":
    main()
