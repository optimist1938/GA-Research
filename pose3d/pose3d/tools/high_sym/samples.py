"""The sample table: one row per annotated PASCAL3D+ object, with the number of its CAD model.

    python -m pose3d.tools.high_sym.samples --pascal ROOT --out hs_samples.npy

ROOT holds PASCAL3D+_release1.1. Rows: Image2Sphere's training list first (split 0), then its validation list
(split 1), the lists and the first-object convention of the symmetrised PASCAL3D+ study (datasets/pascal_sym.py).
Runs where the release is (a Kaggle kernel: scripts/make_highsym_kernel.py --kind samples).
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from pose3d.datasets import pascal_sym as ps

SAMPLE_DTYPE = np.dtype([('split', 'u1'), ('cls', 'u1'), ('cad', 'u1'), ('w', '<u2'), ('h', '<u2'), ('bbox', '<f8', (4,)),
                         ('az', '<f8'), ('el', '<f8'), ('th', '<f8'), ('focal', '<f8'), ('viewport', '<f8'),
                         ('px', '<f8'), ('dist', '<f8'), ('name', 'S40')])
SPLITS = ("train", "val")


def _row(pair):
    img_path, annot_path = pair
    a = ps.read_annotation(annot_path)
    with Image.open(img_path) as im:
        w, h = im.size
    name = os.path.basename(img_path).encode()
    if len(name) > 40:
        raise ValueError(f"{img_path}: the name does not fit the 40 bytes of the table")
    return (a['cls'], a['cad'], w, h, a['bbox'], *a['angle'], *a['cam'], a['principal_point'][0], a['distance'], name)


def sample_table(pairs, split: int, threads: int = 16) -> np.ndarray:
    """Rows of SAMPLE_DTYPE for (image path, annotation path) pairs, in their order."""
    pairs = list(pairs)
    table = np.zeros(len(pairs), dtype=SAMPLE_DTYPE)
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for record, row in zip(table, pool.map(_row, pairs)):
            (record['cls'], record['cad'], record['w'], record['h'], record['bbox'], record['az'], record['el'],
             record['th'], record['focal'], record['viewport'], record['px'], record['dist'], record['name']) = row
    table['split'] = split
    return table


def train_paths(pascal_root: str):
    """(image paths, annotation paths) of Image2Sphere's PASCAL3D+ training set (Pascal3DReal(train=True))."""
    return ps.listed_paths(pascal_root, 'train')


def orig_rotation(row) -> np.ndarray:
    """The upright label of the symmetrised study for a row of the table: roll_crop(..., theta=0)'s rotation."""
    label = ps.roll_label((int(row['h']), int(row['w'])), np.array(row['bbox'], dtype=float),
                          np.array([row['px'], row['px']], dtype=float),
                          np.array([row['az'], row['el'], row['th']], dtype=float),
                          np.array([row['focal'], row['viewport']], dtype=float), float(row['dist']), 0.0)
    return label.numpy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pascal", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    parts = []
    for split, paths in enumerate((train_paths(a.pascal), ps.val_paths(a.pascal))):
        parts.append(sample_table(zip(*paths), split))
        print(f"HS_SAMPLES split={SPLITS[split]} n={len(parts[-1])} "
              f"per_class={np.bincount(parts[-1]['cls'].astype(int), minlength=12).tolist()}", flush=True)
    np.save(a.out, np.concatenate(parts))


if __name__ == "__main__":
    main()
