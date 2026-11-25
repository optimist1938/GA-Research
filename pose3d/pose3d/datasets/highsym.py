"""high-symmetry-PASCAL3D+ for the trainer: where the dataset lives and the (train, val) pair."""
import os

from torch.utils.data import ConcatDataset, Subset

from pose3d.datasets.pascal_highsym import HighSymPascal, VARIANTS

KAGGLE_INPUT = "/kaggle/input"


def find_root(cfg, search=KAGGLE_INPUT) -> str:
    """cfg.data.highsym_dir, else the one directory under `search` holding index.npy and images.bin."""
    if cfg.data.highsym_dir:
        return str(cfg.data.highsym_dir)
    found = sorted(d for d, _, files in os.walk(search) if "index.npy" in files and "images.bin" in files)
    if len(found) != 1:
        raise FileNotFoundError(
            f"expected exactly one directory with index.npy and images.bin under {search} "
            f"(or pass --highsym_dir); found {len(found)}: {found}")
    return found[0]


def highsym_datasets(cfg):
    """(train, val): the `orig` and `uniform` variants of each split joined; bench_eval_images = M > 0
    keeps only the first M images of each variant of the validation split."""
    root = find_root(cfg)
    m = cfg.run.bench_eval_images

    def split(name):
        parts = [HighSymPascal(root, name, v) for v in VARIANTS]
        if name == "val" and m > 0:
            parts = [Subset(p, range(min(m, len(p)))) for p in parts]
        return ConcatDataset(parts)

    return split("train"), split("val")
