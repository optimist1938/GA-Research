"""Read the high-symmetry PASCAL3D+ dataset (index.npy + images.bin, pose3d.tools.high_sym.build).

Needs numpy, OpenCV and torch only, so it also runs where the rest of the repository's dependencies are not
installed. Training code imports it as pose3d.datasets.pascal_highsym.HighSymPascal.
"""
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from pose3d.tools.high_sym import CLASS_NAMES

SPLITS = ("train", "val")
VARIANTS = ("orig", "uniform")


class HighSymPascal(Dataset):
    """Images of one split and variant.

    split: "train" | "val" (the PASCAL3D+ split of the object). variant: "orig" (the annotated pose) | "uniform"
    (rotations uniform over SO(3)). train10: None = every object, True = the 10 % split of the symmetrised study,
    False = the rest (the held-out 90 % of the training objects; every validation object).

    Items: img float32 3x224x224 in 0..1 (the grey render on three channels, the format of the study's crops),
    rot float32 3x3, cls long (1,), src long (the object's number within its split), view long,
    variant long (0: orig, 1: uniform; index in VARIANTS)."""

    def __init__(self, root: str, split: str, variant: str, train10: bool | None = None):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        index = np.load(os.path.join(root, "index.npy"))
        keep = (index["split"] == SPLITS.index(split)) & (index["variant"] == VARIANTS.index(variant))
        if train10 is not None:
            keep &= index["train10"] == bool(train10)
        self.rows = index[keep]
        self.variant_id = VARIANTS.index(variant)
        self.path = os.path.join(root, "images.bin")
        self._blob = None                                   # opened in the process that reads (DataLoader workers)
        self.num_classes, self.class_names = len(CLASS_NAMES), CLASS_NAMES

    def __len__(self):
        return len(self.rows)

    def grey(self, i) -> np.ndarray:
        """Image i decoded: uint8 224x224."""
        if self._blob is None:
            self._blob = np.memmap(self.path, dtype=np.uint8, mode="r")
        row = self.rows[i]
        start = int(row["off"])
        grey = cv2.imdecode(np.asarray(self._blob[start:start + int(row["len"])]), cv2.IMREAD_GRAYSCALE)
        if grey is None:
            raise RuntimeError(f"{self.path}: image {i} ({row['name'].decode()}) does not decode")
        return grey

    def __getitem__(self, i):
        row = self.rows[i]
        grey = self.grey(i)
        img = torch.from_numpy(grey.astype(np.float32) / 255).unsqueeze(0).expand(3, -1, -1).contiguous()
        return dict(img=img, rot=torch.from_numpy(row["rot"].copy()),
                    cls=torch.tensor((int(row["cls"]),), dtype=torch.long),
                    src=torch.tensor(int(row["src"]), dtype=torch.long),
                    view=torch.tensor(int(row["view"]), dtype=torch.long),
                    variant=torch.tensor(self.variant_id, dtype=torch.long))

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_blob"] = None
        return state
