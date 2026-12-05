"""N-gon benchmarks: SYMSOL-style renders of regular n-gonal pyramids and prisms, one compressed npz per shape.

Two benchmarks are built from these files (reports/ngon_benchmarks.md):

* out-of-distribution n (dataset 3): train on some pyramids, test on others (--symsol_shapes / --symsol_test_shapes);
* unified high irreps (dataset 2): one model on the pyramids (and prisms) n = 7..13.

Shapes. "pyr<n>": the SYMSOL-CHILE pyramid of datasets/symsol_chile.py (apex (0, 0, 1), regular n-gon base in z = -1 at
radius 1, scaled by 1/sqrt 2); its rotation group is C_n, the n turns about e3. "prism<n>": a regular n-gonal prism of
half-height 1/sqrt 2 whose side faces are at distance (1/sqrt 2) cos(pi/n) from the axis (the vertices lie on the radius
1/sqrt 2 cylinder); its group is D_n, the n turns about e3 and the n half turns Rz(2 pi k/n) Rx(pi), 2n elements. Both are
the shapes of the SYMSOL-CHILE tilt-curriculum kernels (POOL_SRC of chile3d-pyr10/prism10-bfw-*), with the same groups.

Views (the rendered pose R maps the object frame to the camera frame, camera at the origin looking along +e3):
    bottom      R = Rz(theta): the axis points along the optical axis and the base faces the camera, so only the turn
                theta about the axis varies (a 2D pose problem; the n-gon outline is plainly visible).
    tilt<deg>   R = Rz(phi) Ry(t) Rz(theta), phi and theta uniform on [0, 2 pi), and the tilt t (the angle between the
                object's axis R e3 and the optical axis) distributed as sin(t) on [0, deg]: poses uniform on SO(3)
                restricted to tilt <= deg. tilt180 is SYMSOL-CHILE's full 3D regime.
The equivalent poses of an image at pose R are R g for g in the shape's group (index 0: g = identity, the rendered pose).

Files, under cfg.run.path_to_datasets / --symsol_dir:
    <dir>/{train,test}/<shape>.npz     images (N, 224, 224) uint8 grey, rots (N, 3, 3) float32 rendered pose,
                                       tilt (N,) float32 degrees
Grey uint8 keeps a 10,000-view shape at 0.5 GB in RAM (three identical RGB channels are made in __getitem__).
Poses are seeded per (view regime, split, shape), so adding shapes never changes the others and a re-render is identical.

usage: python -m pose3d.datasets.ngon --root DIR --dir ngon_bottom --view bottom --shapes pyr3,pyr4 --train 10000 --test 1000
"""

import argparse
import math
import os
import time
import zlib

import numpy as np
import torch
from torch.utils.data import Dataset

from pose3d.datasets import symsol_chile as sc


def parse_shape(shape: str):
    """("pyr" | "prism", n) of a shape name such as "pyr7" or "prism10"."""
    for kind in ("prism", "pyr"):
        if shape.startswith(kind) and shape[len(kind):].isdigit() and int(shape[len(kind):]) >= 3:
            return kind, int(shape[len(kind):])
    raise ValueError(f"n-gon shapes are 'pyr<n>' or 'prism<n>' with n >= 3, got {shape!r}")


def prism_faces(n: int) -> np.ndarray:
    """Half-spaces <a_f, x> <= b_f of the prism, (n + 2, 4): n side faces, then top and bottom (as the bfw kernels)."""
    s = 1 / math.sqrt(2)
    ang = 2 * np.pi * (np.arange(n) + 0.5) / n
    sides = np.stack([np.cos(ang), np.sin(ang), np.zeros(n), np.full(n, s * math.cos(math.pi / n))], 1)
    return np.concatenate([sides, [[0, 0, 1, s], [0, 0, -1, s]]])


def dihedral_group(n: int) -> np.ndarray:
    """D_n: the n turns about e3, then those turns composed with the half turn about e1, (2n, 3, 3)."""
    Z = sc.pyramid_group(n)
    return np.concatenate([Z, Z @ np.diag([1.0, -1.0, -1.0])])


def shape_group(shape: str) -> np.ndarray:
    kind, n = parse_shape(shape)
    return sc.pyramid_group(n) if kind == "pyr" else dihedral_group(n)


def shape_faces(shape: str) -> np.ndarray:
    kind, n = parse_shape(shape)
    return sc.pyramid_faces(n) if kind == "pyr" else prism_faces(n)


def parse_view(view: str) -> float:
    """Largest tilt in degrees of a view regime: "bottom" -> 0, "tilt45" -> 45."""
    if view == "bottom":
        return 0.0
    if view.startswith("tilt") and view[4:].replace(".", "", 1).isdigit() and 0 < float(view[4:]) <= 180:
        return float(view[4:])
    raise ValueError(f"view is 'bottom' or 'tilt<degrees>' (0 < degrees <= 180), got {view!r}")


def _rz(a):
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, -s, z, s, c, z, z, z, o], -1).view(-1, 3, 3)


def _ry(a):
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, z, s, z, o, z, -s, z, c], -1).view(-1, 3, 3)


def sample_poses(n: int, view: str, generator: torch.Generator):
    """(rotations (n, 3, 3) float64, tilt in degrees (n,)) of a view regime."""
    cap = math.radians(parse_view(view))
    theta = 2 * math.pi * torch.rand(n, generator=generator, dtype=torch.float64)
    phi = 2 * math.pi * torch.rand(n, generator=generator, dtype=torch.float64)
    u = torch.rand(n, generator=generator, dtype=torch.float64)
    # density sin(t) on [0, cap]: cos t uniform on [cos cap, 1]
    t = torch.arccos(1 - u * (1 - math.cos(cap))) if cap > 0 else torch.zeros(n, dtype=torch.float64)
    return _rz(phi) @ _ry(t) @ _rz(theta), torch.rad2deg(t)


def seed_of(view: str, split: str, shape: str) -> int:
    return zlib.crc32(f"ngon/{view}/{split}/{shape}".encode())


def generate(root: str, directory: str, view: str, split: str, views: int, shapes, device: str = "cpu", log=print):
    path = os.path.join(root, directory, split)
    os.makedirs(path, exist_ok=True)
    rays = sc._rays(device)
    for shape in shapes:
        t0 = time.time()
        gen = torch.Generator().manual_seed(seed_of(view, split, shape))
        R, tilt = sample_poses(views, view, gen)
        faces = shape_faces(shape)
        step = max(1, min(256, int(3e8 // (len(rays) * 0.3 * len(faces) * 4))))
        images = np.empty((views, sc.SIZE, sc.SIZE), np.uint8)
        for i in range(0, views, step):
            images[i:i + step] = sc.render(faces, R[i:i + step].to(device), rays).cpu().numpy()
        np.savez_compressed(os.path.join(path, f"{shape}.npz"), images=images, rots=R.numpy().astype(np.float32),
                            tilt=tilt.numpy().astype(np.float32))
        log(f"{directory}/{split} {shape}: {views} views ({view}) in {time.time() - t0:.0f} s", flush=True)


def split_shapes(text: str):
    return tuple(s.strip() for s in text.split(",") if s.strip())


class NgonSet(Dataset):
    """The n-gon renders of `shapes` (one class per shape, in that order) from <root>/<directory>/<split>/.

    Same items as datasets/symsol.Symsol: training items carry a fresh random equivalent pose each read (or, with
    train_equivalents, all of them for nearest coupling); test items carry every equivalent (rots_eq padded to the
    largest group of the set, n_eq). No "cls" key: no model is told the shape. `max_tilt` keeps the views with tilt <= it.
    """

    def __init__(self, root: str, directory: str, train: bool, shapes, num_views=None, train_equivalents=False,
                 max_tilt=None, label_turn=0.0):
        self.train, self.train_equivalents, self.shapes = train, train_equivalents, tuple(shapes)
        path = os.path.join(root, directory, "train" if train else "test")
        images, rots, tilt, cls, self.groups = [], [], [], [], []
        for c, shape in enumerate(self.shapes):
            with np.load(os.path.join(path, f"{shape}.npz")) as f:
                keep = np.arange(len(f["rots"]))
                if max_tilt is not None:
                    keep = keep[f["tilt"] <= max_tilt]
                keep = keep[:num_views]
                images.append(f["images"][keep])
                rots.append(f["rots"][keep])
                tilt.append(f["tilt"][keep])
            self.groups.append(torch.from_numpy(shape_group(shape)).float())
            cls.append(np.full(len(keep), c))
        self.images = torch.from_numpy(np.concatenate(images))            # (N, H, W) uint8
        self.rot = torch.from_numpy(np.concatenate(rots))                 # (N, 3, 3) rendered pose
        if label_turn:   # diagnostic body-frame turn about e3 (config.ngon_label_turn); commutes with C_n
            a = math.radians(label_turn)
            turn = torch.tensor([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
            self.rot = self.rot @ turn
        self.tilt = torch.from_numpy(np.concatenate(tilt))
        self.cls = torch.from_numpy(np.concatenate(cls)).long()
        self.max_equivalents = max(len(g) for g in self.groups)

    def __len__(self):
        return len(self.images)

    def equivalents(self, i):
        return self.rot[i] @ self.groups[int(self.cls[i])]               # (|G|, 3, 3): R g

    def __getitem__(self, i):
        img = (self.images[i].float() / 255.0).expand(3, -1, -1).contiguous()
        cls = self.cls[i:i + 1]
        g = self.groups[int(self.cls[i])]
        if self.train and not self.train_equivalents:
            return dict(img=img, rot=self.rot[i] @ g[torch.randint(len(g), ()).item()], cls_eval=cls)
        rots = self.rot[i] @ g
        padded = rots.new_zeros(self.max_equivalents, 3, 3)
        padded[:len(rots)] = rots
        return dict(img=img, rot=rots[0], cls_eval=cls, rots_eq=padded, n_eq=torch.tensor(len(rots)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dir", required=True, help="directory under the root, e.g. ngon_bottom")
    ap.add_argument("--view", required=True, help="bottom | tilt<degrees>")
    ap.add_argument("--shapes", required=True, help="comma-separated, e.g. pyr3,pyr4,prism7")
    ap.add_argument("--train", type=int, default=10000)
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    parse_view(a.view)
    for split, views in (("test", a.test), ("train", a.train)):
        if views:
            generate(a.root, a.dir, a.view, split, views, split_shapes(a.shapes), a.device)


if __name__ == "__main__":
    main()
