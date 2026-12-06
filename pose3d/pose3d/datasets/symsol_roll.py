"""SYMSOL roll hold-out (reports/equivariance_benchmark.md): train on a window of camera rolls, test on all of them.

Why. Only an in-plane roll (a rotation about the optical axis e3) acts on a 2D image as an image transformation; a
model that is equivariant to it can predict the pose of a rolled view it has never seen, a model that is not cannot.
So the benchmark holds out a range of rolls: training views have roll in [-theta, theta], the test set is SYMSOL's
standard test set (every roll).

Which shapes. A roll window leaks for a symmetric solid: a view is "seen" if ANY of its |G| equivalent poses lies in
the window, so the tetrahedron keeps 46 % of its training views and 97 % of its test views lie within 20 deg of a
training pose at theta = 15 deg (cube and icosahedron are worse). The cone and the cylinder do not leak: their pose up
to symmetry is the direction of their axis, a = R e3_object (the object's z axis, the third column of R; checked on the
SYMSOL equivalents), and their roll is its azimuth in the image plane,

    roll(R) = atan2(a_2, a_1)     (camera frame: e1 image columns, e2 image rows, e3 optical axis; datasets/symsol.py)

which a camera roll by phi changes to roll + phi. The cylinder is also symmetric end over end (a ~ -a); its roll is
that of the representative facing the camera half-space (a_3 >= 0), again modulo 360 deg. (A 180 deg camera roll is NOT
a symmetry of a tilted cylinder: it maps (a_1, a_2, a_3) to (-a_1, -a_2, a_3), while the symmetry maps a to -a.)

d_min. Every test view is labelled with its distance to the training set in SO(3)/G,

    d_min(R) = min over training views R' of  min over g, g' in G of  angle(R g, R' g')

which for the cone is the angle between the axes, arccos(a . a'), and for the cylinder arccos|a . a'|. A view with
d_min > ~20 deg is out of distribution (OOD): no training view shows anything close, only a rolled version of it.
Views looking along the axis (a ~ +-e3) have no defined roll and small d_min whatever the window.

Equivalents. The cone's are R Rz(k deg), k = 0..359; the cylinder adds the end-over-end flip R Rz(k) diag(1, -1, -1)
(720), as in SYMSOL's own rotations.npz (matched to 0.5 deg). `expand_equivalents` rebuilds them, so the Kaggle
dataset (symsol-roll) stores only the rendered pose.
"""

import math

import numpy as np
import torch

# shape -> symmetric end over end (axis a ~ -a)
ROLL_SHAPES = {"cone": False, "cyl": True}
D_MIN_BINS = (0.0, 5.0, 15.0, 45.0, 180.0)
OOD_DEG = 20.0


def _check(shape):
    if shape not in ROLL_SHAPES:
        raise ValueError(f"the roll hold-out is defined for {sorted(ROLL_SHAPES)} only (other SYMSOL shapes leak "
                         f"through their symmetry, see datasets/symsol_roll.py), got {shape!r}")


def axis(rots: np.ndarray) -> np.ndarray:
    """(n, 3) camera-frame symmetry axes R e3 of the rendered poses (n, 3, 3)."""
    return np.asarray(rots)[..., :, 2]


def roll_deg(rots: np.ndarray, shape: str) -> np.ndarray:
    """Roll of each pose in degrees, in [-180, 180): the image-plane azimuth of the axis (for the cylinder, of the
    representative with a_3 >= 0)."""
    _check(shape)
    a = axis(rots)
    if ROLL_SHAPES[shape]:
        a = np.where(a[:, 2:3] < 0, -a, a)
    r = np.degrees(np.arctan2(a[:, 1], a[:, 0]))
    return (r + 180.0) % 360.0 - 180.0


def in_window(rots: np.ndarray, shape: str, theta: float) -> np.ndarray:
    """Boolean mask of the poses whose roll lies in [-theta, theta]."""
    return np.abs(roll_deg(rots, shape)) <= theta


def expand_equivalents(rots: np.ndarray, shape: str) -> np.ndarray:
    """(n, 3, 3) rendered poses -> (n, 360 | 720, 3, 3) equivalent poses at 1 deg, as in SYMSOL's rotations.npz."""
    _check(shape)
    k = np.radians(np.arange(360.0))
    rz = np.zeros((360, 3, 3))
    rz[:, 0, 0] = rz[:, 1, 1] = np.cos(k)
    rz[:, 0, 1], rz[:, 1, 0] = -np.sin(k), np.sin(k)
    rz[:, 2, 2] = 1.0
    eq = np.einsum("nij,kjl->nkil", np.asarray(rots, dtype=np.float64), rz)
    if ROLL_SHAPES[shape]:
        eq = np.concatenate([eq, eq @ np.diag([1.0, -1.0, -1.0])], axis=1)
    return eq.astype(np.float32)


def d_min(test_rots: np.ndarray, train_rots: np.ndarray, shape: str, chunk: int = 2048) -> np.ndarray:
    """(n_test,) distance in degrees, in SO(3)/G, from each test pose to the nearest training pose (rendered poses)."""
    _check(shape)
    a = torch.from_numpy(axis(test_rots).astype(np.float64))
    b = torch.from_numpy(axis(train_rots).astype(np.float64))
    out = []
    for i in range(0, len(a), chunk):
        c = a[i:i + chunk] @ b.T
        if ROLL_SHAPES[shape]:
            c = c.abs()
        out.append(torch.rad2deg(torch.arccos(c.max(dim=1).values.clamp(-1.0, 1.0))))
    return torch.cat(out).numpy()


def binned_report(err: np.ndarray, cls: np.ndarray, dmin: np.ndarray, names) -> dict:
    """Median error, acc@15 / acc@30 and counts per class and d_min bin, plus the OOD (d_min > OOD_DEG) and in-window
    (d_min < 5) summaries the report quotes. Keys: '<class>/<bin>' and 'all/<bin>'."""
    err, cls, dmin = np.asarray(err), np.asarray(cls), np.asarray(dmin)
    groups = [(n, cls == c) for c, n in enumerate(names)] + [("all", np.ones_like(cls, dtype=bool))]
    bins = [(f"{lo:g}-{hi:g}", (dmin >= lo) & (dmin < hi)) for lo, hi in zip(D_MIN_BINS[:-1], D_MIN_BINS[1:])]
    bins += [("ood", dmin > OOD_DEG), ("all", np.ones_like(dmin, dtype=bool))]
    out = {}
    for g, gm in groups:
        for b, bm in bins:
            m = gm & bm
            if m.sum() == 0:
                continue
            e = err[m]
            out[f"{g}/{b}"] = dict(n=int(m.sum()), median=float(np.median(e)), mean=float(np.mean(e)),
                                   acc15=float(np.mean(e < 15)), acc30=float(np.mean(e < 30)))
    return out


def format_report(rep: dict) -> str:
    lines = [f"{'group/d_min bin':>18} {'n':>6} {'median':>8} {'mean':>8} {'acc@15':>7} {'acc@30':>7}"]
    for k, v in rep.items():
        lines.append(f"{k:>18} {v['n']:6d} {v['median']:8.2f} {v['mean']:8.2f} {v['acc15']:7.3f} {v['acc30']:7.3f}")
    return "\n".join(lines)


# ---- Synthetic roll curve (evaluation only) -------------------------------------------------------------------------
# In-distribution test views (d_min < 5 deg, axis at least 25 deg away from the optical axis, so that the roll is well
# defined) are rolled in the image by alpha = 0, 15, ..., 345 deg, with their labels R -> Rz(alpha) R. The error as a
# function of alpha separates equivariance from everything else: the image content is the same at every alpha, only
# its roll changes. Rolled corners read 0 (SYMSOL's black background); the polar front end does not read them.
ROLL_CURVE_ANGLES = tuple(range(0, 360, 15))


def unshard(arr, world: int):
    """Per-view array joined over `world` DDP ranks (rank r scored views r, r + world, ...; the ranks' parts are
    concatenated in rank order, engine/distributed.gather_errors) -> the same array in the dataset's order.
    world = 1 (no DDP) returns it unchanged."""
    arr = np.asarray(arr)
    if world <= 1:
        return arr
    order = np.concatenate([np.arange(r, len(arr), world) for r in range(world)])
    out = np.empty_like(arr)
    out[order] = arr
    return out


class RolledViews(torch.utils.data.Dataset):
    """Views `indices` of a test Symsol dataset, rolled by `alpha` degrees (image and every equivalent label)."""

    def __init__(self, base, indices, alpha: float):
        from pose3d.models.polar_front import rot_z
        self.base, self.indices, self.alpha = base, list(indices), float(alpha)
        self.q = rot_z(np.radians(alpha))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        from pose3d.models.polar_front import roll_image
        item = dict(self.base[self.indices[i]])
        item["img"] = roll_image(item["img"][None], np.radians(self.alpha))[0]
        item["rot"] = self.q @ item["rot"]
        n = int(item["n_eq"])
        rots = item["rots_eq"].clone()
        rots[:n] = self.q @ rots[:n]
        item["rots_eq"] = rots
        return item


def roll_curve_indices(val, per_shape: int = 100, max_d: float = 5.0, min_tilt_deg: float = 25.0):
    """Indices (into the test dataset) of the views the roll curve uses: per shape the first `per_shape` views with
    d_min < max_d whose axis is at least min_tilt_deg away from the optical axis."""
    out, start = [], 0
    for s in val.shapes:
        rend = val.rendered[s]
        a = axis(rend)
        ok = (val.d_min[start:start + len(rend)] < max_d) & (np.abs(a[:, 2]) < np.cos(np.radians(min_tilt_deg)))
        out += list(start + np.flatnonzero(ok)[:per_shape])
        start += len(rend)
    return out
