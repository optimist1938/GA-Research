"""Rotational symmetries of the CAD models, and the rotation error that counts them.

A render shows the model turned by R about the centre of its bounding box (render.py). If a rotation g about that
centre maps the model's surface onto itself, the poses R and R g give the same picture, so no estimator can tell them
apart and the plain error against one of them is bounded from below. The symmetry-aware error of a prediction is its
distance to the nearest of the poses that look like the labelled one:

    none     the plain error;
    finite   min over the group's g of the angle between the prediction and R g (a rectangular table: 2 poses);
    axial    every turn about one axis is a symmetry (a bottle): the angle between the predicted and the labelled
             direction of that axis; with `flip` (the model also turns end over end) the direction counts without sign.

find_symmetry tests rotations about candidate axes through the centre: the principal axes of the surface and the
coordinate axes of the model. A rotation is a symmetry when no tested point of the turned surface is farther than
TOLERANCE (in bounding radii; one radius is about 100 px of the 224 px render) from the surface. Not looked for:
two-fold axes across an n-fold one (n >= 3) that lie along neither a principal nor a coordinate axis, and the groups
of the regular solids.

    python -m pose3d.tools.high_sym.symmetry --cad_dir data_cache/highsym --out pose3d/tools/high_sym/symmetries.json
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

from pose3d.tools.high_sym import CLASS_NAMES
from pose3d.tools.high_sym.mesh import bounding_sphere, read_off

TOLERANCE = 0.02                    # of the bounding radius: about 2 px of the render
ORDERS = tuple(range(2, 13))        # n-fold turns tried about every candidate axis
GENERIC = (17.0, 43.0, 71.0, 101.0, 137.0, 163.0)   # degrees; all of them hold only for a surface of revolution
SAME_AXIS = float(np.cos(np.deg2rad(5.0)))         # candidate axes closer than 5 degrees are one axis
TABLE = Path(__file__).with_name("symmetries.json")


def axis_rotation(axis, degrees: float) -> np.ndarray:
    """The rotation by `degrees` about `axis` (right-handed)."""
    x, y, z = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    a = np.deg2rad(degrees)
    c, s, v = np.cos(a), np.sin(a), 1 - np.cos(a)
    return np.array([[c + x * x * v, x * y * v - z * s, x * z * v + y * s],
                     [y * x * v + z * s, c + y * y * v, y * z * v - x * s],
                     [z * x * v - y * s, z * y * v + x * s, c + z * z * v]])


def _second_moment(verts, faces) -> np.ndarray:
    """The integral of x x^T over the surface, exactly (no sampling: its eigenvectors are the candidate axes)."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    s = a + b + c
    outer = sum(np.einsum("ni,nj->nij", p, p) for p in (a, b, c, s))
    return np.einsum("n,nij->ij", area / 12, outer)


def _points(verts, faces, n: int, rng) -> np.ndarray:
    """`n` points spread by area over the surface, and up to `n` of its vertices (thin parts have little area)."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    pick = rng.choice(len(faces), n, p=area / area.sum())
    u = rng.random((n, 2))
    s = np.sqrt(u[:, :1])
    spread = (1 - s) * a[pick] + s * (1 - u[:, 1:]) * b[pick] + s * u[:, 1:] * c[pick]
    used = np.unique(faces)
    return np.vstack([spread, verts[rng.choice(used, min(n, len(used)), replace=False)]])


def _closure(generators) -> list:
    group = [np.eye(3)]
    grew = True
    while grew:
        grew = False
        for g in list(group):
            for h in generators:
                new = g @ h
                if not any(np.allclose(new, known, atol=1e-6) for known in group):
                    group.append(new)
                    grew = True
        if len(group) > 120:
            raise RuntimeError("the symmetries found do not close into a finite group")
    return group


def find_symmetry(verts, faces, tolerance: float = TOLERANCE, n_points: int = 4000, seed: int = 0) -> dict:
    """The symmetry of a mesh about the centre of its bounding box: dict(kind, group, axis, flip, accepted, rejected).

    kind "none" | "finite" | "axial"; group: the rotations of a finite symmetry, the identity first (the identity
    alone otherwise); axis and flip: of an axial one (None, False otherwise); accepted: the largest deviation among the
    rotations taken as symmetries, rejected: the smallest among those refused (both in bounding radii; 0.0 and inf
    when there is none)."""
    import open3d as o3d

    verts, faces = np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)
    centre, radius = bounding_sphere(verts)
    verts = (verts - centre) / radius
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(verts, dtype=np.float32)),
                        o3d.core.Tensor(np.ascontiguousarray(faces, dtype=np.uint32)))
    points = _points(verts, faces, n_points, np.random.default_rng(seed))
    seen = {"accepted": 0.0, "rejected": float("inf")}

    def holds(g) -> bool:
        deviation = float(scene.compute_distance(o3d.core.Tensor((points @ g.T).astype(np.float32))).numpy().max())
        key = "accepted" if deviation <= tolerance else "rejected"
        seen[key] = max(seen[key], deviation) if key == "accepted" else min(seen[key], deviation)
        return deviation <= tolerance

    axes = []
    for axis in (*np.eye(3), *np.linalg.eigh(_second_moment(verts, faces))[1].T):
        if not any(abs(float(axis @ known)) > 1 - 1e-9 for known in axes):
            axes.append(axis)
    found = []
    for axis in axes:
        axial = all(holds(axis_rotation(axis, angle)) for angle in GENERIC)
        orders = [n for n in ORDERS if holds(axis_rotation(axis, 360.0 / n))]
        if axial or orders:
            found.append(dict(axis=axis, axial=axial, order=max(orders, default=0)))
    kept = []                       # a principal axis next to a coordinate axis is the same symmetry found twice
    for one in sorted(found, key=lambda f: (not f["axial"], -f["order"])):
        if not any(abs(float(one["axis"] @ k["axis"])) > SAME_AXIS for k in kept):
            kept.append(one)
    if kept and kept[0]["axial"]:
        axis = kept[0]["axis"]
        across = np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))])
        flip = holds(axis_rotation(across, 180.0))
        return dict(kind="axial", group=[np.eye(3)], axis=axis, flip=flip, **seen)
    group = _closure([axis_rotation(k["axis"], 360.0 / k["order"]) for k in kept])
    return dict(kind="finite" if len(group) > 1 else "none", group=group, axis=None, flip=False, **seen)


def _angle(cos) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def symmetric_error(pred, rot, symmetry: dict) -> np.ndarray:
    """Degrees from each predicted rotation (N x 3 x 3) to the nearest pose that looks like the labelled one."""
    pred, rot = np.asarray(pred, dtype=np.float64), np.asarray(rot, dtype=np.float64)
    if symmetry["kind"] == "axial":
        axis = np.asarray(symmetry["axis"], dtype=np.float64)
        cos = np.einsum("ni,ni->n", pred @ axis, rot @ axis)
        return _angle(np.abs(cos) if symmetry["flip"] else cos)
    group = np.asarray(symmetry["group"], dtype=np.float64)
    trace = np.einsum("nij,nik,gkj->ng", pred, rot, group)             # trace(pred^T rot g)
    return _angle((trace.max(axis=1) - 1) / 2)


def _key(cls, cad) -> str:
    return f"{CLASS_NAMES[int(cls)]}/{int(cad):02d}"


NONE = dict(kind="none", group=[np.eye(3)], axis=None, flip=False)


def errors(arrays: dict, table: dict) -> np.ndarray:
    """The symmetry-aware error of every row of the evaluation arrays (pred, rot, cls, cad); a model that is not in
    `table` has no symmetry."""
    cls, cad = np.asarray(arrays["cls"]).reshape(-1), np.asarray(arrays["cad"]).reshape(-1)
    out = np.empty(len(cls), dtype=np.float64)
    for key in {(int(c), int(d)) for c, d in zip(cls, cad)}:
        rows = (cls == key[0]) & (cad == key[1])
        out[rows] = symmetric_error(arrays["pred"][rows], arrays["rot"][rows], table.get(_key(*key), NONE))
    return out


def symmetric(arrays: dict, table: dict) -> np.ndarray:
    """bool per row: the row's model has a symmetry."""
    return np.array([table.get(_key(c, d), NONE)["kind"] != "none"
                     for c, d in zip(np.asarray(arrays["cls"]).reshape(-1), np.asarray(arrays["cad"]).reshape(-1))])


def build_table(cad_dir: str, tolerance: float = TOLERANCE) -> dict:
    """{"<class>/<NN>": find_symmetry(...)} for every CAD/<class>/<NN>.off under `cad_dir`."""
    table = {}
    for path in sorted(glob.glob(os.path.join(cad_dir, "CAD", "*", "*.off"))):
        class_name, number = Path(path).parent.name, Path(path).stem
        if class_name in CLASS_NAMES and number.isdigit():
            try:
                table[f"{class_name}/{int(number):02d}"] = find_symmetry(*read_off(path), tolerance=tolerance)
            except RuntimeError as e:
                raise RuntimeError(f"{path}: {e}") from e
    return table


def load_table(path=TABLE) -> dict:
    """The models of a table written by main()."""
    return json.loads(Path(path).read_text())["models"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cad_dir", required=True, help="the directory holding CAD/<class>/<NN>.off")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tolerance", type=float, default=TOLERANCE)
    a = ap.parse_args(argv)
    models = {}
    for key, s in build_table(a.cad_dir, a.tolerance).items():
        models[key] = dict(kind=s["kind"], group=[np.round(g, 12).tolist() for g in s["group"]],
                           axis=None if s["axis"] is None else np.round(s["axis"], 12).tolist(), flip=bool(s["flip"]),
                           accepted=round(s["accepted"], 5),
                           rejected=None if not np.isfinite(s["rejected"]) else round(s["rejected"], 5))
        print(f"{key}: {s['kind']}" + (f", {len(s['group'])} poses" if s["kind"] == "finite" else "")
              + (", flips" if s["flip"] else ""), flush=True)
    a.out.write_text(json.dumps(dict(tolerance=a.tolerance, models=models), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
