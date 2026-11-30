"""Mode evaluation on high-symmetry-PASCAL3D+ (--hs_modes_only): does a model spread its prediction over all the poses
that look like the labelled one, or put it on a few of them?

The symmetry-aware error (pose3d/tools/high_sym/symmetry.py) scores one prediction per image, so it cannot tell a model
that covers the whole set of equivalent poses (the circle R Rz(phi) of a bottle, the two poses of a rectangular table)
from one that always answers a single member of it. This evaluation keeps the whole predicted distribution instead, on
the images whose class has symmetric CAD models (bottle, diningtable, tvmonitor):

* every model: S = --hs_modes_samples rotations per image. A flow keeps its S raw samples (the medoid step of its
  `predict` is skipped); a grid model (Image2Sphere, Wigner-D) draws S grid rotations from its density over the
  level-5 grid: softmax(score) for Image2Sphere (trained with a cross-entropy, its scores are log-probabilities),
  max(score, 0) for Wigner-D (trained by regressing D(R), its score <Psi, D(R)> is a band-limited density itself);
* grid models also: the score along the circle R Rz(phi), phi = 0, 5, ..., 355 degrees (the bottle's circle; it holds
  a rectangular table's half turn at 180 degrees) and at R g for g = 1, Rx(180), Ry(180), Rz(180), with the largest
  score over the grid for scale.

Images: every validation image of those classes (both variants), and the first --hs_modes_train images per variant of
the training images of the axially symmetric bottles. A training label's turn about the bottle axis is arbitrary
(nothing in the picture shows it), so a model that reproduces it on training images and not on validation images has
memorised it.

Rank 0 writes <out>/<run_name>.hs_modes.npz: samples (N, S, 3, 3), rot (N, 3, 3), cls, cad, variant, src, view,
split (0 train, 1 val), and for grid models ring (N, 72), at_g (N, 4), grid_max (N,). Analysis: scripts/highsym_modes_report.py.
"""
import time

import numpy as np
import torch

from pose3d.engine.distributed import is_main
from pose3d.engine.metrics import _sampling_kwargs, _supports_class_argument
from pose3d.engine.sym_eval import out_dir

BOTTLE, DININGTABLE, TVMONITOR = 3, 7, 11
RING_STEPS = 72
GRID_MODELS = ("i2s_real", "wignerd")


def _unwrap(model):
    model = getattr(model, "module", model)            # DDP
    return getattr(model, "_orig_mod", model)          # torch.compile


def axis_turn(axis: int, degrees) -> np.ndarray:
    """Rotations by `degrees` (array) about coordinate axis 0, 1 or 2, (..., 3, 3)."""
    t = np.deg2rad(np.asarray(degrees, dtype=np.float64))
    c, s = np.cos(t), np.sin(t)
    out = np.zeros(t.shape + (3, 3))
    i, j = [k for k in range(3) if k != axis]
    out[..., axis, axis] = 1
    out[..., i, i], out[..., i, j], out[..., j, i], out[..., j, j] = c, -s, s, c
    return out


RING = axis_turn(2, np.arange(RING_STEPS) * 360.0 / RING_STEPS)                      # (72, 3, 3)
HALF_TURNS = np.stack([np.eye(3), axis_turn(0, 180.0), axis_turn(1, 180.0), axis_turn(2, 180.0)])


def selected_rows(index: np.ndarray, n_train: int, table: dict):
    """Positions in `index` of the images this evaluation scores, as (split, variant) groups in index order."""
    from pose3d.tools.high_sym import CLASS_NAMES

    cls, cad = index["cls"].astype(int), index["cad"].astype(int)
    val = (index["split"] == 1) & (np.isin(cls, (BOTTLE, DININGTABLE)) | ((cls == TVMONITOR) & (cad == 4)))
    axial = np.array([table.get(f"{CLASS_NAMES[c]}/{d:02d}", {}).get("kind") == "axial" for c, d in zip(cls, cad)])
    picked = [np.flatnonzero(val)]
    for v in (0, 1):
        train = np.flatnonzero((index["split"] == 0) & (index["variant"] == v) & (cls == BOTTLE) & axial)
        picked.append(train[:n_train])
    return np.sort(np.concatenate(picked))


@torch.no_grad()
def _flow_samples(model, img, cls, n):
    """(B, n, 3, 3): the n raw samples of a flow's predict (its medoid step replaced by a pass-through)."""
    m = _unwrap(model)
    medoid = m._medoid
    m._medoid = lambda x: x.reshape(-1, x.shape[-1]) if x.shape[-1] == 4 else x
    try:
        kwargs = _sampling_kwargs(m.predict, n)
        out = m.predict(img, cls, **kwargs) if _supports_class_argument(m.predict) else m.predict(img, **kwargs)
    finally:
        m._medoid = medoid
    return out.reshape(img.shape[0], n, 3, 3)


def _flat_wigner_of(m, rots: torch.Tensor) -> torch.Tensor:
    """(K, M): the flattened Wigner-D coefficients of rotations (K, 3, 3), as the model's grid uses them."""
    from e3nn import o3
    from image2sphere import so3_utils

    abg = o3.matrix_to_angles(rots.detach().double().cpu())
    return so3_utils.flat_wigner(m.lmax, *abg).float().to(rots.device)


@torch.no_grad()
def _grid_outputs(model, img, rot, n, kind):
    m = _unwrap(model)
    wig, grid = m._eval_grid(img.device)
    psi = m.forward(img).squeeze(1).float()                                     # (B, M)
    score = psi @ wig                                                           # (B, Q)
    weight = torch.softmax(score, dim=1) if kind == "i2s_real" else score.clamp_min(0)
    weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-30)
    idx = torch.multinomial(weight, n, replacement=True)                        # (B, n)
    samples = grid[idx]
    b = img.shape[0]
    ring_rots = torch.einsum("bij,kjl->bkil", rot, torch.as_tensor(RING, dtype=rot.dtype, device=rot.device))
    g_rots = torch.einsum("bij,kjl->bkil", rot, torch.as_tensor(HALF_TURNS, dtype=rot.dtype, device=rot.device))
    ring = (psi[:, None, :] * _flat_wigner_of(m, ring_rots.reshape(-1, 3, 3)).view(b, RING_STEPS, -1)).sum(-1)
    at_g = (psi[:, None, :] * _flat_wigner_of(m, g_rots.reshape(-1, 3, 3)).view(b, len(HALF_TURNS), -1)).sum(-1)
    return samples, ring, at_g, score.max(1).values


def modes_evaluation(model, cfg, run=None) -> dict:
    """Score the selected images (rank 0 only; a single process is enough) and write <run_name>.hs_modes.npz."""
    from pose3d.datasets.highsym import find_root
    from pose3d.engine.highsym_eval import run_name
    from pose3d.tools.high_sym.symmetry import load_table
    from pose3d.datasets.pascal_highsym import HighSymPascal

    if not is_main():
        return {}
    root, n = find_root(cfg), int(cfg.run.hs_modes_samples)
    index = np.load(f"{root}/index.npy")
    rows = selected_rows(index, int(cfg.run.hs_modes_train), load_table())
    kind = cfg.model.name if cfg.model.name in GRID_MODELS else "flow"
    # One reader per (split, variant), addressed by the position of each row within it.
    readers = {}
    for s, split in enumerate(("train", "val")):
        for v, variant in enumerate(("orig", "uniform")):
            keep = np.flatnonzero((index["split"] == s) & (index["variant"] == v))
            readers[(s, v)] = (HighSymPascal(root, split, variant), {int(p): i for i, p in enumerate(keep)})
    device = cfg.device
    model.eval()
    model.to(device)
    torch.manual_seed(1234)
    out = {k: [] for k in ("samples", "rot", "ring", "at_g", "grid_max")}
    t0, batch = time.time(), 32
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        items = []
        for p in chunk:
            reader, pos = readers[(int(index["split"][p]), int(index["variant"][p]))]
            items.append(reader[pos[int(p)]])
        img = torch.stack([it["img"] for it in items]).to(device)
        rot = torch.stack([it["rot"] for it in items]).to(device).float()
        cls = torch.stack([it["cls"] for it in items]).to(device)
        if kind == "flow":
            samples = _flow_samples(model, img, cls, n)
        else:
            samples, ring, at_g, gmax = _grid_outputs(model, img, rot, n, kind)
            out["ring"].append(ring.cpu().numpy()); out["at_g"].append(at_g.cpu().numpy())
            out["grid_max"].append(gmax.cpu().numpy())
        out["samples"].append(samples.float().cpu().numpy()); out["rot"].append(rot.cpu().numpy())
        if (start // batch) % 5 == 0:
            print(f"HS_MODES {start + len(chunk)}/{len(rows)} images {time.time() - t0:.0f}s", flush=True)
    arrays = {k: np.concatenate(v) for k, v in out.items() if v}
    for f in ("cls", "cad", "variant", "src", "view", "split"):
        arrays[f] = index[f][rows].astype(np.int64)
    arrays["kind"] = np.array(kind)
    path = out_dir(cfg) / f"{run_name(cfg)}.hs_modes.npz"
    np.savez(path, **arrays)
    print(f"HS_MODES_DONE images={len(rows)} samples={n} kind={kind} wall={time.time() - t0:.0f}s -> {path}", flush=True)
    return arrays
