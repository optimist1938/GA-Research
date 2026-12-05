"""Evaluation of the high-irreps n-gon benchmark (reports/high_irreps_benchmark.md, scripts/hirr_eval.py).

Inputs per test image: the rendered pose R (3, 3), the shape's group G (|G|, 3, 3) (C_n for "pyr<n>", D_n for
"prism<n>", datasets/ngon.py), the image's tilt, a point estimate P (3, 3) and K samples S_k (K, 3, 3) of the
predicted distribution. Everything is computed in the object (body) frame of the rendered pose, Delta = R^T X for a
prediction X, so that the symmetry axis is e3 and the n equivalent poses are Delta = g, g in G.

Metrics (per shape, and pooled):
  * error: the nearest-equivalent rotation error of P, min over g in G of angle(R g, P), in degrees;
    median, acc@2 / acc@5 / acc@15, and the median by tilt bin.
  * axis error: the angle between the predicted and true symmetry axes, angle(P e3, R e3) (for a prism, whose half
    turns flip the axis, the smaller of that and its supplement). Small axis error with a large rotation error means
    the model found the axis and guessed the turn about it (the low-pass failure mode).
  * twist spectrum: swing-twist of each sample's Delta_k about e3 gives a twist angle phi_k (for a prism a sample whose
    axis is flipped is first composed with the half turn Rx(pi), an element of D_n). c_k = mean over images of
    |mean over samples of exp(i k phi)|, k = 1..16. A distribution with equal mass on the n equivalent poses has c_k = 1
    at multiples of n and 0 elsewhere; one that knows the axis and guesses the turn has c_k ~ 0 for all k (the floor is
    ~ 1 / sqrt(K)); one collapsed on a single pose has c_k = 1 for every k.
  * mode shares: the fraction of samples within 5 deg (rotation error) of some equivalent pose ("near"), and, among
    images, the mean number of distinct equivalent poses that received a sample ("modes hit", out of |G|).
"""

import math

import numpy as np
import torch

TILT_BINS = (0, 5, 15, 30, 45, 60, 90, 180)
K_MAX = 16


def angle_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Geodesic angle in degrees between rotation batches a, b (..., 3, 3)."""
    tr = (a * b).sum((-1, -2))
    return torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))


def nearest_equivalent(rot: torch.Tensor, group: torch.Tensor, pred: torch.Tensor):
    """(error in degrees, index of the nearest g) of predictions pred (..., 3, 3) to rot G. rot (B, 3, 3), group
    (|G|, 3, 3), pred (B, 3, 3) or (B, K, 3, 3)."""
    eq = torch.einsum("bij,gjk->bgik", rot, group)                                  # (B, |G|, 3, 3)
    if pred.dim() == 3:
        d = angle_deg(eq, pred[:, None])                                            # (B, |G|)
    else:
        d = angle_deg(eq[:, None], pred[:, :, None])                                # (B, K, |G|)
    err, idx = d.min(-1)
    return err, idx


def twist_angles(rot: torch.Tensor, samples: torch.Tensor, dihedral: bool) -> torch.Tensor:
    """Twist phi (B, K) of Delta = R^T S about e3, by swing-twist; dihedral: flip-axis samples composed with Rx(pi)."""
    delta = rot.transpose(-1, -2)[:, None] @ samples                                 # (B, K, 3, 3)
    if dihedral:
        flip = torch.diag(torch.tensor([1.0, -1.0, -1.0], dtype=delta.dtype, device=delta.device))
        flipped = delta[..., 2, 2] < 0
        delta = torch.where(flipped[..., None, None], delta @ flip, delta)
    # quaternion (w, z) part of Delta: w = sqrt(1 + tr) / 2, z = (D10 - D01) / (4 w); twist = 2 atan2(z, w).
    # atan2 of (D10 - D01, 1 + tr) is the same angle without the square root and stays finite near w = 0.
    tr = delta[..., 0, 0] + delta[..., 1, 1] + delta[..., 2, 2]
    return 2 * torch.atan2(delta[..., 1, 0] - delta[..., 0, 1], 1 + tr)


def twist_spectrum(phi: torch.Tensor, k_max: int = K_MAX) -> torch.Tensor:
    """(B, k_max): |mean over samples of exp(i k phi)| per image, k = 1..k_max."""
    k = torch.arange(1, k_max + 1, dtype=phi.dtype, device=phi.device)
    a = phi[..., None] * k                                                         # (B, K, k_max)
    return torch.sqrt(torch.cos(a).mean(1) ** 2 + torch.sin(a).mean(1) ** 2)


def axis_error(rot: torch.Tensor, pred: torch.Tensor, dihedral: bool) -> torch.Tensor:
    c = (rot[..., :, 2] * pred[..., :, 2]).sum(-1).clamp(-1, 1)
    if dihedral:
        c = c.abs()
    return torch.rad2deg(torch.arccos(c))


class Accumulator:
    """Collects per-image arrays of one shape; summary() returns the metrics above as plain floats."""

    def __init__(self, group: torch.Tensor, dihedral: bool):
        self.group, self.dihedral = group, dihedral
        self.err, self.axis, self.tilt, self.spec, self.near, self.hit = [], [], [], [], [], []

    @torch.no_grad()
    def add(self, rot, tilt, pred, samples=None):
        g = self.group.to(rot.device, rot.dtype)
        err, _ = nearest_equivalent(rot, g, pred)
        self.err.append(err.cpu())
        self.axis.append(axis_error(rot, pred, self.dihedral).cpu())
        self.tilt.append(tilt.cpu())
        if samples is not None:
            serr, sidx = nearest_equivalent(rot, g, samples)                         # (B, K)
            near = serr < 5.0
            self.near.append(near.float().mean(1).cpu())
            onehot = torch.zeros(*sidx.shape, len(g), device=sidx.device)
            onehot.scatter_(-1, sidx[..., None], near[..., None].float())
            self.hit.append((onehot.sum(1) > 0).sum(-1).float().cpu())
            self.spec.append(twist_spectrum(twist_angles(rot, samples, self.dihedral)).cpu())

    def summary(self) -> dict:
        err, axis, tilt = (torch.cat(x).numpy() for x in (self.err, self.axis, self.tilt))
        out = dict(n=int(len(err)), group=int(len(self.group)), median=float(np.median(err)),
                   mean=float(err.mean()), acc2=float((err < 2).mean()), acc5=float((err < 5).mean()),
                   acc15=float((err < 15).mean()), axis_median=float(np.median(axis)),
                   guess_level=float(90.0 / (len(self.group) // (2 if self.dihedral else 1))))
        bins = {}
        for lo, hi in zip(TILT_BINS[:-1], TILT_BINS[1:]):
            m = (tilt >= lo) & (tilt < hi)
            if m.sum() >= 10:
                bins[f"{lo}-{hi}"] = dict(n=int(m.sum()), median=float(np.median(err[m])))
        out["by_tilt"] = bins
        if self.spec:
            spec = torch.cat(self.spec).mean(0).numpy()
            out["twist_spectrum"] = [round(float(v), 4) for v in spec]
            out["near5"] = float(torch.cat(self.near).mean())
            out["modes_hit"] = float(torch.cat(self.hit).mean())
        return out


def spectrum_line(name: str, s: dict) -> str:
    """One log line per shape: HIRR_SHAPE name median= ... spec=[c_1 .. c_16] with c_n marked."""
    spec = s.get("twist_spectrum")
    n = s["group"] // (2 if name.startswith("prism") else 1)
    tail = ""
    if spec:
        cells = [(f"*{v:.2f}*" if (k + 1) % n == 0 else f"{v:.2f}") for k, v in enumerate(spec)]
        tail = f" near5={s['near5']:.3f} modes_hit={s['modes_hit']:.2f}/{s['group']} spec=[{' '.join(cells)}]"
    tilt = " ".join(f"{k}:{v['median']:.2f}" for k, v in s["by_tilt"].items())
    return (f"HIRR_SHAPE {name} n={s['n']} median={s['median']:.2f} acc2={s['acc2']:.3f} acc5={s['acc5']:.3f} "
            f"acc15={s['acc15']:.3f} axis={s['axis_median']:.2f} guess={s['guess_level']:.1f}{tail} tilt[{tilt}]")


def rot_exp(v: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (..., 3, 3) of axis-angle vectors v (..., 3) (Rodrigues)."""
    theta = v.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    k = v / theta
    K = torch.zeros(*v.shape[:-1], 3, 3, dtype=v.dtype, device=v.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - K.transpose(-1, -2)
    s, c = torch.sin(theta)[..., None], torch.cos(theta)[..., None]
    eye = torch.eye(3, dtype=v.dtype, device=v.device).expand_as(K)
    return eye + s * K + (1 - c) * (K @ K)


def local_offsets(radius_deg: float, steps: int = 5, device="cpu") -> torch.Tensor:
    """(steps^3, 3, 3): rotations exp(v) for v on a cube grid of half-width radius_deg (identity included)."""
    r = math.radians(radius_deg)
    t = torch.linspace(-r, r, steps, device=device, dtype=torch.float64)
    v = torch.stack(torch.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3)
    return rot_exp(v).float()
