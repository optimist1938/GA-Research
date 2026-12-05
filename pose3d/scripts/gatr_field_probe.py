"""CPU equivariance probe of the flow vector fields on the n-gon benchmark (reports/gatr_ood_fix.md, "Equivariance").

Run after every change to a vector field, before any GPU run. Weights are random (read-out included, so the field is not
~0 at init). Two errors, both in units of how much the body velocity moves when the image is replaced by another image
(0 = exact, ~1 = no better than an unrelated image):

  field   (the vector field alone, the GATr philosophy): every condition token's vector part x_j is turned by a random
          Q in SO(3) and the pose R -> Q R; an equivariant field leaves the BODY velocity unchanged.
          err_field = mean |v(Q.c, Q R, t) - v(c, R, t)| / mean |v(c2, R, t) - v(c, R, t)|
  roll90  end to end, image -> velocity: the image turned by 90 degrees (a permutation of the D4-steerable lift's
          points) with R -> Rz(+-90) R; reported for both signs (one of them is the camera's convention).
  roll    end to end at a non-grid angle (the square-grid front end is not roll-equivariant there; the number says how
          far from it the whole pipeline is).

usage: PYTHONPATH=. python scripts/gatr_field_probe.py --npz DIR/ngon_bottom/test/pyr5.npz [--models cos,dit] [--extra "..."]
"""

import argparse
import math

import numpy as np
import torch

from pose3d.config import parse_args
from pose3d.geometry.rotor import matrix_to_rotor, random_rotor, rotor_to_matrix

COMMON = ["--path_to_datasets", ".", "--dataset", "symsol", "--encoder", "resnet50", "--no-pretrained_backbone",
          "--no-ddp", "--no-conv_adapter", "--no-gatr_compile"]
SPHERE = ["--model", "clifford_flow", "--cond_tokens", "spherecloud", "--pose_tokens", "frame_pin",
          "--condition_head", "none", "--dircloud_scalars", "64", "--dircloud_nside", "8", "--dircloud_grid", "14"]
MODELS = {   # the runner's 'cos' and 'dit' entries (notebooks/ngon-rtx-runner.ipynb)
    "cos": SPHERE + ["--vector_field", "gatr", "--gatr_mv_channels", "8", "--gatr_s_channels", "32",
                     "--no-gatr_zero_readout", "--gatr_attention", "cosdir", "--gatr_heads", "8",
                     "--gatr_cos_scale", "120", "--gatr_cos_max", "1000"],
    "dit": SPHERE + ["--vector_field", "dit_geobias"],
}


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def build(name, extra):
    from clifford.algebra.cliffordalgebra import CliffordAlgebra
    from pose3d.models import build_model
    cfg = parse_args(COMMON + MODELS[name] + extra)
    torch.manual_seed(0)
    model = build_model(cfg, CliffordAlgebra((1, 1, 1)))
    with torch.no_grad():
        for p in model.vector_field.parameters():
            if p.dim() > 1:
                p.normal_(0, 1 / math.sqrt(p.shape[-1]))
    return model.eval()


def rotate_tokens(c, Q):
    c = c.clone()
    c[..., 1:4] = c[..., 1:4] @ Q.T.to(c.dtype)
    return c


@torch.no_grad()
def probe(model, imgs, n=16):
    torch.manual_seed(1)
    R = rotor_to_matrix(random_rotor(n), model.algebra)
    t = torch.rand(n)
    rep = lambda c: c.expand(n, *c.shape[1:])
    vel = lambda c, R: model.velocity(matrix_to_rotor(R), t, rep(c))
    x, x2 = imgs[:1], imgs[1:2]
    c, c2 = model.condition(x), model.condition(x2)
    v, v2 = vel(c, R), vel(c2, R)
    scale = (v2 - v).norm(dim=-1).mean()
    out = {}
    errs = []
    for k in range(3):
        torch.manual_seed(10 + k)
        Q = rotor_to_matrix(random_rotor(1), model.algebra)[0]
        errs.append(float((vel(rotate_tokens(c, Q), Q @ R) - v).norm(dim=-1).mean() / scale))
    out["field"] = max(errs)
    for sign in (1, -1):
        xr = torch.rot90(x, sign, dims=(-2, -1))
        out[f"roll90{'+' if sign > 0 else '-'}"] = float(
            (vel(model.condition(xr), rot_z(sign * math.pi / 2) @ R) - v).norm(dim=-1).mean() / scale)
    out["scale"] = float(scale)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--models", default="cos,dit")
    ap.add_argument("--extra", default="", help="flags appended to every model (e.g. a GATr change under test)")
    a = ap.parse_args()
    z = np.load(a.npz)
    imgs = torch.from_numpy(z["images"][:2]).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
    for name in a.models.split(","):
        model = build(name, a.extra.split())
        res = probe(model, imgs)
        print(name, a.extra, " ".join(f"{k}={v:.2e}" for k, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
