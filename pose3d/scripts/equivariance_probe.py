"""CPU probe of roll equivariance, before any GPU run (reports/equivariance_benchmark.md, "Equivariance error").

For each model (GATr-cos, DiT-geobias, Wigner-D) and front end (the standard square-grid lift, the polar front end of
models/polar_front.py) at random initialisation, an image x and its roll x' = roll(x, alpha) (R -> Q R, Q = R_z(alpha))
are compared:

  flows (GATr-cos, DiT-geobias): the body velocity v(x, R, t) must equal v(x', Q R, t) for an equivariant field.
      err = mean_R,t |v(x', Q R, t) - v(x, R, t)| / mean_R,t |v(x2, R, t) - v(x, R, t)|
  Wigner-D: the score s(x, R) = <Psi(x), D(R)> must satisfy s(x', Q R) = s(x, R).
      err = mean_R |s(x', Q R) - s(x, R)| / mean_R |s(x2, R) - s(x, R)|

x2 is a different image (another SYMSOL view), so err is the equivariance error in units of how much the output moves
when the input changes: 0 = exactly equivariant, ~1 = no better than an unrelated image. Also, for the polar front end,
the feature map of x' against the cyclically shifted map of x (relative error).

Usage: python scripts/equivariance_probe.py --zip symsol_dataset.zip [--out probe.json]
"""

import argparse
import io
import json
import math
import zipfile

import numpy as np
import torch
from PIL import Image

from pose3d.config import parse_args
from pose3d.geometry.rotor import matrix_to_rotor, random_rotor, rotor_to_matrix
from pose3d.models import build_model
from pose3d.models.polar_front import roll_image, rot_z

COMMON = ["--path_to_datasets", ".", "--dataset", "symsol", "--encoder", "resnet50", "--no-pretrained_backbone", "--no-ddp", "--no-gatr_compile"]
FLOW = ["--model", "clifford_flow", "--cond_tokens", "spherecloud", "--pose_tokens", "frame_pin",
        "--condition_head", "none", "--dircloud_scalars", "64", "--gatr_mv_channels", "8", "--gatr_s_channels", "32",
        "--no-gatr_zero_readout", "--no-conv_adapter"]
MODELS = {
    "gatr_cos": FLOW + ["--vector_field", "gatr", "--gatr_attention", "cosdir", "--gatr_heads", "8"],
    "dit_geobias": FLOW + ["--vector_field", "dit_geobias"],
    "wignerd": ["--model", "wignerd"],
}
ANGLES = (360 / 28, 2 * 360 / 28, 5.0, 20.0, 45.0, 90.0, 137.0, 180.0)


def load_images(zip_path, names):
    z = zipfile.ZipFile(zip_path)
    out = []
    for n in names:
        img = np.asarray(Image.open(io.BytesIO(z.read(n))).convert("RGB"), dtype=np.float32) / 255.0
        out.append(torch.from_numpy(img).permute(2, 0, 1))
    return torch.stack(out)


def build(name, polar):
    argv = COMMON + MODELS[name] + (["--polar_front"] if polar else [])
    cfg = parse_args(argv)
    from clifford.algebra.cliffordalgebra import CliffordAlgebra
    torch.manual_seed(0)
    model = build_model(cfg, CliffordAlgebra((1, 1, 1)))
    if name != "wignerd":
        with torch.no_grad():          # random readout weights so the field is not ~constant at init
            for p in model.vector_field.parameters():
                if p.dim() > 1:
                    p.normal_(0, 1 / math.sqrt(p.shape[-1]))
    return model.eval()


@torch.no_grad()
def flow_err(model, x, x2, alpha, n=16):
    torch.manual_seed(1)
    R = rotor_to_matrix(random_rotor(n), model.algebra)
    t = torch.rand(n)
    Q = rot_z(math.radians(alpha))
    xr = roll_image(x, math.radians(alpha))
    c, cr, c2 = model.condition(x), model.condition(xr), model.condition(x2)
    rep = lambda c: c.expand(n, *c.shape[1:])
    v = model.velocity(matrix_to_rotor(R), t, rep(c))
    vr = model.velocity(matrix_to_rotor(Q @ R), t, rep(cr))
    v2 = model.velocity(matrix_to_rotor(R), t, rep(c2))
    return float((vr - v).norm(dim=-1).mean() / (v2 - v).norm(dim=-1).mean())


@torch.no_grad()
def wigner_err(model, x, x2, alpha, n=256):
    from e3nn import o3
    from image2sphere import so3_utils
    torch.manual_seed(1)
    R = o3.rand_matrix(n)
    Q = rot_z(math.radians(alpha))
    xr = roll_image(x, math.radians(alpha))

    def score(img, rots):
        psi = model.forward(img).squeeze(1)
        if getattr(model, "transpose_labels", False):     # the polar Wigner-D scores at R^T (models/wignerd.py)
            rots = rots.transpose(-1, -2)
        return (psi @ so3_utils.flat_wigner(model.lmax, *o3.matrix_to_angles(rots)).T).squeeze(0)

    s, sr, s2 = score(x, R), score(xr, Q @ R), score(x2, R)
    return float((sr - s).abs().mean() / (s2 - s).abs().mean())


@torch.no_grad()
def fmap_shift_err(model, name, x, cells):
    """Relative error of the polar feature map of the image rolled by `cells` cells against the shifted map."""
    enc = model.net.encoder if name == "wignerd" else model.adapter.backbone
    m = enc(x).shape[-1]
    alpha = 2 * math.pi * cells / m
    f, fr = enc(x), enc(roll_image(x, alpha))
    return float((fr - torch.roll(f, cells, dims=-1)).norm() / f.norm())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--models", default="gatr_cos,dit_geobias,wignerd")
    a = ap.parse_args()
    imgs = load_images(a.zip, ["test/images/tet_00000.png", "test/images/tet_00001.png"])
    x, x2 = imgs[:1], imgs[1:]
    results = {}
    for name in a.models.split(","):
        for polar in (False, True):
            model = build(name, polar)
            key = f"{name}/{'polar' if polar else 'standard'}"
            row = {}
            for alpha in ANGLES:
                row[f"{alpha:.2f}"] = (wigner_err if name == "wignerd" else flow_err)(model, x, x2, alpha)
            if polar:
                row["fmap_shift_1cell"] = fmap_shift_err(model, name, x, 1)
                row["fmap_shift_7cells"] = fmap_shift_err(model, name, x, 7)
            results[key] = row
            print(key, " ".join(f"{k}:{v:.3g}" for k, v in row.items()), flush=True)
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
