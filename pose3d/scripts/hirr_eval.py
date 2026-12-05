"""Benchmark evaluation of one trained run of the high-irreps n-gon benchmark (engine/hirr_eval.py for the metrics).

    python scripts/hirr_eval.py --checkpoint RUN.pth --out RUN.hirr.json [--views 300] [--samples 32] -- <the run's flags>

The run's own flags rebuild the model and the test set (datasets/ngon.py NgonSet); the weights come from the checkpoint
`python -m pose3d` saves at the end (<run_name>.pth). Point estimates and samples:
  * flows (clifford_flow, any vector field): K samples by the Euler sampler (engine/grid_likelihood.sample_flow, 20
    steps) from the uniform distribution; the point estimate is their geodesic medoid.
  * Wigner-D (--model wignerd): the scores <Psi, D(R)> on the SO(3) HEALPix grid of level --grid_level (4: 294,912
    rotations, ~3.75 deg; the level-5 matrix is 42 GB at L = 14), built in chunks; the argmax is then refined by three
    rounds of a 7^3 local search (half-widths 3, 1 and 1/3 deg) on <Psi, D(R)> itself, so the estimate is not limited by
    the grid. Samples: K grid rotations drawn with probability proportional to max(score, 0).
Writes the per-shape summaries and the pooled ones (all shapes; the shapes with n >= 7) as JSON and prints one
HIRR_SHAPE line per shape and a HIRR_POOLED line.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pose3d.config import parse_args  # noqa: E402
from pose3d.engine import hirr_eval as he  # noqa: E402


def medoid(samples: torch.Tensor) -> torch.Tensor:
    """(B, 3, 3): the sample with the least summed geodesic angle to the others, samples (B, K, 3, 3)."""
    tr = torch.einsum("bkij,blij->bkl", samples, samples)
    d = torch.arccos(((tr - 1) / 2).clamp(-1, 1)).sum(-1)
    return samples[torch.arange(len(samples)), d.argmin(-1)]


class WignerScorer:
    def __init__(self, model, level, device, chunk=32768):
        from e3nn import o3
        from image2sphere import so3_utils
        self.model, self.lmax, self.o3, self.su = model, model.lmax, o3, so3_utils
        a, b, g = (t.to(device) for t in so3_utils.so3_healpix_grid(rec_level=level))
        m = (self.lmax + 1) * (2 * self.lmax + 1) * (2 * self.lmax + 3) // 3
        self.wig = torch.empty(m, a.numel(), device=device)
        for i in range(0, a.numel(), chunk):
            self.wig[:, i:i + chunk] = so3_utils.flat_wigner(self.lmax, a[i:i + chunk], b[i:i + chunk], g[i:i + chunk]).T
        self.rots = o3.angles_to_matrix(a, b, g).float()
        print(f"Wigner-D grid: level {level}, {a.numel()} rotations, L = {self.lmax}, matrix "
              f"{self.wig.numel() * 4 / 1e9:.1f} GB", flush=True)

    def score_at(self, psi, rots):
        """<Psi_b, D(R_bj)> for rots (B, J, 3, 3) -> (B, J)."""
        b, j = rots.shape[:2]
        flat = rots.reshape(-1, 3, 3).double()
        u, _, vh = torch.linalg.svd(flat)
        flat = u @ vh
        abg = self.o3.matrix_to_angles(flat)
        w = self.su.flat_wigner(self.lmax, *abg).float().view(b, j, -1)
        return (w * psi[:, None]).sum(-1)

    @torch.no_grad()
    def __call__(self, img, k):
        psi = self.model.forward(img).squeeze(1).float()
        scores = psi @ self.wig                                                       # (B, Q)
        best = self.rots[scores.argmax(1)]                                            # (B, 3, 3)
        for radius in (3.0, 1.0, 1.0 / 3):
            cand = best[:, None] @ he.local_offsets(radius, 7, img.device)[None]      # (B, 343, 3, 3)
            s = self.score_at(psi, cand)
            best = cand[torch.arange(len(cand)), s.argmax(1)]
        p = scores.clamp(min=0)
        p = torch.where(p.sum(1, keepdim=True) > 0, p, torch.ones_like(p))
        idx = torch.multinomial(p, k, replacement=True)
        return best, self.rots[idx]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", type=int, default=300, help="test views per shape (the first ones)")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--grid_level", type=int, default=4)
    ap.add_argument("--batch", type=int, default=50)
    a, rest = ap.parse_known_args(argv)
    rest = [r for r in rest if r != "--"]
    cfg = parse_args(rest)
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.device = device

    from pose3d.datasets.ngon import NgonSet, parse_shape, shape_group, split_shapes
    from pose3d.models import build_model
    from pose3d.train import make_algebra
    model = build_model(cfg, make_algebra(cfg.model.algebra_dim)).to(device).eval()
    state = torch.load(a.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    d = cfg.data
    shapes = split_shapes(d.symsol_test_shapes) or split_shapes(d.symsol_shapes)
    is_wigner = cfg.model.name == "wignerd"
    if is_wigner:
        scorer = WignerScorer(model, a.grid_level, device)
    else:
        from pose3d.engine.grid_likelihood import sample_flow

    results, pooled_all, pooled_hi = {}, None, None
    t0 = time.time()
    accs = {}
    for shape in shapes:
        ds = NgonSet(cfg.run.path_to_datasets, d.symsol_dir, False, (shape,), num_views=a.views, max_tilt=d.symsol_max_tilt)
        kind, n = parse_shape(shape)
        acc = he.Accumulator(torch.from_numpy(shape_group(shape)).float(), dihedral=kind == "prism")
        for i in range(0, len(ds), a.batch):
            idx = range(i, min(i + a.batch, len(ds)))
            img = torch.stack([ds[j]["img"] for j in idx]).to(device)
            rot, tilt = ds.rot[i:idx[-1] + 1].to(device), ds.tilt[i:idx[-1] + 1]
            with torch.no_grad():
                if is_wigner:
                    pred, samples = scorer(img, a.samples)
                else:
                    samples = sample_flow(model, model.condition(img), a.samples).view(len(img), a.samples, 3, 3).float()
                    pred = medoid(samples)
            acc.add(rot, tilt, pred, samples)
        s = acc.summary()
        results[shape] = s
        accs[shape] = acc
        print(he.spectrum_line(shape, s), f"({time.time() - t0:.0f}s)", flush=True)
    # pooled: medians over every image of the listed shapes
    def pool(names):
        err = np.concatenate([torch.cat(accs[x].err).numpy() for x in names])
        return dict(shapes=list(names), n=int(len(err)), median=float(np.median(err)), acc2=float((err < 2).mean()),
                    acc5=float((err < 5).mean()), acc15=float((err < 15).mean()),
                    class_mean_median=float(np.mean([results[x]["median"] for x in names])))
    hi = [x for x in shapes if parse_shape(x)[1] >= 7]
    lo = [x for x in shapes if parse_shape(x)[1] < 7]
    summary = dict(all=pool(shapes), **({"n_ge_7": pool(hi)} if hi else {}), **({"n_lt_7": pool(lo)} if lo else {}))
    for k, v in summary.items():
        print(f"HIRR_POOLED {k} n={v['n']} median={v['median']:.2f} class_mean_median={v['class_mean_median']:.2f} "
              f"acc2={v['acc2']:.3f} acc5={v['acc5']:.3f} acc15={v['acc15']:.3f}", flush=True)
    out = dict(run=cfg.run.run_name, model=cfg.model.name, vector_field=cfg.flow.vector_field,
               views=a.views, samples=a.samples, grid_level=a.grid_level if is_wigner else None,
               shapes=results, pooled=summary, wall_s=round(time.time() - t0, 1))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"HIRR_DONE {a.out} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
