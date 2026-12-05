"""N-gon evaluation (--symsol_shapes runs, datasets/ngon.py): does the predicted distribution have the test shape's n-fold
symmetry, also for an n never seen in training?

The usual symmetry-aware error scores one prediction per image (nearest equivalent pose), so it cannot tell a model that
spreads its samples over all n equivalent poses from one that always answers one of them, nor a model that answers the
n-fold set of the test shape from one that answers the m-fold set of a training shape (each m-fold mode within
180/(n m)-ish of some n-fold pose still scores well on the nearest-equivalent error). This evaluation keeps S samples per
test image and measures the symmetry of the sample set itself.

Notation. R: the rendered pose of a test image (object frame -> camera frame), n: the order of the test shape's turn
group C_n = {Rz(2 pi j / n), j = 0..n-1} about the object axis e3, and S_s, s = 1..S: the model's samples for that image.
M_s = R^T S_s is sample s seen in the object frame; M_s = Rz(2 pi j / n) for some j exactly when S_s is a correct pose.
Swing-twist decomposition of M_s about e3: M_s = W_s Rz(phi_s), where Rz(phi_s) is a turn about e3 (the twist,
phi_s in (-pi, pi]) and W_s a turn about an axis perpendicular to e3 (the swing).

Per image, from the S samples:
* ne_err: the nearest-equivalent error of each sample, min_j angle(M_s, Rz(2 pi j / n)) in degrees (the median over
  samples is reported);
* axis_err: the swing angle, angle(M_s e3, e3) in degrees: how far the predicted object axis is from the true one;
* the twist spectrum R_k = | (1/S) sum_s exp(i k phi_s) |, k = 1..K (K = 16). For samples spread evenly over the n
  correct poses R_k = 1 when n divides k and ~0 otherwise; one mode only (collapse) gives R_k ~ 1 for every k; the
  m-fold set of a training shape m gives the peaks at multiples of m (memorisation). With S samples drawn from a
  distribution whose true R_k is 0, E R_k ~ sqrt(pi / (4 S)) (the noise floor, 0.16 for S = 32);
* R_k is blind to WHERE the k-fold set sits; two phase-aware numbers fix that. A_n = mean over images of
  Re((1/S) sum_s exp(i n phi_s)): 1 when the samples form the n-fold set at the true turn, 0 when they form it at a
  random turn or form no n-fold set. psi = arg((1/S) sum_s exp(i n phi_s)) / n, in degrees on (-180/n, 180/n]: the turn
  offset of the predicted n-fold set; |psi| is uniform on [0, 180/n] (median 90/n) for a random offset;
* dominant order: per image, the k in 3..K with the largest R_k; dom_n / dom_train = the fraction of images whose
  dominant order is n / an order seen in training other than n (memorisation);
* shares: the fraction of samples whose twist is nearest to each of the n correct twists 2 pi j / n; coverage = the
  fraction of the n poses that receive at least half their fair share 1 / (2 n); eff_modes = exp(entropy of shares) / n
  (1: even spread over all n poses, 1/n: one pose). Both carry multinomial noise when S / n is small (with S = 64 and
  n = 13, an exactly even sampler still shows coverage ~ 0.9 and eff_modes ~ 0.9).
Grid models (Wigner-D, Image2Sphere) also give their score along the ring R Rz(phi), phi on a 5 degree grid, whose
Fourier magnitudes |F_k| / F_0 (k = 1..K) are the density's own twist spectrum, free of sampling noise.

Rank 0 prints one NGON line per test shape and NGON_TEMPERATURE lines (the learned inverse temperatures of GATr-cos
attention, per block and head), and writes <out>/<run_name>.ngon.npz. Analysis across runs: scripts/ngon_report.py.
"""
import math
import time

import numpy as np
import torch

K_MAX = 16


# ---- pure metrics (numpy), unit-tested in tests/test_ngon_eval.py ------------------------------------------------------

def twist_and_axis(M: np.ndarray):
    """(twist phi in radians (...), axis error in degrees (...)) of rotations M (..., 3, 3) about e3.

    The swing-twist split M = W Rz(phi): with the quaternion (w, x, y, z) of M, the twist quaternion is (w, 0, 0, z)
    normalised, so phi = 2 atan2(z, w); the swing moves e3 to M e3, so the axis error is acos(M_33).
    """
    M = np.asarray(M, dtype=np.float64)
    # quaternion components w, z up to a common sign (enough for atan2 of the twist): w = sqrt(1 + tr) / 2 is unstable
    # near half turns, so use the standard branch-free pair 4 w z = M_10 - M_01, 4 w^2 = 1 + tr.
    tr = M[..., 0, 0] + M[..., 1, 1] + M[..., 2, 2]
    w2 = np.clip(1 + tr, 0, None)                   # = 4 w^2
    wz = M[..., 1, 0] - M[..., 0, 1]                # = 4 w z
    # z^2 from 4 z^2 = 1 - M00 - M11 + M22; sign of z from wz (w >= 0 chosen)
    z2 = np.clip(1 - M[..., 0, 0] - M[..., 1, 1] + M[..., 2, 2], 0, None)
    w = np.sqrt(w2)
    z = np.sqrt(z2) * np.where(wz >= 0, 1.0, -1.0)
    phi = 2 * np.arctan2(z, w)
    phi = (phi + np.pi) % (2 * np.pi) - np.pi
    axis = np.degrees(np.arccos(np.clip(M[..., 2, 2], -1, 1)))
    return phi, axis


def nearest_equivalent_error(M: np.ndarray, n: int) -> np.ndarray:
    """min_j angle(M, Rz(2 pi j / n)) in degrees, for rotations M (..., 3, 3)."""
    M = np.asarray(M, dtype=np.float64)
    best = np.full(M.shape[:-2], np.inf)
    for j in range(n):
        a = 2 * np.pi * j / n
        c, s = math.cos(a), math.sin(a)
        # trace(Rz(a)^T M) = c (M00 + M11) + s (M10 - M01) + M22
        tr = c * (M[..., 0, 0] + M[..., 1, 1]) + s * (M[..., 1, 0] - M[..., 0, 1]) + M[..., 2, 2]
        best = np.minimum(best, np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1))))
    return best


def twist_spectrum(phi: np.ndarray, k_max: int = K_MAX) -> np.ndarray:
    """R_k = |mean over the last axis of exp(i k phi)|, k = 1..k_max: (..., k_max)."""
    k = np.arange(1, k_max + 1)
    e = np.exp(1j * phi[..., None, :] * k[:, None])            # (..., K, S)
    return np.abs(e.mean(-1))


def aligned_strength(phi: np.ndarray, n: int):
    """(A_n per image (...), psi in degrees per image (...)) of twists phi (..., S): see the module docstring."""
    z = np.exp(1j * n * phi).mean(-1)
    return z.real, np.degrees(np.angle(z)) / n


def dominant_order(phi: np.ndarray, k_min: int = 3, k_max: int = K_MAX) -> np.ndarray:
    """Per image (...), the k in k_min..k_max with the largest R_k."""
    spec = twist_spectrum(phi, k_max)[..., k_min - 1:]
    return np.argmax(spec, -1) + k_min


def mode_shares(phi: np.ndarray, n: int) -> np.ndarray:
    """(..., n): the fraction of samples (last axis of phi) whose twist is nearest to 2 pi j / n, j = 0..n-1."""
    j = np.rint(phi * n / (2 * np.pi)).astype(np.int64) % n
    return (j[..., None] == np.arange(n)).mean(-2)


def coverage_and_spread(shares: np.ndarray):
    """(coverage, eff_modes) of shares (..., n): see the module docstring."""
    n = shares.shape[-1]
    coverage = (shares >= 0.5 / n).mean(-1)
    p = np.clip(shares, 1e-12, 1)
    entropy = -(shares * np.log(p)).sum(-1)
    return coverage, np.exp(entropy) / n


def ring_spectrum(ring: np.ndarray, k_max: int = K_MAX) -> np.ndarray:
    """|F_k| / F_0 of a non-negative density sampled on an even ring (..., steps), k = 1..k_max."""
    f = np.fft.rfft(np.clip(ring, 0, None), axis=-1)
    return np.abs(f[..., 1:k_max + 1]) / np.clip(np.abs(f[..., :1]), 1e-30, None)


def noise_floor(samples: int) -> float:
    """E|mean of S unit phasors with uniform phases| ~ sqrt(pi / (4 S)) (Rayleigh mean)."""
    return math.sqrt(math.pi / (4 * samples))


def summarize_shape(M: np.ndarray, n: int, ring=None, k_max: int = K_MAX, train_ns=()) -> dict:
    """Metrics of one test shape from samples in the object frame M (N images, S samples, 3, 3)."""
    phi, axis = twist_and_axis(M)
    spec = twist_spectrum(phi, k_max)                        # (N, K)
    shares = mode_shares(phi, n)                             # (N, n)
    cov, eff = coverage_and_spread(shares)
    ne = nearest_equivalent_error(M, n)                      # (N, S)
    mean_spec = spec.mean(0)
    A, psi = aligned_strength(phi, n)
    dom = dominant_order(phi, 3, k_max)
    out = dict(n=n, images=M.shape[0], samples=M.shape[1],
               ne_med=float(np.median(ne)), ne_img_med=float(np.median(np.median(ne, 1))),
               acc5=float((ne < 5).mean()), axis_med=float(np.median(axis)),
               spectrum=mean_spec, peak_k=int(np.argmax(mean_spec) + 1),
               R_n=float(mean_spec[n - 1]) if n <= k_max else float("nan"),
               coverage=float(cov.mean()), eff_modes=float(eff.mean()), noise=noise_floor(M.shape[1]),
               A_n=float(A.mean()), psi_med=float(np.median(np.abs(psi))),
               dom_n=float((dom == n).mean()),
               dom_train=float(np.isin(dom, [k for k in train_ns if k != n]).mean()) if train_ns else float("nan"),
               dom_hist={int(k): float((dom == k).mean()) for k in np.unique(dom)})
    if ring is not None:
        rs = ring_spectrum(ring, k_max).mean(0)
        out["ring_spectrum"] = rs
        out["ring_peak_k"] = int(np.argmax(rs) + 1)
        out["ring_flatness"] = float(np.mean(np.clip(ring, 0, None).min(-1) / np.clip(ring.max(-1), 1e-30, None)))
    return out


def format_line(name: str, split: str, m: dict) -> str:
    spec = " ".join(f"{v:.2f}" for v in m["spectrum"])
    line = (f"NGON shape={name} n={m['n']} split={split} images={m['images']} S={m['samples']} "
            f"ne_med={m['ne_med']:.2f} ne_img_med={m['ne_img_med']:.2f} acc5={m['acc5']:.3f} axis_med={m['axis_med']:.2f} "
            f"R_n={m['R_n']:.3f} peak_k={m['peak_k']} coverage={m['coverage']:.3f} eff_modes={m['eff_modes']:.3f} "
            f"A_n={m['A_n']:.3f} psi_med={m['psi_med']:.2f} dom_n={m['dom_n']:.2f} dom_train={m['dom_train']:.2f} "
            f"noise={m['noise']:.2f} R_1..{len(m['spectrum'])}=[{spec}]")
    if "ring_spectrum" in m:
        line += (f" ring_peak_k={m['ring_peak_k']} ring_flatness={m['ring_flatness']:.3f} ring_F_1..="
                 f"[{' '.join(f'{v:.2f}' for v in m['ring_spectrum'])}]")
    return line


def split_of(n: int, train_ns) -> str:
    """in (n seen in training), interp (inside the training range), extrap (beyond it)."""
    if n in train_ns:
        return "in"
    return "interp" if min(train_ns) < n < max(train_ns) else "extrap"


# ---- model side ---------------------------------------------------------------------------------------------------------

def attention_temperatures(model) -> list:
    """[(module name, inverse temperatures per head)] of every cosine-attention module (models/cos_attention.py)."""
    out = []
    for name, mod in model.named_modules():
        if hasattr(mod, "log_scale") and hasattr(mod, "max_scale"):
            s = mod.log_scale.detach().float().clamp(max=math.log(mod.max_scale)).exp().cpu().numpy()
            out.append((name, s))
    return out


@torch.no_grad()
def ngon_evaluation(model, cfg, run=None) -> dict:
    """Score --ngon_eval_views test images per test shape with --ngon_eval_samples samples each (rank 0 only)."""
    from pose3d.datasets.ngon import NgonSet, parse_shape, split_shapes
    from pose3d.engine.distributed import is_main
    from pose3d.engine.highsym_modes import GRID_MODELS, _flow_samples, _grid_outputs, _unwrap
    from pose3d.engine.sym_eval import out_dir

    if not is_main():
        return {}
    d = cfg.data
    S, views = int(d.ngon_eval_samples), int(d.ngon_eval_views)
    train_shapes = split_shapes(d.symsol_shapes)
    test_shapes = split_shapes(d.symsol_test_shapes) or train_shapes
    train_ns = {parse_shape(s)[1] for s in train_shapes}
    kind = cfg.model.name if cfg.model.name in GRID_MODELS else "flow"
    device = cfg.device
    model.eval()
    model.to(device)
    torch.manual_seed(4321)
    for name, s in attention_temperatures(_unwrap(model)):
        print(f"NGON_TEMPERATURE {name} " + " ".join(f"{v:.1f}" for v in s), flush=True)
    arrays, results, t0 = {}, {}, time.time()
    batch = max(1, int(d.ngon_eval_batch))
    for shape in test_shapes:
        kind_, n = parse_shape(shape)
        ds = NgonSet(cfg.run.path_to_datasets, d.symsol_dir, False, (shape,), num_views=views,
                     max_tilt=d.symsol_max_tilt)
        Ms, rings = [], []
        for start in range(0, len(ds), batch):
            items = [ds[i] for i in range(start, min(len(ds), start + batch))]
            img = torch.stack([it["img"] for it in items]).to(device)
            rot = torch.stack([it["rot"] for it in items]).to(device).float()
            cls = torch.stack([it["cls_eval"] for it in items]).to(device)
            if kind == "flow":
                samples = _flow_samples(model, img, cls, S)
            else:
                samples, ring, _, _ = _grid_outputs(model, img, rot, S, kind)
                rings.append(ring.float().cpu().numpy())
            Ms.append(torch.einsum("bji,bsjk->bsik", rot, samples.float().to(rot.device)).cpu().numpy())
        M = np.concatenate(Ms)
        ring = np.concatenate(rings) if rings else None
        m = summarize_shape(M, n, ring, train_ns=tuple(sorted(train_ns)))
        if kind_ == "prism":
            m["note"] = "prism: twist metrics use C_n only (half-turn equivalents ignored)"
        split = split_of(n, train_ns)
        results[shape] = dict(m, split=split)
        print(format_line(shape, split, m) + f" t={time.time() - t0:.0f}s", flush=True)
        arrays[f"{shape}_M"] = M.astype(np.float32)
        if ring is not None:
            arrays[f"{shape}_ring"] = ring.astype(np.float32)
    try:
        from pose3d.engine.highsym_eval import run_name
        path = out_dir(cfg) / f"{run_name(cfg)}.ngon.npz"
        np.savez_compressed(path, **arrays)
        print(f"NGON_DONE shapes={len(test_shapes)} samples={S} kind={kind} wall={time.time() - t0:.0f}s -> {path}",
              flush=True)
    except Exception as e:                                    # the printed lines are the record; the npz is a bonus
        print(f"NGON_DONE (npz not written: {e!r})", flush=True)
    if run is not None:
        flat = {}
        for shape, m in results.items():
            for key in ("ne_med", "axis_med", "R_n", "peak_k", "coverage", "eff_modes"):
                flat[f"ngon/{shape}/{key}"] = m[key]
        try:
            run.summary.update(flat)
        except Exception:
            pass
    return results
