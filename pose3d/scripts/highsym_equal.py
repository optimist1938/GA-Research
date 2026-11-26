"""Whether a speed option of stage 2 leaves the result unchanged, on high-symmetry-PASCAL3D+.

    python scripts/highsym_equal.py --check solo --models dit i2s --root <dataset> --out DIR [--ranks N] [--images 64]
    python scripts/highsym_equal.py --check predict --models i2s --option eager --root <dataset> --out DIR

--check solo: layout solo trains in one process with the global batch where the recipe runs DDP with SyncBatchNorm
over several GPUs. The claim: BatchNorm over the N images in one process gives the output, the gradient and the
running statistics that SyncBatchNorm gives over R ranks. The model is the recipe in fp32 without compilation
(highsym_recipes.flags(model, "t4x2", n_epochs=1, speed=[]) --no-backbone_bf16 --no-gatr_compile; TF32 off), with
weights W0 drawn once. What is compared is its `conditioning`, the deterministic part of the model through which every
BatchNorm layer goes, computed three times:
  one process  W0, the first N training images in dataset order, loss (y * w).sum() / N for a fixed random tensor w
  ddp          R ranks under torch.distributed.run (this script with --role rank --dir D), W0, the trainer's
               convert_sync_bn and wrap_ddp (with --ddp_find_unused: the parts of the model outside the conditioning
               get no gradient); rank r takes the images and w at [r::R], loss_r = (y_r * w_r).sum() / (N / R)
  control      the same ranks without SyncBatchNorm (--no-sync_bn), which must differ
each in train mode (--mode eval: the running statistics, for the tests) and with torch seeded right before its forward
(Image2Sphere draws sphere points in every forward). The ranks' output is put back in dataset order (`assemble`); the
gradient is rank 0's after backward (DDP has averaged it), the running statistics are rank 0's BatchNorm buffers.
One line a model:

    EQUAL check=solo model=dit ranks=2 images=64 feature_rel=.. grad_rel=.. buffer_rel=.. control_feature_rel=.. ok=True

feature_rel = rel(one process, ddp) of the outputs, grad_rel of the gradients, buffer_rel the largest rel over the
BatchNorm buffers, control_feature_rel = rel(one process, control) of the outputs; ok when the first three are at most
1e-3 and the control's is above. --no_sync: the ddp ranks without SyncBatchNorm too (the tests: on the CPU the ranks
use gloo, and SyncBatchNorm does not run there). The ranks' output goes to <out>/equal_solo_<model>_<run>.log.

--check predict: the recipe (highsym_recipes.flags(model, "t4x2", n_epochs=1)) and the recipe plus the flags of
--option (highsym_bench.OPTIONS), the second with the weights of the first, predict the first N validation images
(256 by default) in batches of 64, torch seeded the same before each predict (the flows draw one sample). One line a
model:

    EQUAL check=predict model=i2s option=eager images=256 median_deg=.. max_deg=.. max_abs=.. ok=True

The degrees between the two predictions of an image (median, largest) and the largest difference of a rotation-matrix
entry. ok: max_abs <= 1e-3 when neither model runs its backbone under autocast on this device, else median_deg <= 0.1.

Both checks print their lines, rewrite <out>/equal.json (a list of dicts) after each model and exit with code 0
(ranks that fail stop the script with the end of their log). --extra is the last option and takes the rest of the
line: flags added to the recipe of both sides (the tests' --no-pretrained_backbone).
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]                  # pose3d/: the ranks run from here
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
from highsym_bench import OPTIONS, _save  # noqa: E402
from highsym_recipes import flags  # noqa: E402
from sym_recipes import MODELS  # noqa: E402

from pose3d.config import parse_args  # noqa: E402
from pose3d.engine import distributed  # noqa: E402

CHECKS = ("solo", "predict")
ACCEL = "t4x2"                                              # the hardware of the recipe (highsym_recipes.CHOICE)
SEED = 0
FP32 = ["--no-backbone_bf16", "--no-gatr_compile"]          # check solo: the recipe without autocast or compilation
IMAGES = {"solo": 64, "predict": 256}                       # the global batch; the images predicted
BATCH = 64                                                  # check predict: images a predict
TOLERANCE = 1e-3                    # solo: feature_rel, grad_rel, buffer_rel at most this, control_feature_rel above
MAX_ABS = 1e-3                      # predict without autocast: rotation-matrix entries
MEDIAN_DEG = 0.1                    # predict under autocast
FLOWS = ("clifford_flow", "dit_flow")                       # their predict draws samples
LINE = {"solo": ("check", "model", "ranks", "images", "feature_rel", "grad_rel", "buffer_rel", "control_feature_rel",
                 "ok"),
        "predict": ("check", "model", "option", "images", "median_deg", "max_deg", "max_abs", "ok")}
TAIL = 30                                                   # log lines in the error of failed ranks


def conditioning(cfg, model, img: torch.Tensor) -> torch.Tensor:
    """The deterministic part of the model, through which every BatchNorm layer goes."""
    name = cfg.model.name
    if name == "clifford_flow":
        return model._features(img, None)[0]
    if name == "dit_flow":
        return model.condition(img)
    if name in ("i2s_real", "wignerd"):
        return model(img)
    raise ValueError(f"no conditioning for model {name!r}")


class Conditioning(nn.Module):
    """`conditioning` as a module: what DDP wraps on the ranks."""

    def __init__(self, cfg, model):
        super().__init__()
        self.cfg, self.model = cfg, model

    def forward(self, img):
        return conditioning(self.cfg, self.model, img)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """max|a - b| / max(max|a|, 1e-12); ValueError for different shapes."""
    if a.shape != b.shape:
        raise ValueError(f"different shapes {tuple(a.shape)} and {tuple(b.shape)}")
    a, b = a.detach().double(), b.detach().double()
    return ((a - b).abs().max() / a.abs().max().clamp(min=1e-12)).item()


def _same_names(a: dict, b: dict, what: str) -> None:
    if set(a) != set(b):
        raise ValueError(f"different {what}: only in the first {sorted(set(a) - set(b))}, "
                         f"only in the second {sorted(set(b) - set(a))}")


def grad_rel(ga: dict, gb: dict) -> float:
    """The L2 norm of ga - gb over all parameters over that of ga (floored at 1e-12); ValueError when the two hold
    different parameter names."""
    _same_names(ga, gb, "parameters")
    diff = norm = torch.zeros((), dtype=torch.float64)
    for name, g in ga.items():
        g = g.detach().double()
        diff = diff + (g - gb[name].detach().double()).pow(2).sum()
        norm = norm + g.pow(2).sum()
    return (diff.sqrt() / norm.sqrt().clamp(min=1e-12)).item()


def buffer_rel(ba: dict, bb: dict) -> float:
    """The largest rel over the buffers; ValueError when the two hold different names."""
    _same_names(ba, bb, "buffers")
    return max((rel(ba[name], bb[name]) for name in ba), default=0.0)


def assemble(parts: list) -> torch.Tensor:
    """The outputs of R ranks, rank r holding the items [r::R], put back in dataset order."""
    out = parts[0].new_empty((sum(len(p) for p in parts), *parts[0].shape[1:]))
    for r, part in enumerate(parts):
        out[r::len(parts)] = part
    return out


def build(cfg) -> nn.Module:
    """The model of `cfg`, as the trainer builds it (on the CPU)."""
    from pose3d.models import build_model
    from pose3d.train import make_algebra
    return build_model(cfg, make_algebra(cfg.model.algebra_dim))


def grads(model) -> dict:
    """The gradients of the parameters that have one, on the CPU."""
    return {name: p.grad.detach().cpu().clone() for name, p in model.named_parameters() if p.grad is not None}


def bn_buffers(model) -> dict:
    """The running statistics of the BatchNorm layers (SyncBatchNorm ones too), on the CPU."""
    return {f"{name}.{key}": getattr(m, key).detach().cpu().clone()
            for name, m in model.named_modules()
            if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.track_running_stats
            for key in ("running_mean", "running_var")}


def images(cfg, split: str, indices) -> torch.Tensor:
    """The images of `split` (train, val) at `indices`, read from the dataset in order, stacked on the CPU."""
    from pose3d.datasets.highsym import highsym_datasets
    dataset = highsym_datasets(cfg)[("train", "val").index(split)]
    return torch.stack([dataset[i]["img"] for i in indices])


def _paths(root) -> list[str]:
    return ["--path_to_datasets=/tmp", f"--highsym_dir={root}"]


def solo_flags(model: str, root, extra=()) -> list[str]:
    """The trainer flags of both sides of check solo: the recipe in fp32 without compilation."""
    return [*_paths(root), *flags(model, ACCEL, n_epochs=1, speed=[]), *FP32, *extra]


def _full_fp32() -> None:
    """No TF32 in convolutions and matrix products (cuDNN uses it by default from Ampere on). Torch 2.9 warns about
    the older flags and refuses to read them once only some of the newer ones are set."""
    cudnn = torch.backends.cudnn
    if hasattr(getattr(cudnn, "conv", None), "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        cudnn.conv.fp32_precision = cudnn.rnn.fp32_precision = "ieee"
    else:
        torch.backends.cuda.matmul.allow_tf32 = cudnn.allow_tf32 = False


def _free_gpu() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def one_process(cfg, n: int, mode: str):
    """The one-process side of check solo: (W0, w, dict(y, grads, buffers)), all on the CPU."""
    torch.manual_seed(SEED)
    model = build(cfg)
    w0 = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.to(cfg.device).train(mode == "train")
    img = images(cfg, "train", range(n)).to(cfg.device)
    torch.manual_seed(SEED)
    y = conditioning(cfg, model, img)
    w = torch.randn(y.shape, generator=torch.Generator().manual_seed(SEED))
    ((y * w.to(y.device)).sum() / n).backward()
    return w0, w, dict(y=y.detach().cpu(), grads=grads(model), buffers=bn_buffers(model))


def run_ranks(model: str, root, ranks: int, n: int, mode: str, sync: bool, extra, d: Path, log: Path) -> list[dict]:
    """The ranks of check solo (this script with --role rank) on W0 and w in `d`; what each rank saved there.
    RuntimeError with the end of the log when they fail."""
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={ranks}",
           str(Path(__file__).resolve()), "--role", "rank", "--dir", str(d), "--models", model, "--root", str(root),
           "--images", str(n), "--mode", mode, *([] if sync else ["--no_sync"]), "--extra", *extra]
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 1) // ranks)))
    with open(log, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                            cwd=REPO).returncode
    if rc != 0:
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-TAIL:])
        raise RuntimeError(f"the ranks failed (exit code {rc}): {' '.join(cmd)}\nlast lines of {log}:\n{tail}")
    return [torch.load(d / f"rank{r}.pt", weights_only=True) for r in range(ranks)]


def check_solo(model: str, root, out: Path, ranks: int, n: int, mode: str = "train", no_sync: bool = False,
               extra=()) -> dict:
    """The row of check solo for `model` (the module's docstring)."""
    cfg = parse_args(solo_flags(model, root, extra))
    distributed.setup(cfg)                          # outside torchrun: only the device
    _full_fp32()
    w0, w, solo = one_process(cfg, n, mode)
    _free_gpu()                                     # the ranks need GPU 0 too
    runs = {}
    with tempfile.TemporaryDirectory(prefix="highsym_equal_") as tmp:
        for run, sync in (("ddp", not no_sync), ("control", False)):
            d = Path(tmp) / run
            d.mkdir()
            torch.save(w0, d / "w0.pt")
            torch.save(w, d / "w.pt")
            runs[run] = run_ranks(model, root, ranks, n, mode, sync, extra, d, out / f"equal_solo_{model}_{run}.log")
    ddp = runs["ddp"]
    row = dict(check="solo", model=model, ranks=ranks, images=n, mode=mode, sync=not no_sync, device=str(cfg.device),
               feature_rel=rel(solo["y"], assemble([part["y"] for part in ddp])),
               grad_rel=grad_rel(solo["grads"], ddp[0]["grads"]),
               buffer_rel=buffer_rel(solo["buffers"], ddp[0]["buffers"]),
               control_feature_rel=rel(solo["y"], assemble([part["y"] for part in runs["control"]])))
    row["ok"] = (max(row["feature_rel"], row["grad_rel"], row["buffer_rel"]) <= TOLERANCE
                 and row["control_feature_rel"] > TOLERANCE)
    return row


def rank_main(a) -> None:
    """--role rank: one rank of check solo under torch.distributed.run; saves <dir>/rank<r>.pt (y; on rank 0 also the
    gradients and the BatchNorm buffers)."""
    [model_name] = a.models
    sync = not a.no_sync
    cfg = parse_args([*solo_flags(model_name, a.root, a.extra), "--ddp_find_unused",
                      *([] if sync else ["--no-sync_bn"])])
    distributed.setup(cfg)                          # joins the process group: device, rank, world_size
    _full_fp32()
    d = Path(a.dir)
    torch.manual_seed(SEED)
    model = build(cfg)
    model.load_state_dict(torch.load(d / "w0.pt", weights_only=True))
    model.to(cfg.device)
    model = distributed.convert_sync_bn(model, cfg)
    model.train(a.mode == "train")
    net = distributed.wrap_ddp(Conditioning(cfg, model), cfg)
    r, n_ranks = cfg.rank, cfg.world_size
    img = images(cfg, "train", range(a.images)[r::n_ranks]).to(cfg.device)
    w = torch.load(d / "w.pt", weights_only=True)[r::n_ranks].to(cfg.device)
    torch.manual_seed(SEED)
    y = net(img)
    ((y * w).sum() / (a.images / n_ranks)).backward()
    saved = dict(y=y.detach().cpu())
    if r == 0:
        saved.update(grads=grads(model), buffers=bn_buffers(model))
    torch.save(saved, d / f"rank{r}.pt")
    distributed.cleanup()


def predict(cfg, model, img: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (B, 3, 3); one sample for the flows."""
    if cfg.model.name in FLOWS:
        return model.predict(img, n_samples=1)
    return model.predict(img)


def under_autocast(cfg, device) -> bool:
    """Whether the model of `cfg` runs its backbone under autocast on `device` (for dit_flow, i2s_real and wignerd
    the autocast flags count only with --torch_compile: pose3d.models._speed)."""
    from pose3d.models import _speed
    from pose3d.models.clifford_flow import backbone_autocast_dtype
    if cfg.model.name == "clifford_flow":
        half = cfg.features.backbone_bf16, cfg.features.backbone_fp16_fallback
    else:
        speed = _speed(cfg)
        half = speed["backbone_bf16"], speed["backbone_fp16_fallback"]
    return backbone_autocast_dtype(device, *half) is not None


def _nearest_rotation(m: torch.Tensor) -> torch.Tensor:
    """The nearest rotation of each matrix, in float64."""
    u, _, vh = torch.linalg.svd(m.double())
    u = torch.cat([u[..., :2], u[..., 2:] * torch.det(u @ vh)[..., None, None]], dim=-1)
    return u @ vh


def degrees(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The angle in degrees between the rotations of a and b (B, 3, 3). Both are made orthonormal in float64 first:
    on float32 matrices the arccos inside the geodesic distance reads rounding as up to 0.07 degrees."""
    from pose3d.geometry.matrix import geodesic_distance
    return torch.rad2deg(geodesic_distance(_nearest_rotation(a), _nearest_rotation(b)))


def check_predict(model: str, option: str, root, n: int, extra=()) -> dict:
    """The row of check predict for `model` and `option` (the module's docstring). The two models run one after the
    other: each holds its own evaluation grid (4.3 GB at level 5 for i2s and wignerd)."""
    recipe = [*_paths(root), *flags(model, ACCEL, n_epochs=1)]
    cfgs = [parse_args([*recipe, *extra]), parse_args([*recipe, *OPTIONS[option]["flags"], *extra])]
    for cfg in cfgs:
        distributed.setup(cfg)
    device = cfgs[0].device
    img = images(cfgs[0], "val", range(n))
    torch.manual_seed(SEED)
    weights, preds = None, []
    for cfg in cfgs:
        net = build(cfg)
        if weights is None:
            weights = {key: value.detach().clone() for key, value in net.state_dict().items()}
        else:
            net.load_state_dict(weights)
        net.to(device).eval()
        parts = []
        for start in range(0, n, BATCH):
            torch.manual_seed(SEED)
            parts.append(predict(cfg, net, img[start:start + BATCH].to(device)).float().cpu())
        preds.append(torch.cat(parts))
        del net
        _free_gpu()
    deg = degrees(*preds)
    autocast = any(under_autocast(cfg, device) for cfg in cfgs)
    row = dict(check="predict", model=model, option=option, images=n, device=str(device), autocast=autocast,
               median_deg=deg.median().item(), max_deg=deg.max().item(),
               max_abs=(preds[0] - preds[1]).abs().max().item())
    row["ok"] = row["median_deg"] <= MEDIAN_DEG if autocast else row["max_abs"] <= MAX_ABS
    return row


def _shown(value) -> str:
    return f"{value:.3g}" if isinstance(value, float) else str(value)


def line(row: dict) -> str:
    """The EQUAL line of a row."""
    return "EQUAL " + " ".join(f"{key}={_shown(row[key])}" for key in LINE[row["check"]])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", choices=CHECKS)
    ap.add_argument("--models", nargs="+", choices=MODELS)
    ap.add_argument("--root", help="the dataset directory (index.npy, images.bin)")
    ap.add_argument("--out", type=Path, help="equal.json and the ranks' logs")
    ap.add_argument("--ranks", type=int, help="solo: DDP's ranks (default: the GPUs, at least 2)")
    ap.add_argument("--images", type=int, help=f"images of each side (default: {IMAGES})")
    ap.add_argument("--option", choices=list(OPTIONS), help="predict: the option (highsym_bench.OPTIONS)")
    ap.add_argument("--mode", choices=("train", "eval"), default="train", help="solo: the mode of the model")
    ap.add_argument("--no_sync", action="store_true", help="solo: the ddp ranks without SyncBatchNorm too")
    ap.add_argument("--role", choices=("main", "rank"), default="main",
                    help="rank: one rank of check solo, started by the main role under torch.distributed.run")
    ap.add_argument("--dir", help="--role rank: W0 and w, and what the rank saves")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="flags added to the recipe of both sides; the last option")
    a = ap.parse_args(argv)
    if a.root:
        a.root = os.path.abspath(a.root)                    # the ranks run from REPO
    if a.role == "rank":
        rank_main(a)
        return 0
    if not (a.check and a.models and a.root and a.out):
        ap.error("--check, --models, --root and --out are needed")
    if a.check == "predict" and not a.option:
        ap.error("--check predict needs --option")
    n = a.images or IMAGES[a.check]
    ranks = a.ranks or max(2, torch.cuda.device_count())
    if a.check == "solo" and n % ranks:
        ap.error(f"--images {n} is not divisible by {ranks} ranks")
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for model in a.models:
        if a.check == "solo":
            row = check_solo(model, a.root, a.out, ranks, n, a.mode, a.no_sync, a.extra)
        else:
            row = check_predict(model, a.option, a.root, n, a.extra)
        print(line(row), flush=True)
        rows.append(row)
        _save(a.out / "equal.json", rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
