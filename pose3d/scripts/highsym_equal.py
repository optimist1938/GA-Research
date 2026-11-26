"""Whether a speed option of stage 2 leaves the result unchanged, on high-symmetry-PASCAL3D+.

    python scripts/highsym_equal.py --check solo --models dit i2s --root <dataset> --out DIR [--ranks N] [--images 32] [--limit 900]
    python scripts/highsym_equal.py --check predict --models i2s --option eager --root <dataset> --out DIR

--check solo: layout solo trains in one process with the global batch where the recipe runs DDP with SyncBatchNorm
over several GPUs. The claim: BatchNorm over the N images in one process gives the output, the gradient and the
running statistics that SyncBatchNorm gives over R ranks. The model is the recipe without autocast or compilation
(highsym_recipes.flags(model, "t4x2", n_epochs=1, speed=[]) --no-backbone_bf16 --no-gatr_compile; TF32 off), with
weights W0 drawn once in float32 and run in float64 (--dtype float64, the default; --dtype float32 for the float32
run). In float32 the gradient cannot be judged: forward rounding is amplified in the gradient of a deep ReLU network
(units whose sign flips). On 2 x T4 (dit, 64 images, float32) features and buffers agreed (4.6e-5, 1.5e-6) but
grad_rel was 9.4e-3; on the CPU one process with the same batch in two orders gives grad_rel up to 8e-5 in float32 and
about 1e-11 in float64. N is 32 by default (float64 doubles the memory, the one-process side holds all N images on one
GPU, and the identity does not depend on the batch size). What is compared is the model's `conditioning`, the
deterministic part of the model through which every BatchNorm layer goes, computed three times:
  one process  W0, the first N training images in dataset order, loss (y * w).sum() / N for a fixed random tensor w
  ddp          R ranks under torch.distributed.run (this script with --role rank --dir D), W0, the trainer's
               convert_sync_bn and wrap_ddp (with --ddp_find_unused: the parts of the model outside the conditioning
               get no gradient); rank r takes the images and w at [r::R], loss_r = (y_r * w_r).sum() / (N / R)
  control      the same ranks without SyncBatchNorm (--no-sync_bn), which must differ
each in train mode (--mode eval: the running statistics, for the tests) and with torch seeded right before its forward
(Image2Sphere draws sphere points in every forward). The model is converted to --dtype after W0 is loaded (on the
ranks after convert_sync_bn, before wrap_ddp), the images and w too; a model that cannot run in that dtype stops the
check with an error naming the model and the dtype (no fall-back). The ranks' output is put back in dataset order
(`assemble`); the gradient is rank 0's after backward (DDP has averaged it), the running statistics are rank 0's
BatchNorm buffers. One line a model:

    EQUAL check=solo model=dit ranks=2 images=32 dtype=float64 feature_rel=.. grad_rel=.. buffer_rel=.. control_feature_rel=.. ok=True

feature_rel = rel(one process, ddp) of the outputs, grad_rel of the gradients, buffer_rel the largest rel over the
BatchNorm buffers, control_feature_rel = rel(one process, control) of the outputs; ok when the first three are at most
1e-3 and the control's is above. --no_sync: the ddp ranks without SyncBatchNorm too (the tests: on the CPU the ranks
use gloo, and SyncBatchNorm does not run there). The ranks' output goes to <out>/equal_solo_<model>_<run>.log. Each
launch of the ranks runs through highsym_bench.run_group with a limit of --limit seconds (900): on a timeout torchrun
and every rank (torchrun starts each in a session of its own) are killed. While `main` runs the script is a child
subreaper, so ranks that a dead torchrun left behind become its children and are killed after the launch.

--check predict: the recipe (highsym_recipes.flags(model, "t4x2", n_epochs=1)) and the recipe plus the flags of
--option (highsym_bench.OPTIONS) predict the first N validation images (256 by default) in batches of 64, torch seeded
the same before each predict (the flows draw one sample), in eval mode. The recipe's model is built first (seeded);
every floating-point parameter tensor of it that is entirely zero is filled with seeded normal noise (std 0.02):
fresh weights have such tensors, and DiT's zero read-out alone makes its predict return the seeded random start
whatever the image. The option's model loads those weights. An option the check cannot see is refused (ValueError,
before anything is built): one that does not apply to the model here (OPTIONS[...]["applies"]), or whose two
configurations have the same backbone autocast on this device and the same compiled modules (preload_gpu, nccl_p2p,
eager without --torch_compile). One line a model:

    EQUAL check=predict model=i2s option=eager images=256 filled=.. image_dependent=.. feature_rel=.. median_deg=.. max_deg=.. max_abs=.. ok=True

filled: the tensors filled. image_dependent: the recipe's predictions change (max abs > 1e-6) when the images of each
batch are rolled by one position, the same seed before each predict; predictions that ignore the image prove nothing.
feature_rel: the largest rel over the batches between the two models' `conditioning` (same seed before each; evidence
for the reader, not part of ok). The degrees between the two predictions of an image (median, largest; inf for a
non-finite prediction) and the largest difference of a rotation-matrix entry. ok: every prediction finite,
image_dependent, and max_abs <= 1e-3 when neither model runs its backbone under autocast on this device, else
median_deg <= 0.1.

Both checks print their lines, rewrite <out>/equal.json (a list of dicts) after each model and exit with code 0. A
model whose check raises (ranks that fail or time out, the GPU's memory, ...) gets a row with ok False and `error` (the
exception; for the ranks the timeout or the exit code and the end of their log), its traceback on stderr and its EQUAL
line (None for what it did not measure) followed by `EQUAL_FAILED check=.. model=..: <error>`; the next model goes on.
--extra is the last option and takes the rest of the line: flags added to the recipe of both sides (the tests'
--no-pretrained_backbone).
"""
import argparse
import contextlib
import math
import os
import sys
import tempfile
import traceback
from pathlib import Path

import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]                  # pose3d/: the ranks run from here
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
from highsym_bench import OPTIONS, _become_subreaper, _save, _subreaper, native_bf16, run_group  # noqa: E402
from highsym_recipes import CHOICE, flags  # noqa: E402
from sym_recipes import MODELS  # noqa: E402

from pose3d.config import parse_args  # noqa: E402
from pose3d.engine import distributed  # noqa: E402

CHECKS = ("solo", "predict")
ACCEL = "t4x2"                                              # the hardware of the recipe (highsym_recipes.CHOICE)
SEED = 0
FP32 = ["--no-backbone_bf16", "--no-gatr_compile"]          # check solo: the recipe without autocast or compilation
IMAGES = {"solo": 32, "predict": 256}           # solo: one GPU holds all of them in float64; predict: images predicted
DTYPES = ("float64", "float32")                             # check solo: the first is the default
BATCH = 64                                                  # check predict: images a predict
TOLERANCE = 1e-3                    # solo: feature_rel, grad_rel, buffer_rel at most this, control_feature_rel above
MAX_ABS = 1e-3                      # predict without autocast: rotation-matrix entries
MEDIAN_DEG = 0.1                    # predict under autocast
FILL_STD = 0.02                     # predict: the noise put into the reference's parameters that are entirely zero
IMAGE_DEPENDENT = 1e-6              # predict: image_dependent when rolling the batches moves a prediction more (max abs)
FLOWS = ("clifford_flow", "dit_flow")                       # their predict draws samples
LINE = {"solo": ("check", "model", "ranks", "images", "dtype", "feature_rel", "grad_rel", "buffer_rel",
                 "control_feature_rel", "ok"),
        "predict": ("check", "model", "option", "images", "filled", "image_dependent", "feature_rel", "median_deg",
                    "max_deg", "max_abs", "ok")}
LIMIT = 900                                 # seconds one launch of the ranks may run (--limit)
TORCHRUN = [sys.executable, "-m", "torch.distributed.run"]  # the ranks' launcher (the tests replace it)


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
    """The trainer flags of both sides of check solo: the recipe without autocast or compilation, in the layout ddp
    whatever CHOICE says (the ranks are a DDP run; the one process is given all the images by the check itself)."""
    return [*_paths(root), *flags(model, ACCEL, n_epochs=1, layout="ddp", speed=[]), *FP32, *extra]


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


def to_dtype(model, dtype: str):
    """`model` with its floating-point parameters and buffers in `dtype` (float64: .double(), float32: .float())."""
    return model.double() if dtype == "float64" else model.float()


@contextlib.contextmanager
def _naming(model: str, dtype: str):
    """Any error inside is raised again as a RuntimeError naming the model and the dtype: a module of the conditioning
    that cannot run in `dtype` stops the check, with no fall-back to float32."""
    try:
        yield
    except Exception as e:
        raise RuntimeError(f"{model} in {dtype}: {type(e).__name__}: {e}") from e


def _require_dtype(y: torch.Tensor, dtype: str) -> None:
    if y.dtype != getattr(torch, dtype):
        raise TypeError(f"the conditioning returned {y.dtype}, not {dtype}")


def one_process(cfg, n: int, mode: str, dtype: str = "float64"):
    """The one-process side of check solo: (W0 as built, w (float32), dict(y, grads, buffers) in `dtype`), all on the
    CPU. The model runs in `dtype` from W0 on, the images and w too; an error names the model and the dtype."""
    torch.manual_seed(SEED)
    model = build(cfg)
    w0 = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.to(cfg.device)
    img = images(cfg, "train", range(n)).to(cfg.device, getattr(torch, dtype))
    with _naming(cfg.model.name, dtype):
        to_dtype(model, dtype).train(mode == "train")
        torch.manual_seed(SEED)
        y = conditioning(cfg, model, img)
        _require_dtype(y, dtype)
        w = torch.randn(y.shape, generator=torch.Generator().manual_seed(SEED))
        ((y * w.to(y.device, y.dtype)).sum() / n).backward()
    return w0, w, dict(y=y.detach().cpu(), grads=grads(model), buffers=bn_buffers(model))


def run_ranks(model: str, root, ranks: int, n: int, mode: str, sync: bool, extra, d: Path, log: Path,
              dtype: str = "float64", limit: float = LIMIT) -> list[dict]:
    """The ranks of check solo (this script with --role rank, under TORCHRUN) on W0 and w in `d`; what each rank saved
    there. They run as one job of highsym_bench.run_group: after `limit` seconds the launcher and every rank (each in
    a session of its own) are killed, and what a dead launcher left below this process is killed after it.
    RuntimeError naming the model and the log, with run_group's error (the timeout or the exit code, and the end of
    the log), when they fail or time out."""
    cmd = [*TORCHRUN, "--standalone", f"--nproc_per_node={ranks}",
           str(Path(__file__).resolve()), "--role", "rank", "--dir", str(d), "--models", model, "--root", str(root),
           "--images", str(n), "--mode", mode, "--dtype", dtype, *([] if sync else ["--no_sync"]), "--extra", *extra]
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 1) // ranks)))
    what = f"the ranks of {model} ({log.name})"
    ((rc, error, _, _),) = run_group([dict(cmd=cmd, env=env, log=log, what=what)], limit)
    if rc != 0:
        raise RuntimeError(f"{what} failed: {error}")
    return [torch.load(d / f"rank{r}.pt", weights_only=True) for r in range(ranks)]


def check_solo(model: str, root, out: Path, ranks: int, n: int, mode: str = "train", no_sync: bool = False,
               extra=(), dtype: str = "float64", limit: float = LIMIT) -> dict:
    """The row of check solo for `model` (the module's docstring); each launch of the ranks may run `limit` seconds.
    ValueError, before the ranks run, when one process leaves no gradient or no BatchNorm running statistics to
    compare (grad_rel and buffer_rel would be 0)."""
    cfg = parse_args(solo_flags(model, root, extra))
    distributed.setup(cfg)                          # outside torchrun: only the device
    _full_fp32()
    w0, w, solo = one_process(cfg, n, mode, dtype)
    if not solo["grads"]:
        raise ValueError(f"{model}: no parameter has a gradient after backward in one process: nothing to compare")
    if not solo["buffers"]:
        raise ValueError(f"{model}: no BatchNorm running statistics: nothing to compare")
    _free_gpu()                                     # the ranks need GPU 0 too
    runs = {}
    with tempfile.TemporaryDirectory(prefix="highsym_equal_") as tmp:
        for run, sync in (("ddp", not no_sync), ("control", False)):
            d = Path(tmp) / run
            d.mkdir()
            torch.save(w0, d / "w0.pt")
            torch.save(w, d / "w.pt")
            runs[run] = run_ranks(model, root, ranks, n, mode, sync, extra, d, out / f"equal_solo_{model}_{run}.log",
                                  dtype, limit)
    ddp = runs["ddp"]
    row = dict(check="solo", model=model, ranks=ranks, images=n, dtype=dtype, mode=mode, sync=not no_sync,
               device=str(cfg.device),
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
    with _naming(cfg.model.name, a.dtype):
        to_dtype(model, a.dtype).train(a.mode == "train")
    net = distributed.wrap_ddp(Conditioning(cfg, model), cfg)
    r, n_ranks = cfg.rank, cfg.world_size
    real = getattr(torch, a.dtype)
    img = images(cfg, "train", range(a.images)[r::n_ranks]).to(cfg.device, real)
    w = torch.load(d / "w.pt", weights_only=True)[r::n_ranks].to(cfg.device, real)
    with _naming(cfg.model.name, a.dtype):
        torch.manual_seed(SEED)
        y = net(img)
        _require_dtype(y, a.dtype)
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


def autocast_dtype(cfg, device):
    """The autocast dtype of the backbone of the model of `cfg` on `device`, None for full precision (for dit_flow,
    i2s_real and wignerd the autocast flags count only with --torch_compile: pose3d.models._speed)."""
    from pose3d.models import _speed
    from pose3d.models.clifford_flow import backbone_autocast_dtype
    if cfg.model.name == "clifford_flow":
        half = cfg.features.backbone_bf16, cfg.features.backbone_fp16_fallback
    else:
        speed = _speed(cfg)
        half = speed["backbone_bf16"], speed["backbone_fp16_fallback"]
    return backbone_autocast_dtype(device, *half)


def compiled(cfg) -> bool:
    """Whether the model of `cfg` compiles modules: CliffordFlow its GATr (--gatr_compile), the others with
    --torch_compile and without --autocast_only (pose3d.models._speed)."""
    from pose3d.models import _speed
    return cfg.flow.gatr_compile if cfg.model.name == "clifford_flow" else _speed(cfg)["compile"]


def require_visible(model: str, option: str, cfgs: list, device) -> None:
    """ValueError naming `option` and `model` when the option does not apply to the model on this machine
    (OPTIONS[option]["applies"], in the recipe's layout) or leaves what the model computes unchanged on `device`: the
    same backbone autocast and the same compiled modules in both configurations (preload_gpu and nccl_p2p act on the
    loaders and the ranks only): such a check would print ok=True having compared nothing."""
    where = (model, native_bf16(), CHOICE[ACCEL][model]["layout"], max(1, torch.cuda.device_count()))
    if not OPTIONS[option]["applies"](*where):
        raise ValueError(f"option {option!r} does not apply to {model} on this machine")
    seen = [(autocast_dtype(cfg, device), compiled(cfg)) for cfg in cfgs]
    if seen[0] == seen[1]:
        raise ValueError(f"option {option!r} leaves the model of {model} unchanged on {device} (backbone autocast "
                         f"{seen[0][0]}, compiled {seen[0][1]}): check predict cannot see it")


def fill_zero_parameters(model) -> int:
    """Fill every floating-point parameter tensor that is entirely zero with normal noise of standard deviation
    FILL_STD (one generator seeded with SEED, the parameters in named_parameters() order); the number filled. Fresh
    weights have such tensors, DiT's zero-initialised read-out among them: without the fill its velocity is 0 and
    predict returns the seeded random start whatever the image."""
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    filled = 0
    with torch.no_grad():
        for _, p in model.named_parameters():
            if p.is_floating_point() and p.numel() and not p.any():
                p.copy_(torch.randn(p.shape, generator=generator, dtype=p.dtype) * FILL_STD)
                filled += 1
    return filled


def predictions(cfg, model, img: torch.Tensor, device, shift: int = 0) -> torch.Tensor:
    """predict over `img` in batches of BATCH, torch seeded the same before each, on the CPU in float32; `shift`
    rolls the images of each batch by that many positions."""
    parts = []
    for start in range(0, len(img), BATCH):
        batch = img[start:start + BATCH].roll(shift, 0).to(device)
        torch.manual_seed(SEED)
        parts.append(predict(cfg, model, batch).float().cpu())
    return torch.cat(parts)


@torch.no_grad()
def conditionings(cfg, model, img: torch.Tensor, device) -> list:
    """`conditioning` of each batch of BATCH images, torch seeded the same before each, on the CPU."""
    parts = []
    for start in range(0, len(img), BATCH):
        batch = img[start:start + BATCH].to(device)
        torch.manual_seed(SEED)
        parts.append(conditioning(cfg, model, batch).float().cpu())
    return parts


def _nearest_rotation(m: torch.Tensor) -> torch.Tensor:
    """The nearest rotation of each matrix, in float64."""
    u, _, vh = torch.linalg.svd(m.double())
    u = torch.cat([u[..., :2], u[..., 2:] * torch.det(u @ vh)[..., None, None]], dim=-1)
    return u @ vh


def degrees(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The angle in degrees between the rotations of a and b (B, 3, 3); inf where either matrix has a non-finite
    entry. Both are made orthonormal in float64 first: on float32 matrices the arccos inside the geodesic distance
    reads rounding as up to 0.07 degrees."""
    from pose3d.geometry.matrix import geodesic_distance
    finite = torch.isfinite(a).all(-1).all(-1) & torch.isfinite(b).all(-1).all(-1)
    out = torch.full(finite.shape, math.inf, dtype=torch.float64)
    if finite.any():
        out[finite] = torch.rad2deg(geodesic_distance(_nearest_rotation(a[finite]), _nearest_rotation(b[finite])))
    return out


def predict_configs(model: str, option: str, root, extra=()):
    """([the recipe's configuration, the option's], the device both are set to); ValueError for an option the check
    cannot see (require_visible)."""
    recipe = [*_paths(root), *flags(model, ACCEL, n_epochs=1)]
    cfgs = [parse_args([*recipe, *extra]), parse_args([*recipe, *OPTIONS[option]["flags"], *extra])]
    for cfg in cfgs:
        distributed.setup(cfg)
    device = cfgs[0].device
    require_visible(model, option, cfgs, device)
    return cfgs, device


def check_predict(model: str, option: str, root, n: int, extra=()) -> dict:
    """The row of check predict for `model` and `option` (the module's docstring); ValueError for an option it cannot
    see (require_visible), before anything is built. The two models run one after the other: each holds its own
    evaluation grid (4.3 GB at level 5 for i2s and wignerd)."""
    cfgs, device = predict_configs(model, option, root, extra)
    img = images(cfgs[0], "val", range(n))
    weights, filled, rolled, preds, conds = None, 0, None, [], []
    for cfg in cfgs:
        torch.manual_seed(SEED)
        net = build(cfg)
        if weights is None:                         # the reference: the recipe
            filled = fill_zero_parameters(net)
            weights = {key: value.detach().clone() for key, value in net.state_dict().items()}
        else:
            net.load_state_dict(weights)
        net.to(device).eval()
        conds.append(conditionings(cfg, net, img, device))
        preds.append(predictions(cfg, net, img, device))
        if rolled is None:                          # the vacuity guard, on the reference
            rolled = predictions(cfg, net, img, device, shift=1)
        del net
        _free_gpu()
    deg = degrees(*preds)
    autocast = any(autocast_dtype(cfg, device) is not None for cfg in cfgs)
    finite = all(bool(torch.isfinite(p).all()) for p in preds)
    rels = [rel(a, b) for a, b in zip(*conds)]
    row = dict(check="predict", model=model, option=option, images=n, device=str(device), autocast=autocast,
               finite=finite, filled=filled,
               image_dependent=bool((preds[0] - rolled).abs().max() > IMAGE_DEPENDENT),
               feature_rel=torch.tensor(rels, dtype=torch.float64).max().item(),
               median_deg=deg.median().item(), max_deg=deg.max().item(),
               max_abs=(preds[0] - preds[1]).abs().max().item())
    agree = row["median_deg"] <= MEDIAN_DEG if autocast else row["max_abs"] <= MAX_ABS
    row["ok"] = finite and row["image_dependent"] and agree
    return row


def _shown(value) -> str:
    return f"{value:.3g}" if isinstance(value, float) else str(value)


def line(row: dict) -> str:
    """The EQUAL line of a row (None for what a failed check did not measure)."""
    return "EQUAL " + " ".join(f"{key}={_shown(row.get(key))}" for key in LINE[row["check"]])


def failed_row(check: str, model: str, error: str, **known) -> dict:
    """The row of a check that raised: the keys of its EQUAL line (None where `known` does not give them), ok False
    and `error`."""
    return {**dict.fromkeys(LINE[check]), **known, "check": check, "model": model, "ok": False, "error": error}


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
    ap.add_argument("--dtype", choices=DTYPES, default=DTYPES[0], help="solo: the dtype both sides run in")
    ap.add_argument("--limit", type=float, default=LIMIT, metavar="SECONDS",
                    help=f"solo: seconds one launch of the ranks may run (default {LIMIT})")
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
    if a.check == "predict":                                # every model, before any is built
        for model in a.models:
            try:
                predict_configs(model, a.option, a.root, a.extra)
            except ValueError as e:
                ap.error(str(e))
    n = a.images or IMAGES[a.check]
    ranks = a.ranks or max(2, torch.cuda.device_count())
    if a.check == "solo" and n % ranks:
        ap.error(f"--images {n} is not divisible by {ranks} ranks")
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    subreaper = _become_subreaper()                         # ranks orphaned by a dead launcher become its children
    try:
        for model in a.models:
            try:
                if a.check == "solo":
                    row = check_solo(model, a.root, a.out, ranks, n, a.mode, a.no_sync, a.extra, a.dtype, a.limit)
                else:
                    row = check_predict(model, a.option, a.root, n, a.extra)
            except Exception as e:                          # this model's row says so; the next model goes on
                traceback.print_exc()
                known = dict(ranks=ranks, images=n, dtype=a.dtype) if a.check == "solo" else dict(option=a.option,
                                                                                                   images=n)
                row = failed_row(a.check, model, f"{type(e).__name__}: {e}", **known)
            print(line(row), flush=True)
            if "error" in row:
                _free_gpu()                                 # what the failed check held, before the next model
                print(f"EQUAL_FAILED check={a.check} model={model}: " + row["error"].replace("\n", "\n    | "),
                      flush=True)
            rows.append(row)
            _save(a.out / "equal.json", rows)
    finally:
        if subreaper:                                       # leave a caller's process (a test) as it was
            _subreaper(0, "WARNING: could not stop being a child subreaper ({})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
