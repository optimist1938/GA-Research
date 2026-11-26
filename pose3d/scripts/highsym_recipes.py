"""The recipes of the four models on high-symmetry-PASCAL3D+, by model and by hardware type.

    python scripts/highsym_recipes.py <model> <accel> [--seed N] [--n_epochs N] [--layout L] [--speed FLAG ...]

--speed is the last option and takes the rest of the line (trainer flags, `--`-prefixed); `--speed` alone means
no speed flags, no `--speed` means CHOICE. It prints the trainer flags (without paths) as one JSON line. CHOICE holds the accepted speed options.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sym_recipes import MODEL, MODELS, SPEED, TRAIN  # noqa: E402

ACCELS = ("t4x2", "l4x4")
GPUS = {"t4x2": 2, "l4x4": 4}
LAYOUTS = ("ddp", "solo")           # solo: one training per GPU in one process (--num_gpus 1, no DDP)
HIGHSYM_DATA = ["--dataset", "pascal_highsym", "--no-use_warp", "--no-use_synth", "--no-pre_cache"]

# Changed only by measurements, each with a reference to the section of the stage-2 report that justifies it.
CHOICE = {a: {m: {"layout": "ddp", "speed": list(SPEED[m])} for m in MODELS} for a in ACCELS}
# 2 x T4, reports/highsym_speed.md section 7. 7.1: one training per GPU is 8 - 29 % faster than DDP + SyncBN and computes
# the same. 7.4: the fp16 ResNet (28 - 63 % faster) passed the short training for Wigner-D; it shifts DiT's result
# (rejected); for Image2Sphere and GATr-cos the spec's rule says fail on deviations that are not for the worse, and
# the user accepted fp16 for both on 2026-11-26 (7.6).
FP16 = "--backbone_fp16_fallback"
for _model in MODELS:
    CHOICE["t4x2"][_model]["layout"] = "solo"
    if _model != "dit":
        CHOICE["t4x2"][_model]["speed"].append(FP16)


def flags(model, accel, seed=0, n_epochs=100, layout=None, speed=None) -> list[str]:
    """Trainer flags of `model` on `accel`; layout and speed default to CHOICE."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}, expected one of {MODELS}")
    if accel not in ACCELS:
        raise ValueError(f"unknown hardware {accel!r}, expected one of {ACCELS}")
    choice = CHOICE[accel][model]
    layout = choice["layout"] if layout is None else layout
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}, expected one of {LAYOUTS}")
    speed = choice["speed"] if speed is None else speed
    train = list(TRAIN)
    train[train.index("--n_epochs") + 1] = str(n_epochs)
    out = MODEL[model] + train + list(speed) + HIGHSYM_DATA + ["--seed", str(seed)]
    return out + ["--num_gpus", "1"] if layout == "solo" else out


def run_name(model, accel, seed=0) -> str:
    return f"hsym_{model}_{accel}_s{seed}"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("accel")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_epochs", type=int, default=100)
    p.add_argument("--layout", choices=LAYOUTS)
    p.add_argument("--speed", nargs=argparse.REMAINDER,
                   help="last option: the rest of the line is the speed flags (none: an empty list)")
    a = p.parse_args()
    print(json.dumps(flags(a.model, a.accel, a.seed, a.n_epochs, a.layout, a.speed)))
