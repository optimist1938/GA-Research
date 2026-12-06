"""Write a kernel notebook for the OOD-L n-gon benchmark from notebooks/ngon-rtx-runner.ipynb.

usage: python scripts/make_ngon_kernel.py OUT.ipynb --commit 5fe0de6ace --run NAME:MODEL:EPOCHS:SEED:MINUTES[:EXTRA ...]

MODEL is a key of MODELS in the runner's config cell (cos, dit, wd8, ...). EXTRA is a space-separated flag list
appended to that run (e.g. "--symsol_train_views 2000"). --model_def KEY="python list" adds or replaces an entry of
MODELS (e.g. --model_def 'wd16=[\"--model\", \"wignerd\", \"--lmax\", \"16\"]').
The notebook is pushed with gpu_pool/launcher.py --notebook OUT.ipynb (attach the datasets listed in its first cell).

--accel names the accelerator the kernel is launched on and puts that accelerator's speed flags (ACCEL_FLAGS) in front of
each run's EXTRA, so a flag in EXTRA still wins. Without --accel nothing is added (the runner's flags as they are: one
GPU, and the trainer's default speed options, which already are the fast ones on an RTX card).
"""
import argparse
import json
import os

# Speed flags per accelerator (reports/highsym_speed.md, section 7; pose3d/USAGE.md "speed options"). Keys of the inner
# dict are MODELS keys of the runner, "*" is every run.
#   rtx   nothing to add: dense EquiLinear, the compiled GATr field and the bf16 ResNet are the trainer's defaults.
#   t4x2  --ddp --sync_bn: one training over both T4s, 32 images per GPU, BatchNorm statistics over the global batch of
#         64 (the same function as one GPU with batch 64, checked in float64 in section 7.1).
#         --backbone_fp16_fallback (GATr-cos only): the ResNet under fp16 autocast, since a T4 has no native bf16 and
#         runs it in fp32 otherwise; the GATr field stays fp32. It changes the ResNet's rounding (as bf16 does on an
#         RTX card), was checked for GATr-cos by a short training (section 7.4) and is not applied to the other models:
#         it shifted DiT's result there. --no_fp16 leaves it out.
ACCEL_FLAGS = {
    "rtx": {},
    "t4x2": {"*": ["--ddp", "--sync_bn"], "cos": ["--backbone_fp16_fallback"]},
}

RUNNER = os.path.join(os.path.dirname(__file__), "..", "notebooks", "ngon-rtx-runner.ipynb")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--commit", required=True)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--model_def", action="append", default=[])
    ap.add_argument("--train", default=None, help="override TRAIN (comma-separated shapes)")
    ap.add_argument("--test", default=None, help="override TEST")
    ap.add_argument("--accel", choices=sorted(ACCEL_FLAGS), default=None,
                    help="add this accelerator's speed flags (ACCEL_FLAGS) to every run; default: add nothing")
    ap.add_argument("--no_fp16", action="store_true", help="with --accel t4x2: keep the ResNet in fp32")
    a = ap.parse_args()
    speed = ACCEL_FLAGS[a.accel] if a.accel else {}
    nb = json.load(open(RUNNER))
    cfg = "".join(nb["cells"][0]["source"])
    cfg = cfg.replace("COMMIT = 'XXXXXXXXXX'", f"COMMIT = {a.commit!r}")
    if a.train:
        cfg = cfg.replace("TRAIN = 'pyr3,pyr4,pyr5,pyr6,pyr8'", f"TRAIN = {a.train!r}")
    if a.test:
        cfg = cfg.replace("TEST = 'pyr3,pyr4,pyr5,pyr6,pyr7,pyr8,pyr9,pyr10,pyr11,pyr12,pyr13'", f"TEST = {a.test!r}")
    runs = []
    for r in a.run:
        name, model, epochs, seed, minutes, *extra = r.split(":", 5)
        added = [f for f in [*speed.get("*", []), *speed.get(model, [])]
                 if not (a.no_fp16 and f == "--backbone_fp16_fallback")]
        extra = [*added, *(extra[0].split() if extra else [])]
        runs.append(f"    ({name!r}, {model!r}, {int(epochs)}, {int(seed)}, {extra!r}, {int(minutes)}),")
    defs = "".join(f"MODELS[{d.split('=', 1)[0]!r}] = {d.split('=', 1)[1]}\n" for d in a.model_def)
    cfg = cfg[:cfg.index("RUNS = [")] + defs + "RUNS = [\n" + "\n".join(runs) + "\n]\n"
    nb["cells"][0]["source"] = cfg.splitlines(True)
    json.dump(nb, open(a.out, "w"), indent=1)
    print(cfg[cfg.index("RUNS = ["):])


if __name__ == "__main__":
    main()
