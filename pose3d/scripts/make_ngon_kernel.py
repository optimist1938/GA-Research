"""Write a kernel notebook for the OOD-L n-gon benchmark from notebooks/ngon-rtx-runner.ipynb.

usage: python scripts/make_ngon_kernel.py OUT.ipynb --commit 5fe0de6ace --run NAME:MODEL:EPOCHS:SEED:MINUTES[:EXTRA ...]

MODEL is a key of MODELS in the runner's config cell (cos, dit, wd8, ...). EXTRA is a space-separated flag list
appended to that run (e.g. "--symsol_train_views 2000"). --model_def KEY="python list" adds or replaces an entry of
MODELS (e.g. --model_def 'wd16=[\"--model\", \"wignerd\", \"--lmax\", \"16\"]').
The notebook is pushed with gpu_pool/launcher.py --notebook OUT.ipynb (attach the datasets listed in its first cell).
"""
import argparse
import json
import os

RUNNER = os.path.join(os.path.dirname(__file__), "..", "notebooks", "ngon-rtx-runner.ipynb")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--commit", required=True)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--model_def", action="append", default=[])
    ap.add_argument("--train", default=None, help="override TRAIN (comma-separated shapes)")
    ap.add_argument("--test", default=None, help="override TEST")
    a = ap.parse_args()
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
        runs.append(f"    ({name!r}, {model!r}, {int(epochs)}, {int(seed)}, {extra[0].split() if extra else []!r}, {int(minutes)}),")
    defs = "".join(f"MODELS[{d.split('=', 1)[0]!r}] = {d.split('=', 1)[1]}\n" for d in a.model_def)
    cfg = cfg[:cfg.index("RUNS = [")] + defs + "RUNS = [\n" + "\n".join(runs) + "\n]\n"
    nb["cells"][0]["source"] = cfg.splitlines(True)
    json.dump(nb, open(a.out, "w"), indent=1)
    print(cfg[cfg.index("RUNS = ["):])


if __name__ == "__main__":
    main()
