"""The report of the trainings on high-symmetry-PASCAL3D+ from what the campaign's sessions left.

    python scripts/highsym_report.py --runs runs/highsym_train --out reports/highsym_training.md

Reads every <run>.hs_eval.npz under --runs (engine/highsym_eval.py: the error of each validation image of the final
evaluation), the campaign's state (campaign.json) and the pack.json of its sessions (the curves).

The main value of a model is the mean of its per-class median errors on val-`uniform` over the 10 classes whose label
is not ambiguous. The verdict compares GATr-cos with each other model of seed 0 by the paired difference of that value
and its 95 % bootstrap interval over the validation images (the same images for both models, resampled within a
class): "best" when every difference is above 0 with its interval, "not_best" when one is below 0 with its interval,
"undecided" otherwise. Design: docs/superpowers/specs/2026-11-26-highsym-training-design.md, section 6.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sym_recipes import MODELS  # noqa: E402

from pose3d.engine.highsym_eval import AMBIGUOUS, VARIANT_NAMES, hs_report  # noqa: E402
from pose3d.tools.high_sym import CLASS_NAMES  # noqa: E402

LABEL = {"gatr_cos": "GATr-cos", "dit": "DiT", "i2s": "Image2Sphere", "wignerd": "Wigner-D"}
RUN = re.compile(r"hsym_(" + "|".join(MODELS) + r")_t4x2_s(\d+)")
KEY = ("variant", "src", "view")
STATUS_TEXT = {
    "best": "GATr-cos is the best of the four models",
    "not_best": "GATr-cos is not the best of the four models",
    "undecided": "no difference is established on one seed",
    "incomplete": "incomplete: not every model has finished",
}


def run_name(model: str, seed: int = 0) -> str:
    return f"hsym_{model}_t4x2_s{seed}"


def label(name: str) -> str:
    match = RUN.fullmatch(name)
    if not match:
        return name
    return LABEL[match.group(1)] + ("" if match.group(2) == "0" else f" (seed {match.group(2)})")


def load_evals(directory) -> dict:
    """{run name: arrays} of every <run>.hs_eval.npz under `directory`; a run found twice is an error."""
    evals, seen = {}, {}
    for path in sorted(Path(directory).rglob("*.hs_eval.npz")):
        name = path.name[:-len(".hs_eval.npz")]
        if name in seen:
            raise ValueError(f"two files for the run {name}: {seen[name]} and {path}")
        seen[name] = path
        with np.load(path) as saved:
            evals[name] = {k: saved[k] for k in saved.files}
    return evals


def check_evals(evals: dict) -> None:
    """Every run scored the same images in the same order, with the same classes: the paired comparison needs it."""
    reference_name = next(iter(evals), None)
    for name, a in evals.items():
        ref = evals[reference_name]
        if len(a["err"]) != len(ref["err"]) or any(not np.array_equal(a[k], ref[k]) for k in (*KEY, "cls")):
            raise ValueError(f"{name} and {reference_name} did not score the same validation images")


def _mask(arrays: dict, variant: str, classes: int) -> np.ndarray:
    chosen = np.asarray(arrays["variant"]).reshape(-1) == VARIANT_NAMES.index(variant)
    if classes == 10:
        chosen &= ~np.isin(np.asarray(arrays["cls"]).reshape(-1), AMBIGUOUS)
    return chosen


def main_value(arrays: dict, variant: str, classes: int) -> float:
    """Mean of the per-class median errors of one variant, over 12 classes or the 10 unambiguous ones."""
    report = hs_report(arrays)
    key = f"{variant}/{classes}/class_mean"
    if key not in report:
        raise ValueError(f"no image of variant {variant} with {classes} classes")
    return report[key]


def paired_bootstrap(a: dict, b: dict, variant: str, classes: int, n: int = 2000, seed: int = 0):
    """(difference, low, high) of main_value(b) - main_value(a): the 95 % interval over `n` resamples of the images,
    drawn within each class and used for both models."""
    mask = _mask(a, variant, classes)
    cls = np.asarray(a["cls"]).reshape(-1)[mask]
    err_a, err_b = np.asarray(a["err"], dtype=np.float64)[mask], np.asarray(b["err"], dtype=np.float64)[mask]
    rng = np.random.default_rng(seed)
    medians_a, medians_b = [], []
    for c in np.unique(cls):
        members = np.flatnonzero(cls == c)
        picks = members[rng.integers(0, len(members), size=(n, len(members)))]
        medians_a.append(np.median(err_a[picks], axis=1))
        medians_b.append(np.median(err_b[picks], axis=1))
    draws = np.mean(medians_b, axis=0) - np.mean(medians_a, axis=0)
    diff = main_value(b, variant, classes) - main_value(a, variant, classes)
    return float(diff), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def verdict(evals: dict, variant: str = "uniform", classes: int = 10, n: int = 2000) -> dict:
    """The comparison of GATr-cos with each other model of seed 0 (see the module docstring)."""
    out = dict(variant=variant, classes=classes, diffs={}, values={}, missing=[])
    out["missing"] = [run_name(m) for m in MODELS if run_name(m) not in evals]
    out["values"] = {m: main_value(evals[run_name(m)], variant, classes) for m in MODELS if run_name(m) in evals}
    if out["missing"]:
        return dict(out, status="incomplete")
    ours = evals[run_name("gatr_cos")]
    out["diffs"] = {m: paired_bootstrap(ours, evals[run_name(m)], variant, classes, n) for m in MODELS if m != "gatr_cos"}
    if all(diff > 0 and lo > 0 for diff, lo, _ in out["diffs"].values()):
        status = "best"
    elif any(diff < 0 and hi < 0 for diff, _, hi in out["diffs"].values()):
        status = "not_best"
    else:
        status = "undecided"
    return dict(out, status=status)


def _number(value):
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def curves(sessions: list) -> dict:
    """{run: [{epoch, train_loss, mre}]} through the sessions (each a pack.json's rows), one row per epoch."""
    out = {}
    for session in sessions:
        for row in session:
            mine = out.setdefault(row["name"], {})
            for m in row.get("metrics") or []:
                epoch = _number(m.get("epoch"))
                if epoch is not None and int(epoch) not in mine:
                    mine[int(epoch)] = dict(epoch=int(epoch), train_loss=_number(m.get("train_loss")), mre=_number(m.get("mre")))
    return {name: [rows[e] for e in sorted(rows)] for name, rows in out.items()}


def _figure(curve: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in sorted(curve):
        rows = curve[name]
        loss = [(r["epoch"], r["train_loss"]) for r in rows if r["train_loss"] is not None]
        mre = [(r["epoch"], r["mre"]) for r in rows if r["mre"] is not None]
        if loss:
            first = loss[0][1] or 1.0
            axes[0].plot(*zip(*[(e, v / first) for e, v in loss]), label=label(name))
        if mre:
            axes[1].plot(*zip(*mre), marker="o", ms=3, label=label(name))
    axes[0].set(xlabel="epoch", ylabel="training loss / its value after epoch 1", yscale="log")
    axes[1].set(xlabel="epoch", ylabel="median error on the whole val, one sample, degrees", yscale="log")
    for ax in axes:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _order(evals: dict) -> list:
    def key(name):
        match = RUN.fullmatch(name)
        return (int(match.group(2)), MODELS.index(match.group(1))) if match else (99, 0)
    return sorted(evals, key=key)


def _table(evals: dict, variant: str) -> list:
    lines = ["| model | mean of class medians, 10 classes | the same, 12 classes | median, all images | acc@5 | acc@15 | acc@30 | images |",
             "|---|---|---|---|---|---|---|---|"]
    for name in _order(evals):
        r = hs_report(evals[name])
        if r[f"{variant}/12/n"] == 0:
            continue
        lines.append(f"| {label(name)} | {r[f'{variant}/10/class_mean']:.2f} | {r[f'{variant}/12/class_mean']:.2f} | "
                     f"{r[f'{variant}/12/median']:.2f} | {r[f'{variant}/12/acc5']:.3f} | {r[f'{variant}/12/acc15']:.3f} | "
                     f"{r[f'{variant}/12/acc30']:.3f} | {r[f'{variant}/12/n']:,} |")
    return lines


def _per_class(evals: dict, variant: str) -> list:
    lines = ["| model | " + " | ".join(CLASS_NAMES) + " |", "|---|" + "---|" * len(CLASS_NAMES)]
    for name in _order(evals):
        a = evals[name]
        chosen = np.asarray(a["variant"]).reshape(-1) == VARIANT_NAMES.index(variant)
        cls, err = np.asarray(a["cls"]).reshape(-1)[chosen], np.asarray(a["err"])[chosen]
        cells = [f"{np.median(err[cls == c]):.1f}" if (cls == c).any() else "" for c in range(len(CLASS_NAMES))]
        lines.append(f"| {label(name)} | " + " | ".join(cells) + " |")
    return lines


def _verdict_lines(v: dict) -> list:
    head = f"val-`{v['variant']}`, {v['classes']} classes"
    if v["status"] == "incomplete":
        return [f"* {head}: **{STATUS_TEXT['incomplete']}** (missing: {', '.join(v['missing'])})."]
    parts = [f"{LABEL[m]} {diff:+.2f} [{lo:+.2f}, {hi:+.2f}]" for m, (diff, lo, hi) in v["diffs"].items()]
    return [f"* {head}: **{STATUS_TEXT[v['status']]}**. Other model minus GATr-cos, degrees, with the 95 % interval: "
            + "; ".join(parts) + "."]


def render(evals: dict, state: dict, figure, n: int = 2000) -> str:
    out = ["# Training on high-symmetry-PASCAL3D+", "",
           "Four models, each trained for 100 epochs on the whole training part (18,371 `orig` + 73,484 `uniform` renders) "
           "and scored on the whole validation part (1,309 + 5,236), last epoch, no selection on the validation set. "
           "Flows: medoid of 32 samples, 20 Euler steps; grid models: argmax at level 5. Design: "
           "`docs/superpowers/specs/2026-11-26-highsym-training-design.md`.", "",
           f"Final evaluations found: {', '.join(label(n_) for n_ in _order(evals)) or 'none'}.", ""]
    out += ["## Verdict", ""]
    main_verdict = verdict(evals, "uniform", 10, n)
    out += _verdict_lines(main_verdict)
    out += ["", "Secondary readings:", ""]
    for variant, classes in (("uniform", 12), ("orig", 10), ("orig", 12)):
        out += _verdict_lines(verdict(evals, variant, classes, n))
    extra = [name for name in _order(evals) if RUN.fullmatch(name) and RUN.fullmatch(name).group(2) != "0"]
    if extra:
        out += ["", f"{', '.join(label(e) for e in extra)}: shown in the tables, not part of the verdict."]
    for variant in ("uniform", "orig"):
        out += ["", f"## val-`{variant}`", ""] + _table(evals, variant)
        out += ["", "Median error by class, degrees:", ""] + _per_class(evals, variant)
    out += ["", "10 classes: without bottle and diningtable, whose label is ambiguous by the object's own symmetry; "
            "12 classes: all. acc@5 / 15 / 30: share of the images within that many degrees."]
    if figure:
        out += ["", "## Curves", "", f"![training loss and monitor error by epoch]({figure})"]
    chains = (state or {}).get("chains", {})
    if chains:
        out += ["", "## Sessions", "", "| chain | session | kernel | hours asked | quota before → after | epochs reached | ended as |",
                "|---|---|---|---|---|---|---|"]
        for name, chain in chains.items():
            for s in chain.get("sessions", []):
                reached = ", ".join(f"{label(k)} {v}" for k, v in (s.get("epochs") or {}).items())
                out.append(f"| {name} | {s.get('no')} | `{s.get('ref')}` | {s.get('hours')} | {s.get('quota_before')} → "
                           f"{s.get('quota_after')} | {reached} | {s.get('ended_as', s.get('status'))} |")
        for name, chain in chains.items():
            if chain.get("halted"):
                out += ["", f"Chain {name} HALTED: " + "; ".join(chain["halted"]) + "."]
    out += ["", "## Caveats", "",
            "* There is one seed per model: an interval covers the sample of validation images, not the spread between trainings.",
            "* The training set holds four `uniform` renders for each `orig` one.",
            "* The same 79 CAD models are in the training and the validation part: the test is the pose, not the shape.",
            "* bottle and diningtable have ambiguous labels (symmetric objects); the main value leaves them out.",
            "* Backbone precision differs: DiT's ResNet-50 runs in fp32, the others' in fp16 (fp16 shifts DiT's result; "
            "see `reports/highsym_speed.md`, 7.4).",
            "* Renders are another domain than photographs: the numbers do not compare with PASCAL3D+ results."]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, type=Path, help="the campaign's directory (campaign.json, one directory per session)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args(argv)
    evals = load_evals(a.runs)
    check_evals(evals)
    state_path = a.runs / "campaign.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    sessions = []
    for chain in state.get("chains", {}).values():
        for s in chain.get("sessions", []):
            pack = a.runs / s["slug"] / "pack.json"
            if pack.exists():
                sessions.append(json.loads(pack.read_text()))
    curve = curves(sessions)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    figure = None
    if any(curve.values()):
        figure = a.out.with_name(a.out.stem + "_curves.png")
        _figure(curve, figure)
    a.out.write_text(render(evals, state, figure.name if figure else None, a.bootstrap))
    print(f"{len(evals)} final evaluations -> {a.out}; verdict: {verdict(evals, n=a.bootstrap)['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
