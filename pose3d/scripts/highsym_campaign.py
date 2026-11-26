"""The training campaign on high-symmetry-PASCAL3D+: four models, 100 epochs each, on 2 x T4 as chains of Kaggle sessions.

    python3 scripts/highsym_campaign.py --state runs/highsym_train/campaign.json [--once] [--dry_run] [--only a|b]

Design: docs/superpowers/specs/2026-11-26-highsym-training-design.md. A session is a pack (scripts/highsym_pack.py) of
two trainings, one per GPU, with the per-epoch checkpoint; it ends between epochs before Kaggle's 12 hours and the
next session, a new kernel that mounts the previous one's output, continues from the checkpoints. Chain A (account3)
is GATr-cos + DiT, chain B (account5) Image2Sphere + Wigner-D; when one training of a chain is finished and the other
is not, the free GPU trains CHAINS[...]["spare"].

Everything the campaign knows is in the state file, saved after every change: start the same command again after a
reboot and it goes on. A chain that breaks a stop rule (`judge`) is halted, with the reasons in the state, and is
left alone until `halted` is emptied by hand.
"""
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import highsym_recipes  # noqa: E402

ACCEL = "t4x2"
N_EPOCHS = 100
CHAINS = {
    "a": {"account": "account3", "owner": "saudabubin", "runs": [("gatr_cos", 0), ("dit", 0)], "spare": ("wignerd", 1)},
    "b": {"account": "account5", "owner": "avgurpetrovich", "runs": [("i2s", 0), ("wignerd", 0)], "spare": None},
}
# The first session of a chain is short: it checks the forecast, the curves and the resume before the quota is spent.
FIRST_STOP = {"gatr_cos": 10, "dit": 16, "i2s": 10, "wignerd": 10}
# Forecast of one epoch on the clock, seconds, one training on one T4 (reports/highsym_speed.md, 7.5, twice the
# session's share).
EPOCH_S = {"gatr_cos": 1660, "dit": 1060, "i2s": 380, "wignerd": 405}
MAX_HOURS = 10.5            # --segment_hours of a full session
QUOTA_MARGIN = 0.5          # hours of quota left untouched by a session
MIN_QUOTA = 1.5             # below this the chain waits for the weekly refresh
QUOTA_CAP = 75.0            # hours the whole campaign may spend
EPOCH_TOLERANCE = 0.20      # first session: measured epoch against EPOCH_S
MIN_GRAD_SCALE = 1024       # GATr-cos, fp16 backbone: the GradScaler's scale after an epoch
PACK_SLACK_S = 3600         # the pack may run this long after --segment_hours (the final evaluation)
LOSS_JUMP = 3.0             # after a resume: times the largest step among the last three epochs before it
RUN = re.compile(r"hsym_(?P<model>[a-z0-9_]+)_" + ACCEL + r"_s(?P<seed>\d+)")
RESUMED = re.compile(r"^RESUMED from \S+ at epoch (\d+) / \d+", re.M)
GRAD_SCALE = re.compile(r"^GRAD_SCALE scale=(\S+)", re.M)


# ---- sessions -------------------------------------------------------------------------------------------------------

def run_of(model: str, seed: int) -> str:
    return highsym_recipes.run_name(model, ACCEL, seed)


def segment_hours(quota_left: float):
    """--segment_hours of the next session of an account with `quota_left` hours; None: wait for the refresh."""
    if quota_left < MIN_QUOTA:
        return None
    return round(min(MAX_HOURS, quota_left - QUOTA_MARGIN), 2)


def tag(chain_name: str, session_no: int) -> str:
    return f"train-{chain_name}-s{session_no:02d}"


def slug(chain_name: str, session_no: int) -> str:
    return f"hsym-pack-{ACCEL}-{tag(chain_name, session_no)}"


def pack_timeout(hours: float) -> int:
    return int(hours * 3600 + PACK_SLACK_S)


def job_flags(model: str, seed: int, hours: float, stop_after, resume: bool) -> list[str]:
    """The trainer's flags of one training of a session."""
    flags = [*highsym_recipes.flags(model, ACCEL, seed, n_epochs=N_EPOCHS), "--step_timing", "10", "--epoch_checkpoint",
             "--segment_hours", f"{hours:g}"]
    if stop_after:
        flags += ["--stop_after_epoch", str(stop_after)]
    if resume:
        flags += ["--resume_from", f"@prev/{run_of(model, seed)}.latest.pth"]
    return flags


def _done(progress: dict, name: str) -> int:
    return int(progress.get(name, {}).get("epochs_done", 0))


def _finished(progress: dict, name: str) -> bool:
    return bool(progress.get(name, {}).get("finished"))


def chain_done(chain: dict, progress: dict) -> bool:
    """Every training of the chain is finished; a spare that has begun counts, one that never began does not."""
    if not all(_finished(progress, run_of(*run)) for run in chain["runs"]):
        return False
    spare = chain.get("spare")
    return not spare or _done(progress, run_of(*spare)) == 0 or _finished(progress, run_of(*spare))


def session_jobs(chain: dict, progress: dict, hours: float) -> list[dict]:
    """The jobs {name, flags, gpus} of the chain's next session: its unfinished trainings on their GPUs, the spare on a
    GPU that a finished training left; [] when the chain is done."""
    first = all(_done(progress, run_of(*run)) == 0 for run in chain["runs"])
    jobs, free = [], []
    for gpu, (model, seed) in enumerate(chain["runs"]):
        name = run_of(model, seed)
        if _finished(progress, name):
            free.append(gpu)
            continue
        jobs.append(dict(name=name, gpus=[gpu], flags=job_flags(model, seed, hours, FIRST_STOP[model] if first else None,
                                                               resume=_done(progress, name) > 0)))
    spare = chain.get("spare")
    if spare and free and not _finished(progress, run_of(*spare)):
        name = run_of(*spare)
        if jobs or _done(progress, name) > 0:           # it begins beside a running training, and is then finished
            jobs.append(dict(name=name, gpus=[free[0]],
                             flags=job_flags(*spare, hours, None, resume=_done(progress, name) > 0)))
    return sorted(jobs, key=lambda j: j["gpus"])


# ---- reading a finished session -------------------------------------------------------------------------------------

def _finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def _number(text: str):
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def read_job(row: dict, log: str) -> dict:
    """What a training did in a session, from its row of pack.json and its log."""
    match = RUN.fullmatch(row["name"])
    losses = {int(m["epoch"]): m.get("train_loss") for m in row.get("metrics") or [] if _finite(m.get("epoch"))}
    times = [t["train_s"] for t in (row.get("epoch_times") or [])[1:] if _finite(t.get("train_s"))]
    resumed = RESUMED.search(log)
    scales = [v for v in map(_number, GRAD_SCALE.findall(log)) if v is not None]
    return dict(name=row["name"], model=match["model"] if match else None, rc=row.get("rc"),
                epochs_done=max(losses) if losses else None, losses=losses,
                nonfinite=any(not _finite(v) for v in losses.values()),
                finished="\nHS_FINAL variant=all " in "\n" + log, segment_done="\nSEGMENT_DONE:" in "\n" + log,
                resumed_at=int(resumed.group(1)) if resumed else None,
                epoch_s=statistics.median(times) if times else None,
                min_grad_scale=min(scales) if scales else None)


def judge(jobs: list[dict], before: dict, first_session: bool) -> list[str]:
    """The reasons to halt the chain after a session (section 7 of the design); [] means go on. `jobs`: read_job of
    every training of the session; `before`: the chain's progress before it."""
    reasons = []
    for job in jobs:
        name, prior = job["name"], before.get(job["name"], {})
        if job["rc"] != 0:
            reasons.append(f"{name}: exit code {job['rc']}")
        if job["nonfinite"]:
            reasons.append(f"{name}: a training loss is not a number")
        if not (job["finished"] or job["segment_done"]):
            reasons.append(f"{name}: ended without SEGMENT_DONE and without the final evaluation (killed by the "
                           f"session's time limit, or crashed)")
        done = int(prior.get("epochs_done", 0))
        if done and job["resumed_at"] != done + 1:
            got = "did not resume" if job["resumed_at"] is None else f"resumed at epoch {job['resumed_at']}"
            reasons.append(f"{name}: {got}, expected epoch {done + 1}")
        if not done and job["resumed_at"] is not None:
            reasons.append(f"{name}: resumed at epoch {job['resumed_at']} although it had no earlier session")
        history = [v for v in prior.get("losses", [])[-3:] if _finite(v)]
        first_loss = job["losses"].get(done + 1)
        if done and len(history) == 3 and _finite(first_loss):
            step = max(abs(history[1] - history[0]), abs(history[2] - history[1]))
            if first_loss - history[-1] > LOSS_JUMP * step:
                reasons.append(f"{name}: the loss after the resume is {first_loss:.4g}, it was {history[-1]:.4g} before "
                               f"(the last steps were at most {step:.3g})")
        forecast = EPOCH_S.get(job["model"])
        if first_session and forecast and job["epoch_s"] is not None:
            off = job["epoch_s"] / forecast - 1
            if abs(off) > EPOCH_TOLERANCE:
                reasons.append(f"{name}: an epoch takes {job['epoch_s']:.0f} s, the forecast is {forecast} s "
                               f"({off:+.0%})")
        if job["model"] == "gatr_cos" and job["min_grad_scale"] is not None and job["min_grad_scale"] < MIN_GRAD_SCALE:
            reasons.append(f"{name}: the GradScaler's scale fell to {job['min_grad_scale']:g} "
                           f"(below {MIN_GRAD_SCALE}: fp16 skips many steps)")
    return reasons


def advance(progress: dict, jobs: list[dict]) -> dict:
    """The chain's progress after a session: epochs done, finished, the training losses by epoch (a list)."""
    out = {name: dict(p, losses=list(p.get("losses", []))) for name, p in progress.items()}
    for job in jobs:
        if job["epochs_done"] is None:
            continue                                    # the session did not finish an epoch of this training
        entry = out.setdefault(job["name"], dict(epochs_done=0, finished=False, losses=[]))
        for epoch in sorted(job["losses"]):
            if epoch > entry["epochs_done"]:
                entry["losses"].append(job["losses"][epoch])
        entry["epochs_done"] = max(entry["epochs_done"], job["epochs_done"])
        entry["finished"] = bool(entry["finished"] or job["finished"])
    return out


# ---- state ----------------------------------------------------------------------------------------------------------

def new_state() -> dict:
    return {"version": 1, "chains": {name: dict(sessions=[], halted=[], progress={}) for name in CHAINS}}


def load_state(path) -> dict:
    path = Path(path)
    if not path.exists():
        return new_state()
    with open(path) as f:
        return json.load(f)


def save_state(path, state: dict) -> None:
    """Through a temporary file and os.replace: a crash never leaves a torn state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def quota_spent(state: dict) -> float:
    """Hours of quota the campaign's sessions cost: measured when both readings exist, else the session's planned hours."""
    total = 0.0
    for chain in state["chains"].values():
        for s in chain["sessions"]:
            if _finite(s.get("quota_before")) and _finite(s.get("quota_after")):
                total += s["quota_before"] - s["quota_after"]
            else:
                total += s.get("hours") or 0.0
    return total
