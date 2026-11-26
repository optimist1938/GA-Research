"""The training campaign on high-symmetry-PASCAL3D+: four models, 100 epochs each, on 2 x T4 as chains of Kaggle sessions.

    $PY scripts/highsym_campaign.py --state runs/highsym_train/campaign.json [--new] [--once] [--dry_run] [--only a|b]

($PY: the project's Python with PYTHONPATH=.:<the overlay>, as for the tests: the kernel generator imports torch.)

Design: docs/superpowers/specs/2026-11-26-highsym-training-design.md. A session is a pack (scripts/highsym_pack.py) of
two trainings, one per GPU, with the per-epoch checkpoint; it ends between epochs before Kaggle's 12 hours and the
next session, a new kernel that mounts the previous one's output, continues from the checkpoints. Chain A (account3)
is GATr-cos + DiT, chain B (account5) Image2Sphere + Wigner-D; when one training of a chain is finished and the other
is not, the free GPU trains CHAINS[...]["spare"].

Everything the campaign knows is in the state file, saved after every change: start the same command again after a
reboot and it goes on (a first start needs --new: a missing file is otherwise taken for a mistyped path). One process
per state file (a lock beside it). A chain that breaks a stop rule (`judge`) is halted, with the reasons in the state,
and is left alone until `halted` is emptied by hand: STOP the process first, edit the file, start again; a running
process rewrites the file from its memory. The sessions run the code of the commit in the state's `commit`; if the
training code changes afterwards the chain halts instead of mixing two versions in one run.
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
PACK_SLACK_S = 4500         # the pack may run this long after --segment_hours: GATr-cos's final evaluation is ~48 min
LOSS_JUMP = 3.0             # after a resume: times the largest step among the last three epochs before it
# What a session's code is made of: a change here between two sessions of a run would mix two versions.
CODE_PATHS = ("pose3d", "scripts/sym_recipes.py", "scripts/highsym_recipes.py", "scripts/highsym_pack.py",
              "scripts/highsym_bench.py", "scripts/make_speed_kernel.py", "scripts/make_sym_kernel.py",
              "scripts/kernel_assets")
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
                grad_scales=scales, min_grad_scale=min(scales) if scales else None)


def judge(jobs: list[dict], before: dict, session_no: int) -> tuple[list[str], list[str]]:
    """(reasons to halt the chain, warnings) after its session number `session_no` (section 7 of the design); no
    reasons means go on. `jobs`: read_job of every training of the session; `before`: the chain's progress before it.

    The forecast rule belongs to the first session. The loss rule halts at the first resume, the design's "second
    session"; later a resumed epoch is another draw of the data order and the rule would fire by chance now and then
    over a dozen resumes, so there it only warns."""
    reasons, warnings = [], []
    first_session = session_no == 1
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
                (reasons if session_no == 2 else warnings).append(
                    f"{name}: the loss after the resume is {first_loss:.4g}, it was {history[-1]:.4g} before "
                    f"(the last steps were at most {step:.3g})")
        forecast = EPOCH_S.get(job["model"])
        if first_session and forecast and job["epoch_s"] is not None:
            off = job["epoch_s"] / forecast - 1
            if abs(off) > EPOCH_TOLERANCE:
                reasons.append(f"{name}: an epoch takes {job['epoch_s']:.0f} s, the forecast is {forecast} s "
                               f"({off:+.0%})")
        if job["model"] == "gatr_cos":
            # One GRAD_SCALE line per epoch. The first epoch of the run is set aside (a warning): fp16 skips steps at
            # the very start of training (3 of the first 20 in the check kernel of 2026-11-26), which says nothing
            # about the hundred epochs after it.
            scales = list(job.get("grad_scales") or [])
            if not done and scales:
                if scales[0] < MIN_GRAD_SCALE:
                    warnings.append(f"{name}: the GradScaler's scale was {scales[0]:g} after the first epoch of the run "
                                    f"(below {MIN_GRAD_SCALE}; the first epoch is not judged)")
                scales = scales[1:]
            if scales and min(scales) < MIN_GRAD_SCALE:
                reasons.append(f"{name}: the GradScaler's scale fell to {min(scales):g} "
                               f"(below {MIN_GRAD_SCALE}: fp16 skips many steps)")
    return reasons, warnings


def advance(progress: dict, jobs: list[dict]) -> dict:
    """The chain's progress after a session: epochs done, finished, the training losses by epoch (a list)."""
    out = {name: dict(p, losses=list(p.get("losses", []))) for name, p in progress.items()}
    for job in jobs:
        if job["epochs_done"] is None:                  # the session did not finish an epoch of this training ...
            if job["finished"] and job["name"] in out:  # ... but it may have run the final evaluation alone
                out[job["name"]]["finished"] = True
            continue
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
    """Hours of quota the campaign's sessions cost. A session's cost is the drop of the account's quota over it; when
    that is not a drop (the weekly refresh came in between) or a reading is missing, its time on the clock (a
    2 x T4 session costs its wall time); for a session that has not ended, its planned hours."""
    total = 0.0
    for chain in state["chains"].values():
        for s in chain["sessions"]:
            start, end = s.get("pushed_at", s.get("created_at")), s.get("closed_at")
            if _finite(s.get("quota_before")) and _finite(s.get("quota_after")) and s["quota_before"] >= s["quota_after"]:
                total += s["quota_before"] - s["quota_after"]
            elif _finite(start) and _finite(end) and end >= start:
                total += (end - start) / 3600
            else:
                total += s.get("hours") or 0.0
    return total


# ---- Kaggle ---------------------------------------------------------------------------------------------------------

KG = "/home/bebra/GA-Research/.claude/worktrees/pose-pe/gpu_pool/kg.py"
ENDED = ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED", "CANCEL_REQUESTED")
LIVE = ("RUNNING", "QUEUED", "NEW", "PENDING")
FETCH = r"(pack\.json|pack_.*\.log|.*\.hs_eval\.npz)$"      # never the checkpoints: kernel outputs download slowly
FETCH_ATTEMPTS = 3              # passes that look for pack.json of an ended session before the chain is halted
STATUS = re.compile(r"KernelWorkerStatus\.([A-Z_]+)")


def parse_status(text: str) -> str:
    """The kernel's status word; MISSING when Kaggle says it cannot access the kernel (it does so for a kernel that
    does not exist); UNKNOWN for anything else (no connection, an error page)."""
    match = STATUS.search(text)
    if match:
        return match.group(1)
    if "Cannot access kernel" in text or "wrong kernel slug" in text:
        return "MISSING"
    return "UNKNOWN"


def listed(text: str, ref: str):
    """Whether `kernels list --mine --search` shows `ref`: True, False, or None when the answer is not a listing."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and lines[0].startswith("ref,"):
        return any(line.split(",", 1)[0] == ref for line in lines[1:])
    if lines == ["Not found"]:
        return False
    return None


def parse_quota(text: str):
    """Hours of GPU quota left, from `quota --format json`; None when the answer is not that."""
    try:
        rows = json.loads(text)
        gpu = next(r for r in rows if r.get("resource") == "GPU")
        return float(str(gpu["remaining"]).rstrip("h"))
    except (ValueError, StopIteration, KeyError, TypeError, AttributeError):
        return None


class Kaggle:
    """The four things the campaign asks of Kaggle, through gpu_pool/kg.py. A call that fails says so (None, UNKNOWN,
    False); it never guesses."""

    def __init__(self, kg: str = KG):
        self.kg = kg

    def _call(self, account: str, *args, timeout: float = 180):
        import subprocess

        try:
            # kg.py ends the kaggle CLI itself after KG_TIMEOUT seconds; killing kg.py alone would leave the CLI behind
            # (a push that lands later, a download still writing).
            r = subprocess.run([sys.executable, self.kg, account, *args], capture_output=True, text=True,
                               timeout=timeout + 30, env={**os.environ, "KG_TIMEOUT": f"{timeout:g}"})
            return r.returncode, (r.stdout + r.stderr).strip()
        except subprocess.TimeoutExpired:
            return 1, "timeout"

    def quota(self, account: str):
        return parse_quota(self._call(account, "quota", "--format", "json", timeout=90)[1])

    def status(self, account: str, ref: str) -> str:
        """RUNNING, COMPLETE, ...; NOT_FOUND only when the status call says the kernel is missing AND the account's
        listing does not show it; UNKNOWN whenever Kaggle gave no clear answer."""
        status = parse_status(self._call(account, "kernels", "status", ref, timeout=90)[1])
        if status != "MISSING":
            return status
        code, text = self._call(account, "kernels", "list", "--mine", "--search", ref.split("/", 1)[1], "--csv", timeout=90)
        return "NOT_FOUND" if code == 0 and listed(text, ref) is False else "UNKNOWN"

    def push(self, account: str, directory) -> tuple[bool, str]:
        code, text = self._call(account, "kernels", "push", "-p", str(directory), timeout=600)
        return code == 0 and "successfully pushed" in text, text

    def fetch(self, account: str, ref: str, directory, pattern: str = FETCH) -> None:
        Path(directory).mkdir(parents=True, exist_ok=True)
        self._call(account, "kernels", "output", ref, "-p", str(directory), "--file-pattern", pattern, timeout=1800)


def make_kernel(owner: str, slug_: str, jobs: list[dict], timeout: int, resume_kernel, out) -> Path:
    """The kernel directory of a session: make_speed_kernel's pack of `jobs`, with the previous kernel mounted."""
    import make_speed_kernel

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "jobs.json").write_text(json.dumps(jobs, indent=1))
    prefix = f"hsym-pack-{ACCEL}-"
    if not slug_.startswith(prefix):
        raise ValueError(f"{slug_}: a session's slug starts with {prefix}")
    argv = ["--kind", "pack", "--owner", owner, "--accel", ACCEL, "--out", str(out / "kernel"), "--jobs",
            str(out / "jobs.json"), "--tag", slug_[len(prefix):], "--timeout", str(timeout)]
    return make_speed_kernel.main(argv + (["--resume_kernel", resume_kernel] if resume_kernel else []))


# ---- the runner -----------------------------------------------------------------------------------------------------

def _commit() -> str:
    import subprocess

    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def code_changed(pinned: str) -> list[str]:
    """The files of CODE_PATHS that differ between the commit `pinned` and HEAD (what a new kernel would carry)."""
    import subprocess

    r = subprocess.run(["git", "diff", "--name-only", pinned, "HEAD", "--", *CODE_PATHS],
                       cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    if r.returncode != 0:
        return [f"git diff {pinned} HEAD failed: {r.stderr.strip()[-200:]}"]
    return [line for line in r.stdout.splitlines() if line.strip()]


def _halt(chain_state: dict, reasons: list[str], lines: list[str], name: str) -> None:
    chain_state["halted"] = [*chain_state["halted"], *reasons]
    lines += [f"HALT chain {name}: {reason}" for reason in reasons]


def _missing_output(directory: Path, rows) -> str | None:
    """What of an ended session's output is not on disk yet (downloads come file by file and may stop half way)."""
    if rows is None:
        return "pack.json"
    for row in rows:
        log = directory / f"pack_{row['name']}.log"
        if not log.exists():
            return log.name
        if "\nHS_FINAL variant=all " in "\n" + log.read_text(errors="replace") and \
                not (directory / f"{row['name']}.hs_eval.npz").exists():
            return f"{row['name']}.hs_eval.npz"
    return None


def _close(state, name, session, status, kaggle, out_dir, now, lines) -> bool:
    """Read an ended session into the state; False while its output is not all there yet."""
    chain, c = CHAINS[name], state["chains"][name]
    directory = Path(out_dir) / session["slug"]
    kaggle.fetch(chain["account"], session["ref"], directory, FETCH)
    reasons, warnings = ([] if status == "COMPLETE" else [f"kernel status {status}"]), []
    pack = directory / "pack.json"
    try:
        rows = json.loads(pack.read_text()) if pack.exists() else None
    except ValueError:
        rows = None                                      # half a file
    missing = _missing_output(directory, rows)
    if missing:
        session["fetch_attempts"] = session.get("fetch_attempts", 0) + 1
        if session["fetch_attempts"] < FETCH_ATTEMPTS:
            lines.append(f"chain {name}: {session['ref']} ended as {status}, {missing} is not fetched yet "
                         f"(attempt {session['fetch_attempts']} of {FETCH_ATTEMPTS})")
            return False
        reasons.append(f"{session['ref']} ended as {status} and its {missing} could not be fetched in "
                       f"{FETCH_ATTEMPTS} passes (pack.json missing: the session died before the pack wrote it)")
        jobs = []
    else:
        jobs = [read_job(row, (directory / f"pack_{row['name']}.log").read_text(errors="replace")) for row in rows]
        halting, warnings = judge(jobs, c["progress"], session["no"])
        reasons += halting
        c["progress"] = advance(c["progress"], jobs)
    session.update(status="DONE", ended_as=status, reasons=reasons, warnings=warnings, closed_at=now,
                   quota_after=kaggle.quota(chain["account"]),
                   epochs={j["name"]: j["epochs_done"] for j in jobs}, epoch_s={j["name"]: j["epoch_s"] for j in jobs},
                   finished=[j["name"] for j in jobs if j["finished"]])
    lines.append(f"chain {name}: {session['ref']} ended as {status}: " + ", ".join(
        f"{j['name']} epoch {j['epochs_done']}" + (" FINISHED" if j["finished"] else "") for j in jobs))
    lines += [f"WARN chain {name}: {w}" for w in warnings]
    if reasons:
        _halt(c, reasons, lines, name)
    spent = quota_spent(state)
    if spent > QUOTA_CAP:
        for other, other_state in state["chains"].items():
            _halt(other_state, [f"the campaign has spent {spent:.1f} h of quota, its cap is {QUOTA_CAP:g} h"], lines, other)
    return True


def _push(state, name, session, kaggle, make, now, out_dir, save, lines) -> None:
    chain = CHAINS[name]
    directory = make(chain["owner"], session["slug"], session["job_list"], pack_timeout(session["hours"]),
                     session.get("resume_kernel"), Path(out_dir) / session["slug"] / "kernel_src")
    save()                                               # PUSHING is on disk before Kaggle is asked
    ok, text = kaggle.push(chain["account"], directory)
    if ok:
        session.update(status="QUEUED", pushed_at=now)
        lines.append(f"chain {name}: pushed {session['ref']} ({session['hours']:g} h, {', '.join(session['jobs'])})")
        return
    status = kaggle.status(chain["account"], session["ref"])      # a push may report an error and still go through
    if status in LIVE or status in ENDED:
        session.update(status=status, pushed_at=now)
        lines.append(f"chain {name}: the push of {session['ref']} reported an error but the kernel is {status}")
    else:
        lines.append(f"chain {name}: push of {session['ref']} failed, will be looked at again: {text[-200:]!r}")


def _silent(memo, key, lines, text) -> None:
    """Log `text` once per streak of the condition `key` (a pass every few minutes would fill the log)."""
    if memo is None or not memo.get(key):
        lines.append(text)
    if memo is not None:
        memo[key] = True


def _chain_step(state, name, kaggle, make, now, out_dir, save, changed, memo, lines) -> None:
    chain, c = CHAINS[name], state["chains"][name]
    if c["halted"]:
        return
    session = c["sessions"][-1] if c["sessions"] else None
    if session and session["status"] != "DONE":
        status = kaggle.status(chain["account"], session["ref"])
        if status == "UNKNOWN":                          # no answer is not an answer
            _silent(memo, name, lines, f"chain {name}: no answer about {session['ref']} (it is asked again every pass)")
            return
        if session["status"] == "PUSHING" and status == "NOT_FOUND":
            _push(state, name, session, kaggle, make, now, out_dir, save, lines)
            return
        if status == "NOT_FOUND":                        # a kernel that was seen cannot vanish: ask again later
            _silent(memo, name, lines, f"chain {name}: Kaggle does not find {session['ref']}, which was {session['status']}")
            return
        if memo is not None:
            memo[name] = False
        if status not in ENDED:
            session["status"] = status
            session.setdefault("pushed_at", now)
            return
        if not _close(state, name, session, status, kaggle, out_dir, now, lines):
            return
    if c["halted"] or chain_done(chain, c["progress"]):
        return
    quota = kaggle.quota(chain["account"])
    if quota is None:
        lines.append(f"chain {name}: quota unknown ({chain['account']} did not answer)")
        return
    hours = segment_hours(quota)
    if hours is None:
        lines.append(f"chain {name}: waiting for quota ({chain['account']} has {quota:g} h left)")
        return
    jobs = session_jobs(chain, c["progress"], hours)
    if not jobs:
        return
    number = len(c["sessions"]) + 1
    ref = f"{chain['owner']}/{slug(name, number)}"
    exists = kaggle.status(chain["account"], ref)        # a kernel the state does not know must not be pushed over
    if exists == "UNKNOWN":
        _silent(memo, name, lines, f"chain {name}: no answer about {ref}, nothing is pushed until Kaggle says it is free")
        return
    if memo is not None:
        memo[name] = False
    if exists != "NOT_FOUND":
        _halt(c, [f"the kernel {ref} already exists on Kaggle ({exists}) and the state file does not know it: a wrong "
                  f"--state path, or a second campaign"], lines, name)
        return
    pinned = state.setdefault("commit", _commit())
    differs = changed(pinned)
    if differs:
        _halt(c, [f"the training code changed since {pinned}, the commit this campaign runs ({', '.join(differs[:5])}): "
                  f"go back to it, or set `commit` in the state to accept the new code"], lines, name)
        return
    wants_previous = any(f.startswith("@prev/") for j in jobs for f in j["flags"])
    sources = [s["ref"] for s in c["sessions"] if any(v is not None for v in (s.get("epochs") or {}).values())]
    session = dict(no=number, slug=slug(name, number), ref=ref, status="PUSHING", hours=hours,
                   jobs=[j["name"] for j in jobs], job_list=jobs, quota_before=quota, quota_after=None, created_at=now,
                   commit=_commit(), resume_kernel=sources[-1] if wants_previous and sources else None)
    c["sessions"].append(session)
    _push(state, name, session, kaggle, make, now, out_dir, save, lines)


def step(state: dict, kaggle, make, now: float, out_dir, save=lambda: None, only=None, code_changed=code_changed,
         memo=None) -> list[str]:
    """One pass over the chains: poll a running session, read an ended one, push the next. Returns log lines.
    An error in one chain is logged and does not stop the other; `memo` (a dict the caller keeps) silences repeats."""
    lines = []
    for name in CHAINS:
        if only and name != only:
            continue
        try:
            _chain_step(state, name, kaggle, make, now, out_dir, save, code_changed, memo, lines)
        except (Exception, SystemExit) as e:             # not KeyboardInterrupt
            lines.append(f"ERROR chain {name}: {type(e).__name__}: {e} (the pass goes on; this chain is tried again)")
    return lines


class locked:
    """Hold the campaign's lock (a file beside the state) for a `with` block; BlockingIOError when another holds it."""

    def __init__(self, state_path):
        self.path = Path(str(state_path) + ".lock")

    def __enter__(self):
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, "w")
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.file.close()
            raise
        return self

    def __exit__(self, *exc):
        import fcntl

        fcntl.flock(self.file, fcntl.LOCK_UN)
        self.file.close()
        return False


def campaign_over(state: dict, only=None) -> bool:
    return all(c["halted"] or chain_done(CHAINS[name], c["progress"]) for name, c in state["chains"].items()
               if not only or name == only)


def main(argv=None) -> int:
    import argparse
    import time

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True, type=Path, help="the campaign's state file (created when missing)")
    ap.add_argument("--once", action="store_true", help="one pass, then exit")
    ap.add_argument("--dry_run", action="store_true", help="print the next sessions' jobs; nothing is sent or saved")
    ap.add_argument("--interval", type=float, default=300.0, help="seconds between passes")
    ap.add_argument("--only", choices=sorted(CHAINS))
    ap.add_argument("--new", action="store_true", help="start a campaign: create the state file (a missing file is an "
                                                       "error without it)")
    a = ap.parse_args(argv)
    a.state = a.state.resolve()
    if not a.dry_run and not a.state.exists() and not a.new:
        ap.error(f"no state file at {a.state}: a mistyped path? Pass --new to start a campaign there")
    state = load_state(a.state)
    if a.dry_run:
        for name, chain in CHAINS.items():
            if a.only and name != a.only:
                continue
            c = state["chains"][name]
            number = len(c["sessions"]) + 1
            print(f"chain {name}: {chain['account']} ({chain['owner']}), next session {slug(name, number)}, "
                  f"halted: {c['halted'] or 'no'}")
            for job in session_jobs(chain, c["progress"], MAX_HOURS):
                print(f"  {job['name']} gpus {job['gpus']}: {' '.join(job['flags'])}")
        return 0
    try:
        import make_speed_kernel  # noqa: F401  (needs torch: the project's Python, see the plan's Global Constraints)
    except ImportError as e:
        ap.error(f"cannot import make_speed_kernel ({e}): run the campaign with the project's Python and PYTHONPATH")
    out_dir, kaggle, memo = a.state.parent, Kaggle(), {}
    try:
        lock = locked(a.state)
        lock.__enter__()
    except BlockingIOError:
        ap.error(f"another campaign process holds {a.state}: two would push the same sessions")
    try:
        print(time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), f"campaign on {a.state}", flush=True)
        while True:
            lines = step(state, kaggle, make_kernel, time.time(), out_dir, save=lambda: save_state(a.state, state),
                         only=a.only, memo=memo)
            save_state(a.state, state)
            stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
            for line in lines:
                print(stamp, line, flush=True)
            if a.once or campaign_over(state, a.only):
                if campaign_over(state, a.only):
                    print(stamp, "CAMPAIGN OVER:", {n: ("halted" if c["halted"] else "done")
                                                    for n, c in state["chains"].items() if not a.only or n == a.only},
                          flush=True)
                return 0
            time.sleep(a.interval)
    finally:
        lock.__exit__(None, None, None)


if __name__ == "__main__":
    sys.exit(main())
