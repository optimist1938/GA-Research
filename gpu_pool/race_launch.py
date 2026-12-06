"""Race launch: push the same notebook to several pool accounts, keep the first that starts, delete the rest.

Kaggle's RTX queue can hold a kernel for a long time, and re-pushing one copy at a time only puts it at the back of
another queue. This tool pushes identical copies to every given account at once, polls their status, and as soon as
one copy is RUNNING (or already finished) deletes every other copy that is still queued. Deleting removes a queued
kernel; if two copies start between two polls, both keep running (the pool cannot cancel a running kernel) and the
tool reports it, so keep the poll interval short.

Run it inside `pose3d-pool` (it needs KAGGLE_TOKENS_DIR and KAGGLE_CLI, never prints a token):

    pose3d-pool python3 gpu_pool/race_launch.py --notebook NB.ipynb --title my-run --accelerator rtx6000 \
        --no-internet --accounts account5,account9,account15 \
        --dataset syfry5suvzovvakmuj/ga-research-offline-deps --dataset '{user}/gatr-ood-snapshot' ...

`{user}` in a --dataset is replaced by each account's Kaggle user name, so every copy attaches its own account's
copy of the dataset (each account must hold it). Accounts that fail to push (rate limit, missing competition) are
skipped. Output: one line per event and a final `WINNER <account> <owner>/<slug>` line.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def kaggle(account: str, *args: str, timeout: float = 120) -> str:
    """Run the kaggle CLI as one pool account; returns stdout + stderr (the token is never echoed)."""
    token = (Path(os.environ["KAGGLE_TOKENS_DIR"]) / account / "token").read_text().strip()
    with tempfile.TemporaryDirectory() as cfg:
        env = dict(os.environ, KAGGLE_CONFIG_DIR=cfg, KAGGLE_API_TOKEN=token)
        r = subprocess.run([os.environ.get("KAGGLE_CLI", "kaggle"), *args], env=env, capture_output=True,
                           text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()


def user_of(account: str) -> str:
    """The Kaggle user name of a pool account (from `kaggle config view`)."""
    out = kaggle(account, "config", "view")
    m = re.search(r"username:\s*(\S+)", out)
    if not m:
        raise RuntimeError(f"cannot read the user name of {account}")
    return m.group(1)


def push(account: str, user: str, a) -> str | None:
    cmd = [sys.executable, str(HERE / "launcher.py"), "--tokens-dir", os.environ["KAGGLE_TOKENS_DIR"],
           "--notebook", a.notebook, "--title", a.title, "--accelerator", a.accelerator, "--account", account,
           "--min-hours", str(a.min_hours)]
    if a.no_internet:
        cmd.append("--no-internet")
    for d in a.dataset:
        cmd += ["--dataset", d.replace("{user}", user)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    m = re.search(r"kaggle\.com/code/([^/\s]+)/([^/\s]+)", r.stdout + r.stderr)
    if not m:
        print(f"PUSH-FAILED {account}: {(r.stdout + r.stderr).strip().splitlines()[-1:]}", flush=True)
        return None
    return f"{m.group(1)}/{m.group(2)}"


def status(account: str, ref: str) -> str:
    out = kaggle(account, "kernels", "status", ref)
    m = re.search(r"KernelWorkerStatus\.(\w+)", out)
    return m.group(1) if m else ("RATELIMIT" if "rate limit" in out.lower() else "UNKNOWN")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--notebook")
    p.add_argument("--title")
    p.add_argument("--watch", help="resume a race without pushing: account=owner/slug,account=owner/slug,...")
    p.add_argument("--accelerator", default="rtx6000")
    p.add_argument("--accounts", help="comma-separated pool account names, e.g. account5,account9")
    p.add_argument("--dataset", action="append", default=[], help="owner/slug; {user} = the account's user name")
    p.add_argument("--no-internet", action="store_true")
    p.add_argument("--min-hours", type=float, default=0.6)
    p.add_argument("--poll", type=float, default=45.0, help="seconds between status rounds")
    p.add_argument("--timeout", type=float, default=4 * 3600, help="give up (leave all queued copies) after this")
    a = p.parse_args()

    copies = {}
    if a.watch:
        copies = dict(item.split("=", 1) for item in a.watch.split(","))
    for acct in ([] if a.watch else a.accounts.split(",")):
        try:
            user = user_of(acct)
            ref = push(acct, user, a)
        except Exception as e:  # noqa: BLE001 - one bad account must not stop the race
            print(f"PUSH-FAILED {acct}: {e}", flush=True)
            continue
        if ref:
            copies[acct] = ref
            print(f"PUSHED {acct} {ref}", flush=True)
    if not copies:
        sys.exit("no copy could be pushed")

    start = time.time()
    while time.time() - start < a.timeout:
        states = {acct: status(acct, ref) for acct, ref in copies.items()}
        print(time.strftime("%H:%M:%S"), " ".join(f"{acct}={s}" for acct, s in states.items()), flush=True)
        for acct in [acct for acct, s in states.items() if s in ("ERROR", "CANCEL_ACKNOWLEDGED")]:
            print(f"FAILED {acct} {copies.pop(acct)} (errored before winning; dropped from the race)", flush=True)
        if not copies:
            sys.exit("every copy failed")
        started = [acct for acct, s in states.items() if s in ("RUNNING", "COMPLETE") and acct in copies]
        if started:
            winner = started[0]
            if len(started) > 1:
                print(f"WARNING {len(started)} copies started in the same poll: {started}; extra ones keep running",
                      flush=True)
            for acct, ref in copies.items():
                if acct not in started:
                    print(f"DELETE {acct} {ref}: {kaggle(acct, 'kernels', 'delete', '-y', ref).splitlines()[-1:]}",
                          flush=True)
            print(f"WINNER {winner} {copies[winner]}", flush=True)
            return
        time.sleep(a.poll)
    print("TIMEOUT: no copy started; all copies are still queued", flush=True)


if __name__ == "__main__":
    main()
