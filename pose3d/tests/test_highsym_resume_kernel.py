"""A pack kernel that continues the trainings of the previous kernel: its output is mounted and every job that asks for
a checkpoint gets the one file of that name, or the kernel stops before any training starts."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import highsym_bench  # noqa: E402
import make_speed_kernel  # noqa: E402
from test_highsym_bench import TIMED, _jobs_file, _kernel  # noqa: E402

CKPT = "hsym_dit_t4x2_s0.latest.pth"
RESUMING = [dict(name="hsym_dit_t4x2_s0", flags=[*TIMED, "--resume_from", f"@prev/{CKPT}"], gpus=[0]),
            dict(name="fresh", flags=[*TIMED, "--x"], gpus=[1])]


def test_resolve_prev_finds_the_one_checkpoint(tmp_path):
    deep = tmp_path / "notebooks" / "someone" / "hsym-pack-t4x2-train-a-s01"
    deep.mkdir(parents=True)
    (deep / CKPT).write_bytes(b"x")
    (deep / "other.latest.pth").write_bytes(b"y")
    flags = ["--a", "--resume_from", f"@prev/{CKPT}", "--b"]
    assert make_speed_kernel.PREV == "@prev/"
    assert make_speed_kernel.resolve_prev(flags, str(tmp_path)) == ["--a", "--resume_from", str(deep / CKPT), "--b"]
    assert make_speed_kernel.resolve_prev(["--a", "1"], str(tmp_path / "nowhere")) == ["--a", "1"]


def test_resolve_prev_refuses_none_and_several(tmp_path):
    with pytest.raises(FileNotFoundError, match=CKPT):
        make_speed_kernel.resolve_prev(["--resume_from", f"@prev/{CKPT}"], str(tmp_path))
    for sub in ("one", "two"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / CKPT).write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match=r"2 files.*one.*two"):
        make_speed_kernel.resolve_prev(["--resume_from", f"@prev/{CKPT}"], str(tmp_path))


def test_pack_kernel_mounts_the_previous_kernel(tmp_path):
    meta, cells = _kernel(tmp_path / "k", "--kind", "pack", "--jobs", _jobs_file(tmp_path, RESUMING), "--tag", "train-a-s02",
                          "--timeout", "900", "--resume_kernel", "saudic/hsym-pack-t4x2-train-a-s01")
    assert meta["kernel_sources"] == ["saudic/hsym-pack-t4x2-train-a-s01"] and meta["is_private"]
    src = "\n".join(cells)
    compile(src, "kernel", "exec")
    ns = {}
    exec(src[src.index("JOBS = "):].split("\n", 1)[0], ns)
    assert ns["JOBS"] == RESUMING                                # the token travels to the kernel as it is
    assert src.index("resolve_prev(j['flags'], '/kaggle/input')") < src.index("scripts/highsym_pack.py")
    plain, _ = _kernel(tmp_path / "p", "--kind", "pack", "--jobs", _jobs_file(tmp_path, [RESUMING[1]]), "--tag", "t",
                       "--timeout", "900")
    assert plain["kernel_sources"] == []


def test_resume_flags_and_resume_kernel_go_together(tmp_path, capsys):
    common = ["--kind", "pack", "--owner", "saudic", "--accel", "t4x2", "--out", str(tmp_path / "o"), "--code", "stub",
              "--tag", "t", "--timeout", "900"]
    (tmp_path / "resuming.json").write_text(json.dumps(RESUMING))
    (tmp_path / "fresh.json").write_text(json.dumps([RESUMING[1]]))
    resuming, fresh = str(tmp_path / "resuming.json"), str(tmp_path / "fresh.json")
    cases = ((["--jobs", resuming], "--resume_kernel"),
             (["--jobs", fresh, "--resume_kernel", "saudic/prev"], "@prev/"),
             (["--jobs", resuming, "--resume_kernel", "not-a-ref"], "OWNER/SLUG"))
    for extra, why in cases:
        with pytest.raises(SystemExit):
            make_speed_kernel.main([*common, *extra])
        assert why in capsys.readouterr().err, why
    with pytest.raises(SystemExit):
        make_speed_kernel.main(["--kind", "canary", "--owner", "saudic", "--accel", "t4x2", "--out", str(tmp_path / "o"),
                                "--code", "stub", "--resume_kernel", "saudic/prev"])
    assert "--kind pack" in capsys.readouterr().err
    assert not (tmp_path / "o" / "kernel-metadata.json").exists()


def _run_cell(tmp_path, monkeypatch, cells, inputs):
    work = tmp_path / "working"
    work.mkdir()
    started = []

    def popen(cmd, env, **kwargs):
        started.append(cmd)
        return SimpleNamespace(stdout=iter([]), wait=lambda: 0)

    monkeypatch.chdir(tmp_path)
    ns = dict(P=str(Path(highsym_bench.__file__).parents[1]), os=os, shutil=shutil, sys=sys, time=time, json=json,
              ARGS=["--timeout", "900"],
              subprocess=SimpleNamespace(Popen=popen, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT))
    cell = cells[-1].replace("/kaggle/working", str(work)).replace("/tmp/jobs.json", str(tmp_path / "jobs_in_cell.json"))
    cell = cell.replace("'/kaggle/input'", repr(str(inputs)))
    cell = cell.replace("find_root(parse_args(['--path_to_datasets=/tmp']))", "'/data'")
    return cell, ns, started


def test_pack_cell_resolves_before_training(tmp_path, monkeypatch):
    _, cells = _kernel(tmp_path / "k", "--kind", "pack", "--jobs", _jobs_file(tmp_path, RESUMING), "--tag", "s02",
                       "--timeout", "900", "--resume_kernel", "saudic/prev")
    inputs = tmp_path / "input"
    (inputs / "notebooks" / "saudic" / "prev").mkdir(parents=True)
    cell, ns, started = _run_cell(tmp_path, monkeypatch, cells, inputs)
    with pytest.raises(FileNotFoundError, match=CKPT):            # the previous kernel left no checkpoint
        exec(compile(cell, "pack", "exec"), ns)
    assert started == [] and not (tmp_path / "jobs_in_cell.json").exists()   # no training began from epoch 1
    found = inputs / "notebooks" / "saudic" / "prev" / CKPT
    found.write_bytes(b"x")
    exec(compile(cell, "pack", "exec"), ns)
    assert len(started) == 1
    written = json.loads((tmp_path / "jobs_in_cell.json").read_text())
    assert written[0]["flags"] == [*TIMED, "--resume_from", str(found)] and written[1] == RESUMING[1]
