"""scripts/highsym_pack.py (several trainings in one session) and scripts/highsym_trial.py (the short-training verdict)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import highsym_pack  # noqa: E402
import highsym_trial  # noqa: E402
from highsym_bench import parse_log  # noqa: E402
from highsym_pack import check_jobs, main  # noqa: E402
from highsym_trial import verdict  # noqa: E402

from pose3d.engine.timing import metrics_line  # noqa: E402


TIMED = ["--step_timing", "10"]                             # the EPOCH_METRICS lines need it


def job(name, gpus, flags=TIMED):
    return dict(name=name, gpus=list(gpus), flags=list(flags))


@pytest.mark.parametrize("jobs", [
    [job("a", [0, 1]), job("b", [1])],                      # overlapping GPUs
    [job("a", [0]), job("a", [1])],                         # the same name twice
    [job("a", [0]), job("b", [4])],                         # a GPU number out of range
    [job("a", [-1])],
    [job("a b", [0])],                                      # a name that is not a file name
    [job("", [0])],
    [dict(gpus=[0], flags=TIMED)],                          # no name
    [job("a", [])],                                         # no GPU
    [job("a", [0], [*TIMED, "--x", 1])],                    # flags not strings
    [dict(name="a", gpus=[0], flags="--x")],                # flags not a list
])
def test_check_jobs_rejects(jobs):
    with pytest.raises(ValueError):
        check_jobs(jobs, 4)


@pytest.mark.parametrize("flags", [
    [],                                                     # no EPOCH_METRICS: `not measured` after the training
    ["--lr", "1e-4"],
    ["--step_timing", "0"],
    ["--step_timing=0"],
    ["--step_timing", "10", "--step_timing", "0"],          # the last one wins
    ["--step_timing", "-1"],
    ["--step_timing", "ten"],
    ["--step_timing"],
])
def test_check_jobs_needs_step_timing_above_zero(flags):
    with pytest.raises(ValueError, match="--step_timing"):
        check_jobs([job("a", [0]), job("b", [1], flags)], 4)


def test_check_jobs_accepts():
    check_jobs([job("a-1", [0, 1]), job("b_2", [2], ["--lr", "1e-4", *TIMED]), job("c", [3], ["--step_timing=5"])], 4)


def stub(monkeypatch, texts=None):
    calls = []

    def run_group(jobs, timeout, fail_fast=True):
        calls.append(dict(jobs=jobs, timeout=timeout, fail_fast=fail_fast))
        out = []
        for i, j in enumerate(jobs):
            text = (texts or {}).get(j["what"], "")
            out.append((0 if text else 1, None if text else "boom", 1.5 + i, text))
        return out

    monkeypatch.setattr(highsym_pack, "run_group", run_group)
    monkeypatch.setattr(highsym_pack, "gpu_count", lambda: 4)
    return calls


@pytest.mark.parametrize("bad", [[job("a", [0, 1]), job("b", [1])], [job("a", [0]), job("b", [1], [])]])
def test_invalid_file_runs_nothing(tmp_path, monkeypatch, bad):
    calls = stub(monkeypatch)
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        main(["--jobs", str(jobs), "--root", "/data", "--out", str(tmp_path / "out")])
    assert calls == []


def test_command_and_environment(tmp_path, monkeypatch):
    calls = stub(monkeypatch)
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps([job("a", [0]), job("b", [1], [*TIMED, "--num_workers", "3"]),
                                job("c", [2, 3], [*TIMED, "--x"])]))
    main(["--jobs", str(jobs), "--root", "/data", "--out", str(tmp_path / "out"), "--timeout", "99"])
    (call,) = calls
    assert call["fail_fast"] is False and call["timeout"] == 99
    a, b, c = call["jobs"]
    assert "--run_name=a" in a["cmd"] and "--highsym_dir=/data" in a["cmd"] and "--platform=kaggle" in a["cmd"]
    assert a["cmd"].count("--num_workers") == 1 and b["cmd"].count("--num_workers") == 1
    assert b["cmd"][b["cmd"].index("--num_workers") + 1] == "3"
    assert a["env"]["CUDA_VISIBLE_DEVICES"] == "0" and b["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert c["env"]["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert a["log"] == tmp_path / "out" / "pack_a.log"
    dirs = {j["env"]["POSE3D_PRELOAD_DIR"] for j in call["jobs"]}
    assert len(dirs) == 3 and all(d.endswith(n) for d, n in zip((j["env"]["POSE3D_PRELOAD_DIR"] for j in call["jobs"]),
                                                                  "abc"))
    assert not any(Path(d).exists() for d in dirs)


def test_preload_dirs_removed_even_when_the_group_fails(tmp_path, monkeypatch):
    seen = []

    def run_group(jobs, timeout, fail_fast=True):
        for j in jobs:
            Path(j["env"]["POSE3D_PRELOAD_DIR"]).mkdir()
            seen.append(j["env"]["POSE3D_PRELOAD_DIR"])
        raise RuntimeError("bench error")

    monkeypatch.setattr(highsym_pack, "run_group", run_group)
    monkeypatch.setattr(highsym_pack, "gpu_count", lambda: 2)
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps([job("a", [0]), job("b", [1])]))
    with pytest.raises(RuntimeError):
        main(["--jobs", str(jobs), "--root", "/data", "--out", str(tmp_path / "out")])
    assert len(seen) == 2 and not any(Path(d).exists() for d in seen)


GOOD = ("noise\nEPOCH_METRICS epoch=1 train_loss=1.0 val_loss=0.9 mre=20.0\n"
        "EPOCH_METRICS epoch=2 train_loss=0.8 val_loss=nan mre=nan\n")


def test_pack_json(tmp_path, monkeypatch):
    stub(monkeypatch, {"a": GOOD})
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps([job("a", [0], [*TIMED, "--x"]), job("b", [1])]))
    out = tmp_path / "out"
    assert main(["--jobs", str(jobs), "--root", "/data", "--out", str(out)]) == 1
    a, b = json.loads((out / "pack.json").read_text())
    assert (a["name"], a["gpus"], a["flags"], a["rc"], a["error"]) == ("a", [0], [*TIMED, "--x"], 0, None)
    assert len(a["metrics"]) == 2 and a["metrics"][1]["val_loss"] is None and a["wall_s"] == 1.5
    assert b["rc"] == 1 and b["metrics"] == [] and b["error"] == "boom"
    assert {"epochs", "epoch_times", "startup"} <= set(a)


def test_exit_code_zero(tmp_path, monkeypatch):
    stub(monkeypatch, {"a": GOOD})
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps([job("a", [0])]))
    assert main(["--jobs", str(jobs), "--root", "/data", "--out", str(tmp_path / "out")]) == 0


def rows(loss, val=None, mre=None):
    val = val or [0.5 * x for x in loss]
    mre = mre or [10 * x for x in loss]
    return [dict(epoch=float(i + 1), train_loss=a, val_loss=b, mre=c) for i, (a, b, c) in enumerate(zip(loss, val, mre))]


def test_verdict_pass():
    got = verdict(rows([1.00, 0.80]), rows([1.04, 0.83]), rows([1.01, 0.81]))
    assert got["verdict"] == "pass" and len(got["rows"]) == 6 and all(r["ok"] for r in got["rows"])


def test_verdict_fail_names_the_row():
    got = verdict(rows([1.00, 0.80]), rows([1.04, 0.83]), rows([1.10, 0.81]))
    assert got["verdict"] == "fail"
    bad = [r for r in got["rows"] if not r["ok"]]
    assert bad and bad[0]["metric"] == "train_loss" and bad[0]["epoch"] == 1.0


def test_the_verdict_after_the_epoch_metrics_line_is_the_verdict_on_the_numbers():
    """base0 0.1234, base1 0.1249, option 0.1252: d_opt 0.0018 > d_seed 0.0015 is `fail`; rounded to 0.001 both
    distances would be 0.002, a tie, and `pass`. The other way: 0.12549, 0.12451, 0.12599 is `pass` (0.0005 against
    0.00098), and rounded it would be `fail` (0.001 against 0)."""
    def through_the_log(train_loss):
        return parse_log(metrics_line(1, train_loss, 0.5, 10.0) + "\n")["metrics"]

    assert verdict(*map(through_the_log, (0.1234, 0.1249, 0.1252)))["verdict"] == "fail"
    assert verdict(*map(through_the_log, (0.12549, 0.12451, 0.12599)))["verdict"] == "pass"


def test_verdict_missing_epoch():
    got = verdict(rows([1.00, 0.80]), rows([1.04, 0.83]), rows([1.01]))
    assert got["verdict"] == "not measured" and got["rows"]


@pytest.mark.parametrize("bad", [float("nan"), None])
def test_verdict_unmeasured_value(bad):
    option = rows([1.01, 0.81])
    option[1]["mre"] = bad
    got = verdict(rows([1.00, 0.80]), rows([1.04, 0.83]), option)
    assert got["verdict"] == "not measured"
    assert any(r.get("run") == "option" and r["metric"] == "mre" and r["epoch"] == 2.0 for r in got["rows"])


RECIPE = ["--model", "dit_flow", "--hidden_dim", "64", "64", "--n_epochs", "2", "--step_timing", "10"]


def entry(name, loss, flags, rc=0):
    """A pack.json row: the run's rc, flags and metrics."""
    return dict(name=name, rc=rc, flags=list(flags), metrics=rows(loss))


def three(base1=(), option=("--backbone_fp16_fallback",), **rc):
    """b0 (seed 0), b1 (seed 1) and opt (seed 0) on RECIPE; `base1` and `option` appended to theirs."""
    return [entry("b0", [1.0, 0.8], [*RECIPE, "--seed", "0"], rc.get("b0", 0)),
            entry("b1", [1.04, 0.83], [*RECIPE, "--seed", "1", *base1], rc.get("b1", 0)),
            entry("opt", [1.01, 0.81], [*RECIPE, "--seed", "0", *option], rc.get("opt", 0))]


def trial(tmp_path, *packs, names=("b0", "b1", "opt")):
    """highsym_trial's exit code on the pack.json files holding `packs` (lists of rows)."""
    paths = []
    for k, pack in enumerate(packs):
        paths.append(tmp_path / f"pack{k}.json")
        paths[-1].write_text(json.dumps(pack))
    base0, base1, option = names
    return highsym_trial.main(["--pack", *map(str, paths), "--base0", base0, "--base1", base1, "--option", option])


def test_trial_cli(tmp_path, capsys):
    assert trial(tmp_path, three()) == 0
    out = capsys.readouterr().out
    assert "TRIAL metric=train_loss epoch=1" in out and "ok=True" in out
    assert "TRIAL_FLAGS option=opt added=--backbone_fp16_fallback removed=none" in out.splitlines()
    assert "TRIAL_VERDICT option=opt verdict=pass" in out


def test_trial_flags_name_what_the_option_adds_and_removes(tmp_path, capsys):
    """Both forms of a flag (--seed=1, --hidden_dim 64 64) are read; an option may change a value."""
    pack = three(option=("--hidden_dim", "32", "--highsym_preload", "gpu"))
    pack[1]["flags"] = [*RECIPE, "--seed=1"]
    assert trial(tmp_path, pack) == 0
    assert ("TRIAL_FLAGS option=opt added=--hidden_dim=32,--highsym_preload=gpu removed=none"
            in capsys.readouterr().out.splitlines())
    pack[2]["flags"] = [f for f in pack[0]["flags"] if f != "--step_timing" and f != "10"] + ["--step_timing=20"]
    assert trial(tmp_path, pack) == 0
    assert ("TRIAL_FLAGS option=opt added=--step_timing=20 removed=--step_timing=10"
            in capsys.readouterr().out.splitlines())


@pytest.mark.parametrize("packs,names,reason", [
    ([three()], ("b0", "b1", "b0"), "distinct"),                                    # the option is base0
    ([three()], ("b0", "b0", "opt"), "distinct"),                                   # base1 is base0
    ([three(), three()[:1]], ("b0", "b1", "opt"), "b0 is found more than once"),    # a name in two packs
    ([[*three(), three()[1]]], ("b0", "b1", "opt"), "b1 is found more than once"),  # twice in one
    ([three(opt=1)], ("b0", "b1", "opt"), "rc"),                                    # the option failed
    ([three(b1=None)], ("b0", "b1", "opt"), "rc"),                                  # given up
    ([three(base1=("--lr", "1e-3"))], ("b0", "b1", "opt"), "--lr=1e-3"),            # base1 is not the recipe
    ([three(option=("--backbone_fp16_fallback", "--seed", "1"))], ("b0", "b1", "opt"), "--seed"),
    ([three(option=())], ("b0", "b1", "opt"), "nothing"),                           # the option is the recipe
    ([[{k: v for k, v in r.items() if k != "flags"} for r in three()]], ("b0", "b1", "opt"), "no flags"),
])
def test_trial_refuses(tmp_path, capsys, packs, names, reason):
    assert trial(tmp_path, *packs, names=names) == 2
    printed = capsys.readouterr()
    assert printed.err.startswith("highsym_trial: ") and reason in printed.err
    assert "TRIAL" not in printed.out                                       # no verdict, no rows


def test_trial_refuses_bases_on_one_seed(tmp_path, capsys):
    pack = three()
    pack[1]["flags"] = [*RECIPE, "--seed", "0"]
    assert trial(tmp_path, pack) == 2
    assert "seed" in capsys.readouterr().err
