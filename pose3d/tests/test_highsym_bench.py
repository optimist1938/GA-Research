"""scripts/highsym_bench.py (short timed runs of the real trainer) and scripts/make_speed_kernel.py (their kernels)."""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import highsym_bench  # noqa: E402
import make_speed_kernel  # noqa: E402
from highsym_bench import BENCH, configs, parse_log, recipe, summary  # noqa: E402
from make_sym_kernel import IMAGE  # noqa: E402
from sym_recipes import MODELS  # noqa: E402

from pose3d.config import parse_args  # noqa: E402

HAVE_OPEN3D = importlib.util.find_spec("open3d") is not None
if HAVE_OPEN3D:                                   # the mini dataset is built by the renderer
    from test_high_sym_build import cad  # noqa: F401  (a fixture)
    from test_high_sym_dataset import root  # noqa: F401  (a fixture)


@pytest.mark.parametrize("series", ["d1", "d2-gatr_cos", "d2-dit", "d2-i2s", "d2-wignerd"])
def test_every_config_parses_and_keeps_the_protocol(series):
    for c in configs(series, n_gpus=4, steps=150, images=128, workers=2):
        cfg = parse_args(["--path_to_datasets=/tmp", *c["flags"]])
        assert cfg.run.dataset == "pascal_highsym" and cfg.run.bench_steps == 150 and cfg.run.step_timing == 10
        assert cfg.run.bench_eval_images == 128 and cfg.train.n_epochs == 2 and cfg.train.eval_every == 1
        assert cfg.train.lr == 1e-4 and cfg.train.optimizer == "adamw" and cfg.model.encoder == "resnet50"
        if c["label"] != "one_gpu":
            assert cfg.train.batch_size == 64


def test_labels():
    assert [c["label"] for c in configs("d1", 4, 150, 128, 2)] == ["base"] * 4
    assert [c["model"] for c in configs("d1", 4, 150, 128, 2)] == list(MODELS)
    labels = [c["label"] for c in configs("d2-i2s", 4, 150, 128, 2)]
    assert labels == ["base", "preload_gpu", "workers1", "workers2", "workers8", "one_gpu", "no_syncbn", "no_compile",
                      "no_autocast", "freeze_unused"]
    assert labels == [c["label"] for c in configs("d2-i2s", 4, 150, 128, 2, native_bf16=True)]
    # Without native bf16 the backbone runs in full precision with --backbone_bf16 or without: no no_autocast.
    assert [c["label"] for c in configs("d2-i2s", 4, 150, 128, 2, native_bf16=False)] == [
        "base", "preload_gpu", "workers1", "workers2", "workers8", "one_gpu", "no_syncbn", "no_compile", "freeze_unused"]
    assert "one_gpu" not in [c["label"] for c in configs("d2-dit", 1, 150, 128, 2)]
    assert "no_syncbn" not in [c["label"] for c in configs("d2-dit", 1, 150, 128, 2)]
    assert "freeze_unused" not in [c["label"] for c in configs("d2-gatr_cos", 4, 150, 128, 2)]
    assert configs("synthetic", 4, 150, 128, 2) == []
    with pytest.raises(ValueError):
        configs("d3", 4, 150, 128, 2)


def test_no_autocast_is_a_change_only_where_bf16_is_native(monkeypatch):
    """On a GPU without native bf16 (and the recipe's fp16 fallback off) the backbone autocast is off either way."""
    from pose3d.models.clifford_flow import backbone_autocast_dtype
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (7, 5))         # a T4
    assert backbone_autocast_dtype("cuda", True, False) is backbone_autocast_dtype("cuda", False, False) is None
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 9))         # an L4
    assert backbone_autocast_dtype("cuda", True, False) is torch.bfloat16


def test_the_bench_detects_native_bf16_with_the_models_test(monkeypatch, tmp_path, capsys):
    """False on the CPU; on a GPU the models' own test (from sm_80 on). On the CPU no_autocast is not run."""
    assert highsym_bench.native_bf16() is False and not torch.cuda.is_available()
    highsym_bench.main(["--series", "d2-dit", "--root", "/x", "--out", str(tmp_path), "--dry_run"])
    commands = [line for line in capsys.readouterr().out.splitlines() if " -m pose3d " in line]
    assert len(commands) == len(configs("d2-dit", 1, 150, 128, 2, native_bf16=False))
    assert not any("--no-backbone_bf16" in line for line in commands)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for capability, native in (((7, 5), False), ((8, 0), True), ((8, 9), True)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, c=capability: c)
        assert highsym_bench.native_bf16() is native


def test_compare_to_names_the_label_of_a_single_change():
    """Dropping --torch_compile also turns the backbone autocast off for dit, i2s and wignerd (models._speed): where
    bf16 is native, no_compile is read against no_autocast. Elsewhere, and for every other label, against base."""
    for native in (True, False):
        for model in MODELS:
            for c in configs(f"d2-{model}", 4, 150, 128, 3, native_bf16=native):
                both = native and model != "gatr_cos" and c["label"] == "no_compile"
                assert c["compare_to"] == ("no_autocast" if both else "base"), (native, model, c["label"])
        assert {c["compare_to"] for c in configs("d1", 4, 150, 128, 3, native_bf16=native)} == {"base"}


def test_compare_to_differs_by_one_speed_option():
    from pose3d.models import _speed
    for model in ("dit", "i2s", "wignerd"):
        rows = {c["label"]: c for c in configs(f"d2-{model}", 4, 150, 128, 3, native_bf16=True)}
        speed = {label: _speed(parse_args(["--path_to_datasets=/tmp", *c["flags"]])) for label, c in rows.items()}
        against = speed[rows["no_compile"]["compare_to"]]
        assert {key for key, value in speed["no_compile"].items() if against[key] != value} == {"compile"}
        assert {key for key, value in speed["no_compile"].items() if speed["base"][key] != value} == {
            "compile", "backbone_bf16"}


def test_the_workers_entry_with_the_default_count_is_bases_repeat():
    """workers<K> with K the default count is base's command, kept as its noise repeat."""
    for workers in (1, 2, 8):
        rows = configs("d2-dit", 4, 150, 128, workers)
        assert {c["label"]: c["repeat_of"] for c in rows if c["repeat_of"]} == {f"workers{workers}": "base"}
        repeat = next(c for c in rows if c["repeat_of"])
        assert repeat["flags"] == next(c for c in rows if c["label"] == "base")["flags"]
    assert not any(c["repeat_of"] for c in configs("d2-dit", 4, 150, 128, 3))
    assert not any(c["repeat_of"] for c in configs("d1", 4, 150, 128, 2))


def test_one_gpu_keeps_the_per_gpu_batch():
    c = next(c for c in configs("d2-dit", 4, 150, 128, 2) if c["label"] == "one_gpu")
    cfg = parse_args(["--path_to_datasets=/tmp", *c["flags"]])
    assert cfg.train.batch_size == 16 and cfg.distributed.num_gpus == 1


def test_default_workers_are_stage_1s():
    """make_sym_kernel's RUN cell: max(2, min(6, (cpus - 2) // gpus)) DataLoader workers per rank."""
    assert [highsym_bench.default_workers(c, g) for c, g in ((4, 2), (8, 1), (32, 4), (48, 4), (2, 1))] == [2, 6, 6, 6, 2]
    assert highsym_bench.default_workers(16, 4) == 3


def _cfg(series, label, n_gpus=4, workers=3):
    c = next(c for c in configs(series, n_gpus, 150, 128, workers) if c["label"] == label)
    return parse_args(["--path_to_datasets=/tmp", *c["flags"]])


def test_every_config_has_one_worker_count():
    """The configurations that do not change the workers run with stage 1's count; one_gpu keeps base's (per rank)."""
    for series in ("d1", *(f"d2-{m}" for m in MODELS)):
        for c in configs(series, 4, 150, 128, 3):
            assert c["flags"].count("--num_workers") == 1, (series, c["label"])
            k = c["flags"][c["flags"].index("--num_workers") + 1]
            assert k == (c["label"][len("workers"):] if c["label"].startswith("workers") else "3"), (series, c["label"])
    assert _cfg("d2-dit", "base").data.num_workers == _cfg("d2-dit", "one_gpu").data.num_workers == 3


def test_each_change_against_the_recipe():
    for model in MODELS:
        base = _cfg(f"d2-{model}", "base")
        assert base.data.highsym_preload == "none" and base.data.num_workers == 3
        assert base.features.ddp and base.distributed.sync_bn
        assert _cfg(f"d2-{model}", "preload_gpu").data.highsym_preload == "gpu"
        assert [_cfg(f"d2-{model}", f"workers{k}").data.num_workers for k in (1, 2, 8)] == [1, 2, 8]
        assert not _cfg(f"d2-{model}", "no_syncbn").distributed.sync_bn
        assert not _cfg(f"d2-{model}", "no_autocast").features.backbone_bf16
    assert not _cfg("d2-gatr_cos", "no_compile").flow.gatr_compile and _cfg("d2-gatr_cos", "base").flow.gatr_compile
    for model in ("dit", "i2s", "wignerd"):
        assert _cfg(f"d2-{model}", "base").features.torch_compile
        no_compile = next(c for c in configs(f"d2-{model}", 4, 150, 128, 2) if c["label"] == "no_compile")
        assert "--torch_compile" not in no_compile["flags"]
        assert not parse_args(["--path_to_datasets=/tmp", *no_compile["flags"]]).features.torch_compile
    for model in ("i2s", "wignerd"):
        assert _cfg(f"d2-{model}", "base").distributed.ddp_find_unused
        frozen = _cfg(f"d2-{model}", "freeze_unused")
        assert not frozen.distributed.ddp_find_unused and frozen.i2s.i2s_freeze_unused


def test_recipe_and_bench_flags():
    assert recipe("dit")[-5:] == ["--dataset", "pascal_highsym", "--no-use_warp", "--no-use_synth", "--no-pre_cache"]
    assert BENCH == ["--n_epochs", "2", "--eval_every", "1", "--step_timing", "10"]
    flags = configs("d1", 4, 60, 32, 2, timing_every=25)[0]["flags"]
    cfg = parse_args(["--path_to_datasets=/tmp", *flags])
    assert (cfg.run.step_timing, cfg.run.bench_steps, cfg.run.bench_eval_images) == (25, 60, 32)
    assert flags.count("--step_timing") == 1


def test_parse_log():
    text = "noise\nSTARTUP rank_main=3.0 data=9.5\nSTEP_TIMING epoch=1 wall_ms=200\nSTEP_TIMING epoch=2 wall_ms=120\nEVAL_TIMING n_samples=32 ms_per_img=4.2\n"
    got = parse_log(text)
    assert got["startup"]["data"] == 9.5 and [e["wall_ms"] for e in got["epochs"]] == [200, 120] and got["evals"][0]["n_samples"] == 32


def test_parse_log_counts_recompiles_and_keeps_the_other_lines():
    text = textwrap.dedent("""\
        COMPILED point=build modules=vector_field unique_graphs=0
        V1125 12:00:00.000000 77 torch/_dynamo/guards.py:4181] [0/1] [__recompiles] Recompiling function forward in /x.py:10
        V1125 12:00:00.000000 77 torch/_dynamo/guards.py:4181] [0/1] [__recompiles]     triggered by the following guard failure(s):
        V1125 12:00:01.000000 77 torch/_dynamo/guards.py:4181] [0/2] [__recompiles] Recompiling function forward in /x.py:10
        EPOCH_TIMING epoch=1 train_s=10.0 val_loss_s=1.0 eval_s=2.0 total_s=14.0
        """)
    got = parse_log(text)
    assert got["recompiles"] == 2 and got["hit_recompile_limit"] is False and got["startup"] is None
    assert got["compiled"] == [{"point": "build", "modules": "vector_field", "unique_graphs": 0.0}]
    assert got["epoch_times"] == [{"epoch": 1.0, "train_s": 10.0, "val_loss_s": 1.0, "eval_s": 2.0, "total_s": 14.0}]
    assert got["epochs"] == [] and got["evals"] == []
    limit = "W1125 12:00:02.000000 77 torch/_dynamo/convert_frame.py:1358] torch._dynamo hit config.recompile_limit (8)\n"
    assert parse_log(text + limit)["hit_recompile_limit"] is True


def test_summary_takes_the_second_epoch_and_the_last_evaluations():
    got = parse_log(textwrap.dedent("""\
        STEP_TIMING epoch=1 steps=150 measured=14 plain_ms=900.0 wall_ms=950.0 data_ms=9.0
        STARTUP rank_main=3.0 data=9.5 model=12.0 first_step=40.0 epoch1=200.0
        EVAL_TIMING n_samples=1 images=256 ms_per_img=3.0
        STEP_TIMING epoch=2 steps=150 measured=14 plain_ms=200.0 wall_ms=210.0 data_ms=1.0 to_gpu_ms=2.0 backbone_ms=50.0 head_ms=60.0 backward_ms=70.0 optim_ms=20.0 other_ms=7.0
        EVAL_TIMING n_samples=1 images=256 ms_per_img=2.5
        EVAL_TIMING n_samples=32 images=256 ms_per_img=40.0
        """))
    row = summary(got)
    assert row == {"step_ms": 200.0, "data_ms": 1.0, "to_gpu_ms": 2.0, "backbone_ms": 50.0, "head_ms": 60.0,
                   "backward_ms": 70.0, "optim_ms": 20.0, "other_ms": 7.0, "eval_ms_per_img": 2.5,
                   "final_ms_per_img": 40.0, "start_s": 40.0}
    line = highsym_bench.bench_line("dit", "base", row)
    assert line.startswith("BENCH model=dit label=base step_ms=200.000 data_ms=1.000 to_gpu_ms=2.000 ")
    assert line.endswith(" eval_ms_per_img=2.500 final_ms_per_img=40.000 start_s=40.000")


def test_summary_of_a_run_that_measured_nothing():
    """Two steps an epoch (all among the first SKIP) and one evaluation batch: no part, no ms_per_img."""
    row = summary(parse_log("STEP_TIMING epoch=1 steps=2 measured=0 first_steps_s=9.0\n"
                            "STEP_TIMING epoch=2 steps=2 measured=0 first_steps_s=8.0\n"
                            "EVAL_TIMING n_samples=1 images=4 total_s=1.0 first_batch_s=1.0\n"))
    assert set(row.values()) == {None}
    assert summary(parse_log("")) == row
    line = highsym_bench.bench_line("dit", "base", row)
    assert "step_ms=nan" in line and "start_s=nan" in line and "None" not in line


def test_summary_of_a_glued_line_does_not_raise():
    """A rank's output glued onto a timing line makes a value a string: not a number, and never an exception."""
    row = summary(parse_log("STEP_TIMING epoch=2 steps=150 plain_ms=200.0[rank1]:W1125 head_ms=60.0\n"
                            "EVAL_TIMING n_samples=1x images=4 ms_per_img=2.0\n"
                            "EVAL_TIMING n_samples=32 images=4 ms_per_img=9.0[rank1]:x\n"))
    assert row["step_ms"] is None and row["head_ms"] == 60.0
    assert row["eval_ms_per_img"] is None and row["final_ms_per_img"] is None
    line = highsym_bench.bench_line("dit", "base", {"step_ms": "12.0[rank1]:x", "head_ms": 1.0, "data_ms": None})
    assert line == "BENCH model=dit label=base step_ms=12.0[rank1]:x head_ms=1.000 data_ms=nan"


def test_bench_json_is_standard_json(tmp_path):
    """A measured nan / inf is stored as null (json.dumps would write NaN / Infinity)."""
    path = tmp_path / "bench.json"
    highsym_bench._save(path, [{"a": float("nan"), "b": [1.5, float("inf"), {"c": -float("inf")}], "d": "nan"}])
    strict = json.loads(path.read_text(), parse_constant=lambda name: pytest.fail(f"non-standard JSON: {name}"))
    assert strict == [{"a": None, "b": [1.5, None, {"c": None}], "d": "nan"}]


# A trainer that prints timing lines and fills the preload directory the bench gives it; it exits with 1 for GATr-cos.
# For DiT it checks that bench.json already holds the first configuration (written after every configuration) and that
# the first configuration's preload directory is gone, and exits with 3 if not.
FAKE_TRAINER = textwrap.dedent("""\
    import json, os, sys
    args = " ".join(sys.argv)
    preload = os.environ["POSE3D_PRELOAD_DIR"]
    if "dit_flow" in args:
        rows = json.load(open(os.path.join(os.environ["POSE3D_OUT_DIR"], "bench.json")))
        if [r["rc"] for r in rows] != [1] or os.path.exists(preload):
            sys.exit(3)
    os.makedirs(preload, exist_ok=True)
    open(os.path.join(preload, "train.u8.npy"), "wb").write(b"x")
    print("preload in " + preload)
    print("STARTUP rank_main=1.0 data=2.0 model=3.0 first_step=4.5 epoch1=9.0")
    print("STEP_TIMING epoch=1 steps=150 measured=14 plain_ms=300.0 wall_ms=310.0")
    print("STEP_TIMING epoch=2 steps=150 measured=14 plain_ms=200.0 wall_ms=210.0 data_ms=1.0 backbone_ms=50.0")
    print("EVAL_TIMING n_samples=1 images=256 ms_per_img=2.0")
    print("EVAL_TIMING n_samples=1 images=256 ms_per_img=1.5")
    print("EVAL_TIMING n_samples=32 images=256 ms_per_img=40.0")
    print("some other line")
    print("RuntimeError: the field broke", file=sys.stderr)
    if "clifford_flow" in args:
        sys.exit(1)
    """)


@pytest.fixture
def preloads(tmp_path, monkeypatch):
    """The base directory of the bench's preload directory, holding an unrelated run's preload and another directory."""
    base = tmp_path / "shm"
    (base / "pose3d_highsym_123").mkdir(parents=True)
    (base / "pose3d_highsym_123" / "train.u8.npy").write_bytes(b"x")
    (base / "other").mkdir()
    monkeypatch.setattr(highsym_bench, "preload_base", lambda: str(base))
    return base


def _untouched(base):
    return (base / "pose3d_highsym_123" / "train.u8.npy").exists() and (base / "other").exists()


def test_a_failing_config_does_not_stop_the_series(tmp_path, monkeypatch, capsys, preloads):
    monkeypatch.setattr(highsym_bench, "TRAINER", [sys.executable, "-c", FAKE_TRAINER])
    out = tmp_path / "out"
    highsym_bench.main(["--series", "d1", "--root", str(tmp_path / "data"), "--out", str(out), "--only", "gatr_cos",
                        "dit", "--extra", "--no-ddp"])
    rows = json.loads((out / "bench.json").read_text())
    assert [(r["model"], r["label"], r["rc"]) for r in rows] == [("gatr_cos", "base", 1), ("dit", "base", 0)]
    assert [(r["compare_to"], r["repeat_of"]) for r in rows] == [("base", None)] * 2
    assert "exit code 1" in rows[0]["error"] and "RuntimeError: the field broke" in rows[0]["error"]
    assert rows[1]["error"] is None and rows[1]["wall_s"] >= 0
    assert rows[1]["flags"][-1] == "--no-ddp" and "--step_timing" in rows[1]["flags"]
    assert rows[0]["workers"] == rows[1]["workers"] == highsym_bench.default_workers(os.cpu_count(), 1)
    assert [e["epoch"] for e in rows[1]["epochs"]] == [1, 2] and len(rows[1]["evals"]) == 3
    assert rows[1]["bench"]["step_ms"] == 200.0 and rows[1]["bench"]["head_ms"] is None
    assert (rows[1]["bench"]["eval_ms_per_img"], rows[1]["bench"]["final_ms_per_img"]) == (1.5, 40.0)
    assert (out / "bench_gatr_cos_base.log").exists() and "some other line" in (out / "bench_dit_base.log").read_text()

    # The bench's own preload directory, under the base, removed after each configuration; nothing else touched.
    own = preloads / f"pose3d_highsym_bench_{os.getpid()}"
    assert f"preload in {own}" in (out / "bench_dit_base.log").read_text()
    assert not own.exists() and _untouched(preloads)

    printed = capsys.readouterr().out.splitlines()
    bench = [line for line in printed if line.startswith("BENCH ")]
    assert len(bench) == 2 and bench[1].startswith("BENCH model=dit label=base step_ms=200.000 ")
    # Only the timing lines are echoed, once each (the command lines also hold the fake's source); the failure's last
    # log lines are indented.
    assert sum(line.startswith("STEP_TIMING epoch=2 ") for line in printed) == 2
    assert "some other line" not in printed and "    | RuntimeError: the field broke" in printed
    assert any(line.startswith("BENCH_FAILED model=gatr_cos label=base rc=1: exit code 1") for line in printed)


def _state(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return "gone"


def test_a_config_that_hangs_is_killed_with_its_whole_tree(tmp_path, monkeypatch, preloads):
    """torchrun starts its ranks in sessions of their own: the timeout must reach them too."""
    pid_file = tmp_path / "grandchild.pid"
    hang = textwrap.dedent(f"""\
        import subprocess, sys, time
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
        open({str(pid_file)!r}, "w").write(str(child.pid))
        print("STARTUP rank_main=1.0", flush=True)
        time.sleep(120)
        """)
    monkeypatch.setattr(highsym_bench, "TRAINER", [sys.executable, "-c", hang])
    out = tmp_path / "out"
    highsym_bench.main(["--series", "d2-dit", "--root", str(tmp_path), "--out", str(out), "--only", "base",
                        "--timeout", "3"])
    (row,) = json.loads((out / "bench.json").read_text())
    assert row["rc"] != 0 and row["error"].startswith("timeout after 3 s") and row["wall_s"] < 60
    assert row["startup"] == {"rank_main": 1.0}                                 # what it printed before is kept
    assert _state(int(pid_file.read_text())) in ("gone", "Z")


# A torchrun agent that dies on its own (the OOM killer, say) and leaves a rank behind, in a session of its own.
ORPHANING_TRAINER = textwrap.dedent("""\
    import os, subprocess, sys
    pid_file = os.path.join(os.environ["POSE3D_OUT_DIR"], "rank.pid")
    if "clifford_flow" in " ".join(sys.argv):
        rank = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
        open(pid_file, "w").write(str(rank.pid))
        os._exit(1)
    pid = int(open(pid_file).read())
    try:
        state = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        state = "gone"
    sys.exit(0 if state in ("gone", "Z") else 4)          # the next configuration starts after the rank is dead
    """)


def test_ranks_orphaned_by_a_configuration_are_killed_before_the_next(tmp_path, monkeypatch, capsys, preloads):
    monkeypatch.setattr(highsym_bench, "TRAINER", [sys.executable, "-c", ORPHANING_TRAINER])
    out = tmp_path / "out"
    highsym_bench.main(["--series", "d1", "--root", str(tmp_path), "--out", str(out), "--only", "gatr_cos", "dit"])
    rows = json.loads((out / "bench.json").read_text())
    assert [r["rc"] for r in rows] == [1, 0]
    assert _state(int((out / "rank.pid").read_text())) in ("gone", "Z")
    assert any(line.startswith("BENCH_LEFTOVER model=gatr_cos label=base killed=1") for line in
               capsys.readouterr().out.splitlines())


def test_stopping_processes_waits_until_they_are_gone():
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    assert highsym_bench._stop([sleeper.pid]) == []                            # none still running after the wait
    assert _state(sleeper.pid) == "gone"                                       # the bench's own child is reaped
    sleeper.wait()


def test_an_error_in_the_bench_itself_does_not_stop_the_series(tmp_path, monkeypatch, capsys, preloads):
    monkeypatch.setattr(highsym_bench, "TRAINER", [sys.executable, "-c", FAKE_TRAINER])
    real, calls = highsym_bench.summary, []

    def summary_failing_once(parsed):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return real(parsed)

    monkeypatch.setattr(highsym_bench, "summary", summary_failing_once)
    out = tmp_path / "out"
    highsym_bench.main(["--series", "d1", "--root", str(tmp_path), "--out", str(out), "--only", "i2s", "wignerd"])
    rows = json.loads((out / "bench.json").read_text())
    assert [(r["model"], r["rc"]) for r in rows] == [("i2s", 0), ("wignerd", 0)]
    assert rows[0]["error"].endswith("RuntimeError: boom") and len(rows[0]["epochs"]) == 2
    assert rows[1]["error"] is None and rows[1]["bench"]["step_ms"] == 200.0
    assert not (preloads / f"pose3d_highsym_bench_{os.getpid()}").exists()
    assert any(line.startswith("BENCH model=wignerd ") for line in capsys.readouterr().out.splitlines())


def test_a_measured_nan_is_null_in_bench_json(tmp_path, monkeypatch, preloads):
    fake = ('print("STEP_TIMING epoch=2 steps=9 measured=1 plain_ms=inf wall_ms=nan")\n'
            'print("EVAL_TIMING n_samples=1 images=4 ms_per_img=nan")\n')
    monkeypatch.setattr(highsym_bench, "TRAINER", [sys.executable, "-c", fake])
    out = tmp_path / "out"
    highsym_bench.main(["--series", "d2-dit", "--root", str(tmp_path), "--out", str(out), "--only", "base"])
    (row,) = json.loads((out / "bench.json").read_text(), parse_constant=lambda name: pytest.fail(name))
    assert row["epochs"][0]["plain_ms"] is None and row["epochs"][0]["wall_ms"] is None
    assert row["bench"]["step_ms"] is None and row["bench"]["eval_ms_per_img"] is None


def test_dry_run_prints_the_commands_only(tmp_path, capsys):
    out = tmp_path / "out"
    highsym_bench.main(["--series", "d2-i2s", "--root", "/data/hs", "--out", str(out), "--only", "base",
                        "freeze_unused", "--synthetic", "--dry_run", "--extra", "--num_workers", "3"])
    lines = [line for line in capsys.readouterr().out.splitlines() if " -m pose3d " in line]
    assert len(lines) == 2 and not out.exists()
    for line, label in zip(lines, ("base", "freeze_unused")):
        assert (f" -m pose3d --path_to_datasets=/tmp --platform=kaggle --run_name=bench_{label} "
                f"--highsym_dir=/data/hs ") in line
        assert line.endswith(" --num_workers 3")
    assert "--i2s_freeze_unused" in lines[1] and "--i2s_freeze_unused" not in lines[0]


def test_only_must_match_a_configuration(tmp_path):
    with pytest.raises(SystemExit):
        highsym_bench.main(["--series", "d1", "--root", "/x", "--out", str(tmp_path), "--only", "bsae", "--dry_run"])


def test_the_training_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("POSE3D_PRELOAD_DIR", "/elsewhere")
    env = highsym_bench.environment(tmp_path, n_gpus=2, preload_dir="/dev/shm/pose3d_highsym_bench_7")
    assert env["TORCH_LOGS"] == "recompiles" and env["POSE3D_OUT_DIR"] == str(tmp_path)
    assert env["WANDB_MODE"] == "offline" and env["POSE3D_PRELOAD_DIR"] == "/dev/shm/pose3d_highsym_bench_7"
    assert env["OMP_NUM_THREADS"] == str(max(1, os.cpu_count() // 2)) and env["PYTHONUNBUFFERED"] == "1"
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True" and env["PACKED_MMAP"] == "1"


def test_each_configuration_counts_its_start_up_from_its_start(tmp_path, monkeypatch, preloads):
    """POSE3D_T0 is set when the bench starts the configuration (train.main keeps it), so STARTUP holds the first
    process's interpreter start and imports; a value in the bench's own environment is not passed on."""
    monkeypatch.setenv("POSE3D_T0", "1.0")
    fake = "import os, time\nprint('T0', os.environ['POSE3D_T0'], time.time())\n"
    monkeypatch.setattr(highsym_bench, "TRAINER", [sys.executable, "-c", fake])
    out = tmp_path / "out"
    before = time.time()
    highsym_bench.main(["--series", "d1", "--root", str(tmp_path), "--out", str(out), "--only", "gatr_cos", "dit"])
    starts = []
    for model in ("gatr_cos", "dit"):
        line = next(line for line in (out / f"bench_{model}_base.log").read_text().splitlines() if line.startswith("T0 "))
        t0, child_now = map(float, line.split()[1:])
        assert before <= t0 <= child_now
        starts.append(t0)
    assert starts[0] < starts[1]


def test_every_entry_holds_the_host(tmp_path, monkeypatch, preloads):
    """The same `host` on every entry of bench.json, the synthetic one included: hardware and code identity."""
    monkeypatch.setenv("POSE3D_COMMIT", "abc1234")
    monkeypatch.setattr(highsym_bench, "TRAINER", [sys.executable, "-c", FAKE_TRAINER])
    monkeypatch.setattr(highsym_bench, "SYNTHETIC", [sys.executable, "-c", FAKE_TIME_MODELS])
    out = tmp_path / "out"
    highsym_bench.main(["--series", "d1", "--root", str(tmp_path), "--out", str(out), "--only", "wignerd", "i2s",
                        "--synthetic"])
    rows = json.loads((out / "bench.json").read_text())
    assert [r["label"] for r in rows] == ["base", "base", "synthetic"]
    assert rows[0]["host"] == rows[1]["host"] == rows[2]["host"] == {
        "n_gpus": torch.cuda.device_count(), "gpus": [], "n_cpus": os.cpu_count(), "torch": torch.__version__,
        "native_bf16": False, "commit": "abc1234", "warm_s": None}      # tmp_path holds no dataset: not warmed
    monkeypatch.delenv("POSE3D_COMMIT")
    assert highsym_bench.host(True) == {**rows[0]["host"], "native_bf16": True, "commit": None}


def _dataset_files(root, sizes=(5000, 300)):
    root.mkdir(exist_ok=True)
    (root / "images.bin").write_bytes(b"i" * sizes[0])
    (root / "index.npy").write_bytes(b"n" * sizes[1])


def test_warm_reads_both_files(tmp_path, monkeypatch):
    _dataset_files(tmp_path)
    monkeypatch.setattr(highsym_bench, "WARM_CHUNK", 64)            # several chunks a file
    result = highsym_bench.warm(str(tmp_path))
    assert (result["files"], result["bytes"]) == (2, 5300)
    assert isinstance(result["seconds"], float) and result["seconds"] >= 0
    (tmp_path / "images.bin").unlink()
    with pytest.raises(FileNotFoundError, match="images.bin"):
        highsym_bench.warm(str(tmp_path))


def _warm_run(tmp_path, monkeypatch, capsys, root, argv_extra=()):
    monkeypatch.setattr(highsym_bench, "TRAINER", [sys.executable, "-c", "print('STEP_TIMING epoch=2 plain_ms=1.0')"])
    out = tmp_path / "out"
    highsym_bench.main(["--series", "d1", "--root", str(root), "--out", str(out), "--only", "gatr_cos", "dit",
                        *argv_extra])
    return capsys.readouterr().out.splitlines(), out


def test_the_series_warms_once_before_its_first_configuration(tmp_path, monkeypatch, capsys, preloads):
    _dataset_files(tmp_path / "data")
    printed, out = _warm_run(tmp_path, monkeypatch, capsys, tmp_path / "data")
    warm = [i for i, line in enumerate(printed) if line.startswith("WARM")]
    first = next(i for i, line in enumerate(printed) if line.startswith("=== "))
    assert len(warm) == 1 and warm[0] < first
    assert re.fullmatch(r"WARM files=2 bytes=5300 seconds=\d+\.\d{3}", printed[warm[0]])
    rows = json.loads((out / "bench.json").read_text())
    seconds = float(printed[warm[0]].rsplit("=", 1)[1])
    assert [r["host"]["warm_s"] for r in rows] == [seconds, seconds]


def test_a_failed_warm_up_does_not_stop_the_series(tmp_path, monkeypatch, capsys, preloads):
    printed, out = _warm_run(tmp_path, monkeypatch, capsys, tmp_path / "nodata")
    assert sum(line.startswith("WARM failed: FileNotFoundError: ") for line in printed) == 1
    assert not any(line.startswith("WARM files") for line in printed)
    rows = json.loads((out / "bench.json").read_text())
    assert [(r["rc"], r["host"]["warm_s"]) for r in rows] == [(0, None), (0, None)]


def test_dry_run_check_preload_and_synthetic_do_not_warm(tmp_path, monkeypatch, capsys):
    called = []
    monkeypatch.setattr(highsym_bench, "warm", lambda root: called.append(root))
    monkeypatch.setattr(highsym_bench, "check_preload", lambda *a, **k: "PRELOAD_EQUAL")
    monkeypatch.setattr(highsym_bench, "SYNTHETIC", [sys.executable, "-c", FAKE_TIME_MODELS])
    highsym_bench.main(["--series", "d1", "--root", str(tmp_path), "--out", str(tmp_path / "o"), "--dry_run"])
    highsym_bench.main(["--check_preload", "--root", str(tmp_path)])
    highsym_bench.main(["--series", "synthetic", "--out", str(tmp_path / "o2")])
    assert called == [] and "WARM" not in capsys.readouterr().out


def test_the_preload_base(monkeypatch, tmp_path):
    """/dev/shm when it has 6 GB free, else the temporary directory."""
    free = {}
    monkeypatch.setattr(highsym_bench.shutil, "disk_usage", lambda path: SimpleNamespace(free=free[path]))
    monkeypatch.setattr(highsym_bench.os.path, "isdir", lambda path: path == "/dev/shm")
    free["/dev/shm"] = 6 * 2**30
    assert highsym_bench.preload_base() == "/dev/shm"
    free["/dev/shm"] = 6 * 2**30 - 1
    assert highsym_bench.preload_base() == tempfile.gettempdir()
    assert highsym_bench.own_preload_dir().endswith(f"/pose3d_highsym_bench_{os.getpid()}")


FAKE_TIME_MODELS = textwrap.dedent("""\
    print("device cpu x 1 (cpu), native bf16 False, torch 2.9")
    print("TIMING model=dit mode=base gpus=1 batch=64 train_step_ms=120.0 predict_ms_per_img=3.50 compile_s=0 max_abs_diff=0.00e+00 median_deg=0.000 mem_gb=0.0")
    print("TIMING_FAILED model=i2s mode=compile error=RuntimeError: no")
    """)


def test_synthetic_series_runs_time_models_only(tmp_path, monkeypatch, capsys, preloads):
    monkeypatch.setattr(highsym_bench, "TRAINER", [sys.executable, "-c", "raise SystemExit(5)"])
    monkeypatch.setattr(highsym_bench, "SYNTHETIC", [sys.executable, "-c", FAKE_TIME_MODELS])
    out = tmp_path / "out"
    highsym_bench.main(["--series", "synthetic", "--out", str(out)])
    (row,) = json.loads((out / "bench.json").read_text())
    assert row["label"] == "synthetic" and row["rc"] == 0 and row["error"] is None
    assert row["synthetic"] == [{"model": "dit", "mode": "base", "gpus": 1.0, "batch": 64.0, "train_step_ms": 120.0,
                                 "predict_ms_per_img": 3.5, "compile_s": 0.0, "max_abs_diff": 0.0, "median_deg": 0.0,
                                 "mem_gb": 0.0}]
    assert row["synthetic_failed"] == ["TIMING_FAILED model=i2s mode=compile error=RuntimeError: no"]
    printed = capsys.readouterr().out
    assert "TIMING model=dit mode=base" in printed and "TIMING_FAILED model=i2s" in printed
    assert (out / "bench_synthetic.log").exists()


def test_synthetic_after_a_series(tmp_path, monkeypatch, preloads):
    monkeypatch.setattr(highsym_bench, "TRAINER", [sys.executable, "-c", FAKE_TRAINER])
    monkeypatch.setattr(highsym_bench, "SYNTHETIC", [sys.executable, "-c", FAKE_TIME_MODELS])
    out = tmp_path / "out"
    highsym_bench.main(["--series", "d1", "--root", str(tmp_path), "--out", str(out), "--only", "wignerd",
                        "--synthetic"])
    rows = json.loads((out / "bench.json").read_text())
    assert [r["label"] for r in rows] == ["base", "synthetic"] and rows[1]["synthetic"][0]["model"] == "dit"


@pytest.mark.skipif(not HAVE_OPEN3D, reason="the mini dataset is built by the renderer (open3d)")
def test_check_preload_on_the_mini_dataset(root, tmp_path, monkeypatch, capsys, preloads):  # noqa: F811
    monkeypatch.setenv("POSE3D_PRELOAD_DIR", "/nonexistent/not/the/check's")
    argv = ["--check_preload", "--root", root, "--extra", "--batch_size", "4", "--num_workers", "0"]
    highsym_bench.main(argv)
    # 10 validation images in batches of 4, 4, 2; 20 training images: 5 batches.
    assert capsys.readouterr().out.splitlines()[-1] == (
        "PRELOAD_EQUAL device=cpu val_batches=3 train_batches=5 equal=True max_abs_diff=0")
    assert not (preloads / f"pose3d_highsym_bench_{os.getpid()}").exists() and _untouched(preloads)
    assert os.environ["POSE3D_PRELOAD_DIR"] == "/nonexistent/not/the/check's"

    from pose3d.datasets import highsym_gpu    # CUDA's x / 255: a multiplication by fl(1 / 255), off by an ulp
    monkeypatch.setattr(highsym_gpu, "_lut", lambda device: torch.from_numpy(
        np.arange(256, dtype=np.float32) * np.float32(1 / 255)).to(device))
    assert highsym_bench.main(argv) == 0
    line = capsys.readouterr().out.splitlines()[-1]
    assert " equal=False " in line and float(line.split("max_abs_diff=")[1]) > 0


@pytest.mark.parametrize("kind,accel", [("canary", "t4x2"), ("canary", "rtx"), ("bench", "t4x2"), ("bench", "l4x4")])
def test_kernel_is_private_and_offline(tmp_path, kind, accel):
    out = make_speed_kernel.main(["--kind", kind, "--series", "d1", "--owner", "saudic", "--accel", accel, "--out", str(tmp_path), "--code", "stub"])
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["is_private"] and not meta["enable_internet"] and meta["docker_image"] == IMAGE
    assert "saudic/high-symmetry-pascal3d" in meta["dataset_sources"] and "saudic/ga-research-offline-deps-native-bottom2" in meta["dataset_sources"]
    assert set(meta["dataset_sources"]) == {"syfry5suvzovvakmuj/ga-research-offline-deps",
                                            "saudic/high-symmetry-pascal3d",
                                            "saudic/ga-research-offline-deps-native-bottom2"}
    assert meta["enable_gpu"] and meta["kernel_sources"] == [] and meta["id"] == f"saudic/{meta['title']}"
    assert meta["title"] == {"canary": f"hsym-canary-{accel}", "bench": f"hsym-bench-d1-{accel}"}[kind]
    assert meta["machine_shape"] == {"t4x2": "NvidiaTeslaT4", "l4x4": "NvidiaL4", "rtx": "NvidiaRtxPro6000"}[accel]
    assert meta["competition_sources"] == {"t4x2": [], "l4x4": ["gemma-4-developer-agent"],
                                           "rtx": ["arc-prize-2026-arc-agi-3"]}[accel]
    nb = json.loads((out / meta["code_file"]).read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    compile(src, "kernel", "exec")                                   # every cell is valid Python
    assert "torch.cuda.is_available()" in src and "by_project" in src and "resnet50" in src
    assert "make_speed_kernel.py" in src and "symmetrised PASCAL3D+ 10 % study" not in src
    assert ", ({}, {!r})\n".format(*{"t4x2": (2, "T4"), "l4x4": (4, "L4"), "rtx": (1, "RTX")}[accel]) in src  # EXPECT
    if kind == "canary":
        assert "canary.json" in src and "--check_preload" in src and "/dev/shm" in src and "SHA256.txt" in src
        assert "18371" in src and "73484" in src and "1309" in src and "5236" in src
    else:
        assert "scripts/highsym_bench.py" in src and "ARGS = ['--series', 'd1', '--steps', '150', '--images', '128', " \
                                                    "'--timing_every', '10', '--timeout', '1500']" in src
        assert "rmtree('/kaggle/working/GA-Research'" in src and "rmtree('/kaggle/working/wheels'" in src


def test_bench_kernel_passes_the_series_options(tmp_path):
    out = make_speed_kernel.main(["--kind", "bench", "--series", "d2-gatr_cos", "--owner", "saudic", "--accel", "t4x2",
                                  "--out", str(tmp_path), "--code", "stub", "--steps", "60", "--images", "64",
                                  "--timing_every", "25", "--timeout", "2400", "--only", "base", "no_compile",
                                  "--synthetic", "--tag", "part1"])
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"] == "saudic/hsym-bench-d2-gatr-cos-t4x2-part1" and meta["code_file"].startswith(meta["title"])
    nb = json.loads((out / meta["code_file"]).read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    args = ["--series", "d2-gatr_cos", "--steps", "60", "--images", "64", "--timing_every", "25", "--timeout", "2400",
            "--only", "base", "no_compile", "--synthetic"]
    assert f"ARGS = {args!r}\n" in src


@pytest.mark.parametrize("extra", [[],                                       # bench without a series
                                   ["--series", "d1", "--only", "dit"],      # --only without --tag
                                   ["--series", "d1", "--tag", "a_b"],       # not letters, digits, dashes
                                   ["--series", "d1", "--tag", "x" * 40]])   # a slug longer than Kaggle's 50
def test_bench_kernel_refuses(tmp_path, extra):
    with pytest.raises(SystemExit):
        make_speed_kernel.main(["--kind", "bench", "--owner", "saudic", "--accel", "t4x2", "--out", str(tmp_path),
                                "--code", "stub", *extra])


@pytest.mark.parametrize("accel,only", [("t4x2", ["base", "bsae"]),          # a typo
                                        ("t4x2", ["no_autocast"]),           # a T4 has no native bf16
                                        ("rtx", ["one_gpu"]),                # one GPU
                                        ("l4x4", ["wignerd"])])              # not a model of d2-dit
def test_bench_kernel_refuses_an_only_that_matches_nothing(tmp_path, capsys, accel, only):
    with pytest.raises(SystemExit):
        make_speed_kernel.main(["--kind", "bench", "--series", "d2-dit", "--owner", "saudic", "--accel", accel,
                                "--out", str(tmp_path), "--code", "stub", "--only", *only, "--tag", "x"])
    err = capsys.readouterr().err
    assert f"--only {only[-1]} matches no configuration" in err and "base, preload_gpu, workers1" in err
    assert "models: dit" in err and not (tmp_path / "kernel-metadata.json").exists()


def test_bench_kernel_accepts_the_labels_of_its_accelerator(tmp_path):
    assert set(make_speed_kernel.NATIVE_BF16) == set(make_speed_kernel.ACCEL)
    for accel, only in (("l4x4", ["no_autocast", "one_gpu"]), ("t4x2", ["dit", "one_gpu"]), ("rtx", ["no_autocast"])):
        make_speed_kernel.main(["--kind", "bench", "--series", "d2-dit", "--owner", "saudic", "--accel", accel,
                                "--out", str(tmp_path / accel), "--code", "stub", "--only", *only, "--tag", "x"])


def test_bench_cell_passes_the_archives_commit(tmp_path, monkeypatch):
    """The cell that runs the bench gives it the short commit of the code archive as POSE3D_COMMIT."""
    monkeypatch.setattr(make_speed_kernel, "code_archive", lambda: ("", "abc1234"))
    kernel = make_speed_kernel.main(["--kind", "bench", "--series", "synthetic", "--owner", "saudic", "--accel", "t4x2",
                                     "--out", str(tmp_path / "kernel")])
    meta = json.loads((kernel / "kernel-metadata.json").read_text())
    cell = "".join(json.loads((kernel / meta["code_file"]).read_text())["cells"][-1]["source"])
    working = tmp_path / "working"
    working.mkdir()
    started = []

    def popen(cmd, env, **kwargs):
        started.append(env)
        return SimpleNamespace(stdout=iter(()), wait=lambda: 0)

    monkeypatch.chdir(tmp_path)                                              # restored after the cell's own chdir
    namespace = dict(P=str(Path(highsym_bench.__file__).parents[1]), ARGS=["--series", "synthetic"], os=os,
                     shutil=shutil, sys=sys, time=time,
                     subprocess=SimpleNamespace(Popen=popen, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT))
    exec(compile(cell.replace("/kaggle/working", str(working)), "bench", "exec"), namespace)
    (env,) = started
    assert env["POSE3D_COMMIT"] == "abc1234" and env["PYTHONUNBUFFERED"] == "1"


def test_canary_cell_keeps_its_report_when_a_block_fails(tmp_path, monkeypatch, capsys):
    """A malformed SHA256.txt, an index.npy without the expected fields and a failing --check_preload: each is recorded
    as <block>_error and canary.json keeps everything else."""
    kernel = make_speed_kernel.main(["--kind", "canary", "--owner", "saudic", "--accel", "t4x2",
                                     "--out", str(tmp_path / "kernel"), "--code", "stub"])
    meta = json.loads((kernel / "kernel-metadata.json").read_text())
    cell = "".join(json.loads((kernel / meta["code_file"]).read_text())["cells"][-1]["source"])
    data, working = tmp_path / "data", tmp_path / "working"
    data.mkdir(), working.mkdir()
    np.save(data / "index.npy", np.arange(3))
    (data / "images.bin").write_bytes(b"")
    (data / "SHA256.txt").write_text("three words here\n")
    find = "find_root(parse_args(['--path_to_datasets=/tmp']))"
    assert cell.count(find) == 1 and "'/kaggle/working/canary.json'" in cell
    cell = cell.replace("/kaggle/working", str(working)).replace(
        find, f"find_root(parse_args(['--path_to_datasets=/tmp', '--highsym_dir={data}']))")
    monkeypatch.chdir(tmp_path)                                              # restored after the cell's own chdir
    header = dict(P=str(Path(highsym_bench.__file__).parents[1]), GPUS=["Tesla T4"], WEIGHTS=["/w/resnet50-11ad3fa6.pth"],
                  torch=SimpleNamespace(__version__="stub", cuda=SimpleNamespace(get_device_capability=lambda i: (7, 5))),
                  json=json, os=os, shutil=shutil, subprocess=subprocess, sys=sys, time=time)
    exec(compile(cell, "canary", "exec"), header)
    report = json.loads((working / "canary.json").read_text())
    assert report["gpus"] == ["Tesla T4"] and report["weights"] == ["resnet50-11ad3fa6.pth"]
    assert report["ram_total_gb"] > 0 and report["shm"]["path"] == "/dev/shm" and report["dataset"] == str(data)
    assert {"rows_error", "sha_error", "preload_equal_error"} <= set(report)
    assert not {"rows", "sha_ok", "preload_equal", "dataset_error"} & set(report)
    assert "CANARY {" in capsys.readouterr().out
