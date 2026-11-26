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


def test_parse_log_keeps_the_epoch_metrics():
    got = parse_log("EPOCH_METRICS epoch=1 train_loss=0.5 val_loss=0.75 mre=12.25\nnoise\n"
                    "EPOCH_METRICS epoch=2 train_loss=0.25 val_loss=0.5 mre=10.0\n")
    assert got["metrics"] == [{"epoch": 1.0, "train_loss": 0.5, "val_loss": 0.75, "mre": 12.25},
                              {"epoch": 2.0, "train_loss": 0.25, "val_loss": 0.5, "mre": 10.0}]
    assert parse_log("")["metrics"] == []


def test_summary_takes_the_second_epoch_and_the_last_evaluations():
    got = parse_log(textwrap.dedent("""\
        STEP_TIMING epoch=1 steps=150 measured=14 plain_ms=900.0 wall_ms=950.0 data_ms=9.0
        STARTUP rank_main=3.0 data=9.5 model=12.0 first_step=40.0 epoch1=200.0
        EVAL_TIMING n_samples=1 images=256 ms_per_img=3.0
        STEP_TIMING epoch=2 mem_mb=2048.5 steps=150 measured=14 plain_ms=200.0 wall_ms=210.0 data_ms=1.0 to_gpu_ms=2.0 backbone_ms=50.0 head_ms=60.0 backward_ms=70.0 optim_ms=20.0 other_ms=7.0
        EVAL_TIMING n_samples=1 images=256 ms_per_img=2.5
        EVAL_TIMING n_samples=32 images=256 ms_per_img=40.0
        """))
    row = summary(got)
    assert row == {"step_ms": 200.0, "data_ms": 1.0, "to_gpu_ms": 2.0, "backbone_ms": 50.0, "head_ms": 60.0,
                   "backward_ms": 70.0, "optim_ms": 20.0, "other_ms": 7.0, "mem_mb": 2048.5, "eval_ms_per_img": 2.5,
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
    monkeypatch.setattr(highsym_bench, "preload_base", lambda need=highsym_bench.SHM_FREE: str(base))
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


# Stage 2: the layout and option series, groups of processes, the acceptance rule.

def _by_label(rows):
    return {c["label"]: c for c in rows}


def test_the_layout_series():
    """base is stage 1's recipe under DDP; solo is one process a GPU, each with the recipe's global batch. All first
    runs, then all repeats: a drift of the host shows in the spread of a run and its repeat, as noise."""
    rows = configs("s2-layout-dit", 2, 150, 128, 3)
    assert [c["label"] for c in rows] == ["base", "solo", "solo_alone", "base_r", "solo_r"]
    by = _by_label(rows)
    assert {label: (c["layout"], c["gpus"]) for label, c in by.items()} == {
        "base": ("ddp", [[0, 1]]), "base_r": ("ddp", [[0, 1]]), "solo": ("solo", [[0], [1]]),
        "solo_r": ("solo", [[0], [1]]), "solo_alone": ("solo", [[0]])}
    assert {label: (c["repeat_of"], c["compare_to"]) for label, c in by.items()} == {
        "base": (None, "base"), "base_r": ("base", "base"), "solo": (None, "base"), "solo_r": ("solo", "base"),
        "solo_alone": (None, None)}                             # solo_alone is read by hand, not by the rule
    recipe_ = configs("d2-dit", 2, 150, 128, 3)[0]["flags"]
    assert by["base"]["flags"] == by["base_r"]["flags"] == recipe_
    for label in ("solo", "solo_r", "solo_alone"):
        assert by[label]["flags"] == [*recipe_, "--num_gpus", "1"]
        cfg = parse_args(["--path_to_datasets=/tmp", *by[label]["flags"]])
        assert cfg.train.batch_size == 64 and cfg.distributed.num_gpus == 1
    four = _by_label(configs("s2-layout-dit", 4, 150, 128, 3))
    assert [four[label]["gpus"] for label in ("solo", "solo_r", "solo_alone")] == [[[0], [1], [2], [3]]] * 2 + [[[0]]]
    with pytest.raises(ValueError, match="s2-layout-dit"):
        configs("s2-layout-dit", 1, 150, 128, 3)


def test_the_options_series():
    rows = configs("s2-options-i2s", 2, 150, 128, 3, native_bf16=False, layout="solo",
                   options=("fp16", "eager", "fp16_eager"))
    assert [c["label"] for c in rows] == ["ref", "fp16", "eager", "fp16_eager", "ref_r", "fp16_r", "eager_r",
                                          "fp16_eager_r"]                   # the first runs, then the repeats
    by = _by_label(rows)
    assert {label: c["compare_to"] for label, c in by.items()} == {
        "ref": "ref", "ref_r": "ref", "fp16": "ref", "fp16_r": "ref", "eager": "ref", "eager_r": "ref",
        "fp16_eager": "fp16", "fp16_eager_r": "fp16"}
    assert {label: c["repeat_of"] for label, c in by.items() if c["repeat_of"]} == {
        "ref_r": "ref", "fp16_r": "fp16", "eager_r": "eager", "fp16_eager_r": "fp16_eager"}
    assert all(c["layout"] == "solo" and c["gpus"] == [[0], [1]] for c in rows)
    ref = by["ref"]["flags"]
    assert ref == by["ref_r"]["flags"] == [*configs("d2-i2s", 2, 150, 128, 3)[0]["flags"], "--num_gpus", "1"]
    assert by["fp16"]["flags"] == by["fp16_r"]["flags"] == [*ref, "--backbone_fp16_fallback"]
    assert by["eager"]["flags"] == [*ref, "--autocast_only"]
    both = parse_args(["--path_to_datasets=/tmp", *by["fp16_eager"]["flags"]]).features
    assert both.backbone_fp16_fallback and both.autocast_only and both.torch_compile
    # Under DDP the reference is stage 1's recipe.
    (ddp_ref, p2p, _, _) = configs("s2-options-dit", 4, 150, 128, 3, options=("nccl_p2p",))
    assert ddp_ref["flags"] == configs("d2-dit", 4, 150, 128, 3)[0]["flags"] and ddp_ref["gpus"] == [[0, 1, 2, 3]]
    assert p2p["flags"] == [*ddp_ref["flags"], "--nccl_p2p"] and p2p["layout"] == "ddp"
    assert configs("s2-options-gatr_cos", 1, 150, 128, 3, options=("preload_gpu",))[1]["flags"][-2:] == [
        "--highsym_preload", "gpu"]


@pytest.mark.parametrize("series,n_gpus,kwargs,name", [
    ("s2-options-i2s", 2, dict(native_bf16=False, layout="solo", options=("fp16_eager",)), "fp16_eager"),  # no fp16
    ("s2-options-i2s", 2, dict(native_bf16=True, options=("fp16",)), "fp16"),          # bf16 is native
    ("s2-options-i2s", 2, dict(layout="solo", options=("nccl_p2p",)), "nccl_p2p"),     # no NCCL between processes
    ("s2-options-i2s", 1, dict(options=("nccl_p2p",)), "nccl_p2p"),                    # one GPU
    ("s2-options-gatr_cos", 2, dict(options=("eager",)), "eager"),                     # CliffordFlow: no autocast_only
    ("s2-options-dit", 2, dict(options=("fp17",)), "fp17"),                            # not an option
    ("s2-options-dit", 2, dict(options=("preload_gpu", "preload_gpu")), "preload_gpu"),     # twice
])
def test_an_option_that_does_not_apply_is_refused(series, n_gpus, kwargs, name):
    with pytest.raises(ValueError, match=name):
        configs(series, n_gpus, 150, 128, 3, **kwargs)


def test_layout_and_options_belong_to_the_options_series():
    for series in ("d1", "d2-dit", "s2-layout-dit"):
        with pytest.raises(ValueError, match="options"):
            configs(series, 2, 150, 128, 3, options=("preload_gpu",))
        with pytest.raises(ValueError, match="layout"):
            configs(series, 2, 150, 128, 3, layout="solo")
    with pytest.raises(ValueError, match="needs options"):
        configs("s2-options-dit", 2, 150, 128, 3)
    with pytest.raises(ValueError, match="layout"):
        configs("s2-options-dit", 2, 150, 128, 3, layout="mesh", options=("preload_gpu",))


def test_the_options_table():
    assert set(highsym_bench.OPTIONS) == {"fp16", "eager", "fp16_eager", "preload_gpu", "nccl_p2p"}
    applies = {name: o["applies"] for name, o in highsym_bench.OPTIONS.items()}
    assert applies["fp16"]("dit", False, "solo", 2) and not applies["fp16"]("dit", True, "solo", 2)
    assert [applies["eager"](m, True, "ddp", 4) for m in MODELS] == [m != "gatr_cos" for m in MODELS]
    assert applies["fp16_eager"]("wignerd", False, "ddp", 2) and not applies["fp16_eager"]("wignerd", True, "ddp", 2)
    assert not applies["fp16_eager"]("gatr_cos", False, "ddp", 2)
    assert applies["preload_gpu"]("gatr_cos", True, "solo", 1)
    assert applies["nccl_p2p"]("dit", True, "ddp", 4) and not applies["nccl_p2p"]("dit", True, "ddp", 1)
    assert not applies["nccl_p2p"]("dit", True, "solo", 4)


def test_gatr_cos_skips_the_evaluations_in_stage_2():
    for series, kwargs in (("s2-layout-{}", {}), ("s2-options-{}", dict(options=("preload_gpu",)))):
        for c in configs(series.format("gatr_cos"), 2, 150, 128, 3, **kwargs):
            assert parse_args(["--path_to_datasets=/tmp", *c["flags"]]).run.bench_eval == "none", c["label"]
        assert not any("--bench_eval" in c["flags"] for c in configs(series.format("dit"), 2, 150, 128, 3, **kwargs))
    assert not any("--bench_eval" in c["flags"] for c in configs("d2-gatr_cos", 2, 150, 128, 3))


def _stage2(model):
    every = ("fp16", "eager", "fp16_eager", "preload_gpu", "nccl_p2p")
    options = [o for o in every if highsym_bench.OPTIONS[o]["applies"](model, False, "ddp", 4)]
    return [*configs(f"s2-layout-{model}", 4, 150, 128, 3, native_bf16=False),
            *configs(f"s2-options-{model}", 4, 150, 128, 3, native_bf16=False, options=tuple(options))]


@pytest.mark.parametrize("model", MODELS)
def test_every_stage_2_config_parses_and_keeps_the_protocol(model):
    for c in _stage2(model):
        cfg = parse_args(["--path_to_datasets=/tmp", *c["flags"]])
        assert cfg.run.dataset == "pascal_highsym" and cfg.run.bench_steps == 150 and cfg.run.step_timing == 10
        assert cfg.train.batch_size == 64 and cfg.train.lr == 1e-4 and cfg.train.optimizer == "adamw"
        assert cfg.model.encoder == "resnet50" and cfg.train.n_epochs == 2 and cfg.data.num_workers == 3
        assert c["flags"].count("--num_workers") == c["flags"].count("--batch_size") == 1, c["label"]
        assert (cfg.distributed.num_gpus == 1) == (c["layout"] == "solo"), c["label"]


def test_stage_1_series_are_one_ddp_process():
    for series in ("d1", *(f"d2-{m}" for m in MODELS)):
        for c in configs(series, 2, 150, 128, 3):
            assert (c["layout"], c["gpus"]) == ("ddp", [[0, 1]]), (series, c["label"])


def _python(code: str) -> list[str]:
    return [sys.executable, "-c", textwrap.dedent(code)]


def _jobs(tmp_path, *commands):
    return [dict(cmd=cmd, env=dict(os.environ), log=tmp_path / f"job{k}.log", what=f"job={k}")
            for k, cmd in enumerate(commands)]


# Writes its own file, then waits up to 20 s for the other's: rc 0 only when the two run at the same time.
MEET = """\
    import os, sys, time
    mine, other, k = sys.argv[1:]
    print(f"STARTUP rank_main={k} t0={os.environ['POSE3D_T0']}", flush=True)
    open(mine, "w").close()
    deadline = time.time() + 20
    while not os.path.exists(other) and time.time() < deadline:
        time.sleep(0.05)
    sys.exit(0 if os.path.exists(other) else 1)
    """


def test_a_group_starts_its_processes_at_once(tmp_path, capsys):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    before = time.time()
    results = highsym_bench.run_group(_jobs(tmp_path, [*_python(MEET), a, b, "0"], [*_python(MEET), b, a, "1"]), 60)
    assert [(rc, error) for rc, error, _, _ in results] == [(0, None), (0, None)]
    for k, (_, _, wall, text) in enumerate(results):
        assert 0 <= wall < 30 and text.startswith(sys.executable)                       # the command, then the output
        (startup,) = [line for line in text.splitlines() if line.startswith("STARTUP ")]
        assert startup.startswith(f"STARTUP rank_main={k} t0=")
        assert before <= float(startup.split("t0=")[1]) <= time.time()                 # each its own start
    printed = capsys.readouterr().out.splitlines()
    assert sorted(line.split()[1] for line in printed if line.startswith("STARTUP ")) == ["rank_main=0", "rank_main=1"]


def _hang(pid_file):
    """A process that starts a grandchild in a session of its own (as torchrun its ranks), writes its pid to
    `pid_file` and sleeps."""
    return _python(f"""\
        import os, subprocess, sys, time
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
        open({str(pid_file)!r} + ".tmp", "w").write(str(child.pid))
        os.replace({str(pid_file)!r} + ".tmp", {str(pid_file)!r})
        time.sleep(60)
        """)


def test_with_fail_fast_one_failure_stops_the_others_with_their_trees(tmp_path):
    pid_file = tmp_path / "grandchild.pid"
    fail = f"""\
        import os, sys, time
        while not os.path.exists({str(pid_file)!r}):
            time.sleep(0.05)
        print("RuntimeError: CUDA out of memory", flush=True)
        sys.exit(3)
        """
    start = time.monotonic()
    (failed, stopped) = highsym_bench.run_group(_jobs(tmp_path, _python(fail), _hang(pid_file)), 100, fail_fast=True)
    assert time.monotonic() - start < 20
    assert failed[0] == 3 and failed[1].startswith("exit code 3; last lines:") and "CUDA out of memory" in failed[1]
    assert stopped[0] != 0 and stopped[1].startswith("stopped: job=0 failed")
    assert _state(int(pid_file.read_text())) in ("gone", "Z")                    # its tree went with it


def test_without_fail_fast_the_others_run_to_their_end(tmp_path):
    rows = highsym_bench.run_group(_jobs(tmp_path, _python("import sys; sys.exit(3)"),
                                         _python("import time; time.sleep(2)")), 100, fail_fast=False)
    assert [row[0] for row in rows] == [3, 0] and rows[1][1] is None and rows[1][2] >= 2


def test_a_process_that_does_not_start_stops_the_group(tmp_path):
    start = time.monotonic()
    (missing, stopped) = highsym_bench.run_group(
        _jobs(tmp_path, [str(tmp_path / "no_such_program")], _python("import time; time.sleep(60)")), 100)
    assert missing[0] is None and missing[1].startswith("FileNotFoundError") and missing[3] == ""
    assert stopped[1].startswith("stopped: job=0 failed") and time.monotonic() - start < 20


def test_the_timeout_of_a_group_ends_every_process(tmp_path):
    start = time.monotonic()
    rows = highsym_bench.run_group(_jobs(tmp_path, *[_python("import time; time.sleep(60)")] * 2), 2)
    assert time.monotonic() - start < 20
    assert all(rc != 0 and error.startswith("timeout after 2 s") for rc, error, _, _ in rows)


def test_an_error_while_a_group_starts_kills_what_it_started(tmp_path, monkeypatch):
    """The next configuration's snapshot of the processes below the bench would hold them: they would never go."""
    pid_file, real, started = tmp_path / "grandchild.pid", subprocess.Popen, []

    def popen(*args, **kwargs):
        if started:                                     # the second start fails once the first has its grandchild
            deadline = time.time() + 20
            while not pid_file.exists() and time.time() < deadline:
                time.sleep(0.05)
            raise subprocess.SubprocessError("cannot start")
        started.append(real(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(highsym_bench.subprocess, "Popen", popen)
    with pytest.raises(subprocess.SubprocessError, match="cannot start"):
        highsym_bench.run_group(_jobs(tmp_path, _hang(pid_file), _python("pass")), 100)
    assert _state(started[0].pid) in ("gone", "Z") and _state(int(pid_file.read_text())) in ("gone", "Z")


def test_a_process_that_outlives_its_kill_does_not_hang_the_group(tmp_path, monkeypatch, capsys):
    """A process in uninterruptible sleep (a stuck CUDA call) does not die of SIGKILL: given up after STOP_WAIT."""
    real_kill, sent = highsym_bench._kill, []
    monkeypatch.setattr(highsym_bench, "_kill", sent.extend)                    # SIGKILL that kills nothing
    monkeypatch.setattr(highsym_bench, "STOP_WAIT", 0.5)
    start = time.monotonic()
    ((rc, error, _, _),) = highsym_bench.run_group(_jobs(tmp_path, _python("import time; time.sleep(60)")), 1)
    assert time.monotonic() - start < 15
    assert rc is None and error.startswith("timeout after 1 s; still running 0.5 s after SIGKILL; last lines:")
    printed = capsys.readouterr().out
    assert f"BENCH_LEFTOVER job=0 still running after 0.5 s: pids={sent[0]}" in printed
    monkeypatch.setattr(highsym_bench, "_kill", real_kill)
    assert highsym_bench._stop(sorted(set(sent))) == []                         # the test's own clean-up


def _recording_group(calls, step_ms=(800.0, 640.0), results=None):
    """A run_group that records its jobs and fills each job's preload directory; process k reports step_ms[k]
    (None: no step measured) and the peak memory 1000 + k, or returns `results` as they are."""
    def run_group(jobs, timeout, fail_fast=True):
        calls.append(dict(jobs=jobs, timeout=timeout, fail_fast=fail_fast))
        for job in jobs:
            os.makedirs(job["env"]["POSE3D_PRELOAD_DIR"], exist_ok=True)
        if results is not None:
            return results
        return [(0, None, 10.0 + k, f"STEP_TIMING epoch=2 mem_mb={1000 + k} steps=150"
                                    + ("" if step_ms[k] is None else f" plain_ms={step_ms[k]}") + "\n")
                for k in range(len(jobs))]
    return run_group


def _series(tmp_path, monkeypatch, labels, **recording):
    calls, rows = [], []
    monkeypatch.setattr(highsym_bench, "run_group", _recording_group(calls, **recording))
    todo = [c for c in configs("s2-layout-dit", 2, 150, 128, 3) if c["label"] in labels]
    highsym_bench.run_series(todo, "/data/hs", tmp_path, [], 77, 2, rows, {})
    return calls, rows


def test_each_process_of_solo_has_its_gpu_preload_and_log(tmp_path, monkeypatch, preloads):
    calls, rows = _series(tmp_path, monkeypatch, ("base", "solo"))
    (base,), solo = calls[0]["jobs"], calls[1]["jobs"]
    own = str(preloads / f"pose3d_highsym_bench_{os.getpid()}")
    assert base["env"].get("CUDA_VISIBLE_DEVICES") == os.environ.get("CUDA_VISIBLE_DEVICES")    # as before
    assert base["env"]["POSE3D_PRELOAD_DIR"] == own and base["log"] == tmp_path / "bench_dit_base.log"
    assert "--run_name=bench_base" in base["cmd"] and base["what"] == "model=dit label=base"
    assert [j["env"]["CUDA_VISIBLE_DEVICES"] for j in solo] == ["0", "1"]
    assert [j["env"]["POSE3D_PRELOAD_DIR"] for j in solo] == [own + "_p0", own + "_p1"]
    assert [j["log"] for j in solo] == [tmp_path / "bench_dit_solo_p0.log", tmp_path / "bench_dit_solo_p1.log"]
    assert [[f for f in j["cmd"] if f.startswith("--run_name=")] for j in solo] == [
        ["--run_name=bench_solo_p0"], ["--run_name=bench_solo_p1"]]
    named = [[f for f in j["cmd"] if not f.startswith("--run_name=")] for j in (base, *solo)]
    assert named[1] == named[2] == [*named[0], "--num_gpus", "1"]           # the same command, in one process
    assert all(j["env"]["OMP_NUM_THREADS"] == base["env"]["OMP_NUM_THREADS"] == str(max(1, os.cpu_count() // 2))
               for j in solo)
    assert [c["fail_fast"] for c in calls] == [True, True] and {c["timeout"] for c in calls} == {77}
    # Every process's preload directory is removed after its configuration; nothing else is touched.
    assert not any(os.path.exists(own + s) for s in ("", "_p0", "_p1")) and _untouched(preloads)


def test_the_row_of_a_group(tmp_path, monkeypatch, preloads):
    _, (base, solo) = _series(tmp_path, monkeypatch, ("base", "solo"))
    assert (base["layout"], base["procs"], base["img_s"], base["mem_mb"]) == ("ddp", 1, 80.0, 1000.0)
    assert (solo["layout"], solo["procs"], solo["img_s"], solo["mem_mb"]) == ("solo", 2, 180.0, 1001.0)
    assert [p["step_ms"] for p in solo["per_proc"]] == [800.0, 640.0] and solo["bench"]["step_ms"] == 720.0
    assert solo["bench"]["mem_mb"] == 1000.5 and solo["bench"]["head_ms"] is None
    assert (solo["rc"], solo["error"], solo["wall_s"]) == (0, None, 11.0)
    assert solo["epochs"] == [{"epoch": 2.0, "mem_mb": 1000.0, "steps": 150.0, "plain_ms": 800.0}]   # process 0's


def test_the_preload_base_holds_a_copy_for_every_process_of_a_group(tmp_path, monkeypatch):
    """--highsym_preload gpu writes one copy (4.9 GB) a process: /dev/shm only with room for the largest group's."""
    shm, tmp = tmp_path / "shm", tmp_path / "tmp"
    shm.mkdir(), tmp.mkdir()
    monkeypatch.setattr(highsym_bench, "SHM", str(shm))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    monkeypatch.setattr(highsym_bench.shutil, "disk_usage", lambda path: SimpleNamespace(free=10 * 2**30))
    assert highsym_bench.preload_base() == str(shm) and highsym_bench.preload_base(12 * 2**30) == str(tmp)
    for labels, base in ((("base",), shm), (("base", "solo"), tmp)):            # 6 GB for one process, 12 for two
        calls, _ = _series(tmp_path, monkeypatch, labels)
        assert {os.path.dirname(j["env"]["POSE3D_PRELOAD_DIR"]) for c in calls for j in c["jobs"]} == {str(base)}
    assert not any(shm.iterdir()) and not any(tmp.iterdir())                  # each removed after its configuration


def test_a_group_without_a_step_time_has_no_throughput(tmp_path, monkeypatch, preloads):
    _, (solo,) = _series(tmp_path, monkeypatch, ("solo",), step_ms=(800.0, None))
    assert solo["img_s"] is None and solo["bench"]["step_ms"] == 800.0


def test_the_row_of_a_failed_group_names_the_process(tmp_path, monkeypatch, capsys, preloads):
    """Its rc is the failed process's; it has no img_s even where the logs hold step times (a partial run's)."""
    timed = "STEP_TIMING epoch=2 mem_mb=900.0 steps=150 plain_ms=800.0\n"
    results = [(-9, "stopped: model=dit label=solo proc=1 failed; last lines:\nepoch 1", 5.0, timed),
               (1, "exit code 1; last lines:\ntorch.OutOfMemoryError: CUDA out of memory", 4.0, timed)]
    _, (solo,) = _series(tmp_path, monkeypatch, ("solo",), results=results)
    assert solo["rc"] == 1 and solo["wall_s"] == 5.0 and solo["img_s"] is None
    assert [p["step_ms"] for p in solo["per_proc"]] == [800.0, 800.0] and solo["mem_mb"] == 900.0
    assert "proc=1 failed" in solo["error"] and "CUDA out of memory" in solo["error"]
    printed = capsys.readouterr().out
    assert "BENCH_FAILED model=dit label=solo rc=1: " in printed


def test_dry_run_prints_one_line_a_process(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    highsym_bench.main(["--series", "s2-layout-dit", "--root", "/data/hs", "--out", str(tmp_path / "o"), "--only",
                        "base", "solo", "--dry_run"])
    lines = [line for line in capsys.readouterr().out.splitlines() if " -m pose3d " in line]
    assert len(lines) == 3 and not lines[0].startswith("CUDA_VISIBLE_DEVICES") and " --run_name=bench_base " in lines[0]
    for k, line in enumerate(lines[1:]):
        assert line.startswith(f"CUDA_VISIBLE_DEVICES={k} {sys.executable} -u -m pose3d ")
        assert f" --run_name=bench_solo_p{k} " in line and line.endswith(" --num_gpus 1")
    highsym_bench.main(["--series", "s2-options-i2s", "--root", "/data/hs", "--out", str(tmp_path / "o"), "--layout",
                        "solo", "--options", "eager", "--dry_run"])
    lines = [line for line in capsys.readouterr().out.splitlines() if " -m pose3d " in line]
    assert len(lines) == 8 and all(line.startswith("CUDA_VISIBLE_DEVICES=") for line in lines)
    assert [line.endswith("--num_gpus 1 --autocast_only") for line in lines] == ([False] * 2 + [True] * 2) * 2


@pytest.mark.parametrize("argv", [["--series", "s2-options-dit", "--options", "nccl_p2p", "--layout", "solo"],
                                  ["--series", "s2-layout-dit"]])
def test_main_refuses_a_series_it_cannot_build(tmp_path, monkeypatch, argv):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(SystemExit):
        highsym_bench.main([*argv, "--root", "/x", "--out", str(tmp_path), "--dry_run"])


def _measured(series, img_s, **kwargs):
    """The bench.json rows of `series` with these img_s by label, each ended with rc 0."""
    return [dict(c, rc=0, img_s=img_s[c["label"]]) for c in configs(series, 2, 150, 128, 3, **kwargs)
            if c["label"] in img_s]


FP16 = dict(native_bf16=False, options=("fp16",))


@pytest.mark.parametrize("ref,fp16,verdict,gain,noise", [
    ((100, 101), (120, 119), "accept", 0.1590, 0.00995),
    ((100, 100), (104, 104), "reject", 0.0385, 0.0),                # below 5 %
    ((100, 80), (110, 110), "reject", 0.1919, 0.2222),             # the noise is larger than the gain
])
def test_acceptance(ref, fp16, verdict, gain, noise):
    rows = _measured("s2-options-dit", {"ref": ref[0], "ref_r": ref[1], "fp16": fp16[0], "fp16_r": fp16[1]}, **FP16)
    (got,) = highsym_bench.acceptance([*rows, dict(label="synthetic", model=None, rc=0)])
    assert got == dict(model="dit", option="fp16", against="ref", gain=pytest.approx(gain, abs=1e-4),
                       noise=pytest.approx(noise, abs=1e-4), verdict=verdict,
                       img_s={"fp16": list(fp16), "ref": list(ref)})


def test_acceptance_needs_both_runs_of_both_sides():
    """A missing number, a failed run (its partial number), a run left out or one that hit dynamo's recompile limit
    (it ran eager from there on: not the configuration named): not measured, never one run's verdict."""
    full = {"ref": 100.0, "ref_r": 101.0, "fp16": 120.0, "fp16_r": 119.0}
    within = [dict(r, hit_recompile_limit=False) for r in _measured("s2-options-dit", full, **FP16)]
    assert [v["verdict"] for v in highsym_bench.acceptance(within)] == ["accept"]
    for label in full:
        missing = _measured("s2-options-dit", {**full, label: None}, **FP16)
        failed = [dict(r, rc=1 if r["label"] == label else 0) for r in _measured("s2-options-dit", full, **FP16)]
        absent = [r for r in _measured("s2-options-dit", full, **FP16) if r["label"] != label]
        limited = [dict(r, hit_recompile_limit=r["label"] == label) for r in within]
        for rows in (missing, failed, absent, limited):
            (got,) = highsym_bench.acceptance(rows)
            assert (got["option"], got["against"], got["verdict"]) == ("fp16", "ref", "not measured"), label
            assert got["gain"] is None and got["noise"] is None
    # The line keeps one word a value.
    assert highsym_bench.accept_line(got) == (
        "ACCEPT model=dit option=fp16 against=ref gain=nan noise=nan verdict=not_measured")


def test_acceptance_reads_each_option_against_its_own_reference():
    img_s = dict(ref=100, ref_r=100, fp16=150, fp16_r=150, eager=110, eager_r=110, fp16_eager=160, fp16_eager_r=160)
    rows = _measured("s2-options-i2s", img_s, native_bf16=False, options=("fp16", "eager", "fp16_eager"))
    assert [(v["option"], v["against"], v["verdict"]) for v in highsym_bench.acceptance(rows)] == [
        ("fp16", "ref", "accept"), ("eager", "ref", "accept"), ("fp16_eager", "fp16", "accept")]
    layout = _measured("s2-layout-dit", dict(base=80, base_r=80, solo=128, solo_r=128, solo_alone=70))
    assert [(v["option"], v["against"], v["verdict"]) for v in highsym_bench.acceptance(layout)] == [
        ("solo", "base", "accept")]                                         # solo_alone is not judged
    smoke = _measured("s2-layout-dit", dict(base=80, solo=128))             # --only base solo: no repeats
    assert [(v["option"], v["verdict"]) for v in highsym_bench.acceptance(smoke)] == [("solo", "not measured")]


# Two images of the batch a step under DDP (800 ms a step: 80 images a second), 1000 ms in one process
# (64 + 64 = 128 a second on two GPUs); each prints the GPUs it sees.
FAKE_LAYOUT_TRAINER = textwrap.dedent("""\
    import os, sys
    solo = "--num_gpus" in sys.argv
    print("visible=" + os.environ.get("CUDA_VISIBLE_DEVICES", "all"), flush=True)
    print(f"STEP_TIMING epoch=2 mem_mb=900.0 steps=150 plain_ms={1000.0 if solo else 800.0}", flush=True)
    """)


def test_a_stage_2_series_ends_with_the_acceptance(tmp_path, monkeypatch, capsys, preloads):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "Fake GPU")
    monkeypatch.setattr(highsym_bench, "TRAINER", [sys.executable, "-c", FAKE_LAYOUT_TRAINER])
    out = tmp_path / "out"
    highsym_bench.main(["--series", "s2-layout-dit", "--root", str(tmp_path), "--out", str(out), "--only", "base",
                        "base_r", "solo", "solo_r"])
    rows = json.loads((out / "bench.json").read_text())
    assert [(r["label"], r["layout"], r["procs"], r["img_s"], r["rc"]) for r in rows] == [
        ("base", "ddp", 1, 80.0, 0), ("solo", "solo", 2, 128.0, 0), ("base_r", "ddp", 1, 80.0, 0),
        ("solo_r", "solo", 2, 128.0, 0)]
    def seen(log):
        return [line for line in (out / log).read_text().splitlines() if line.startswith("visible=")]

    assert seen("bench_dit_base.log") == ["visible=all"]
    assert [seen(f"bench_dit_solo_p{k}.log") for k in (0, 1)] == [["visible=0"], ["visible=1"]]
    (verdict,) = json.loads((out / "accept.json").read_text())
    assert verdict == dict(model="dit", option="solo", against="base", gain=pytest.approx(0.375), noise=0.0,
                           verdict="accept", img_s={"solo": [128.0, 128.0], "base": [80.0, 80.0]})
    printed = capsys.readouterr().out.splitlines()
    assert "ACCEPT model=dit option=solo against=base gain=0.375 noise=0.000 verdict=accept" in printed
    assert sum(line.startswith("STEP_TIMING epoch=2 ") for line in printed) == 6       # every process's echoed
    bench = [line for line in printed if line.startswith("BENCH ")]                    # with the number judged
    assert [line.split()[2] for line in bench] == ["label=base", "label=solo", "label=base_r", "label=solo_r"]
    assert [line.rsplit(" ", 1)[1] for line in bench] == ["img_s=80.000", "img_s=128.000"] * 2


def test_stage_1_series_have_no_acceptance(tmp_path, monkeypatch, capsys, preloads):
    monkeypatch.setattr(highsym_bench, "TRAINER", [sys.executable, "-c", FAKE_LAYOUT_TRAINER])
    out = tmp_path / "out"
    highsym_bench.main(["--series", "d2-dit", "--root", str(tmp_path), "--out", str(out), "--only", "base"])
    (row,) = json.loads((out / "bench.json").read_text())
    assert (row["layout"], row["procs"], row["img_s"], row["mem_mb"]) == ("ddp", 1, 80.0, 900.0)
    printed = capsys.readouterr().out
    assert not (out / "accept.json").exists() and "ACCEPT " not in printed
    (bench,) = [line for line in printed.splitlines() if line.startswith("BENCH ")]      # stage 1's line as it was
    assert bench.endswith(" start_s=nan") and "img_s" not in bench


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


def _kernel(tmp_path, *argv, accel="t4x2"):
    out = make_speed_kernel.main(["--owner", "saudic", "--accel", accel, "--out", str(tmp_path), "--code", "stub", *argv])
    meta = json.loads((out / "kernel-metadata.json").read_text())
    nb = json.loads((out / meta["code_file"]).read_text())
    return meta, ["".join(c["source"]) for c in nb["cells"]]


def _jobs_file(tmp_path, jobs):
    path = tmp_path / "jobs.json"
    path.write_text(json.dumps(jobs))
    return str(path)


def test_bench_kernel_passes_the_layout_and_the_options(tmp_path):
    meta, cells = _kernel(tmp_path, "--kind", "bench", "--series", "s2-options-dit", "--layout", "solo",
                          "--options", "fp16", "--tag", "a")
    assert meta["title"] == "hsym-bench-s2-options-dit-t4x2-a"
    assert "ARGS = " in "\n".join(cells) and "'--layout', 'solo', '--options', 'fp16'" in "\n".join(cells)
    _, plain = _kernel(tmp_path / "plain", "--kind", "bench", "--series", "d1")
    assert "--layout" not in "\n".join(plain) and "--options" not in "\n".join(plain)
    _kernel(tmp_path / "layout", "--kind", "bench", "--series", "s2-layout-dit")


def test_bench_kernel_passes_extra_flags_to_every_configuration(tmp_path, monkeypatch, capsys):
    """--extra is the last option of both scripts: the kernel's ARGS end with it, and the bench appends the flags to
    every command."""
    _, cells = _kernel(tmp_path, "--kind", "bench", "--series", "s2-layout-dit", "--only", "base", "solo", "--tag",
                       "fp16", "--extra", "--backbone_fp16_fallback")
    ns = {}
    exec(next(line for line in cells[0].splitlines() if line.startswith("ARGS = ")), ns)
    assert ns["ARGS"][-5:] == ["--only", "base", "solo", "--extra", "--backbone_fp16_fallback"]
    capsys.readouterr()
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert highsym_bench.main(["--root", "/data/hs", "--out", str(tmp_path / "o"), "--dry_run", *ns["ARGS"]]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if " -m pose3d " in line]
    assert len(lines) == 3 and all(line.endswith(" --backbone_fp16_fallback") for line in lines)
    _, plain = _kernel(tmp_path / "plain", "--kind", "bench", "--series", "s2-layout-dit", "--only", "base", "--tag", "a")
    assert "'--extra'" not in plain[0]


@pytest.mark.parametrize("argv,why", [
    (["--kind", "bench", "--series", "d1", "--extra", "--no-ddp"], "--extra needs a --tag"),   # two kernels, one slug
    (["--kind", "equal", "--checks", "solo:dit", "--tag", "t", "--extra", "--no-ddp"], "--extra are for --kind bench"),
])
def test_bench_kernel_extra_needs_a_tag_and_the_kind_bench(tmp_path, capsys, argv, why):
    with pytest.raises(SystemExit):
        make_speed_kernel.main(["--owner", "saudic", "--accel", "t4x2", "--out", str(tmp_path), "--code", "stub", *argv])
    assert why in capsys.readouterr().err and not (tmp_path / "kernel-metadata.json").exists()


@pytest.mark.parametrize("accel,extra", [("l4x4", ["--series", "s2-options-dit", "--options", "fp16"]),   # native bf16
                                         ("t4x2", ["--series", "s2-options-dit"]),                        # no options
                                         ("t4x2", ["--series", "s2-options-dit", "--options", "nope"]),
                                         ("t4x2", ["--series", "d1", "--options", "fp16"]),
                                         ("t4x2", ["--series", "d1", "--layout", "solo"])])
def test_bench_kernel_refuses_unbuildable_series(tmp_path, capsys, accel, extra):
    with pytest.raises(SystemExit):
        make_speed_kernel.main(["--kind", "bench", "--owner", "saudic", "--accel", accel, "--out", str(tmp_path),
                                "--code", "stub", *extra])
    assert "Traceback" not in capsys.readouterr().err and not (tmp_path / "kernel-metadata.json").exists()


def test_equal_kernel_runs_one_invocation_a_group(tmp_path):
    meta, cells = _kernel(tmp_path, "--kind", "equal", "--checks", "solo:dit", "predict:dit:fp16", "solo:i2s",
                          "predict:i2s:fp16", "predict:i2s:eager", accel="l4x4")
    assert meta["title"] == "hsym-equal-l4x4" and meta["id"] == "saudic/hsym-equal-l4x4" and meta["is_private"]
    src = "\n".join(cells)
    compile(src, "kernel", "exec")
    assert "INVOCATIONS = [" in src and "scripts/highsym_equal.py" in src and "equal.json" in src
    ns = {}
    exec(src[src.index("INVOCATIONS = ["):].split("\n", 1)[0], ns)
    assert [(i["dir"], i["args"]) for i in ns["INVOCATIONS"]] == [
        ("solo", ["--check", "solo", "--models", "dit", "i2s", "--ranks", "4"]),
        ("predict-fp16", ["--check", "predict", "--models", "dit", "i2s", "--option", "fp16"]),
        ("predict-eager", ["--check", "predict", "--models", "i2s", "--option", "eager"])]
    assert "rmtree('/kaggle/working/GA-Research'" in src and "POSE3D_COMMIT" in src
    assert _kernel(tmp_path / "t", "--kind", "equal", "--checks", "solo:dit", "--tag", "x")[0]["title"] == "hsym-equal-t4x2-x"


@pytest.mark.parametrize("checks", [["solo"], ["solo:nope"], ["predict:dit"], ["predict:dit:nope"], ["other:dit"],
                                    ["solo:dit:fp16"]])
def test_equal_kernel_refuses_a_bad_check(tmp_path, checks):
    with pytest.raises(SystemExit):
        make_speed_kernel.main(["--kind", "equal", "--owner", "saudic", "--accel", "t4x2", "--out", str(tmp_path),
                                "--code", "stub", "--checks", *checks])


def test_equal_kernel_needs_checks(tmp_path):
    with pytest.raises(SystemExit):
        make_speed_kernel.main(["--kind", "equal", "--owner", "saudic", "--accel", "t4x2", "--out", str(tmp_path),
                                "--code", "stub"])


FAKE_EQUAL = """
import json, os, sys, time
a = sys.argv
out = a[a.index("--out") + 1]
os.makedirs(out, exist_ok=True)
if "hang" in a:                                   # never ends; its child is in a session of its own, like a rank
    if os.fork() == 0:
        os.setsid()
        open(os.path.join(out, "child.tmp"), "w").write(f"{os.getpid()} {os.getsid(0)}")
        os.replace(os.path.join(out, "child.tmp"), os.path.join(out, "child.pid"))
        time.sleep(600)
        os._exit(0)
    time.sleep(600)
json.dump([dict(check=os.path.basename(out), ok="bad" not in a)], open(os.path.join(out, "equal.json"), "w"))
"""


def _run_equal_cell(tmp_path, monkeypatch, checks, limit=None):
    argv = ["--kind", "equal", "--checks", *checks] + (["--timeout", str(limit)] if limit else [])
    _, cells = _kernel(tmp_path / "k", *argv)
    work, repo = tmp_path / "working", tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    work.mkdir()
    (repo / "scripts" / "highsym_equal.py").write_text(FAKE_EQUAL)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))                    # the cell puts <P>/scripts on it
    ns = dict(P=str(repo), os=os, shutil=shutil, sys=sys, time=time, json=json, subprocess=subprocess)
    cell = cells[-1].replace("/kaggle/working", str(work))
    cell = cell.replace("find_root(parse_args(['--path_to_datasets=/tmp']))", "'/data'")
    return cell, ns, work


def test_equal_cell_saves_the_merged_report_then_asserts(tmp_path, monkeypatch):
    cell, ns, work = _run_equal_cell(tmp_path, monkeypatch, ["solo:dit", "predict:dit:fp16"])
    cell = cell.replace("'--check', 'predict'", "'--check', 'predict', 'bad'")
    with pytest.raises(AssertionError):
        exec(compile(cell, "equal", "exec"), ns)
    assert [r["check"] for r in json.loads((work / "equal.json").read_text())] == ["solo", "predict-fp16"]


def test_equal_cell_kills_a_hung_invocation_and_goes_on(tmp_path, monkeypatch):
    cell, ns, work = _run_equal_cell(tmp_path, monkeypatch, ["solo:dit", "predict:dit:fp16", "predict:dit:eager"], limit=900)
    assert "LIMIT = 900" in cell
    cell = cell.replace("LIMIT = 900", "LIMIT = 2").replace("'--check', 'solo'", "'--check', 'solo', 'hang'")
    with pytest.raises(AssertionError, match="exit codes"):
        exec(compile(cell, "equal", "exec"), ns)
    assert ns["codes"] == {"solo": -1, "predict-fp16": 0, "predict-eager": 0}
    assert [r["check"] for r in json.loads((work / "equal.json").read_text())] == ["predict-fp16", "predict-eager"]
    pid, sid = map(int, (work / "solo" / "child.pid").read_text().split())
    assert pid > 0 and sid == pid                       # it led a session of its own: out of the invocation's group
    assert _state(pid) in ("gone", "Z")                 # the whole process tree is gone, not only the group


def test_equal_kernel_limit_defaults_to_1800(tmp_path):
    assert "LIMIT = 1800\n" in "\n".join(_kernel(tmp_path, "--kind", "equal", "--checks", "solo:dit")[1])


TIMED = ["--step_timing", "10"]                             # a pack's jobs need it (their EPOCH_METRICS)


@pytest.mark.parametrize("rc", [0, 1])
def test_pack_cell_runs_the_pack_script(tmp_path, monkeypatch, rc):
    jobs = [dict(name="a", flags=[*TIMED, "--x"], gpus=[0])]
    _, cells = _kernel(tmp_path / "k", "--kind", "pack", "--jobs", _jobs_file(tmp_path, jobs), "--tag", "t",
                       "--timeout", "900")
    work = tmp_path / "working"
    work.mkdir()
    started = []

    def popen(cmd, env, **kwargs):
        started.append((cmd, env))
        return SimpleNamespace(stdout=iter(["line\n"]), wait=lambda: rc)

    monkeypatch.chdir(tmp_path)
    ns = dict(P=str(Path(highsym_bench.__file__).parents[1]), os=os, shutil=shutil, sys=sys, time=time, json=json,
              ARGS=["--timeout", "900"],
              subprocess=SimpleNamespace(Popen=popen, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT))
    cell = cells[-1].replace("/kaggle/working", str(work)).replace("/tmp/jobs.json", str(tmp_path / "jobs_in_cell.json"))
    cell = cell.replace("find_root(parse_args(['--path_to_datasets=/tmp']))", "'/data'")
    if rc:
        with pytest.raises(AssertionError, match="code 1"):
            exec(compile(cell, "pack", "exec"), ns)
    else:
        exec(compile(cell, "pack", "exec"), ns)
    ((cmd, env),) = started
    assert cmd[-6:] == ["--root", "/data", "--out", str(work), "--timeout", "900"] and "highsym_pack.py" in cmd[2]
    assert env["POSE3D_COMMIT"] == "stub" and json.loads((tmp_path / "jobs_in_cell.json").read_text()) == jobs


def test_pack_kernel(tmp_path):
    jobs = [dict(name="a", flags=[*TIMED, "--x"], gpus=[0, 1]), dict(name="b", flags=["--step_timing=5"], gpus=[2])]
    path = _jobs_file(tmp_path, jobs)
    meta, cells = _kernel(tmp_path / "k", "--kind", "pack", "--jobs", path, "--tag", "t1", "--timeout", "900",
                          accel="l4x4")
    assert meta["title"] == "hsym-pack-l4x4-t1" and meta["is_private"] and not meta["enable_internet"]
    src = "\n".join(cells)
    compile(src, "kernel", "exec")
    assert "scripts/highsym_pack.py" in src and "pack.json" in src and "'--timeout', '900'" in src
    ns = {}
    exec(src[src.index("JOBS = "):].split("\n", 1)[0], ns)
    assert ns["JOBS"] == jobs
    assert "rmtree('/kaggle/working/GA-Research'" in src and "rmtree('/kaggle/working/wheels'" in src
    assert "assert rc == 0" in src


def test_pack_kernel_refuses(tmp_path, capsys):
    ok = [dict(name="a", flags=TIMED, gpus=[0])]
    overlap = [dict(name="a", flags=TIMED, gpus=[0, 1]), dict(name="b", flags=TIMED, gpus=[1])]
    untimed = [dict(name="a", flags=TIMED, gpus=[0]), dict(name="b", flags=["--x"], gpus=[1])]  # no EPOCH_METRICS
    common = ["--kind", "pack", "--owner", "saudic", "--accel", "t4x2", "--out", str(tmp_path / "o"), "--code", "stub"]
    for name, jobs in (("ok", ok), ("overlap", overlap), ("untimed", untimed)):
        (tmp_path / f"{name}.json").write_text(json.dumps(jobs))
    for extra, why in ((["--jobs", str(tmp_path / "ok.json"), "--timeout", "900"], "--tag"),
                       (["--jobs", str(tmp_path / "overlap.json"), "--tag", "t", "--timeout", "900"], "GPU 1"),
                       (["--jobs", str(tmp_path / "missing.json"), "--tag", "t", "--timeout", "900"], "missing.json"),
                       (["--jobs", str(tmp_path / "untimed.json"), "--tag", "t", "--timeout", "900"], "--step_timing"),
                       (["--jobs", str(tmp_path / "ok.json"), "--tag", "t"], "--timeout"),        # 1500 s by default
                       (["--tag", "t", "--timeout", "900"], "--jobs")):
        with pytest.raises(SystemExit):
            make_speed_kernel.main([*common, *extra])
        assert why in capsys.readouterr().err, why
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(SystemExit):
        make_speed_kernel.main([*common, "--tag", "t", "--timeout", "900", "--jobs", str(tmp_path / "bad.json")])
    assert not (tmp_path / "o" / "kernel-metadata.json").exists()


def test_new_kinds_keep_the_slug_limit(tmp_path, capsys):
    for argv in (["--kind", "equal", "--checks", "solo:dit"],
                 ["--kind", "pack", "--jobs", _jobs_file(tmp_path, [dict(name="a", flags=TIMED, gpus=[0])]),
                  "--timeout", "900"]):
        with pytest.raises(SystemExit):
            make_speed_kernel.main([*argv, "--tag", "x" * 40, "--owner", "saudic", "--accel", "t4x2",
                                    "--out", str(tmp_path / "o"), "--code", "stub"])
        assert "slug" in capsys.readouterr().err
