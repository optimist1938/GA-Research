"""scripts/highsym_bench.py (short timed runs of the real trainer) and scripts/make_speed_kernel.py (their kernels)."""
import importlib.util
import json
import os
import sys
import textwrap
from pathlib import Path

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
    for c in configs(series, n_gpus=4, steps=150, images=128):
        cfg = parse_args(["--path_to_datasets=/tmp", *c["flags"]])
        assert cfg.run.dataset == "pascal_highsym" and cfg.run.bench_steps == 150 and cfg.run.step_timing == 10
        assert cfg.run.bench_eval_images == 128 and cfg.train.n_epochs == 2 and cfg.train.eval_every == 1
        assert cfg.train.lr == 1e-4 and cfg.train.optimizer == "adamw" and cfg.model.encoder == "resnet50"
        if c["label"] != "one_gpu":
            assert cfg.train.batch_size == 64


def test_labels():
    assert [c["label"] for c in configs("d1", 4, 150, 128)] == ["base"] * 4
    assert [c["model"] for c in configs("d1", 4, 150, 128)] == list(MODELS)
    labels = [c["label"] for c in configs("d2-i2s", 4, 150, 128)]
    assert labels == ["base", "preload_gpu", "workers1", "workers2", "workers8", "one_gpu", "no_syncbn", "no_compile",
                      "no_autocast", "freeze_unused"]
    assert "one_gpu" not in [c["label"] for c in configs("d2-dit", 1, 150, 128)]
    assert "no_syncbn" not in [c["label"] for c in configs("d2-dit", 1, 150, 128)]
    assert "freeze_unused" not in [c["label"] for c in configs("d2-gatr_cos", 4, 150, 128)]
    assert configs("synthetic", 4, 150, 128) == []
    with pytest.raises(ValueError):
        configs("d3", 4, 150, 128)


def test_one_gpu_keeps_the_per_gpu_batch():
    c = next(c for c in configs("d2-dit", 4, 150, 128) if c["label"] == "one_gpu")
    cfg = parse_args(["--path_to_datasets=/tmp", *c["flags"]])
    assert cfg.train.batch_size == 16 and cfg.distributed.num_gpus == 1


def _cfg(series, label, n_gpus=4):
    c = next(c for c in configs(series, n_gpus, 150, 128) if c["label"] == label)
    return parse_args(["--path_to_datasets=/tmp", *c["flags"]])


def test_each_change_against_the_recipe():
    for model in MODELS:
        base = _cfg(f"d2-{model}", "base")
        assert base.data.highsym_preload == "none" and base.data.num_workers is None
        assert base.features.ddp and base.distributed.sync_bn
        assert _cfg(f"d2-{model}", "preload_gpu").data.highsym_preload == "gpu"
        assert [_cfg(f"d2-{model}", f"workers{k}").data.num_workers for k in (1, 2, 8)] == [1, 2, 8]
        assert not _cfg(f"d2-{model}", "no_syncbn").distributed.sync_bn
        assert not _cfg(f"d2-{model}", "no_autocast").features.backbone_bf16
    assert not _cfg("d2-gatr_cos", "no_compile").flow.gatr_compile and _cfg("d2-gatr_cos", "base").flow.gatr_compile
    for model in ("dit", "i2s", "wignerd"):
        assert _cfg(f"d2-{model}", "base").features.torch_compile
        no_compile = next(c for c in configs(f"d2-{model}", 4, 150, 128) if c["label"] == "no_compile")
        assert "--torch_compile" not in no_compile["flags"]
        assert not parse_args(["--path_to_datasets=/tmp", *no_compile["flags"]]).features.torch_compile
    for model in ("i2s", "wignerd"):
        assert _cfg(f"d2-{model}", "base").distributed.ddp_find_unused
        frozen = _cfg(f"d2-{model}", "freeze_unused")
        assert not frozen.distributed.ddp_find_unused and frozen.i2s.i2s_freeze_unused


def test_recipe_and_bench_flags():
    assert recipe("dit")[-5:] == ["--dataset", "pascal_highsym", "--no-use_warp", "--no-use_synth", "--no-pre_cache"]
    assert BENCH == ["--n_epochs", "2", "--eval_every", "1", "--step_timing", "10"]
    flags = configs("d1", 4, 60, 32, timing_every=25)[0]["flags"]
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


# A trainer that prints timing lines and exits with 1 for GATr-cos; for DiT, it checks that bench.json already holds
# the first configuration (written after every configuration) and exits with 3 if it does not.
FAKE_TRAINER = textwrap.dedent("""\
    import json, os, sys
    args = " ".join(sys.argv)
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
    if "dit_flow" in args:
        rows = json.load(open(os.path.join(os.environ["POSE3D_OUT_DIR"], "bench.json")))
        sys.exit(0 if [r["rc"] for r in rows] == [1] else 3)
    """)


@pytest.fixture
def preloads(tmp_path, monkeypatch):
    """Where the series looks for preload directories to remove: one left behind, one that is not a preload."""
    parent = tmp_path / "shm"
    (parent / "pose3d_highsym_123").mkdir(parents=True)
    (parent / "pose3d_highsym_123" / "train.u8.npy").write_bytes(b"x")
    (parent / "other").mkdir()
    monkeypatch.setattr(highsym_bench, "preload_parents", lambda: [str(parent)])
    return parent


def test_a_failing_config_does_not_stop_the_series(tmp_path, monkeypatch, capsys, preloads):
    monkeypatch.setattr(highsym_bench, "TRAINER", [sys.executable, "-c", FAKE_TRAINER])
    out = tmp_path / "out"
    highsym_bench.main(["--series", "d1", "--root", str(tmp_path / "data"), "--out", str(out), "--only", "gatr_cos",
                        "dit", "--extra", "--no-ddp"])
    rows = json.loads((out / "bench.json").read_text())
    assert [(r["model"], r["label"], r["rc"]) for r in rows] == [("gatr_cos", "base", 1), ("dit", "base", 0)]
    assert "exit code 1" in rows[0]["error"] and "RuntimeError: the field broke" in rows[0]["error"]
    assert rows[1]["error"] is None and rows[1]["wall_s"] >= 0
    assert rows[1]["flags"][-1] == "--no-ddp" and "--step_timing" in rows[1]["flags"]
    assert [e["epoch"] for e in rows[1]["epochs"]] == [1, 2] and len(rows[1]["evals"]) == 3
    assert rows[1]["bench"]["step_ms"] == 200.0 and rows[1]["bench"]["head_ms"] is None
    assert (rows[1]["bench"]["eval_ms_per_img"], rows[1]["bench"]["final_ms_per_img"]) == (1.5, 40.0)
    assert (out / "bench_gatr_cos_base.log").exists() and "some other line" in (out / "bench_dit_base.log").read_text()

    printed = capsys.readouterr().out.splitlines()
    bench = [line for line in printed if line.startswith("BENCH ")]
    assert len(bench) == 2 and bench[1].startswith("BENCH model=dit label=base step_ms=200.000 ")
    # Only the timing lines are echoed, once each (the command lines also hold the fake's source); the failure's last
    # log lines are indented.
    assert sum(line.startswith("STEP_TIMING epoch=2 ") for line in printed) == 2
    assert "some other line" not in printed and "    | RuntimeError: the field broke" in printed
    assert any(line.startswith("BENCH_FAILED model=gatr_cos label=base rc=1: exit code 1") for line in printed)
    assert not (preloads / "pose3d_highsym_123").exists() and (preloads / "other").exists()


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
    pid = int(pid_file.read_text())
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        state = "gone"
    assert state in ("gone", "Z")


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
    monkeypatch.setenv("POSE3D_T0", "1.0")
    env = highsym_bench.environment(tmp_path, n_gpus=2)
    assert env["TORCH_LOGS"] == "recompiles" and env["POSE3D_OUT_DIR"] == str(tmp_path)
    assert env["WANDB_MODE"] == "offline"
    assert env["OMP_NUM_THREADS"] == str(max(1, os.cpu_count() // 2)) and env["PYTHONUNBUFFERED"] == "1"
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True" and env["PACKED_MMAP"] == "1"
    assert "POSE3D_T0" not in env                       # each configuration's start-up counts from its own start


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
def test_check_preload_on_the_mini_dataset(root, tmp_path, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setenv("POSE3D_PRELOAD_DIR", str(tmp_path / "pre"))
    monkeypatch.setattr(highsym_bench, "preload_parents", lambda: [])
    argv = ["--check_preload", "--root", root, "--extra", "--batch_size", "4", "--num_workers", "0"]
    highsym_bench.main(argv)
    # 10 validation images in batches of 4, 4, 2; 20 training images: 5 batches.
    assert capsys.readouterr().out.splitlines()[-1] == (
        "PRELOAD_EQUAL device=cpu val_batches=3 train_batches=5 equal=True max_abs_diff=0")

    from pose3d.datasets import highsym_gpu    # CUDA's x / 255: a multiplication by fl(1 / 255), off by an ulp
    monkeypatch.setattr(highsym_gpu, "_lut", lambda device: torch.from_numpy(
        np.arange(256, dtype=np.float32) * np.float32(1 / 255)).to(device))
    monkeypatch.setenv("POSE3D_PRELOAD_DIR", str(tmp_path / "pre2"))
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
                                                    "'--timing_every', '10']" in src
        assert "rmtree('/kaggle/working/GA-Research'" in src and "rmtree('/kaggle/working/wheels'" in src


def test_bench_kernel_passes_the_series_options(tmp_path):
    out = make_speed_kernel.main(["--kind", "bench", "--series", "d2-gatr_cos", "--owner", "saudic", "--accel", "t4x2",
                                  "--out", str(tmp_path), "--code", "stub", "--steps", "60", "--images", "64",
                                  "--timing_every", "25", "--only", "base", "no_compile", "--synthetic"])
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"] == "saudic/hsym-bench-d2-gatr-cos-t4x2"
    nb = json.loads((out / meta["code_file"]).read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    args = ["--series", "d2-gatr_cos", "--steps", "60", "--images", "64", "--timing_every", "25", "--only", "base",
            "no_compile", "--synthetic"]
    assert f"ARGS = {args!r}\n" in src


def test_bench_kernel_needs_a_series(tmp_path):
    with pytest.raises(SystemExit):
        make_speed_kernel.main(["--kind", "bench", "--owner", "saudic", "--accel", "t4x2", "--out", str(tmp_path),
                                "--code", "stub"])
