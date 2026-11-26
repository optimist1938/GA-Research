"""scripts/highsym_equal.py: one process against DDP with SyncBN, and predictions with and without an option."""
import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "highsym_equal.py"
sys.path.insert(0, str(REPO / "scripts"))

import highsym_equal  # noqa: E402
from highsym_equal import assemble, conditioning, grad_rel, rel  # noqa: E402
from highsym_recipes import flags  # noqa: E402

from pose3d.config import parse_args  # noqa: E402

HAVE_OPEN3D = importlib.util.find_spec("open3d") is not None
if HAVE_OPEN3D:                                   # the mini dataset is built by the renderer
    from test_high_sym_build import cad  # noqa: F401  (a fixture)
    from test_high_sym_dataset import root  # noqa: F401  (a fixture)
needs_open3d = pytest.mark.skipif(not HAVE_OPEN3D, reason="the mini dataset needs open3d")

NO_DOWNLOAD = ["--no-pretrained_backbone"]


def test_rel():
    a, b = torch.tensor([1.0, -4.0, 2.0]), torch.tensor([1.0, -3.0, 2.5])
    assert rel(a, b) == pytest.approx(1.0 / 4.0)                      # max|a - b| / max|a|
    assert rel(a, a) == 0.0
    assert rel(torch.zeros(3), torch.full((3,), 1e-13)) == pytest.approx(0.1)     # max|a| floored at 1e-12
    with pytest.raises(ValueError):
        rel(a, b[:2])


def test_grad_rel():
    ga = {"w": torch.tensor([3.0, 0.0]), "b": torch.tensor([4.0])}
    gb = {"w": torch.tensor([3.0, 1.0]), "b": torch.tensor([4.0])}
    assert grad_rel(ga, gb) == pytest.approx(1.0 / 5.0)              # |ga - gb| = 1 over all parameters, |ga| = 5
    assert grad_rel(ga, ga) == 0.0
    with pytest.raises(ValueError):
        grad_rel(ga, {"w": gb["w"]})
    with pytest.raises(ValueError):
        grad_rel(ga, {"w": gb["w"], "c": gb["b"]})


def test_the_ranks_outputs_are_put_back_in_dataset_order():
    y = torch.arange(8 * 3.0).view(8, 3)
    assert torch.equal(assemble([y[r::2] for r in range(2)]), y)
    assert torch.equal(assemble([y[r::4] for r in range(4)]), y)


def test_conditioning_of_i2s_is_the_same_under_the_same_seed():
    """Upstream Image2Sphere draws a random subset of sphere points in every forward: seeded, it is the same."""
    cfg = parse_args(["--path_to_datasets=/tmp", *flags("i2s", "t4x2", n_epochs=1, speed=[]), *NO_DOWNLOAD])
    model = highsym_equal.build(cfg).train()
    img = torch.rand(2, 3, 224, 224)
    outs = []
    for seed in (0, 0, 1):
        torch.manual_seed(seed)
        with torch.no_grad():
            outs.append(conditioning(cfg, model, img))
    assert torch.equal(outs[0], outs[1])
    assert not torch.equal(outs[0], outs[2])                      # the draw matters: the seed is what makes it equal


def _run(root, out, check, *args, extra=()):
    cmd = [sys.executable, str(SCRIPT), "--check", check, "--root", str(root), "--out", str(out), *args,
           "--extra", *NO_DOWNLOAD, *extra]
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout, json.loads((out / "equal.json").read_text())


SOLO_LINE = (r"^EQUAL check=solo model=dit ranks=2 images=8 dtype={} feature_rel=\S+ grad_rel=\S+ buffer_rel=\S+ "
             r"control_feature_rel=\S+ ok=(True|False)$")


@needs_open3d
@pytest.mark.parametrize("dtype, tolerance", [(None, 1e-9), ("float32", 1e-4)])
def test_solo_against_two_ranks_in_eval_mode(root, tmp_path, dtype, tolerance):  # noqa: F811
    """Without BatchNorm statistics the split over the ranks and DDP's gradient average change nothing: to rounding
    in float64 (the default), to float32's rounding with --dtype float32."""
    chosen = ["--dtype", dtype] if dtype else []
    stdout, rows = _run(root, tmp_path, "solo", "--models", "dit", "--ranks", "2", "--images", "8", "--mode", "eval",
                        "--no_sync", *chosen)
    assert re.search(SOLO_LINE.format(dtype or "float64"), stdout, re.M), stdout
    [row] = rows
    assert (row["check"], row["model"], row["ranks"], row["images"]) == ("solo", "dit", 2, 8)
    assert row["dtype"] == (dtype or "float64")
    assert row["feature_rel"] <= tolerance and row["grad_rel"] <= tolerance and row["buffer_rel"] == 0.0
    assert row["control_feature_rel"] <= tolerance and not row["ok"]     # a control that does not differ fails


@needs_open3d
def test_solo_against_two_ranks_in_train_mode_without_sync(root, tmp_path):  # noqa: F811
    """Per-rank BatchNorm statistics: the output, and rank 0's running statistics, differ from one process's."""
    stdout, [row] = _run(root, tmp_path, "solo", "--models", "dit", "--ranks", "2", "--images", "8", "--mode",
                         "train", "--no_sync")
    assert re.search(SOLO_LINE.format("float64"), stdout, re.M), stdout
    assert row["feature_rel"] > 1e-3 and row["buffer_rel"] > 1e-3 and row["control_feature_rel"] > 1e-3
    assert not row["ok"]


def test_the_default_images_and_dtype_of_each_check(monkeypatch, tmp_path):
    seen = []

    def check_solo(model, root, out, ranks, n, mode, no_sync, extra, dtype, limit):
        seen.append(("solo", n, dtype, limit))
        return _solo_row(model, ranks, n, dtype)

    def check_predict(model, option, root, n, extra):
        seen.append(("predict", n))
        return dict(check="predict", model=model, option=option, images=n, filled=1, image_dependent=True,
                    feature_rel=0.0, median_deg=0.0, max_deg=0.0, max_abs=0.0, ok=True)

    monkeypatch.setattr(highsym_equal, "check_solo", check_solo)
    monkeypatch.setattr(highsym_equal, "check_predict", check_predict)
    common = ["--models", "dit", "--root", "/nonexistent", "--out", str(tmp_path)]
    highsym_equal.main(["--check", "solo", *common])
    highsym_equal.main(["--check", "predict", "--option", "eager", *common])
    assert seen == [("solo", 32, "float64", 900.0), ("predict", 256)]        # 900 s a launch of the ranks


def _solo_row(model, ranks, n, dtype):
    return dict(check="solo", model=model, ranks=ranks, images=n, dtype=dtype, feature_rel=0.0, grad_rel=0.0,
                buffer_rel=0.0, control_feature_rel=1.0, ok=True)


@pytest.mark.parametrize("check", ["solo", "predict"])
def test_an_error_in_one_models_check_is_its_row_and_the_next_model_goes_on(monkeypatch, tmp_path, capsys, check):
    def check_solo(model, root, out, ranks, n, mode, no_sync, extra, dtype, limit):
        if model == "dit":
            raise RuntimeError("CUDA out of memory")
        return _solo_row(model, ranks, n, dtype)

    def check_predict(model, option, root, n, extra):
        if model == "dit":
            raise RuntimeError("CUDA out of memory")
        return dict(check="predict", model=model, option=option, images=n, filled=1, image_dependent=True,
                    feature_rel=0.0, median_deg=0.0, max_deg=0.0, max_abs=0.0, ok=True)

    monkeypatch.setattr(highsym_equal, "check_solo", check_solo)
    monkeypatch.setattr(highsym_equal, "check_predict", check_predict)
    option = ["--option", "eager"] if check == "predict" else []
    assert highsym_equal.main(["--check", check, "--models", "dit", "i2s", *option, "--root", "/nonexistent",
                               "--out", str(tmp_path)]) == 0
    failed, done = json.loads((tmp_path / "equal.json").read_text())
    assert (failed["check"], failed["model"], failed["ok"]) == (check, "dit", False)
    assert failed["error"] == "RuntimeError: CUDA out of memory"
    assert (done["model"], done["ok"]) == ("i2s", True) and "error" not in done
    printed = capsys.readouterr().out.splitlines()
    assert any(line.startswith(f"EQUAL check={check} model=dit ") and line.endswith(" ok=False") for line in printed)
    assert f"EQUAL_FAILED check={check} model=dit: RuntimeError: CUDA out of memory" in printed
    assert any(line.startswith(f"EQUAL check={check} model=i2s ") and line.endswith(" ok=True") for line in printed)


# torch.distributed.run in the tests: it starts one rank in a session of its own (as torchrun every rank), writes the
# rank's pid to $RANK_PIDS/<model>.pid, then hangs (dit) or dies at once, leaving the rank behind (i2s).
FAKE_TORCHRUN = """
import os, subprocess, sys, time
a = sys.argv
model = a[a.index("--models") + 1]
rank = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
pid_file = os.path.join(os.environ["RANK_PIDS"], model + ".pid")
open(pid_file + ".tmp", "w").write(str(rank.pid))
os.replace(pid_file + ".tmp", pid_file)
if model == "dit":
    time.sleep(120)
print("the agent died", flush=True)
os._exit(1)
"""


def _state(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return "gone"


def test_ranks_that_hang_or_are_orphaned_are_killed_and_the_next_model_goes_on(monkeypatch, tmp_path, capsys):
    """A launch of the ranks runs under --limit; on a timeout the ranks, each in a session of its own, are killed with
    the launcher, and ranks a dead launcher left behind are found (the script is a child subreaper) and killed."""
    solo = dict(y=torch.zeros(8, 2), grads={"w": torch.ones(2)}, buffers={"bn.running_mean": torch.ones(2)})
    monkeypatch.setattr(highsym_equal, "_full_fp32", lambda: None)
    monkeypatch.setattr(highsym_equal, "one_process", lambda cfg, n, mode, dtype: ({}, torch.zeros(8, 2), solo))
    monkeypatch.setattr(highsym_equal, "TORCHRUN", [sys.executable, "-c", FAKE_TORCHRUN])
    monkeypatch.setenv("RANK_PIDS", str(tmp_path))
    out = tmp_path / "out"
    start = time.monotonic()
    assert highsym_equal.main(["--check", "solo", "--models", "dit", "i2s", "--ranks", "2", "--images", "8",
                               "--limit", "2", "--root", "/nonexistent", "--out", str(out), "--extra",
                               *NO_DOWNLOAD]) == 0
    assert time.monotonic() - start < 60
    hung, orphaning = json.loads((out / "equal.json").read_text())
    assert (hung["model"], hung["ok"], orphaning["model"], orphaning["ok"]) == ("dit", False, "i2s", False)
    assert hung["error"].startswith("RuntimeError: the ranks of dit (equal_solo_dit_ddp.log) failed: timeout after 2 s")
    assert orphaning["error"].startswith("RuntimeError: the ranks of i2s (equal_solo_i2s_ddp.log) failed: exit code 1")
    assert "the agent died" in orphaning["error"]
    for model in ("dit", "i2s"):
        assert _state(int((tmp_path / f"{model}.pid").read_text())) in ("gone", "Z"), model
    assert any(line.startswith("BENCH_LEFTOVER ") and "killed=1" in line
               for line in capsys.readouterr().out.splitlines())                    # the orphaned rank of i2s


@pytest.mark.parametrize("failure", ["raises", "float32"])
def test_a_conditioning_that_cannot_run_in_float64_names_the_model_and_the_dtype(monkeypatch, failure):
    """No silent fall-back to float32: an error, or an output in another dtype, stops the check naming both."""
    def conditioning(cfg, model, img):
        if failure == "raises":
            raise RuntimeError("expected scalar type Double but found Float")
        return model(img).float()

    monkeypatch.setattr(highsym_equal, "build", lambda cfg: torch.nn.Sequential(torch.nn.Conv2d(3, 2, 3),
                                                                               torch.nn.BatchNorm2d(2)))
    monkeypatch.setattr(highsym_equal, "images", lambda cfg, split, indices: torch.rand(len(indices), 3, 8, 8))
    monkeypatch.setattr(highsym_equal, "conditioning", conditioning)
    cfg = parse_args(highsym_equal.solo_flags("dit", "/nonexistent", NO_DOWNLOAD))
    cfg.device = torch.device("cpu")
    with pytest.raises(RuntimeError, match="dit_flow in float64"):
        highsym_equal.one_process(cfg, 4, "train", "float64")


@pytest.mark.parametrize("model", ["gatr_cos", "dit", "i2s", "wignerd"])
def test_solo_flags_do_not_follow_the_choice(model):
    # CHOICE["t4x2"] is `solo` (and fp16 for all but DiT) since stage 2: the check's two sides stay the DDP recipe in fp32.
    got = highsym_equal.solo_flags(model, "/nonexistent")
    assert "--num_gpus" not in got and "--backbone_fp16_fallback" not in got and "--ddp" in got and "--sync_bn" in got


@needs_open3d
@pytest.mark.parametrize("model", ["i2s", "gatr_cos"])
def test_the_conditioning_path_runs_in_float64(root, model):  # noqa: F811
    """One process on 4 images: the output, the gradients and the BatchNorm statistics are float64."""
    cfg = parse_args(highsym_equal.solo_flags(model, root, NO_DOWNLOAD))
    cfg.device = torch.device("cpu")
    w0, w, solo = highsym_equal.one_process(cfg, 4, "train", "float64")
    assert solo["y"].dtype == torch.float64 and solo["grads"] and solo["buffers"]
    assert {g.dtype for g in solo["grads"].values()} == {torch.float64}
    assert {b.dtype for b in solo["buffers"].values()} == {torch.float64}
    assert {v.dtype for v in w0.values() if v.is_floating_point()} == {torch.float32}    # W0 stays as built


def test_the_degrees_of_a_non_finite_prediction_are_infinite():
    a = torch.linalg.qr(torch.randn(3, 3, 3)).Q
    a = a * torch.det(a)[:, None, None]                         # rotations
    b = a.clone()
    b[1, 0, 0] = float("nan")
    deg = highsym_equal.degrees(a, b)
    assert deg[1] == float("inf") and deg[0] <= 1e-6 and deg[2] <= 1e-6


def test_the_parameters_that_are_entirely_zero_are_filled_the_same_way_every_time():
    def net():
        torch.manual_seed(1)
        layers = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
        torch.nn.init.zeros_(layers[1].weight)
        torch.nn.init.zeros_(layers[1].bias)
        return layers

    a, b = net(), net()
    first = a[0].weight.detach().clone()
    assert highsym_equal.fill_zero_parameters(a) == 2 and highsym_equal.fill_zero_parameters(b) == 2
    assert torch.equal(a[0].weight, first)                      # a tensor with a nonzero entry is kept
    assert a[1].weight.abs().min() > 0 and a[1].bias.abs().min() > 0
    assert torch.equal(a[1].weight, b[1].weight) and torch.equal(a[1].bias, b[1].bias)
    assert 0.005 < a[1].weight.std() < 0.05


@pytest.mark.parametrize("model, option, extra", [
    ("gatr_cos", "eager", []),                                  # does not apply (CliffordFlow reads no --autocast_only)
    ("dit", "preload_gpu", []),                                 # the loaders only
    ("i2s", "nccl_p2p", []),                                    # the ranks' transport only
    ("dit", "eager", ["--no-torch_compile"]),                   # without compile, --autocast_only changes nothing
    pytest.param("wignerd", "fp16", [], marks=pytest.mark.skipif(           # fp16 autocast runs on CUDA only
        torch.cuda.is_available(), reason="a CUDA GPU without native bf16 sees fp16")),
])
def test_an_option_the_check_cannot_see_is_refused_before_anything_is_built(monkeypatch, model, option, extra):
    def build(cfg):
        raise AssertionError("built")

    monkeypatch.setattr(highsym_equal, "build", build)
    with pytest.raises(ValueError, match=f"{option}.*{model}|{model}.*{option}"):
        highsym_equal.check_predict(model, option, "/nonexistent", 8, [*NO_DOWNLOAD, *extra])


def test_the_command_line_refuses_the_option_for_every_model_before_building_any(monkeypatch, tmp_path, capsys):
    def build(cfg):
        raise AssertionError("built")

    monkeypatch.setattr(highsym_equal, "build", build)
    with pytest.raises(SystemExit):
        highsym_equal.main(["--check", "predict", "--models", "dit", "gatr_cos", "--option", "eager", "--root",
                            "/nonexistent", "--out", str(tmp_path), "--extra", *NO_DOWNLOAD])
    assert "'eager' does not apply to gatr_cos" in capsys.readouterr().err
    assert not (tmp_path / "equal.json").exists()


def test_an_option_the_check_sees_goes_on_to_build(monkeypatch):
    """eager on dit: the recipe compiles, the option does not."""
    def build(cfg):
        raise AssertionError("built")

    monkeypatch.setattr(highsym_equal, "images", lambda cfg, split, indices: torch.zeros(len(indices), 3, 224, 224))
    monkeypatch.setattr(highsym_equal, "build", build)
    with pytest.raises(AssertionError, match="built"):
        highsym_equal.check_predict("dit", "eager", "/nonexistent", 8, NO_DOWNLOAD)


@pytest.mark.parametrize("empty", ["grads", "buffers"])
def test_a_solo_check_with_nothing_to_compare_raises(monkeypatch, tmp_path, empty):
    solo = dict(y=torch.zeros(8, 2), grads={"w": torch.ones(2)}, buffers={"bn.running_mean": torch.ones(2)})
    solo[empty] = {}
    monkeypatch.setattr(highsym_equal, "_full_fp32", lambda: None)
    monkeypatch.setattr(highsym_equal, "one_process", lambda cfg, n, mode, dtype: ({}, torch.zeros(8, 2), solo))

    def run_ranks(*args, **kwargs):
        raise AssertionError("the ranks ran")

    monkeypatch.setattr(highsym_equal, "run_ranks", run_ranks)
    with pytest.raises(ValueError, match="gradient" if empty == "grads" else "BatchNorm"):
        highsym_equal.check_solo("dit", "/nonexistent", tmp_path, 2, 8, extra=NO_DOWNLOAD)


PREDICT_LINE = (r"^EQUAL check=predict model={} option=eager images=8 filled=\d+ image_dependent=(True|False) "
                r"feature_rel=\S+ median_deg=\S+ max_deg=\S+ max_abs=\S+ ok=(True|False)$")
SMALL_GRID = ["--i2s_eval_rec_level", "1"]


@needs_open3d
@pytest.mark.parametrize("model", ["dit", "i2s"])
def test_predict_against_the_eager_option(root, tmp_path, model):  # noqa: F811
    """The recipe (compiled) against eager, its weights' zero tensors filled: the predictions depend on the image
    and agree."""
    stdout, [row] = _run(root, tmp_path, "predict", "--models", model, "--option", "eager", "--images", "8",
                         extra=SMALL_GRID)
    assert re.search(PREDICT_LINE.format(model), stdout, re.M), stdout
    assert (row["check"], row["model"], row["option"], row["images"]) == ("predict", model, "eager", 8)
    assert row["filled"] >= 1 and row["image_dependent"] and row["finite"] and row["ok"]
    assert row["autocast"] and row["feature_rel"] < 0.02         # both backbones in bf16 on the CPU, the same weights


@pytest.fixture
def no_compile(monkeypatch):
    """torch.compile as a no-op: the flags still differ, the in-process checks do not wait for inductor."""
    import torch._dynamo
    monkeypatch.setattr(torch._dynamo.config, "disable", True)


@needs_open3d
def test_without_the_fill_dit_predicts_the_same_whatever_the_image(root, monkeypatch, no_compile):  # noqa: F811
    """DiT's read-out starts at zero: predict returns its seeded random start, which proves nothing."""
    monkeypatch.setattr(highsym_equal, "fill_zero_parameters", lambda net: 0)
    row = highsym_equal.check_predict("dit", "eager", root, 8, [*NO_DOWNLOAD, *SMALL_GRID])
    assert row["filled"] == 0 and not row["image_dependent"] and row["max_abs"] == 0.0 and not row["ok"]


@needs_open3d
def test_a_nan_prediction_gives_ok_false(root, monkeypatch, no_compile):  # noqa: F811
    real = highsym_equal.predict

    def predict(cfg, net, img):
        out = real(cfg, net, img)
        if cfg.features.autocast_only:                          # the option's side
            out[0, 0, 0] = float("nan")
        return out

    monkeypatch.setattr(highsym_equal, "predict", predict)
    row = highsym_equal.check_predict("dit", "eager", root, 8, [*NO_DOWNLOAD, *SMALL_GRID])
    assert not row["finite"] and not row["ok"] and row["max_deg"] == float("inf")
    assert highsym_equal.line(row).endswith("ok=False")
