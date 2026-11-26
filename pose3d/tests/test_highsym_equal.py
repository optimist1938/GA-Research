"""scripts/highsym_equal.py: one process against DDP with SyncBN, and predictions with and without an option."""
import importlib.util
import json
import re
import subprocess
import sys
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


SOLO_LINE = (r"^EQUAL check=solo model=dit ranks=2 images=8 feature_rel=\S+ grad_rel=\S+ buffer_rel=\S+ "
             r"control_feature_rel=\S+ ok=(True|False)$")


@needs_open3d
def test_solo_against_two_ranks_in_eval_mode(root, tmp_path):  # noqa: F811
    """Without BatchNorm statistics the split over the ranks and DDP's gradient average change nothing."""
    stdout, rows = _run(root, tmp_path, "solo", "--models", "dit", "--ranks", "2", "--images", "8", "--mode", "eval",
                        "--no_sync")
    assert re.search(SOLO_LINE, stdout, re.M), stdout
    [row] = rows
    assert (row["check"], row["model"], row["ranks"], row["images"]) == ("solo", "dit", 2, 8)
    assert row["feature_rel"] <= 1e-5 and row["grad_rel"] <= 1e-4 and row["buffer_rel"] == 0.0
    assert row["control_feature_rel"] <= 1e-5 and not row["ok"]      # a control that does not differ fails the check


@needs_open3d
def test_solo_against_two_ranks_in_train_mode_without_sync(root, tmp_path):  # noqa: F811
    """Per-rank BatchNorm statistics: the output, and rank 0's running statistics, differ from one process's."""
    stdout, [row] = _run(root, tmp_path, "solo", "--models", "dit", "--ranks", "2", "--images", "8", "--mode",
                         "train", "--no_sync")
    assert re.search(SOLO_LINE, stdout, re.M), stdout
    assert row["feature_rel"] > 1e-3 and row["buffer_rel"] > 1e-3 and row["control_feature_rel"] > 1e-3
    assert not row["ok"]


@needs_open3d
@pytest.mark.parametrize("model", ["dit", "i2s"])
def test_predict_with_an_option_that_changes_nothing(root, tmp_path, model):  # noqa: F811
    """Without --torch_compile, --autocast_only (eager) builds the same model: the same predictions."""
    stdout, [row] = _run(root, tmp_path, "predict", "--models", model, "--option", "eager", "--images", "8",
                         extra=["--no-torch_compile", "--i2s_eval_rec_level", "1"])
    assert re.search(rf"^EQUAL check=predict model={model} option=eager images=8 median_deg=\S+ max_deg=\S+ "
                     r"max_abs=\S+ ok=True$", stdout, re.M), stdout
    assert (row["check"], row["model"], row["option"], row["images"]) == ("predict", model, "eager", 8)
    assert row["max_abs"] == 0.0 and row["max_deg"] <= 1e-6 and not row["autocast"] and row["ok"]
