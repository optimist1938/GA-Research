"""scripts/highsym_recipes.py: the recipes on high-symmetry-PASCAL3D+ by model and hardware."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import highsym_bench  # noqa: E402
import highsym_recipes  # noqa: E402
import sym_recipes  # noqa: E402
from highsym_recipes import ACCELS, GPUS, HIGHSYM_DATA, LAYOUTS, flags, run_name  # noqa: E402
from pose3d.config import parse_args  # noqa: E402

CASES = [(m, a) for m in sym_recipes.MODELS for a in ACCELS]


def test_constants():
    assert ACCELS == ("t4x2", "l4x4") and GPUS == {"t4x2": 2, "l4x4": 4} and LAYOUTS == ("ddp", "solo")
    assert highsym_bench.HIGHSYM_DATA is HIGHSYM_DATA


@pytest.mark.parametrize("model,accel", CASES)
def test_flags_match_bench_recipe(model, accel):
    stage1 = flags(model, accel, n_epochs=40, layout="ddp", speed=list(sym_recipes.SPEED[model]))
    assert stage1[:-2] == highsym_bench.recipe(model) and stage1[-2:] == ["--seed", "0"]


@pytest.mark.parametrize("model,accel", CASES)
def test_default_differs_only_in_epochs(model, accel):
    a, b = flags(model, accel, n_epochs=40), flags(model, accel)
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert len(a) == len(b) and [b[i] for i in diff] == ["100"]
    assert a[diff[0] - 1] == "--n_epochs"
    assert sym_recipes.TRAIN[sym_recipes.TRAIN.index("--n_epochs") + 1] == "40"


def test_solo_layout():
    ddp, solo = flags("dit", "t4x2", layout="ddp"), flags("dit", "t4x2", layout="solo")
    assert solo[-2:] == ["--num_gpus", "1"] and solo[:-2] == ddp
    c = parse_args(["--path_to_datasets=/tmp", *solo])
    assert c.per_gpu_batch_size == 64 and c.effective_lr == parse_args(["--path_to_datasets=/tmp", *ddp]).effective_lr


def test_choice():
    # 2 x T4, reports/highsym_speed.md section 7: one training per GPU for every model; the fp16 ResNet for all but
    # DiT (its short training shifts; Image2Sphere and GATr-cos by the user's decision). 4 x L4: stage 1's recipe
    # until its part of stage 2 is measured.
    fp16 = "--backbone_fp16_fallback"
    for model in sym_recipes.MODELS:
        t4, l4 = highsym_recipes.CHOICE["t4x2"][model], highsym_recipes.CHOICE["l4x4"][model]
        assert t4["layout"] == "solo" and flags(model, "t4x2")[-2:] == ["--num_gpus", "1"]
        assert t4["speed"] == list(sym_recipes.SPEED[model]) + ([] if model == "dit" else [fp16])
        assert l4 == {"layout": "ddp", "speed": list(sym_recipes.SPEED[model])} and "--num_gpus" not in flags(model, "l4x4")
    assert fp16 in flags("wignerd", "t4x2") and fp16 not in flags("dit", "t4x2") and fp16 not in flags("i2s", "l4x4")
    assert parse_args(["--path_to_datasets=/tmp", *flags("wignerd", "t4x2")]).features.backbone_fp16_fallback


def test_seed_and_name():
    assert flags("dit", "l4x4", seed=3)[-2:] == ["--seed", "3"]
    assert run_name("dit", "l4x4", 3) == "hsym_dit_l4x4_s3"
    assert run_name("dit", "t4x2") == "hsym_dit_t4x2_s0"


def test_speed_override_and_choice_unaliased():
    assert "--x" in flags("dit", "t4x2", speed=["--x"])
    flags("dit", "t4x2")[:] = []
    assert highsym_recipes.CHOICE["t4x2"]["dit"]["speed"] == list(sym_recipes.SPEED["dit"])


@pytest.mark.parametrize("args", [("x", "t4x2", None), ("dit", "p100", None), ("dit", "t4x2", "x")])
def test_unknown_raises(args):
    with pytest.raises(ValueError):
        flags(args[0], args[1], layout=args[2])


def test_cli():
    out = subprocess.run([sys.executable, "scripts/highsym_recipes.py", "dit", "t4x2", "--seed", "2",
                          "--n_epochs", "5", "--layout", "solo"], capture_output=True, text=True, check=True,
                         cwd=Path(__file__).resolve().parents[1]).stdout
    assert json.loads(out) == flags("dit", "t4x2", seed=2, n_epochs=5, layout="solo")


def _cli(*args):
    out = subprocess.run([sys.executable, "scripts/highsym_recipes.py", *args], capture_output=True, text=True,
                         check=True, cwd=Path(__file__).resolve().parents[1]).stdout
    return json.loads(out)


def test_cli_speed_takes_trainer_flags():
    speed = ["--torch_compile", "--backbone_fp16_fallback"]
    assert _cli("dit", "t4x2", "--speed", *speed) == flags("dit", "t4x2", speed=speed)


def test_cli_speed_alone_is_empty():
    assert _cli("dit", "t4x2", "--speed") == flags("dit", "t4x2", speed=[])


def test_cli_options_before_speed():
    speed = ["--torch_compile"]
    got = _cli("dit", "l4x4", "--seed", "4", "--n_epochs", "7", "--layout", "solo", "--speed", *speed)
    assert got == flags("dit", "l4x4", seed=4, n_epochs=7, layout="solo", speed=speed)
