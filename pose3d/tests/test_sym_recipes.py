"""The four recipes of the symmetrised PASCAL3D+ 10 % study (scripts/sym_recipes.py) and the kernel generator."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from sym_recipes import ARMS, MODELS, flags, run_name  # noqa: E402

from pose3d.config import parse_args  # noqa: E402


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("arm", ARMS)
def test_recipe_parses(model, arm):
    cfg = parse_args(["--path_to_datasets=/tmp", *flags(model, arm)])
    assert cfg.model.encoder == "resnet50" and cfg.train.n_epochs == 40 and cfg.train.batch_size == 64
    assert cfg.data.pascal_sym and cfg.data.pascal_roll == ("uniform" if arm == "roll" else "none")
    assert cfg.data.pascal_train_fraction == 0.1 and cfg.data.pascal_views_per_epoch == 22500
    assert not cfg.features.ema and not cfg.features.use_synth and not cfg.features.use_warp
    assert cfg.train.optimizer == "adamw" and cfg.train.lr == 1e-4 and cfg.train.lr_schedule == "cosine"
    assert cfg.train.warmup_epochs == 0 and cfg.train.eval_every == 5 and cfg.i2s.i2s_eval_rec_level == 5
    assert cfg.model.name == {"gatr_cos": "clifford_flow", "dit": "dit_flow", "i2s": "i2s_real", "wignerd": "wignerd"}[model]


def test_run_name():
    assert run_name("gatr_cos", "roll", 0) == "psym10_gatr_cos_roll_s0"
    assert run_name("wignerd", "upright", 2) == "psym10_wignerd_upright_s2"


def test_models_and_arms():
    assert MODELS == ("gatr_cos", "dit", "i2s", "wignerd") and ARMS == ("roll", "upright")
    with pytest.raises(KeyError):
        flags("resnet", "roll")
    with pytest.raises(KeyError):
        flags("dit", "tilted")


def test_gatr_cos_recipe_is_the_champion_field():
    f = flags("gatr_cos", "roll")
    for a, b in [("--vector_field", "gatr"), ("--cond_tokens", "spherecloud"), ("--pose_tokens", "frame_pin"),
                 ("--condition_head", "none"), ("--gatr_mv_channels", "16"), ("--gatr_s_channels", "128"),
                 ("--gatr_heads", "8"), ("--gatr_attention", "cosdir"), ("--seed", "0")]:
        assert f[f.index(a) + 1] == b
    assert "--no-gatr_zero_readout" in f


def test_fast_switch():
    for model in ("dit", "i2s", "wignerd"):
        assert "--torch_compile" in flags(model, "roll") and "--torch_compile" not in flags(model, "roll", fast=False)
    assert "--torch_compile" not in flags("gatr_cos", "roll")
    slow = flags("gatr_cos", "roll", fast=False)
    assert {"--no-gatr_dense_linear", "--no-gatr_compile", "--no-backbone_bf16"} <= set(slow)
    assert not {"--no-gatr_dense_linear", "--no-gatr_compile", "--no-backbone_bf16"} & set(flags("gatr_cos", "roll"))
    assert flags("dit", "roll", seed=3)[-1] == "3" or "3" in flags("dit", "roll", seed=3)


@pytest.mark.parametrize("kind,accel", [("canary", "t4x2"), ("timing", "l4x4"), ("smoke", "t4x2"), ("train", "l4x4"),
                                         ("eval", "t4x2")])
def test_kernel_generator_writes_a_private_offline_kernel(tmp_path, kind, accel):
    import make_sym_kernel

    out = make_sym_kernel.main(["--kind", kind, "--model", "dit", "--arm", "roll", "--owner", "someone",
                                "--accel", accel, "--out", str(tmp_path), "--code", "stub"])
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert out == tmp_path and meta["is_private"] is True and meta["enable_internet"] is False and meta["enable_gpu"]
    assert meta["id"].startswith("someone/") and len(meta["id"].split("/")[1]) <= 50
    assert meta["docker_image"].endswith("37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461")
    assert meta["machine_shape"] == {"t4x2": "NvidiaTeslaT4", "l4x4": "NvidiaL4"}[accel]
    assert (meta["competition_sources"] == ["gemma-4-developer-agent"]) == (accel == "l4x4")
    assert {"syfry5suvzovvakmuj/ga-research-offline-deps", "syfry5suvzovvakmuj/pascal3d-synth-pack",
            "syfry5suvzovvakmuj/pascal3d", "someone/ga-research-offline-deps-native-bottom2"} == set(meta["dataset_sources"])
    nb = json.loads((tmp_path / meta["code_file"]).read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    compile(src, "kernel", "exec")                                   # every cell is valid Python
    assert "by_project" in src                                       # one wheel per project: two datasets ship gatr / einops
    assert "torch.cuda.is_available()" in src and "WANDB_MODE" in src
    if kind in ("smoke", "train"):
        assert "psym10_dit_roll_s0" in src and "--pascal_sym" in src and "PACKED_MMAP" in src
        # A smoke run must never be mistaken for the real one by the report: its files carry another name.
        assert ("'psym10_dit_roll_s0_smoke'" in src) == (kind == "smoke")
    if kind == "eval":
        assert "--sym_eval_only" in src and meta["kernel_sources"] == ["someone/psym10-dit-roll-s0"]
    if kind == "canary":
        assert "real_train.idx.npy" in src and "resnet50" in src


def test_aperture_variant_has_its_own_names_and_flag():
    assert run_name("dit", "roll", 0, aperture="disc") == "psym10d_dit_roll_s0"
    assert run_name("dit", "roll", 0, aperture="none") == "psym10_dit_roll_s0"
    disc, plain = flags("dit", "roll", aperture="disc"), flags("dit", "roll")
    assert disc[disc.index("--pascal_aperture") + 1] == "disc" and "--pascal_aperture" not in plain
    assert parse_args(["--path_to_datasets=/tmp", *disc]).data.pascal_aperture == "disc"
    with pytest.raises(KeyError):
        flags("dit", "roll", aperture="square")


def test_kernel_of_the_aperture_variant(tmp_path):
    import make_sym_kernel

    make_sym_kernel.main(["--kind", "train", "--model", "i2s", "--arm", "upright", "--aperture", "disc", "--owner", "someone",
                          "--accel", "l4x4", "--out", str(tmp_path), "--code", "stub"])
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["id"] == "someone/psym10d-i2s-upright-s0"
    src = (tmp_path / meta["code_file"]).read_text()
    assert "psym10d_i2s_upright_s0" in src and "--pascal_aperture" in src


def test_models_with_an_unused_parameter_tell_ddp():
    """Upstream Image2Sphere never uses net.feature_sphere.bias (i2s_real and wignerd share the trunk); DDP stops at
    the second step unless it is told to look for parameters without a gradient."""
    for model in MODELS:
        cfg = parse_args(["--path_to_datasets=/tmp", *flags(model, "roll")])
        assert cfg.distributed.ddp_find_unused == (model in ("i2s", "wignerd")), model


def test_universal_pair_is_opt_in_and_size_matched_in_flags():
    """reports/universal_gatr_plan.md 2.2: not among the study's MODELS; same tokens, schedule and s for both."""
    from sym_recipes import UNIVERSAL

    assert UNIVERSAL == ("gatr_u", "dit_geobias_u") and not set(UNIVERSAL) & set(MODELS)
    cfgs = {m: parse_args(["--path_to_datasets=/tmp", *flags(m, "roll", aperture="disc")]) for m in UNIVERSAL}
    for m, cfg in cfgs.items():
        assert cfg.model.name == "clifford_flow" and cfg.flow.cond_tokens == "spherecloud"
        assert (cfg.flow.dircloud_nside, cfg.flow.dircloud_grid, cfg.flow.dircloud_scalars) == (8, 14, 64)
        assert cfg.train.lr_schedule == "step" and cfg.train.lr_step_epochs == 30 and cfg.train.n_epochs == 40
        assert cfg.data.pascal_roll == "uniform" and cfg.data.pascal_aperture == "disc" and cfg.features.ddp
        banned = ("axis_scalars", "pose_lmax", "harmonic", "native_stf", "label_turn")
        assert not [f for f in flags(m, "roll") if any(b in f for b in banned)]
    g, d = cfgs["gatr_u"].flow, cfgs["dit_geobias_u"].flow
    assert (g.vector_field, g.gatr_mv_channels, g.gatr_s_channels, g.gatr_heads) == ("gatr", 8, 32, 8)
    assert (g.gatr_attention, g.gatr_cos_scale, g.gatr_cos_max, g.pin_pose_encoding) == ("cosdir", 30.0, 100.0, "frame_both")
    assert (d.vector_field, d.dit_dim, d.dit_heads, d.dit_blocks, d.dit_mlp_ratio) == ("dit_geobias", 21, 8, 4, 4.0)
    assert d.dit_geobias_scale == g.gatr_cos_scale and d.pin_pose_encoding == "frame"
    # the study's own recipes keep the cosine decay
    assert parse_args(["--path_to_datasets=/tmp", *flags("gatr_cos", "roll")]).train.lr_schedule == "cosine"


def test_kernel_tag_names_a_variant(tmp_path):
    import make_sym_kernel

    make_sym_kernel.main(["--kind", "train", "--model", "gatr_u", "--arm", "roll", "--aperture", "disc", "--owner",
                          "someone", "--accel", "t4x2", "--out", str(tmp_path), "--code", "stub", "--tag", "s120",
                          "--extra=--gatr_cos_scale 120 --gatr_cos_max 1000"])
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["id"] == "someone/psym10d-gatr-u-roll-s0-s120" and len(meta["id"].split("/")[1]) <= 50
    src = (tmp_path / meta["code_file"]).read_text()
    assert "psym10d_gatr_u_roll_s0_s120" in src and "'--gatr_cos_scale', '120', '--gatr_cos_max', '1000']" in src
