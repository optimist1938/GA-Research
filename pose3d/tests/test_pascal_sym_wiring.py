"""--pascal_sym: the flags reach the datasets and the loaders of the symmetrised PASCAL3D+ study."""
import numpy as np
import pytest

pytest.importorskip("image2sphere")
pytest.importorskip("cv2")

from pose3d.config import parse_args  # noqa: E402
from pose3d.datasets import create_dataloaders, pascal_sym  # noqa: E402
from pose3d.datasets.pascal_sym import sym_datasets, sym_final_loaders  # noqa: E402
from tests.test_pascal_sym_data import MINI, make_mini_pack  # noqa: E402


@pytest.fixture(autouse=True)
def _no_val_pack_from_the_environment(monkeypatch):
    monkeypatch.delenv("POSE3D_SYM_VAL_PACK", raising=False)
    monkeypatch.delenv("POSE3D_SYM_EVAL_LIMIT", raising=False)


def _cfg(tmp_path, *extra, n=20):
    return parse_args([f"--path_to_datasets={MINI}", "--pascal_sym", "--pascal_roll", "uniform",
                       "--pascal_views_per_epoch", "6", f"--synth_pack_dir={make_mini_pack(tmp_path, n)}",
                       "--no-use_warp", "--no-use_synth", "--no-ddp", "--num_workers", "0", *extra])


def test_defaults_leave_pascal_alone():
    cfg = parse_args(["--path_to_datasets=/tmp"])
    assert not cfg.data.pascal_sym and cfg.data.pascal_roll == "none" and cfg.data.pascal_aperture == "none"
    assert cfg.data.pascal_train_fraction == 0.1 and cfg.data.pascal_views_per_epoch == 22500
    assert cfg.data.pascal_split_seed == 0


def test_sym_datasets_follow_the_flags(tmp_path):
    cfg = _cfg(tmp_path)
    train, monitor = sym_datasets(cfg)
    assert len(train) == 6 and len(monitor) == 2 and train.roll and monitor.roll
    assert not train.aperture and not monitor.aperture
    finals = sym_final_loaders(cfg)
    assert set(finals) == {"upright", "roll"} and len(finals["roll"].dataset) == 40 - len(train.indices) + 2
    assert len(finals["upright"].dataset) == len(finals["roll"].dataset)
    batch = next(iter(finals["roll"]))
    assert {"img", "rot", "cls", "part", "theta", "oob", "aperture"} <= set(batch)
    assert float(next(iter(finals["upright"]))["theta"].abs().max()) == 0.0 and float(batch["theta"].abs().max()) > 0.0


def test_upright_arm_and_aperture(tmp_path):
    train, monitor = sym_datasets(_cfg(tmp_path, "--pascal_roll", "none", "--pascal_aperture", "disc"))
    assert not train.roll and not monitor.roll and train.aperture and monitor.aperture
    finals = sym_final_loaders(_cfg(tmp_path, "--pascal_roll", "none", "--pascal_aperture", "disc"))
    assert float(next(iter(finals["roll"]))["aperture"].min()) < 1.0      # the final sets carry the aperture too


def test_train_and_heldout_do_not_overlap(tmp_path):
    cfg = _cfg(tmp_path)
    train, _ = sym_datasets(cfg)
    final = sym_final_loaders(cfg)["upright"].dataset
    assert len(np.intersect1d(train.indices, final.heldout)) == 0
    assert len(train.indices) + len(final.heldout) == 40


def test_create_dataloaders_uses_the_sym_datasets(tmp_path):
    cfg = _cfg(tmp_path, "--batch_size", "2")
    train_loader, val_loader = create_dataloaders(cfg)
    assert isinstance(train_loader.dataset, pascal_sym.PascalSymTrain) and len(train_loader.dataset) == 6
    assert isinstance(val_loader.dataset, pascal_sym.PascalSymVal) and len(val_loader.dataset) == 2
    assert next(iter(train_loader))["img"].shape == (2, 3, 224, 224)


def test_pascal_sym_rejects_warp_and_synth():
    with pytest.raises(ValueError):
        sym_datasets(parse_args(["--path_to_datasets=/tmp", "--pascal_sym"]))     # use_warp / use_synth are on by default


def test_pascal_sym_needs_the_pack():
    with pytest.raises(ValueError, match="synth_pack_dir"):
        sym_datasets(parse_args(["--path_to_datasets=/tmp", "--pascal_sym", "--no-use_warp", "--no-use_synth"]))


def test_a_split_that_differs_from_the_committed_one_is_an_error(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(pascal_sym, "load_split", lambda: (np.array([0, 1, 2, 3]), 40))   # same pack length, other images
    with pytest.raises(RuntimeError, match="split"):
        sym_datasets(cfg)
    monkeypatch.setattr(pascal_sym, "load_split", lambda: (np.array([0, 1, 2, 3]), 41))   # another pack: not comparable
    sym_datasets(cfg)


def test_eval_limit_keeps_the_head_of_each_part(tmp_path, monkeypatch):
    monkeypatch.setenv("POSE3D_SYM_EVAL_LIMIT", "1")
    ds = sym_final_loaders(_cfg(tmp_path))["roll"].dataset
    assert len(ds) == 2 and [int(ds[i]["part"]) for i in range(2)] == [0, 1]


def test_final_loaders_are_sharded_under_ddp(tmp_path):
    cfg = _cfg(tmp_path)
    whole = len(sym_final_loaders(cfg)["roll"].dataset)
    cfg.world_size, sizes = 3, []
    for rank in range(3):
        cfg.rank = rank
        sizes.append(len(sym_final_loaders(cfg)["roll"].dataset))
    assert sum(sizes) == whole and max(sizes) - min(sizes) <= 1


def test_the_validation_photographs_are_packed_once(tmp_path, monkeypatch):
    calls = []
    real_pack_val = pascal_sym.pack_val
    monkeypatch.setattr(pascal_sym, "pack_val", lambda root, out: calls.append(root) or real_pack_val(root, out))
    cfg = _cfg(tmp_path)
    sym_datasets(cfg)
    sym_final_loaders(cfg)
    assert calls == [MINI]                                                  # one pack for the monitor and both final sets


def test_no_ram_cache_is_built_for_the_sym_run(tmp_path):
    from pose3d.datasets.pascal import prepare_ram_cache

    assert prepare_ram_cache(_cfg(tmp_path)) is None


def test_the_ddp_launcher_packs_the_validation_set_for_its_ranks(tmp_path, monkeypatch):
    import os

    import torch

    from pose3d.engine import distributed

    cfg = parse_args([f"--path_to_datasets={MINI}", "--pascal_sym", f"--synth_pack_dir={make_mini_pack(tmp_path, 2)}",
                      "--no-use_warp", "--no-use_synth", "--ddp"])
    launched = []
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(distributed, "launched_by_torchrun", lambda: False)
    monkeypatch.setattr(os, "execv", lambda exe, cmd: launched.append(cmd))
    distributed.maybe_relaunch(cfg, ["--pascal_sym"])
    assert len(launched) == 1
    packed = os.environ["POSE3D_SYM_VAL_PACK"]                              # inherited by the ranks torchrun starts
    assert len(np.load(os.path.join(packed, "real", "pascal_val.idx.npy"))) == 2
