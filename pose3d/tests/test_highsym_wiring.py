"""Flags of the high-symmetry speed work."""
import pytest

from pose3d.config import parse_args

pytest.importorskip("open3d")                     # the mini dataset is built by the renderer

from pose3d.datasets.highsym import find_root, highsym_datasets
from pose3d.datasets.pascal import create_dataloaders
from test_high_sym_build import cad, flags, make_samples  # noqa: F401  (cad is a fixture)
from test_high_sym_dataset import root  # noqa: F401  (a fixture)


def test_defaults_are_off():
    cfg = parse_args(["--path_to_datasets=/tmp"])
    assert cfg.run.dataset == "pascal" and not cfg.run.epoch_checkpoint
    assert (cfg.run.step_timing, cfg.run.bench_steps, cfg.run.bench_eval_images) == (0, 0, 0)
    assert cfg.run.bench_eval == "all"
    assert cfg.data.highsym_dir is None and cfg.data.highsym_preload == "none" and not cfg.i2s.i2s_freeze_unused
    assert cfg.data.highsym_preload_dir is None


def test_highsym_flags_parse():
    cfg = parse_args(["--path_to_datasets=/tmp", "--dataset", "pascal_highsym", "--highsym_dir", "/x",
                      "--highsym_preload", "gpu", "--step_timing", "10", "--bench_steps", "150",
                      "--bench_eval_images", "128", "--epoch_checkpoint", "--run_name", "r"])
    assert cfg.run.dataset == "pascal_highsym" and cfg.data.highsym_preload == "gpu" and cfg.run.epoch_checkpoint


def test_epoch_checkpoint_needs_a_run_name():
    with pytest.raises(ValueError):
        parse_args(["--path_to_datasets=/tmp", "--epoch_checkpoint"])


def _cfg(root, *extra):
    return parse_args(["--path_to_datasets=/tmp", "--dataset", "pascal_highsym", f"--highsym_dir={root}",
                       "--no-ddp", "--num_workers", "0", "--batch_size", "4", *extra])


def test_sizes_and_variant(root):  # noqa: F811
    train, val = highsym_datasets(_cfg(root))
    assert len(train) == 20 and len(val) == 10
    assert sorted(int(val[i]["variant"]) for i in range(10)) == [0, 0] + [1] * 8


def test_create_dataloaders_reads_highsym(root):  # noqa: F811
    train_loader, val_loader = create_dataloaders(_cfg(root))
    batch = next(iter(train_loader))
    assert batch["img"].shape == (4, 3, 224, 224) and batch["rot"].shape == (4, 3, 3) and batch["cls"].shape == (4, 1)
    assert sum(len(b["img"]) for b in val_loader) == 10


def test_bench_eval_images_keeps_the_first_of_each_variant(root):  # noqa: F811
    _, val = highsym_datasets(_cfg(root, "--bench_eval_images", "1"))
    assert [int(val[i]["variant"]) for i in range(len(val))] == [0, 1]


def test_ddp_shards_cover_the_validation_set_once(root):  # noqa: F811
    seen = []
    for rank in range(3):
        cfg = _cfg(root)
        cfg.world_size, cfg.rank = 3, rank
        cfg.train.batch_size = 6
        _, val_loader = create_dataloaders(cfg)
        seen += [(int(v), int(s), int(w)) for b in val_loader for v, s, w in zip(b["variant"], b["src"], b["view"])]
    assert len(seen) == 10 and len(set(seen)) == 10


def test_find_root(tmp_path, root):  # noqa: F811
    assert find_root(_cfg(root)) == str(root)
    cfg = parse_args(["--path_to_datasets=/tmp", "--dataset", "pascal_highsym"])
    with pytest.raises(FileNotFoundError):
        find_root(cfg, search=str(tmp_path / "empty"))
    found = tmp_path / "kaggle"
    for name in ("a", "b"):
        d = found / name
        d.mkdir(parents=True)
        (d / "index.npy").write_bytes(b"")
        (d / "images.bin").write_bytes(b"")
    with pytest.raises(FileNotFoundError) as err:
        find_root(cfg, search=str(found))
    assert str(found / "a") in str(err.value) and str(found / "b") in str(err.value)
    (found / "b" / "index.npy").unlink()
    assert find_root(cfg, search=str(found)) == str(found / "a")
