"""--highsym_preload gpu: the whole dataset on the device, batches equal to the DataLoader's."""
import numpy as np
import pytest
import torch

from pose3d.config import parse_args

pytest.importorskip("open3d")                     # the mini dataset is built by the renderer

from pose3d.datasets import highsym_gpu
from pose3d.datasets.pascal import create_dataloaders
from test_high_sym_build import cad, flags, make_samples  # noqa: F401  (cad is a fixture)
from test_high_sym_dataset import root  # noqa: F401  (a fixture)


def _both(root, *extra):
    flags = ["--path_to_datasets=/tmp", "--dataset", "pascal_highsym", f"--highsym_dir={root}", "--no-ddp",
             "--num_workers", "0", "--batch_size", "4", *extra]
    return parse_args(flags), parse_args([*flags, "--highsym_preload", "gpu"])


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert set(x) == set(y)
        assert all(torch.equal(x[k], y[k]) and x[k].dtype == y[k].dtype for k in x)


def test_batches_and_rng_use_match_the_dataloader(root, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("POSE3D_PRELOAD_DIR", str(tmp_path / "pre"))
    plain, fast = _both(root)
    for which in (0, 1):                                   # train (shuffled), val (in order)
        torch.manual_seed(5); a = list(create_dataloaders(plain)[which]); ra = torch.rand(3)
        torch.manual_seed(5); b = list(create_dataloaders(fast)[which]); rb = torch.rand(3)
        assert torch.equal(ra, rb)
        _same(a, b)


def test_second_epoch_reshuffles_like_the_dataloader(root, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("POSE3D_PRELOAD_DIR", str(tmp_path / "pre"))
    plain, fast = _both(root)
    runs = []
    for cfg in (plain, fast):
        torch.manual_seed(3)
        loader = create_dataloaders(cfg)[0]
        runs.append((list(loader), list(loader)))
    _same(runs[0][0], runs[1][0])
    _same(runs[0][1], runs[1][1])
    assert not torch.equal(runs[1][0][0]["src"], runs[1][1][0]["src"]) or not torch.equal(
        runs[1][0][0]["view"], runs[1][1][0]["view"])


def test_ddp_sampler_and_shards(root, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("POSE3D_PRELOAD_DIR", str(tmp_path / "pre"))
    seen = []
    for rank in (0, 1):
        plain, fast = _both(root)
        for cfg in (plain, fast):
            cfg.world_size, cfg.rank = 2, rank
            cfg.train.batch_size = 8
        (pt, pv), (ft, fv) = create_dataloaders(plain), create_dataloaders(fast)
        _same(list(pt), list(ft))
        pt.sampler.set_epoch(1); ft.sampler.set_epoch(1)
        a, b = list(pt), list(ft)
        _same(a, b)
        _same(list(pv), list(fv))
        seen += [(int(v), int(s), int(w)) for x in fv for v, s, w in zip(x["variant"], x["src"], x["view"])]
    assert len(seen) == 10 and len(set(seen)) == 10


def test_prepare_writes_uint8_once(root, tmp_path, monkeypatch):  # noqa: F811
    _, fast = _both(root, f"--highsym_preload_dir={tmp_path / 'pre'}")
    out = highsym_gpu.prepare(fast)
    arr = np.load(f"{out}/train.u8.npy")
    assert arr.dtype == np.uint8 and arr.shape == (20, 224, 224)
    assert np.load(f"{out}/val.u8.npy").shape == (10, 224, 224)
    assert set(highsym_gpu.FIELDS) <= set(np.load(f"{out}/train.npz"))

    def boom(*a, **k):
        raise AssertionError("decoded again")
    monkeypatch.setattr("cv2.imdecode", boom)
    assert highsym_gpu.prepare(fast) == out


def test_bench_eval_images_applies_to_the_preloaded_validation_set(root, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("POSE3D_PRELOAD_DIR", str(tmp_path / "pre"))
    _, fast = _both(root, "--bench_eval_images", "1")
    _, val = create_dataloaders(fast)
    assert sum(len(b["img"]) for b in val) == 2
    assert len(val) == 1


def test_lut_is_the_readers_division():
    lut = highsym_gpu._lut(torch.device("cpu"))
    assert torch.equal(lut, torch.from_numpy(np.arange(256).astype(np.float32) / 255))
    grey = np.arange(256, dtype=np.uint8).reshape(1, 16, 16)
    assert np.array_equal(lut[torch.from_numpy(grey).long()].numpy(), grey.astype(np.float32) / 255)


def test_persistent_workers_draw_once(root, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("POSE3D_PRELOAD_DIR", str(tmp_path / "pre"))
    plain, fast = _both(root, "--num_workers", "1")
    runs = []
    for cfg in (plain, fast):
        torch.manual_seed(4)
        loader = create_dataloaders(cfg)[0]
        epochs = [list(loader), list(loader)]
        runs.append((epochs, torch.get_rng_state()))
    _same(runs[0][0][0], runs[1][0][0])
    _same(runs[0][0][1], runs[1][0][1])
    assert torch.equal(runs[0][1], runs[1][1])


def test_stale_directory_is_rebuilt_or_refused(root, tmp_path):  # noqa: F811
    """A DDP rank only loads what the parent prepared and refuses a stale split; a single process prepares the
    directory itself, so it rebuilds it."""
    pre = f"--highsym_preload_dir={tmp_path / 'pre'}"
    _, small = _both(root, pre, "--bench_eval_images", "1")
    _, full = _both(root, pre)
    out = highsym_gpu.prepare(small)
    assert np.load(f"{out}/val.u8.npy").shape[0] == 2
    full.world_size, full.rank = 2, 0
    with pytest.raises(ValueError, match="does not hold"):
        highsym_gpu.loaders(full)
    assert np.load(f"{out}/val.u8.npy").shape[0] == 2
    full.world_size = 1
    _, val = highsym_gpu.loaders(full)
    assert np.load(f"{out}/val.u8.npy").shape[0] == 10
    assert sum(len(b["img"]) for b in val) == 10


def test_an_explicit_empty_directory_is_prepared_in_a_single_process(root, tmp_path):  # noqa: F811
    """--highsym_preload_dir is read from and written to: on one GPU nobody else prepares it."""
    pre = tmp_path / "pre"
    pre.mkdir()
    _, fast = _both(root, f"--highsym_preload_dir={pre}")
    train, val = create_dataloaders(fast)
    assert [sum(len(b["img"]) for b in loader) for loader in (train, val)] == [20, 10]
    assert (pre / "train.u8.npy").exists() and (pre / "val.u8.npy").exists()


def test_default_directory_falls_back_when_shm_is_small(root, monkeypatch):  # noqa: F811
    _, fast = _both(root)
    monkeypatch.delenv("POSE3D_PRELOAD_DIR", raising=False)
    for free in (1 << 40, 1000):
        monkeypatch.setattr("shutil.disk_usage", lambda p, free=free: type("U", (), dict(free=free))())
        out = highsym_gpu.preload_dir(fast, 30 * 224 * 224)
        assert out.startswith("/dev/shm/pose3d_highsym_") == (free > 1000)
        assert "pose3d_highsym_" in out
