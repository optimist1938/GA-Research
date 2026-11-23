"""The 10 % split and the train / held-out validation datasets of the symmetrised PASCAL3D+ study."""
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

pytest.importorskip("image2sphere")
pytest.importorskip("cv2")

import image2sphere.pascal_dataset as upstream  # noqa: E402

from pose3d.datasets.pascal_sym import (  # noqa: E402
    PACK_DTYPE, PascalSymTrain, PascalSymVal, load_split, pack_val, roll_matrix, split_indices, write_pack,
)

HERE = Path(__file__).parent
MINI = str(HERE / "data" / "pascal3d_mini")


def make_mini_pack(tmp_path, n):
    """A real pack made of n copies of the two fixture photos (2 n entries: aeroplane, car, aeroplane, ...)."""
    real = upstream.Pascal3DReal(MINI, train=False, use_warp=False)
    out = tmp_path / f"pack{n}"
    write_pack(list(zip(real.img_paths, real.annot_paths)) * n, str(out), "real_train")
    return str(out)


def test_pack_layout_is_the_real_packs(tmp_path):
    idx = np.load(f"{make_mini_pack(tmp_path, 2)}/real/real_train.idx.npy")
    assert idx.dtype == PACK_DTYPE and len(idx) == 4 and idx["cls"].tolist() == [0, 5, 0, 5]
    assert idx["w"].tolist() == [500] * 4 and idx["h"].tolist() == [375] * 4
    index = Path("data_cache/real_train.idx.npy")
    if index.exists():
        assert np.load(index).dtype == PACK_DTYPE                 # the Kaggle pack's own index (canary)


def test_split_is_a_stratified_partition():
    classes = np.repeat(np.arange(12), [5, 40, 77, 100, 250, 13, 9, 1000, 31, 64, 128, 3])
    tr, ho = split_indices(classes, 0.1, 0)
    assert len(np.intersect1d(tr, ho)) == 0 and np.array_equal(np.sort(np.concatenate([tr, ho])), np.arange(len(classes)))
    assert np.array_equal(tr, np.sort(tr)) and np.array_equal(ho, np.sort(ho))
    counts = np.bincount(classes[tr], minlength=12)
    assert counts.tolist() == [1, 4, 8, 10, 25, 1, 1, 100, 3, 6, 13, 1]
    assert np.array_equal(tr, split_indices(classes, 0.1, 0)[0])            # deterministic
    assert not np.array_equal(tr, split_indices(classes, 0.1, 1)[0])


def test_split_of_shuffled_labels_keeps_every_class():
    classes = np.random.default_rng(3).permutation(np.repeat(np.arange(12), [5, 40, 77, 100, 250, 13, 9, 1000, 31, 64, 128, 3]))
    tr, _ = split_indices(classes, 0.1, 0)
    assert set(classes[tr]) == set(range(12))


def test_train_views_and_roll(tmp_path):
    pack = make_mini_pack(tmp_path, 4)
    ds = PascalSymTrain(pack, np.array([0, 3, 5]), roll=True, views_per_epoch=10)
    assert len(ds) == 10 and ds[0]["img"].shape == (3, 224, 224) and ds[0]["cls"].shape == (1,)
    assert ds[0]["img"].dtype == torch.float32 and ds[0]["rot"].dtype == torch.float32 and ds[0]["cls"].dtype == torch.long
    assert ds.roll and np.array_equal(ds.indices, [0, 3, 5])
    assert not torch.allclose(ds[0]["rot"], ds[3]["rot"])                  # the same photo, another angle
    assert [int(ds[i]["cls"]) for i in range(3)] == [0, 5, 5]              # view i shows photo indices[i % 3]
    up = PascalSymTrain(pack, np.array([0, 3, 5]), roll=False, views_per_epoch=10)
    assert torch.allclose(up[0]["rot"], up[3]["rot"]) and torch.allclose(up[0]["img"], up[3]["img"])
    # A rolled view is the upright view of the same photo turned about the optical axis.
    rel = ds[0]["rot"].numpy() @ up[0]["rot"].numpy().T
    theta = np.arctan2(rel[0, 1], rel[0, 0])
    assert np.allclose(rel, roll_matrix(theta), atol=1e-5)


def test_workers_draw_different_angles(tmp_path):
    ds = PascalSymTrain(make_mini_pack(tmp_path, 4), np.array([0]), roll=True, views_per_epoch=8)
    rots = torch.cat([b["rot"] for b in DataLoader(ds, batch_size=2, num_workers=2)])
    assert len({tuple(r.flatten().round(decimals=4).tolist()) for r in rots}) == 8


def test_roll_angles_cover_the_circle(tmp_path):
    torch.manual_seed(0)
    ds = PascalSymTrain(make_mini_pack(tmp_path, 1), np.array([0]), roll=True, views_per_epoch=400)
    up = PascalSymTrain(make_mini_pack(tmp_path, 1), np.array([0]), roll=False, views_per_epoch=1)[0]["rot"].numpy()
    angles = []
    for i in range(400):
        rel = ds[i]["rot"].numpy() @ up.T
        angles.append(np.arctan2(rel[0, 1], rel[0, 0]) % (2 * np.pi))
    hist = np.histogram(angles, bins=8, range=(0, 2 * np.pi))[0]
    assert hist.min() >= 25                                                 # uniform: 50 per bin on average


def test_val_parts_and_fixed_angles(tmp_path):
    kw = dict(pack_dir=make_mini_pack(tmp_path, 4), heldout=np.array([1, 2, 4]), pascal_root=MINI)
    v = PascalSymVal(**kw, roll=True)
    assert len(v) == 3 + 2 and [int(v[i]["part"]) for i in range(5)] == [0, 0, 0, 1, 1]
    assert [int(v[i]["cls"]) for i in range(5)] == [5, 0, 0, 0, 5]
    assert torch.equal(v[1]["img"], PascalSymVal(**kw, roll=True)[1]["img"])   # the angle is fixed per image
    u = PascalSymVal(**kw, roll=False)
    assert all(float(u[i]["theta"]) == 0.0 for i in range(5)) and float(v[0]["theta"]) != 0.0
    assert u[0]["oob"].dtype == torch.bool and u[0]["theta"].dtype == torch.float32 and v.roll and not u.roll
    assert [int(v[i]["src"]) for i in range(5)] == [1, 2, 4, 0, 1]         # the photo's index in its source
    thetas = [float(v[i]["theta"]) for i in range(5)]
    assert len(set(thetas)) == 5 and all(0 <= t < 2 * np.pi for t in thetas)
    assert float(PascalSymVal(**kw, roll=True, angle_seed=1)[0]["theta"]) != thetas[0]
    for i in range(5):                                                      # label = Rz(theta) x the upright label
        assert np.allclose(v[i]["rot"].numpy() @ u[i]["rot"].numpy().T, roll_matrix(thetas[i]), atol=1e-5)


def test_val_part_b_alone_and_from_a_val_pack(tmp_path):
    b = PascalSymVal(None, None, MINI, roll=True)
    assert len(b) == 2 and [int(b[i]["part"]) for i in range(2)] == [1, 1]
    packed = pack_val(MINI, str(tmp_path / "valpack"))
    p = PascalSymVal(None, None, packed, roll=True)
    assert len(p) == 2
    for i in range(2):
        assert torch.equal(p[i]["img"], b[i]["img"]) and torch.equal(p[i]["rot"], b[i]["rot"])
        assert int(p[i]["cls"]) == int(b[i]["cls"]) and float(p[i]["theta"]) == float(b[i]["theta"])
    # Part B upright is Image2Sphere's validation label.
    real = upstream.Pascal3DReal(MINI, train=False, use_warp=False)
    u = PascalSymVal(None, None, packed, roll=False)
    assert all(np.allclose(u[i]["rot"].numpy(), real[i]["rot"].numpy(), atol=1e-5) for i in range(2))


def test_val_batches_collate(tmp_path):
    v = PascalSymVal(make_mini_pack(tmp_path, 2), np.array([0, 1, 2]), MINI, roll=True)
    batch = next(iter(DataLoader(v, batch_size=5)))
    assert batch["img"].shape == (5, 3, 224, 224) and batch["part"].tolist() == [0, 0, 0, 1, 1]
    assert batch["oob"].dtype == torch.bool and batch["theta"].shape == (5,) and batch["cls"].shape == (5, 1)


def test_committed_split_matches_the_function():
    index = HERE.parent / "data_cache" / "real_train.idx.npy"
    if not index.exists():
        pytest.skip("pack index not downloaded")
    classes = np.load(index)["cls"]
    tr, ho = split_indices(classes, 0.1, 0)
    saved_train, n_total = load_split()
    assert np.array_equal(tr, saved_train) and n_total == len(classes) == 18371
    assert set(classes[tr].tolist()) == set(range(12)) and len(tr) == 1837 and len(ho) == 16534


def test_datasets_with_the_disc_aperture(tmp_path):
    pack = make_mini_pack(tmp_path, 2)
    plain = PascalSymVal(pack, np.array([0, 1]), MINI, roll=True)
    masked = PascalSymVal(pack, np.array([0, 1]), MINI, roll=True, aperture=True)
    assert all(float(plain[i]["aperture"]) == 1.0 for i in range(4))
    yy, xx = np.mgrid[:224, :224]
    dist = torch.from_numpy(np.hypot(xx - 112, yy - 112))
    for i in range(4):
        a = float(masked[i]["aperture"])
        assert 0.0 < a <= 1.0 and torch.all(masked[i]["img"][:, dist > 112 * a] == 0)
        assert torch.equal(masked[i]["rot"], plain[i]["rot"])
    assert float(masked[0]["aperture"]) < 1.0                              # the aeroplane fills its photograph
    train = PascalSymTrain(pack, np.array([0]), roll=True, views_per_epoch=2, aperture=True)
    assert torch.all(train[0]["img"][:, dist > 112 * float(masked[0]["aperture"])] == 0)
