"""The builder of the high-symmetry PASCAL3D+ dataset: rotations, rows, packing, resuming, checks, metadata."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy import stats

from pose3d.datasets import pascal_sym as ps
from pose3d.tools.high_sym import build as hb
from pose3d.tools.high_sym import samples as hs
from test_high_sym_render import ellipsoid_off

MINI = str(Path(__file__).parent / "data" / "pascal3d_mini")


def make_samples(n_train=4, n_val=2):
    """A table of n_train + n_val objects with the annotation fields of the two fixture photographs:
    aeroplanes use CAD model 1, cars CAD model 2."""
    base = hs.sample_table(zip(*ps.val_paths(MINI)), split=1)
    rows = np.concatenate([base[[i % 2]] for i in range(n_train + n_val)])
    rows["split"] = [0] * n_train + [1] * n_val
    rows["cad"] = np.where(rows["cls"] == 0, 1, 2)
    rows["name"] = [f"photo_{i}.jpg".encode() for i in range(len(rows))]
    return rows


@pytest.fixture
def cad(tmp_path):
    root = tmp_path / "cad_root"
    (root / "CAD" / "aeroplane").mkdir(parents=True)
    (root / "CAD" / "car").mkdir(parents=True)
    Path(ellipsoid_off(tmp_path)).rename(root / "CAD" / "aeroplane" / "01.off")
    Path(ellipsoid_off(tmp_path, axes=(0.4, 1.3, 0.8), name="other.off")).rename(root / "CAD" / "car" / "02.off")
    return str(root)


def flags(samples, chosen=(0, 2)):
    out = np.zeros(len(samples), dtype=bool)
    out[list(chosen)] = True
    return out


def test_view_seed_differs_between_classes_and_views():
    seeds = {hb.view_seed(c, n, k) for c in ("car", "bus") for n in ("a.jpg", "b.jpg") for k in range(4)}
    assert len(seeds) == 16 and all(isinstance(s, int) and 0 <= s < 2 ** 64 for s in seeds)
    assert hb.view_seed("car", "a.jpg", 1) == hb.view_seed("car", "a.jpg", 1)
    assert hb.view_seed("car", "a.jpg/1", 2) != hb.view_seed("car", "a.jpg", 12)


def test_uniform_rotation_is_a_rotation_and_repeatable():
    R = hb.uniform_rotation("car", "a.jpg", 0)
    assert R.dtype == np.float32 and R.shape == (3, 3)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6) and np.isclose(np.linalg.det(R), 1, atol=1e-6)
    assert np.array_equal(R, hb.uniform_rotation("car", "a.jpg", 0))
    assert not np.allclose(R, hb.uniform_rotation("car", "a.jpg", 1))


def test_uniform_rotations_follow_haar():
    rots = np.stack([hb.uniform_rotation("car", f"{i}.jpg", i % 4) for i in range(4000)]).astype(np.float64)
    angle = np.arccos(np.clip((np.trace(rots, axis1=1, axis2=2) - 1) / 2, -1, 1))
    assert stats.kstest(angle, hb.haar_angle_cdf).pvalue > 0.01
    assert np.linalg.norm(rots.mean(axis=0)) < 0.05
    assert stats.kstest(angle, lambda a: a / np.pi).pvalue < 1e-6          # the test can tell Haar from uniform angles


def test_plan_rows_counts_and_order():
    samples = make_samples()
    rows = hb.plan_rows(samples, flags(samples))
    assert rows.dtype == hb.INDEX_DTYPE and len(rows) == 30 and hb.N_UNIFORM == 4
    assert rows["split"].tolist() == [0] * 20 + [1] * 10
    assert rows["src"].tolist() == [i for i in range(4) for _ in range(5)] + [i for i in range(2) for _ in range(5)]
    assert rows["variant"].tolist() == [0, 1, 1, 1, 1] * 6 and rows["view"].tolist() == [0, 0, 1, 2, 3] * 6
    assert rows["train10"].tolist() == [True] * 5 + [False] * 5 + [True] * 5 + [False] * 15
    assert (rows["off"] == 0).all() and (rows["len"] == 0).all()
    for i, sample in enumerate(samples):
        mine = rows[5 * i:5 * i + 5]
        assert (mine["name"] == sample["name"]).all() and (mine["cls"] == sample["cls"]).all()
        assert (mine["cad"] == sample["cad"]).all()
        assert np.array_equal(mine["rot"][0], hs.orig_rotation(sample))
        name, cls = sample["name"].decode(), ps.CLASS_NAMES[sample["cls"]]
        assert all(np.array_equal(mine["rot"][1 + k], hb.uniform_rotation(cls, name, k)) for k in range(4))


def test_same_name_in_two_classes_gets_different_rotations():
    samples = make_samples(2, 0)
    samples["name"] = b"shared.jpg"                                        # one photograph annotated in two classes
    rows = hb.plan_rows(samples, flags(samples, ()))
    assert not np.allclose(rows["rot"][1], rows["rot"][6])


def test_align_reorders_train_and_flags_the_committed_split(monkeypatch):
    samples = make_samples()
    real = np.zeros(4, dtype=ps.PACK_DTYPE)
    order = [2, 0, 3, 1]                                                   # the pack lists the photographs in another order
    real["cls"], real["name"] = samples["cls"][order], samples["name"][order]
    monkeypatch.setattr(ps, "load_split", lambda: (np.array([1, 2]), 4))
    aligned, train10 = hb.align(samples, real)
    assert aligned["name"].tolist() == samples["name"][order + [4, 5]].tolist()
    assert train10.tolist() == [False, True, True, False, False, False]
    with pytest.raises(ValueError, match="photo_0.jpg"):
        hb.align(samples[1:], real)                                        # the pack has an object the table lacks
    monkeypatch.setattr(ps, "load_split", lambda: (np.array([1, 2]), 5))
    with pytest.raises(ValueError, match="split"):
        hb.align(samples, real)                                            # the split was drawn from another pack


def read_dataset(directory):
    index = np.load(Path(directory) / "index.npy")
    blob = (Path(directory) / "images.bin").read_bytes()
    return index, blob


def test_build_writes_decodable_images_and_consistent_offsets(tmp_path, cad):
    pytest.importorskip("open3d")
    samples = make_samples()
    out = hb.build(samples, flags(samples), cad, str(tmp_path / "out"), shard_rows=7)
    index, blob = read_dataset(out)
    assert len(index) == 30 and index["off"][0] == 0 and (index["len"] > 0).all()
    assert np.array_equal(index["off"][1:], np.cumsum(index["len"].astype(np.int64))[:-1])
    assert int(index["off"][-1]) + int(index["len"][-1]) == len(blob)
    planned = hb.plan_rows(samples, flags(samples))
    for field in ("cls", "cad", "split", "train10", "variant", "view", "src", "rot", "name"):
        assert np.array_equal(index[field], planned[field]), field
    for row in index:
        img = cv2.imdecode(np.frombuffer(blob[int(row["off"]):int(row["off"]) + int(row["len"])], np.uint8),
                           cv2.IMREAD_UNCHANGED)
        assert img.shape == (224, 224) and img.dtype == np.uint8 and img.max() > 60


def test_build_resumes_after_an_interruption(tmp_path, cad):
    pytest.importorskip("open3d")
    samples = make_samples()
    whole = hb.build(samples, flags(samples), cad, str(tmp_path / "whole"), shard_rows=7)
    part = hb.build(samples, flags(samples), cad, str(tmp_path / "resumed"), shard_rows=7, limit=10)
    assert len(np.load(Path(part) / "index.npy")) == 10
    (tmp_path / "resumed" / "shards" / "stray.bin.tmp").write_bytes(b"interrupted")      # a shard that never finished
    resumed = hb.build(samples, flags(samples), cad, str(tmp_path / "resumed"), shard_rows=7)
    for name in ("index.npy", "images.bin"):
        assert (Path(resumed) / name).read_bytes() == (Path(whole) / name).read_bytes(), name


def test_build_fails_on_a_missing_model(tmp_path, cad):
    pytest.importorskip("open3d")
    samples = make_samples()
    samples["cad"][3] = 9
    with pytest.raises(RuntimeError, match=r"photo_3\.jpg.*car/09\.off"):
        hb.build(samples, flags(samples), cad, str(tmp_path / "out"))


def rewrite_images(directory, replace):
    """Put other bytes in place of some images (row number -> JPEG bytes) and rebuild the offsets."""
    index, blob = read_dataset(directory)
    parts = [replace.get(i, blob[int(r["off"]):int(r["off"]) + int(r["len"])]) for i, r in enumerate(index)]
    index["len"] = [len(part) for part in parts]
    index["off"] = np.concatenate([[0], np.cumsum(index["len"].astype(np.int64))[:-1]])
    (Path(directory) / "images.bin").write_bytes(b"".join(parts))
    np.save(Path(directory) / "index.npy", index)
    return index, parts


@pytest.fixture
def built(tmp_path, cad):
    pytest.importorskip("open3d")
    samples = make_samples()
    return hb.build(samples, flags(samples), cad, str(tmp_path / "out")), samples, cad


def test_checks_pass_on_a_fresh_build_and_catch_a_corrupted_label(built):
    out, samples, cad = built
    report = hb.checks(out, samples, flags(samples), cad, n_geometry=30)
    assert report["rows"] == 30 and report["geometry_rows"] == 30 and report["vertices_in_mask_min"] >= 0.99
    assert report["render_mean_abs_diff_max"] < 0.8 and report["roll90_mean_abs_diff_max"] < 0.8
    index = np.load(Path(out) / "index.npy")
    index["rot"][5] = index["rot"][5] @ ps.roll_matrix(0.3).astype(np.float32)           # an orig row
    np.save(Path(out) / "index.npy", index)
    with pytest.raises(AssertionError, match="orig labels"):
        hb.checks(out, samples, flags(samples), cad, n_geometry=30)


def test_checks_compare_every_train10_flag_with_the_split(built):
    out, samples, cad = built
    index = np.load(Path(out) / "index.npy")
    index["train10"][0:5], index["train10"][5:10] = False, True      # the same number of objects, other objects
    np.save(Path(out) / "index.npy", index)
    with pytest.raises(AssertionError, match="train10"):
        hb.checks(out, samples, flags(samples), cad, n_geometry=30)
    index["train10"][0:5], index["train10"][5:10] = True, False
    index["train10"][7] = True                                        # one view of an object outside the split
    np.save(Path(out) / "index.npy", index)
    with pytest.raises(AssertionError, match="train10"):
        hb.checks(out, samples, flags(samples), cad, n_geometry=30)


def test_checks_catch_images_exchanged_between_two_views(built):
    out, samples, cad = built
    index, parts = rewrite_images(out, {})
    rewrite_images(out, {21: parts[23], 23: parts[21]})               # two uniform views of one validation object
    with pytest.raises(AssertionError, match=r"(projected vertices|render of its label).*row"):
        hb.checks(out, samples, flags(samples), cad, n_geometry=30)


def test_checks_rerender_every_model_in_both_variants(built):
    """The exact comparison of an image with the render of its label must reach the last model, not only the first
    rows: a picture 5 degrees off its label still covers the projected vertices."""
    from pose3d.tools.high_sym.mesh import read_off
    from pose3d.tools.high_sym.render import Scene

    out, samples, cad = built
    report = hb.checks(out, samples, flags(samples), cad, n_geometry=5)
    assert report["rerendered_rows"] == 4                             # 2 models x (orig, uniform)
    index = np.load(Path(out) / "index.npy")
    car = Scene(*read_off(hb.model_path(cad, 5, 2)))
    first_car_uniform = int(np.flatnonzero((index["cls"] == 5) & (index["variant"] == 1))[0])
    off = ps.roll_matrix(np.deg2rad(5)) @ index["rot"][first_car_uniform].astype(np.float64)
    rewrite_images(out, {first_car_uniform: hb.encode(car.render(off))})
    with pytest.raises(AssertionError, match="render of its label"):
        hb.checks(out, samples, flags(samples), cad, n_geometry=5)


def test_checks_name_every_failing_row(built):
    out, samples, cad = built
    index, parts = rewrite_images(out, {})
    black = hb.encode(np.zeros((224, 224), np.uint8))
    rewrite_images(out, {3: black, 17: black})
    with pytest.raises(AssertionError, match=r"2 rows.*\b3\b.*\b17\b"):
        hb.checks(out, samples, flags(samples), cad, n_geometry=30)


def test_shards_of_other_inputs_are_refused(tmp_path, cad):
    pytest.importorskip("open3d")
    samples = make_samples()
    hb.build(samples, flags(samples), cad, str(tmp_path / "out"), shard_rows=7)
    model = Path(cad) / "CAD" / "car" / "02.off"
    Path(ellipsoid_off(tmp_path, axes=(0.5, 0.5, 1.5), name="changed.off")).rename(model)   # the model was replaced
    with pytest.raises(RuntimeError, match=r"shards.*car/02"):
        hb.build(samples, flags(samples), cad, str(tmp_path / "out"), shard_rows=7)


def test_shards_without_a_signature_are_refused(tmp_path, cad):
    pytest.importorskip("open3d")
    samples = make_samples()
    hb.build(samples, flags(samples), cad, str(tmp_path / "out"), shard_rows=7)
    (tmp_path / "out" / "shards" / "signature.json").unlink()
    with pytest.raises(RuntimeError, match="signature"):
        hb.build(samples, flags(samples), cad, str(tmp_path / "out"), shard_rows=7)


def test_a_shard_whose_rows_changed_is_rendered_again(tmp_path, cad):
    pytest.importorskip("open3d")
    samples = make_samples()
    hb.build(samples, flags(samples), cad, str(tmp_path / "out"), shard_rows=7)
    renamed = samples.copy()
    renamed["name"][1] = b"another.jpg"                               # other seeds for the uniform views of object 1
    again = hb.build(renamed, flags(samples), cad, str(tmp_path / "out"), shard_rows=7)
    fresh = hb.build(renamed, flags(samples), cad, str(tmp_path / "fresh"), shard_rows=7)
    for name in ("index.npy", "images.bin"):
        assert (Path(again) / name).read_bytes() == (Path(fresh) / name).read_bytes(), name


def test_previews_and_finish(tmp_path, cad):
    pytest.importorskip("open3d")
    samples = make_samples()
    out = Path(hb.build(samples, flags(samples), cad, str(tmp_path / "out")))
    hb.previews(str(out))
    sheets = sorted(p.name for p in (out / "preview").iterdir())
    assert sheets == ["aeroplane_orig.jpg", "aeroplane_uniform.jpg", "car_orig.jpg", "car_uniform.jpg"]
    sheet = cv2.imread(str(out / "preview" / "car_uniform.jpg"), cv2.IMREAD_GRAYSCALE)
    assert sheet.shape == (8 * 224, 8 * 224) and sheet[:224, :224].max() > 60 and sheet[-224:, -224:].max() == 0
    hb.finish(str(out), "someone")
    meta = json.loads((out / "dataset-metadata.json").read_text())
    assert meta["title"] == "high-symmetry-PASCAL3D+" and meta["id"] == "someone/high-symmetry-pascal3d"
    assert "isPrivate" not in meta or meta["isPrivate"] is True
    listed = dict(reversed(line.split()) for line in (out / "SHA256.txt").read_text().splitlines())
    assert {"index.npy", "images.bin", "README.md", "preview/car_uniform.jpg"} <= set(listed)
    for name, digest in listed.items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    readme = (out / "README.md").read_text()
    for word in ("index.npy", "images.bin", "uniform", "orig", "train10", "symmetr", "79", "Open3D", "OpenCV"):
        assert word in readme
    assert "bit for bit" not in readme                                # pixels depend on the libraries that drew them
