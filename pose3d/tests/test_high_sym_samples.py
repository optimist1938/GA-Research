"""The sample table of the high-symmetry PASCAL3D+ dataset (one row per annotated object) and its Kaggle kernels."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from pose3d.datasets import pascal_sym as ps
from pose3d.tools.high_sym import samples as hs

MINI = str(Path(__file__).parent / "data" / "pascal3d_mini")
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))


@pytest.fixture(scope="module")
def pairs():
    return list(zip(*ps.val_paths(MINI)))


def test_read_annotation_returns_the_cad_index(pairs):
    assert [ps.read_annotation(annot)["cad"] for _, annot in pairs] == [7, 3]     # aeroplane/07.off, car/03.off


def test_roll_label_equals_roll_crop_label(pairs):
    for img_path, annot_path in pairs:
        s = ps.read_sample(img_path, annot_path)
        args = (s["img"].shape[:2], s["bbox"], s["principal_point"], s["angle"], s["cam"], s["distance"])
        for theta in (0.0, 0.7):
            label = ps.roll_label(*args, theta)
            assert label.dtype == torch.float32 and torch.equal(label, ps.roll_crop(s["img"], *args, theta)[1])


def test_sample_table_rows_match_the_annotations(pairs):
    table = hs.sample_table(pairs, split=1)
    assert table.dtype == hs.SAMPLE_DTYPE and len(table) == 2
    for row, (img_path, annot_path) in zip(table, pairs):
        a = ps.read_annotation(annot_path)
        with Image.open(img_path) as im:
            assert (int(row["w"]), int(row["h"])) == im.size
        assert row["split"] == 1 and row["cls"] == a["cls"] and row["cad"] == a["cad"]
        assert np.array_equal(row["bbox"], a["bbox"]) and row["dist"] == a["distance"] and row["px"] == a["principal_point"][0]
        assert [row["az"], row["el"], row["th"]] == a["angle"].tolist()
        assert [row["focal"], row["viewport"]] == a["cam"].tolist()
        assert row["name"].decode() == Path(img_path).name


def test_orig_rotation_is_the_upright_label(pairs):
    table = hs.sample_table(pairs, split=1)
    for row, (img_path, annot_path) in zip(table, pairs):
        s = ps.read_sample(img_path, annot_path)
        want = ps.roll_crop(s["img"], s["img"].shape[:2], s["bbox"], s["principal_point"], s["angle"], s["cam"],
                            s["distance"], 0.0)[1].numpy()
        got = hs.orig_rotation(row)
        assert got.dtype == np.float32 and got.shape == (3, 3) and np.array_equal(got, want)
        assert np.allclose(got @ got.T, np.eye(3), atol=1e-5) and np.isclose(np.linalg.det(got), 1, atol=1e-5)


def test_train_paths_ask_for_the_training_lists(monkeypatch):
    seen = []
    monkeypatch.setattr(ps._p, "get_image_annotation_paths",
                        lambda directory, mode: seen.append((directory, mode)) or (["a.jpg"], ["a.mat"]))
    assert hs.train_paths("/data") == (["a.jpg"], ["a.mat"])
    assert seen == [("/data/PASCAL3D+_release1.1", "train")]


def test_command_line_writes_train_then_val(tmp_path, monkeypatch, pairs):
    monkeypatch.setattr(hs, "train_paths", lambda root: tuple(map(list, zip(*pairs[:1]))))   # one "training" object
    out = tmp_path / "hs_samples.npy"
    hs.main(["--pascal", MINI, "--out", str(out)])
    table = np.load(out)
    assert table.dtype == hs.SAMPLE_DTYPE and table["split"].tolist() == [0, 1, 1]
    assert table["name"][0] == table["name"][1]


def _generate(tmp_path, *extra):
    import make_highsym_kernel as mk

    out = mk.main(["--owner", "someone", "--out", str(tmp_path / "k"), "--code", "stub", *extra])
    meta = json.loads((out / "kernel-metadata.json").read_text())
    nb = json.loads((out / meta["code_file"]).read_text())
    return meta, "".join("".join(c["source"]) for c in nb["cells"])


def test_samples_kernel_is_private_cpu_offline(tmp_path):
    meta, source = _generate(tmp_path, "--kind", "samples")
    assert meta["id"] == "someone/hs-pascal3d-samples" and meta["is_private"] is True
    assert meta["enable_gpu"] is False and meta["enable_internet"] is False and "machine_shape" not in meta
    assert "syfry5suvzovvakmuj/pascal3d" in meta["dataset_sources"]
    assert "pose3d.tools.high_sym.samples" in source and "hs_samples.npy" in source
    assert "torch.cuda.is_available()" not in source
    compile(source, "kernel", "exec")


def test_canary_kernel_mounts_the_dataset(tmp_path):
    meta, source = _generate(tmp_path, "--kind", "canary", "--dataset", "someone/high-symmetry-pascal3d")
    assert meta["id"] == "someone/hs-pascal3d-canary" and meta["is_private"] is True and meta["enable_gpu"] is False
    assert meta["dataset_sources"] == ["someone/high-symmetry-pascal3d"]
    assert "HighSymPascal" in source and "HS_CANARY OK" in source and "SHA256.txt" in source
    compile(source, "kernel", "exec")


def test_canary_needs_a_dataset(tmp_path):
    with pytest.raises(SystemExit):
        _generate(tmp_path, "--kind", "canary")


def test_needed_lists_each_model_once():
    import fetch_highsym_cad as fc

    table = np.zeros(5, dtype=hs.SAMPLE_DTYPE)
    table["cls"], table["cad"] = [5, 0, 5, 5, 0], [3, 7, 1, 3, 7]
    assert fc.needed(table) == [("aeroplane", 7), ("car", 1), ("car", 3)]
    assert fc.remote_path("car", 3) == "PASCAL3D+_release1.1/CAD/car/03.off"
