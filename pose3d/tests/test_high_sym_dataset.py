"""The reader of the high-symmetry PASCAL3D+ dataset."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("open3d")                     # the datasets read here are built by the renderer

from pose3d.datasets import pascal_sym as ps
from pose3d.datasets.pascal_highsym import HighSymPascal
from pose3d.tools.high_sym import build as hb
from test_high_sym_build import cad, flags, make_samples  # noqa: F401  (cad is a fixture)

MINI = str(Path(__file__).parent / "data" / "pascal3d_mini")


@pytest.fixture
def root(tmp_path, cad):  # noqa: F811
    samples = make_samples()
    return hb.build(samples, flags(samples), cad, str(tmp_path / "out"))


def test_selection_by_split_variant_and_train10(root):
    sizes = {(s, v, t): len(HighSymPascal(root, s, v, t)) for s in ("train", "val") for v in ("orig", "uniform")
             for t in (None, True, False)}
    assert sizes["train", "orig", None] == 4 and sizes["train", "uniform", None] == 16
    assert sizes["train", "orig", True] == 2 and sizes["train", "uniform", True] == 8
    assert sizes["train", "orig", False] == 2 and sizes["train", "uniform", False] == 8
    assert sizes["val", "orig", None] == 2 and sizes["val", "uniform", None] == 8
    assert sizes["val", "uniform", True] == 0 and sizes["val", "uniform", False] == 8
    ds = HighSymPascal(root, "train", "uniform")
    assert ds.num_classes == 12 and ds.class_names == ps.CLASS_NAMES


def test_item_matches_the_index_row(root):
    index = np.load(Path(root) / "index.npy")
    blob = (Path(root) / "images.bin").read_bytes()
    ds = HighSymPascal(root, "train", "uniform", True)
    rows = index[(index["split"] == 0) & (index["variant"] == 1) & index["train10"]]
    for i in range(len(ds)):
        item, row = ds[i], rows[i]
        assert torch.equal(item["rot"], torch.from_numpy(row["rot"])) and item["rot"].dtype == torch.float32
        assert item["cls"].tolist() == [int(row["cls"])] and item["cls"].dtype == torch.long
        assert int(item["src"]) == int(row["src"]) and int(item["view"]) == int(row["view"])
        want = hb.decode(blob[int(row["off"]):int(row["off"]) + int(row["len"])]).astype(np.float32) / 255
        img = item["img"]
        assert img.shape == (3, 224, 224) and img.dtype == torch.float32
        assert torch.equal(img[0], img[1]) and torch.equal(img[0], img[2])
        assert torch.equal(img[0], torch.from_numpy(want)) and 0 <= float(img.min()) and float(img.max()) <= 1


def test_item_has_the_format_of_the_stage1_crops(root):
    img_path, annot_path = [paths[0] for paths in ps.val_paths(MINI)]
    s = ps.read_sample(img_path, annot_path)
    crop, rot, _ = ps.roll_crop(s["img"], s["img"].shape[:2], s["bbox"], s["principal_point"], s["angle"], s["cam"],
                                s["distance"], 0.0)
    stage1 = torch.from_numpy(crop).permute(2, 0, 1)
    item = HighSymPascal(root, "val", "orig")[0]
    assert item["img"].shape == stage1.shape and item["img"].dtype == stage1.dtype
    assert item["rot"].shape == rot.shape and item["rot"].dtype == rot.dtype
    assert torch.equal(item["rot"], rot)                 # the orig view of that photograph's object has its label


def test_the_tool_package_has_the_class_names_of_the_study():
    from pose3d.tools import high_sym
    from pose3d.tools.high_sym import reader

    assert high_sym.CLASS_NAMES == ps.CLASS_NAMES and reader.HighSymPascal is HighSymPascal


def test_unknown_split_or_variant_is_an_error(root):
    with pytest.raises(ValueError, match="split"):
        HighSymPascal(root, "test", "orig")
    with pytest.raises(ValueError, match="variant"):
        HighSymPascal(root, "val", "rolled")


def test_works_in_a_dataloader_with_workers(root):
    loader = torch.utils.data.DataLoader(HighSymPascal(root, "train", "uniform"), batch_size=4, num_workers=2)
    batches = list(loader)
    assert sum(len(b["img"]) for b in batches) == 16 and batches[0]["rot"].shape == (4, 3, 3)


def test_the_reader_needs_neither_image2sphere_nor_open3d():
    code = ("import sys; import pose3d.tools.high_sym.reader as m; "
            "bad = [n for n in ('image2sphere', 'open3d') if n in sys.modules]; assert not bad, bad")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=Path(__file__).parent.parent)
    assert r.returncode == 0, r.stderr[-500:]


def test_canary_cell_reads_through_the_repository_reader(root, tmp_path, capsys):
    """The cell the Kaggle canary runs, executed here on a small dataset in place of the mounted one."""
    import glob, hashlib, os, shutil  # noqa: E401

    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import make_highsym_kernel as mk

    hb.finish(root, "someone")
    cell = mk.CANARY.replace("/kaggle/input", str(Path(root).parent)).replace("/kaggle/working", str(tmp_path / "work"))
    scope = dict(sys=sys, glob=glob, hashlib=hashlib, os=os, shutil=shutil, np=np, P=str(Path(__file__).parent.parent))
    exec(compile(cell, "canary", "exec"), scope)
    sha = hashlib.sha256((Path(root) / "index.npy").read_bytes()).hexdigest()
    assert f"HS_CANARY OK n=30 sha={sha[:16]}" in capsys.readouterr().out
    blob = Path(root) / "images.bin"
    blob.write_bytes(blob.read_bytes()[:-1] + b"\x00")                  # the upload damaged a file
    with pytest.raises(AssertionError, match="images.bin"):
        exec(compile(cell, "canary", "exec"), scope)


def test_item_carries_the_variant(root):
    for variant, code in (("orig", 0), ("uniform", 1)):
        v = HighSymPascal(root, "train", variant)[0]["variant"]
        assert v.dtype == torch.long and v.shape == () and int(v) == code
