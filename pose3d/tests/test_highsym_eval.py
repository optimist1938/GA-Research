"""The final evaluation of a run on high-symmetry-PASCAL3D+: per-image arrays by variant, the weights before it,
and the evaluation repeated from those weights."""
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

pytest.importorskip("open3d")                     # the small datasets read here are built by the renderer

from pose3d import train as train_module  # noqa: E402
from pose3d.config import parse_args  # noqa: E402
from pose3d.datasets.highsym import highsym_datasets  # noqa: E402
from pose3d.engine import highsym_eval as he  # noqa: E402
from pose3d.engine import trainer  # noqa: E402
from pose3d.tools.high_sym import build as hb  # noqa: E402
from pose3d.train import build_optimizer, build_scheduler  # noqa: E402
from test_high_sym_build import cad, flags, make_samples  # noqa: E402,F401  (cad is a fixture)

ANGLE = {0: 3.0, 1: 20.0}                           # degrees a prediction is off, by variant (orig, uniform)


@pytest.fixture
def root(tmp_path, cad):  # noqa: F811
    samples = make_samples()                        # 4 training and 2 validation objects: aeroplane, car
    return hb.build(samples, flags(samples), cad, str(tmp_path / "data"))


def _cfg(root, tmp_path, monkeypatch, *extra):
    monkeypatch.setenv("POSE3D_OUT_DIR", str(tmp_path / "out"))
    cfg = parse_args(["--path_to_datasets=/tmp", "--no-ddp", "--dataset", "pascal_highsym", "--highsym_dir", str(root),
                      "--no-ema", "--warmup_epochs", "0", "--run_name", "r", *extra])
    cfg.device = torch.device("cpu")
    return cfg


class OffByVariant(torch.nn.Module):
    """Predicts the label turned about z by ANGLE[variant]; it finds the image's row by its pixels."""

    def __init__(self, root):
        super().__init__()
        self.net = torch.nn.Linear(2, 2)            # something to save
        self.rows = []
        for ds in highsym_datasets(parse_args(["--path_to_datasets=/tmp", "--dataset", "pascal_highsym",
                                               "--highsym_dir", str(root)]))[1].datasets:
            self.rows += [ds[i] for i in range(len(ds))]

    def predict(self, img):
        out = []
        for one in img:
            row = next(r for r in self.rows if torch.equal(r["img"], one.cpu()))
            a = np.deg2rad(ANGLE[int(row["variant"])])
            turn = torch.tensor([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]],
                                dtype=torch.float32)
            out.append(row["rot"] @ turn)
        return torch.stack(out)


def _val_loader(cfg, batch_size=4):
    return DataLoader(highsym_datasets(cfg)[1], batch_size=batch_size)


def test_cad_of_reads_the_model_numbers_of_val_rows(root):
    index = np.load(Path(root) / "index.npy")
    val = index[index["split"] == 1]
    got = he.cad_of(root, val["variant"], val["src"], val["view"])
    assert np.array_equal(got, val["cad"]) and set(got.tolist()) == {1, 2}
    with pytest.raises(KeyError, match=r"\(1, 99, 0\)"):
        he.cad_of(root, np.array([1]), np.array([99]), np.array([0]))


def test_unique_rows_drops_ddp_duplicates_and_sorts():
    arrays = dict(err=np.array([5.0, 1.0, 2.0, 1.0, 3.0]), cls=np.array([0, 0, 1, 0, 1]),
                  variant=np.array([1, 0, 0, 0, 1]), src=np.array([0, 0, 1, 0, 1]), view=np.array([2, 0, 0, 0, 3]))
    out = he.unique_rows(arrays, expected=4)                      # (0, 0, 0) came from two shards
    assert out["err"].tolist() == [1.0, 2.0, 5.0, 3.0]
    assert list(zip(out["variant"].tolist(), out["src"].tolist(), out["view"].tolist())) == \
        [(0, 0, 0), (0, 1, 0), (1, 0, 2), (1, 1, 3)]
    with pytest.raises(RuntimeError, match="4 of 5"):
        he.unique_rows(arrays, expected=5)                        # an image is missing


def test_unique_rows_refuses_duplicates_that_disagree():
    arrays = dict(err=np.array([1.0, 2.0]), cls=np.array([0, 0]), variant=np.array([0, 0]), src=np.array([0, 0]),
                  view=np.array([0, 0]))
    with pytest.raises(RuntimeError, match="twice"):
        he.unique_rows(arrays, expected=1)


def test_hs_report_splits_by_variant_and_class_set():
    #            orig: car 2, 4 | bottle 50      uniform: car 10 | chair 20, 40 | diningtable 90
    arrays = dict(err=np.array([2.0, 4.0, 50.0, 10.0, 20.0, 40.0, 90.0]), cls=np.array([5, 5, 3, 5, 6, 6, 7]),
                  variant=np.array([0, 0, 0, 1, 1, 1, 1]))
    r = he.hs_report(arrays)
    assert he.AMBIGUOUS == (3, 7) and he.VARIANT_NAMES == ("orig", "uniform")
    assert r["orig/12/n"] == 3 and r["orig/10/n"] == 2 and r["uniform/12/n"] == 4 and r["all/12/n"] == 7
    assert r["orig/12/median"] == 4.0 and r["orig/10/median"] == 3.0
    assert r["orig/12/class_mean"] == pytest.approx((3 + 50) / 2) and r["orig/10/class_mean"] == 3.0
    assert r["uniform/12/class_mean"] == pytest.approx((10 + 30 + 90) / 3)
    assert r["uniform/10/class_mean"] == pytest.approx((10 + 30) / 2)
    assert r["all/10/class_mean"] == pytest.approx((4 + 30) / 2)          # car: 2, 4, 10; chair: 20, 40
    assert r["orig/10/acc5"] == 1.0 and r["uniform/12/acc15"] == 0.25 and r["uniform/12/acc30"] == 0.5
    empty = he.hs_report({k: v[:3] for k, v in arrays.items()})           # no uniform image
    assert empty["uniform/12/n"] == 0 and "uniform/12/median" not in empty


def test_final_evaluation_writes_arrays_and_lines(root, tmp_path, monkeypatch, capsys):
    cfg = _cfg(root, tmp_path, monkeypatch)
    report = he.final_highsym_evaluation(OffByVariant(root), _val_loader(cfg), cfg, None)
    saved = np.load(tmp_path / "out" / "r.hs_eval.npz")
    assert set(saved.files) == {"err", "cls", "variant", "src", "view", "cad", "pred", "rot"} and len(saved["err"]) == 10
    assert saved["pred"].shape == saved["rot"].shape == (10, 3, 3)       # what a symmetry-aware error is computed from
    cos = (np.einsum("nij,nij->n", saved["pred"], saved["rot"]) - 1) / 2
    assert np.allclose(np.degrees(np.arccos(np.clip(cos, -1, 1))), saved["err"], atol=1e-2)
    assert np.allclose(saved["err"][saved["variant"] == 0], 3.0, atol=1e-2)
    assert np.allclose(saved["err"][saved["variant"] == 1], 20.0, atol=1e-2)
    index = np.load(Path(root) / "index.npy")
    val = index[index["split"] == 1]
    assert np.array_equal(saved["cad"], he.cad_of(root, saved["variant"], saved["src"], saved["view"]))
    assert sorted(zip(saved["variant"].tolist(), saved["src"].tolist(), saved["view"].tolist())) == \
        sorted(zip(val["variant"].tolist(), val["src"].tolist(), val["view"].tolist()))
    label = {(int(r["variant"]), int(r["src"]), int(r["view"])): r["rot"] for r in val}
    assert all(np.allclose(saved["rot"][i], label[key], atol=1e-5) for i, key in
               enumerate(zip(saved["variant"].tolist(), saved["src"].tolist(), saved["view"].tolist())))
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("HS_FINAL")]
    assert len(lines) == 6 and lines[-1].startswith("HS_FINAL variant=all classes=10 ")
    uniform = next(line for line in lines if line.startswith("HS_FINAL variant=uniform classes=12 "))
    numbers = dict(part.split("=") for part in uniform.split()[1:])
    assert list(numbers) == ["variant", "classes", "median", "class_mean", "acc5", "acc15", "acc30", "n"]
    assert float(numbers["median"]) == pytest.approx(20.0, abs=1e-2) and numbers["n"] == "8"
    assert float(numbers["acc15"]) == 0.0 and float(numbers["acc30"]) == 1.0
    assert report["orig/12/median"] == pytest.approx(3.0, abs=1e-2)


def test_the_join_of_ddp_ranks_keeps_the_rows_of_rotation_arrays(monkeypatch):
    from pose3d.engine import distributed

    parts = [np.arange(18.0).reshape(2, 3, 3), np.arange(18.0, 45.0).reshape(3, 3, 3)]
    monkeypatch.setattr(distributed, "is_distributed", lambda: True)
    monkeypatch.setattr(distributed.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(distributed.dist, "all_gather_object", lambda out, mine: out.__setitem__(slice(None), parts))
    joined = distributed.gather_errors(parts[0])
    assert joined.shape == (5, 3, 3) and np.array_equal(joined[2:], parts[1])
    monkeypatch.setattr(distributed.dist, "all_gather_object",
                        lambda out, mine: out.__setitem__(slice(None), [np.arange(2.0), np.arange(2.0, 5.0)]))
    assert np.array_equal(distributed.gather_errors(np.arange(2.0)), np.arange(5.0))


def test_final_evaluation_refuses_a_loader_that_misses_images(root, tmp_path, monkeypatch):
    cfg = _cfg(root, tmp_path, monkeypatch)
    short = DataLoader(torch.utils.data.Subset(highsym_datasets(cfg)[1], range(7)), batch_size=4)
    with pytest.raises(RuntimeError, match="7 of 10"):
        he.final_highsym_evaluation(OffByVariant(root), short, cfg, None)
    assert not (tmp_path / "out" / "r.hs_eval.npz").exists()


def _stub_training(monkeypatch):
    monkeypatch.setattr(trainer, "build_step", lambda model, criterion, cfg: None)
    monkeypatch.setattr(trainer, "train_epoch", lambda *a, **k: 0.0)
    monkeypatch.setattr(trainer, "validate_epoch", lambda *a, **k: 0.0)
    monkeypatch.setattr(trainer, "calculate_evaluation_metrics", lambda *a, **k: (np.array([1.0, 2.0]), None))
    monkeypatch.setattr(trainer, "log_offline_sync", lambda *a, **k: None)
    monkeypatch.setattr(trainer, "log_viz", lambda *a, **k: None)


def _train(cfg, model, loader):
    optimizer = build_optimizer(model, cfg)
    return trainer.train(model, None, loader, optimizer, build_scheduler(optimizer, cfg), None, None, cfg)


def test_trainer_saves_final_weights_then_evaluates(root, tmp_path, monkeypatch, capsys):
    cfg = _cfg(root, tmp_path, monkeypatch, "--n_epochs", "1")
    _stub_training(monkeypatch)
    monkeypatch.setattr(trainer, "final_evaluation", lambda *a, **k: pytest.fail("the plain final evaluation ran"))
    model = OffByVariant(root)
    _train(cfg, model, _val_loader(cfg))
    out = capsys.readouterr().out
    assert 0 <= out.index("HS_CHECKPOINT ") < out.index("HS_FINAL ")
    saved = torch.load(tmp_path / "out" / "r.final.pth", weights_only=False)
    assert torch.equal(saved["model"]["net.weight"], model.net.weight)
    assert saved["config"]["run"]["dataset"] == "pascal_highsym"
    assert len(np.load(tmp_path / "out" / "r.hs_eval.npz")["err"]) == 10


def test_final_weights_survive_a_failing_evaluation(root, tmp_path, monkeypatch):
    cfg = _cfg(root, tmp_path, monkeypatch, "--n_epochs", "1")
    _stub_training(monkeypatch)

    def boom(*a, **k):
        raise RuntimeError("the final evaluation died")

    monkeypatch.setattr(trainer, "final_highsym_evaluation", boom)
    with pytest.raises(RuntimeError, match="died"):
        _train(cfg, OffByVariant(root), _val_loader(cfg))
    assert (tmp_path / "out" / "r.final.pth").exists()


def test_segment_end_writes_no_final_files(root, tmp_path, monkeypatch, capsys):
    cfg = _cfg(root, tmp_path, monkeypatch, "--n_epochs", "2", "--stop_after_epoch", "1", "--epoch_checkpoint")
    _stub_training(monkeypatch)
    assert _train(cfg, OffByVariant(root), _val_loader(cfg)) is None
    assert "SEGMENT_DONE" in capsys.readouterr().out
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["r.latest.pth"]


def test_timing_runs_keep_skipping_the_final_evaluation(root, tmp_path, monkeypatch):
    cfg = _cfg(root, tmp_path, monkeypatch, "--n_epochs", "1", "--bench_eval", "monitor")
    _stub_training(monkeypatch)
    _train(cfg, OffByVariant(root), _val_loader(cfg))
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())


def test_other_datasets_keep_their_final_evaluation(tmp_path, monkeypatch):
    monkeypatch.setenv("POSE3D_OUT_DIR", str(tmp_path / "out"))
    cfg = parse_args(["--path_to_datasets=/tmp", "--no-ddp", "--no-ema", "--warmup_epochs", "0", "--n_epochs", "1",
                      "--run_name", "plain"])
    cfg.device = torch.device("cpu")
    _stub_training(monkeypatch)
    called = []
    monkeypatch.setattr(trainer, "final_evaluation", lambda *a, **k: called.append("plain"))
    monkeypatch.setattr(trainer, "final_highsym_evaluation", lambda *a, **k: called.append("highsym"))
    _train(cfg, torch.nn.Linear(2, 2), None)
    assert called == ["plain"]


def test_hs_eval_only_repeats_the_evaluation(root, tmp_path, monkeypatch):
    cfg = _cfg(root, tmp_path, monkeypatch, "--n_epochs", "1")
    _stub_training(monkeypatch)
    model = OffByVariant(root)
    _train(cfg, model, _val_loader(cfg))
    first = dict(np.load(tmp_path / "out" / "r.hs_eval.npz"))
    (tmp_path / "out" / "r.hs_eval.npz").unlink()
    again = OffByVariant(root)
    with torch.no_grad():
        again.net.weight.zero_()
    only = _cfg(root, tmp_path, monkeypatch, "--hs_eval_only", "--path_to_checkpoint", str(tmp_path / "out" / "r.final.pth"))
    train_module.highsym_eval_only(again, _val_loader(only), only, None)
    assert torch.equal(again.net.weight, model.net.weight)                 # the saved weights were loaded
    second = dict(np.load(tmp_path / "out" / "r.hs_eval.npz"))
    assert all(np.array_equal(first[k], second[k]) for k in first)


def test_hs_eval_only_needs_the_dataset_and_a_checkpoint(root, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="hs_eval_only"):
        train_module.highsym_eval_only(None, None, _cfg(root, tmp_path, monkeypatch, "--hs_eval_only"), None)
    plain = parse_args(["--path_to_datasets=/tmp", "--hs_eval_only", "--path_to_checkpoint", "x.pth"])
    with pytest.raises(ValueError, match="hs_eval_only"):
        train_module.highsym_eval_only(None, None, plain, None)
