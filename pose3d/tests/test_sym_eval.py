"""The final evaluation of a --pascal_sym run: per-sample arrays stay paired, the report's numbers, the checkpoint."""
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

pytest.importorskip("image2sphere")

from pose3d.config import parse_args  # noqa: E402
from pose3d.engine import metrics, sym_eval, trainer  # noqa: E402
from pose3d.engine.metrics import evaluate_fields  # noqa: E402
from pose3d.engine.sym_eval import THETA_BINS, out_dir, sym_report  # noqa: E402
from pose3d.train import build_optimizer, build_scheduler  # noqa: E402


def _arrays():
    return dict(err=np.array([2., 4., 6., 8., 50., 70.]), cls=np.array([0, 0, 1, 1, 2, 2]),
                part=np.array([0, 0, 0, 1, 1, 1]), theta=np.deg2rad([10., 40., 100., 200., 300., 350.]),
                oob=np.array([False, False, True, False, False, True]))


def test_sym_report_values():
    r = sym_report(_arrays())
    assert THETA_BINS == 12
    assert r["all/median"] == 7.0 and r["all/n"] == 6
    assert r["all/class_mean_median"] == pytest.approx((3 + 7 + 60) / 3)
    assert r["A/median"] == 4.0 and r["B/median"] == 50.0 and r["A/n"] == 3 and r["B/n"] == 3
    assert r["inb/n"] == 4 and r["inb/median"] == 6.0
    assert r["all/acc15"] == pytest.approx(4 / 6) and r["all/acc30"] == pytest.approx(4 / 6)
    assert r["theta00/median"] == 2.0 and r["theta11/median"] == 70.0
    assert "theta02/median" not in r                                    # no sample in 60..90 degrees


def test_sym_report_is_order_invariant():
    a = _arrays()
    p = np.random.default_rng(0).permutation(6)
    assert sym_report({k: v[p] for k, v in a.items()}) == sym_report(a)


def test_sym_report_of_an_empty_part():
    a = {k: v[:3] for k, v in _arrays().items()}                        # part A only
    r = sym_report(a)
    assert r["B/n"] == 0 and "B/median" not in r and r["A/n"] == 3


def test_sym_report_keeps_a_full_turn_in_the_last_bin():
    a = _arrays()
    a["theta"] = np.full(6, 2 * np.pi - 1e-9)
    assert "theta11/median" in sym_report(a) and "theta00/median" not in sym_report(a)


class _Indexed(Dataset):
    """Sample i: an image that carries i, a random ground-truth rotation and the per-sample fields."""

    def __init__(self, n):
        g = torch.Generator().manual_seed(0)
        q, _ = torch.linalg.qr(torch.randn(n, 3, 3, generator=g))
        self.rot = q * torch.linalg.det(q).view(-1, 1, 1)
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return dict(img=torch.full((3, 2, 2), float(i)), rot=self.rot[i], cls=torch.tensor((i % 3,)),
                    part=torch.tensor(i % 2), theta=torch.tensor(0.1 * i), oob=torch.tensor(i % 4 == 0),
                    idx=torch.tensor(i))


class _OffByIndex(torch.nn.Module):
    """Predicts the ground truth turned by (sample index) degrees about z."""

    def __init__(self, rot):
        super().__init__()
        self.rot = rot

    def predict(self, img):
        i = img[:, 0, 0, 0].long()
        a = torch.deg2rad(i.float())
        turn = torch.zeros(len(i), 3, 3)
        turn[:, 0, 0], turn[:, 0, 1], turn[:, 1, 0], turn[:, 1, 1], turn[:, 2, 2] = a.cos(), -a.sin(), a.sin(), a.cos(), 1.0
        return self.rot[i] @ turn


def _cpu_cfg(*flags):
    cfg = parse_args(["--path_to_datasets=/tmp", "--no-ddp", *flags])
    cfg.device = torch.device("cpu")
    return cfg


def test_evaluate_fields_keeps_arrays_paired(monkeypatch):
    ds = _Indexed(23)
    # Two ranks whose shards are joined second-first: every array must go through the same join.
    monkeypatch.setattr(metrics, "gather_errors", lambda a: np.hstack([a[len(a) // 2:], a[:len(a) // 2]]))
    out = evaluate_fields(_OffByIndex(ds.rot), DataLoader(ds, batch_size=5), _cpu_cfg(), n_samples=1,
                          fields=("cls", "part", "theta", "oob", "idx"))
    assert set(out) == {"err", "cls", "part", "theta", "oob", "idx"}
    assert len({len(v) for v in out.values()}) == 1 and len(out["err"]) == 23
    assert out["idx"][0] == 11                                           # the join really reordered
    assert np.allclose(out["err"], out["idx"], atol=1e-2)
    assert np.array_equal(out["cls"], out["idx"] % 3) and np.array_equal(out["part"], out["idx"] % 2)
    assert np.array_equal(out["oob"], out["idx"] % 4 == 0) and out["oob"].dtype == bool
    assert np.allclose(out["theta"], 0.1 * out["idx"])


def test_evaluate_fields_names_a_missing_field():
    ds = _Indexed(4)
    with pytest.raises(KeyError, match="aperture"):
        evaluate_fields(_OffByIndex(ds.rot), DataLoader(ds, batch_size=2), _cpu_cfg(), n_samples=1, fields=("aperture",))


def test_out_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("POSE3D_OUT_DIR", str(tmp_path / "o"))
    assert out_dir(_cpu_cfg()) == tmp_path / "o" and (tmp_path / "o").is_dir()
    monkeypatch.delenv("POSE3D_OUT_DIR")
    monkeypatch.chdir(tmp_path)
    assert out_dir(_cpu_cfg("--platform", "colab")).resolve() == tmp_path.resolve()


def _train_stubs(monkeypatch):
    monkeypatch.setattr(trainer, "build_step", lambda model, criterion, cfg: None)
    monkeypatch.setattr(trainer, "train_epoch", lambda *a, **k: 0.0)
    monkeypatch.setattr(trainer, "validate_epoch", lambda *a, **k: 0.0)
    monkeypatch.setattr(trainer, "calculate_evaluation_metrics", lambda *a, **k: (np.array([1.0, 2.0]), None))
    monkeypatch.setattr(trainer, "log_offline_sync", lambda *a, **k: None)


def test_checkpoint_is_written_before_the_final_evaluation(tmp_path, monkeypatch):
    monkeypatch.setenv("POSE3D_OUT_DIR", str(tmp_path))
    cfg = _cpu_cfg("--pascal_sym", "--n_epochs", "1", "--no-ema", "--warmup_epochs", "0", "--run_name", "r1")
    _train_stubs(monkeypatch)

    def boom(*args, **kwargs):
        raise RuntimeError("the final evaluation died")

    monkeypatch.setattr(trainer, "final_sym_evaluation", boom)
    model = torch.nn.Linear(2, 2)
    optimizer = build_optimizer(model, cfg)
    with pytest.raises(RuntimeError, match="died"):
        trainer.train(model, None, None, optimizer, build_scheduler(optimizer, cfg), None, None, cfg)
    saved = torch.load(tmp_path / "r1.pre_eval.pth", weights_only=False)
    assert torch.equal(saved["model"]["weight"], model.weight) and saved["config"]["data"]["pascal_sym"] is True


def test_a_plain_pascal_run_keeps_its_final_evaluation(tmp_path, monkeypatch):
    monkeypatch.setenv("POSE3D_OUT_DIR", str(tmp_path))
    cfg = _cpu_cfg("--n_epochs", "1", "--no-ema", "--warmup_epochs", "0", "--run_name", "r2")
    _train_stubs(monkeypatch)
    called = []
    monkeypatch.setattr(trainer, "final_evaluation", lambda *a, **k: called.append("plain"))
    monkeypatch.setattr(trainer, "final_sym_evaluation", lambda *a, **k: called.append("sym"))
    model = torch.nn.Linear(2, 2)
    optimizer = build_optimizer(model, cfg)
    trainer.train(model, None, None, optimizer, build_scheduler(optimizer, cfg), None, None, cfg)
    assert called == ["plain"] and not (tmp_path / "r2.pre_eval.pth").exists()


def test_final_sym_evaluation_writes_arrays_and_lines(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("POSE3D_OUT_DIR", str(tmp_path))
    ds = _Indexed(12)
    extra = lambda i: dict(ds[i], aperture=torch.tensor(1.0), src=torch.tensor(i))

    class WithAperture(Dataset):
        def __len__(self):
            return 12

        def __getitem__(self, i):
            return extra(i)

    loaders = {"upright": DataLoader(WithAperture(), batch_size=4), "roll": DataLoader(WithAperture(), batch_size=4)}
    monkeypatch.setattr(sym_eval, "_final_loaders", lambda cfg: loaders)
    results = sym_eval.final_sym_evaluation(_OffByIndex(ds.rot), _cpu_cfg("--run_name", "r3"), None)
    assert set(results) == {"upright", "roll"} and results["roll"]["all/n"] == 12
    for variant in ("upright", "roll"):
        saved = np.load(tmp_path / f"r3.sym_eval_{variant}.npz")
        assert set(saved.files) == {"err", "cls", "part", "theta", "oob", "aperture", "src"} and len(saved["err"]) == 12
        assert sorted(saved["src"].tolist()) == list(range(12))
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("SYM_FINAL ")]
    assert len(lines) == 8 and "variant=roll subset=all median=5.500" in "\n".join(lines)
    assert all(" class_mean=" in l and " acc15=" in l and " acc30=" in l and " n=" in l for l in lines)
