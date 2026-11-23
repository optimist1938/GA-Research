"""scripts/sym_report.py: the FF / FT / TF / TT table and the verdict of the symmetrised PASCAL3D+ study."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import sym_report  # noqa: E402
from sym_report import load_runs, render, table, verdict  # noqa: E402


def test_verdict():
    t = {"gatr_cos": dict(FF=12.0, TT=14.0), "dit": dict(FF=10.0, TT=15.0),
         "i2s": dict(FF=11.0, TT=16.0), "wignerd": dict(FF=10.5, TT=15.5)}
    v = verdict(t)
    assert v["gap_ff"] == 2.0 and v["gap_tt"] == -1.0 and v["delta"] == 3.0 and v["status"] == "confirmed"
    assert v["best_other_ff"] == "dit" and v["best_other_tt"] == "dit"
    t["gatr_cos"]["TT"] = 16.5
    assert verdict(t)["status"] == "needs_seeds"                     # delta = 0.5
    t["gatr_cos"]["TT"] = 19.0
    assert verdict(t)["status"] == "rejected"                        # delta = -2.0


def test_verdict_needs_gatr_cos_and_a_rival():
    assert verdict({"dit": dict(FF=1.0, TT=1.0)})["status"] == "incomplete"
    assert verdict({"gatr_cos": dict(FF=1.0, TT=1.0)})["status"] == "incomplete"
    assert verdict({"gatr_cos": dict(FF=1.0), "dit": dict(FF=1.0, TT=2.0)})["status"] == "incomplete"


def _save(directory, model, arm, seed, variant, err):
    n = len(err)
    np.savez(directory / f"psym10_{model}_{arm}_s{seed}.sym_eval_{variant}.npz", err=np.asarray(err, dtype=float),
             cls=np.arange(n) % 2, part=(np.arange(n) >= n // 2).astype(int),
             theta=np.linspace(0, 6.2, n) if variant == "roll" else np.zeros(n),
             oob=np.arange(n) % 4 == 0, aperture=np.ones(n))


@pytest.fixture
def runs_dir(tmp_path):
    for model, base in (("gatr_cos", 10.0), ("dit", 20.0)):
        for arm, shift in (("upright", 0.0), ("roll", 1.0)):
            for variant, extra in (("upright", 0.0), ("roll", 5.0 if arm == "upright" else 0.5)):
                _save(tmp_path, model, arm, 0, variant, np.full(8, base + shift + extra))
    _save(tmp_path, "dit", "roll", 1, "roll", np.full(8, 23.5))       # a second seed of one cell
    (tmp_path / "notes.txt").write_text("ignored")
    return tmp_path


def test_load_runs_and_table(runs_dir):
    runs = load_runs(runs_dir)
    assert set(runs) == {("gatr_cos", "upright", 0), ("gatr_cos", "roll", 0), ("dit", "upright", 0), ("dit", "roll", 0),
                         ("dit", "roll", 1)}
    assert set(runs[("dit", "roll", 0)]) == {"upright", "roll"} and set(runs[("dit", "roll", 1)]) == {"roll"}
    t = table(runs, "all/class_mean_median")
    assert t["gatr_cos"] == dict(FF=10.0, FT=15.0, TF=11.0, TT=11.5)
    assert t["dit"]["FF"] == 20.0 and t["dit"]["FT"] == 25.0 and t["dit"]["TF"] == 21.0
    assert t["dit"]["TT"] == pytest.approx((21.5 + 23.5) / 2)         # the mean over the seeds of that cell
    v = verdict(t)
    assert v["gap_ff"] == -10.0 and v["gap_tt"] == pytest.approx(-11.0) and v["status"] == "needs_seeds"


def test_render_is_a_complete_report(runs_dir, tmp_path):
    text = render(load_runs(runs_dir), figure=tmp_path / "theta.png")
    assert "| gatr_cos | 10.00 | 15.00 | 11.00 | 11.50 |" in text
    assert "needs_seeds" in text and "gap(FF)" in text and "gap(TT)" in text
    for needle in ("held-out 90 %", "PASCAL3D+ val", "inside the photograph", "2 seeds", "SO(2)", "theta.png"):
        assert needle in text, needle
    assert (tmp_path / "theta.png").stat().st_size > 1000
    single = {k: v for k, v in load_runs(runs_dir).items() if k[2] == 0}
    assert "one seed" in render(single) and "theta.png" not in render(single)       # no figure asked, none linked


def test_main_writes_the_report(runs_dir, tmp_path):
    out = tmp_path / "report" / "r.md"
    assert sym_report.main(["--inputs", str(runs_dir), "--out", str(out)]) == 0
    assert out.read_text().startswith("# ") and (out.parent / "r_theta.png").exists()


def test_the_aperture_runs_are_a_separate_report(runs_dir):
    _save(runs_dir, "gatr_cos", "roll", 0, "roll", np.full(8, 3.0))
    (runs_dir / "psym10_gatr_cos_roll_s0.sym_eval_roll.npz").rename(runs_dir / "psym10d_gatr_cos_roll_s0.sym_eval_roll.npz")
    plain, disc = load_runs(runs_dir), load_runs(runs_dir, prefix="psym10d")
    assert ("gatr_cos", "roll", 0) in plain and "roll" not in plain[("gatr_cos", "roll", 0)]
    assert set(disc) == {("gatr_cos", "roll", 0)} and table(disc)["gatr_cos"] == dict(TT=3.0)
    assert sym_report.main(["--inputs", str(runs_dir), "--out", str(runs_dir / "d.md"), "--prefix", "psym10d"]) == 0
    assert "| gatr_cos | n/a | n/a | n/a | 3.00 |" in (runs_dir / "d.md").read_text()
