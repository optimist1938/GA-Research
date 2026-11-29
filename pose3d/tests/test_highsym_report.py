"""The report of the trainings on high-symmetry-PASCAL3D+: main value, paired bootstrap, verdict, curves, the text."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import highsym_report as hr  # noqa: E402

MODELS = ("gatr_cos", "dit", "i2s", "wignerd")


def run(model, seed=0):
    return f"hsym_{model}_t4x2_s{seed}"


def arrays(scale=1.0, seed=0, per_cell=60, shift=0.0):
    """12 classes x 2 variants x per_cell images; the error of an image is its own draw times `scale`, plus `shift`:
    two models built with the same seed score the same images, one a constant factor better."""
    rng = np.random.default_rng(seed)
    cls = np.repeat(np.arange(12), 2 * per_cell)
    variant = np.tile(np.repeat([0, 1], per_cell), 12)
    src = np.tile(np.arange(per_cell), 24)
    base = rng.gamma(2.0, 3.0, size=len(cls)) * (1 + 0.5 * variant)
    base[np.isin(cls, (3, 7))] += 60.0                              # the ambiguous classes are far off for every model
    return dict(err=base * scale + shift, cls=cls, variant=variant, src=src, view=np.zeros(len(cls), dtype=int),
                cad=np.ones(len(cls), dtype=int))


def write(directory, name, a):
    Path(directory).mkdir(parents=True, exist_ok=True)
    np.savez(Path(directory) / f"{name}.hs_eval.npz", **a)


def test_main_value_is_the_mean_of_class_medians_and_drops_ambiguous_classes():
    a = dict(err=np.array([2.0, 4.0, 50.0, 10.0, 20.0, 40.0, 90.0]), cls=np.array([5, 5, 3, 5, 6, 6, 7]),
             variant=np.array([0, 0, 0, 1, 1, 1, 1]))
    assert hr.main_value(a, "orig", 12) == pytest.approx((3 + 50) / 2) and hr.main_value(a, "orig", 10) == 3.0
    assert hr.main_value(a, "uniform", 12) == pytest.approx((10 + 30 + 90) / 3)
    assert hr.main_value(a, "uniform", 10) == pytest.approx((10 + 30) / 2)
    with pytest.raises(ValueError, match="no image"):
        hr.main_value({k: v[:3] for k, v in a.items()}, "uniform", 10)


def test_paired_bootstrap_sees_a_real_difference_and_not_a_null_one():
    good, worse = arrays(1.0), arrays(1.15)                         # the same images, 15 % worse on each
    diff, lo, hi = hr.paired_bootstrap(good, worse, "uniform", 10, n=500)
    assert diff == pytest.approx(hr.main_value(worse, "uniform", 10) - hr.main_value(good, "uniform", 10))
    assert 0 < lo < diff < hi
    other = arrays(1.0, seed=1)                                     # another draw of the same quality
    other.update({k: good[k] for k in ("cls", "variant", "src", "view")})
    diff, lo, hi = hr.paired_bootstrap(good, other, "uniform", 10, n=500)
    assert lo < 0 < hi
    assert hr.paired_bootstrap(good, worse, "uniform", 10, n=200, seed=3) == hr.paired_bootstrap(good, worse, "uniform", 10, n=200, seed=3)
    paired = hr.paired_bootstrap(good, worse, "uniform", 10, n=500)   # pairing: far tighter than independent resampling
    assert paired[2] - paired[1] < 0.5 * (hr.main_value(good, "uniform", 10) * 0.15) * 4


def evals_with(factors):
    return {run(m): arrays(f) for m, f in zip(MODELS, factors)}


def test_verdict_best_not_best_undecided_incomplete():
    best = hr.verdict(evals_with([1.0, 1.3, 1.2, 1.15]), n=300)
    assert best["status"] == "best" and set(best["diffs"]) == {"dit", "i2s", "wignerd"}
    assert all(lo > 0 for _, lo, _ in best["diffs"].values()) and best["variant"] == "uniform" and best["classes"] == 10
    assert hr.verdict(evals_with([1.0, 1.3, 0.8, 1.15]), n=300)["status"] == "not_best"
    close = evals_with([1.0, 1.3, 1.2, 1.0])
    close[run("wignerd")] = dict(arrays(1.0, seed=5), **{k: close[run("gatr_cos")][k] for k in ("cls", "variant", "src", "view")})
    assert hr.verdict(close, n=300)["status"] == "undecided"
    partial = evals_with([1.0, 1.3, 1.2, 1.15])
    del partial[run("i2s")]
    missing = hr.verdict(partial, n=300)
    assert missing["status"] == "incomplete" and missing["missing"] == [run("i2s")]


def test_second_seed_is_shown_but_not_judged(tmp_path):
    evals = evals_with([1.0, 1.3, 1.2, 1.15])
    evals[run("wignerd", 1)] = arrays(0.5)                          # a second seed that would beat GATr-cos
    assert hr.verdict(evals, n=300)["status"] == "best"
    text = hr.render(evals, {}, None, n=300)
    assert "Wigner-D (seed 1)" in text and "not part of the verdict" in text


def test_check_evals_refuses_other_images():
    evals = evals_with([1.0, 1.3, 1.2, 1.15])
    hr.check_evals(evals)
    evals[run("dit")] = {k: v[:-1] for k, v in evals[run("dit")].items()}
    with pytest.raises(ValueError, match="hsym_dit_t4x2_s0"):
        hr.check_evals(evals)
    evals = evals_with([1.0, 1.3, 1.2, 1.15])
    evals[run("i2s")]["cls"] = np.roll(evals[run("i2s")]["cls"], 1)
    with pytest.raises(ValueError, match="hsym_i2s_t4x2_s0"):
        hr.check_evals(evals)


def test_load_evals_finds_every_run_once(tmp_path):
    write(tmp_path / "s1", run("dit"), arrays())
    write(tmp_path / "s2", run("i2s"), arrays())
    (tmp_path / "s1" / "pack.json").write_text("[]")
    assert sorted(hr.load_evals(tmp_path)) == [run("dit"), run("i2s")]
    write(tmp_path / "s3", run("dit"), arrays())
    with pytest.raises(ValueError, match="two files"):
        hr.load_evals(tmp_path)


def rows(name, epochs):
    return dict(name=name, rc=0, metrics=[dict(epoch=float(e), train_loss=1.0 / e, val_loss=float("nan"),
                                               mre=20.0 / e if e % 5 == 0 else float("nan")) for e in epochs],
                epoch_times=[dict(epoch=float(e), train_s=400.0) for e in epochs])


def test_curves_join_sessions_without_repeating_epochs():
    sessions = [[rows(run("i2s"), range(1, 11)), rows(run("wignerd"), range(1, 11))],
                [rows(run("i2s"), range(10, 21))]]                  # epoch 10 printed again by mistake
    curves = hr.curves(sessions)
    assert [r["epoch"] for r in curves[run("i2s")]] == list(range(1, 21))
    assert [r["epoch"] for r in curves[run("wignerd")]] == list(range(1, 11))
    assert curves[run("i2s")][4] == dict(epoch=5, train_loss=0.2, mre=4.0) and curves[run("i2s")][0]["mre"] is None


def campaign(tmp_path):
    state = {"version": 1, "chains": {
        "a": dict(halted=[], progress={}, sessions=[dict(no=1, slug="hsym-pack-t4x2-train-a-s01", ref="u/hsym-pack-t4x2-train-a-s01",
                                                          status="DONE", hours=10.5, quota_before=24.0, quota_after=19.0,
                                                          jobs=[run("gatr_cos"), run("dit")], epochs={run("gatr_cos"): 10, run("dit"): 16},
                                                          epoch_s={run("gatr_cos"): 1650.0, run("dit"): 1100.0}, ended_as="COMPLETE",
                                                          reasons=[], commit="abc1234")]),
        "b": dict(halted=["hsym_i2s_t4x2_s0: exit code 1"], progress={}, sessions=[])}}
    (tmp_path / "campaign.json").write_text(json.dumps(state))
    session = tmp_path / "hsym-pack-t4x2-train-a-s01"
    session.mkdir()
    (session / "pack.json").write_text(json.dumps([rows(run("gatr_cos"), range(1, 11)), rows(run("dit"), range(1, 17))]))
    return state


def test_report_has_both_variants_the_caveats_and_the_verdict(tmp_path):
    campaign(tmp_path)
    for model, factor in zip(MODELS, [1.0, 1.3, 1.2, 1.15]):
        write(tmp_path / "hsym-pack-t4x2-train-a-s01", run(model), arrays(factor))
    out = tmp_path / "report" / "highsym_training.md"
    assert hr.main(["--runs", str(tmp_path), "--out", str(out), "--bootstrap", "300"]) == 0
    text = out.read_text()
    for needle in ("val-`uniform`", "val-`orig`", "10 classes", "12 classes", "GATr-cos is the best", "one seed",
                   "bottle", "fp32", "hsym-pack-t4x2-train-a-s01", "24.0", "19.0", "HALTED", "exit code 1",
                   "aeroplane", "tvmonitor", "acc@5"):
        assert needle in text, needle
    assert (out.parent / "highsym_training_curves.png").exists() and "highsym_training_curves.png" in text
    uniform = hr.main_value(arrays(1.0), "uniform", 10)
    assert f"{uniform:.2f}" in text


def test_report_of_an_unfinished_campaign_says_so(tmp_path):
    campaign(tmp_path)
    write(tmp_path / "x", run("gatr_cos"), arrays())
    out = tmp_path / "r.md"
    assert hr.main(["--runs", str(tmp_path), "--out", str(out), "--bootstrap", "100"]) == 0
    text = out.read_text()
    assert "incomplete" in text and run("dit") in text


# ---- symmetry-aware error: a second evaluation that kept the rotations (--sym_evals) ----

from pose3d.tools.high_sym import symmetry as sy  # noqa: E402

Z = (0.0, 0.0, 1.0)
SYMMETRIES = {"bottle/01": dict(kind="axial", group=[np.eye(3).tolist()], axis=list(Z), flip=False, accepted=0.002,
                                rejected=0.2),
              "diningtable/01": dict(kind="finite", group=[np.eye(3).tolist(), sy.axis_rotation(Z, 180.0).tolist()],
                                     axis=None, flip=False, accepted=0.014, rejected=0.09),
              "bottle/05": dict(kind="none", group=[np.eye(3).tolist()], axis=None, flip=False, accepted=0.0,
                                rejected=0.024)}


def sym_arrays(scale=1.0, seed=0):
    """arrays() with rotations. A prediction is the label turned by the image's own small angle; a bottle (model 1:
    every turn about z) is first spun about its axis, a table (model 1: a half turn) is turned by 180 degrees on
    every second image. So the plain error of those two classes is large and the symmetry-aware one small."""
    a = arrays(scale, seed)
    rng = np.random.default_rng(seed + 100)
    n = len(a["cls"])
    small = rng.gamma(2.0, 1.5, size=n) * scale
    rot = np.stack([sy.axis_rotation(rng.normal(size=3), rng.uniform(0, 180)) for _ in range(n)])
    pred = np.empty_like(rot)
    for i in range(n):
        own = np.eye(3)
        if a["cls"][i] == 3:
            own = sy.axis_rotation(Z, 40.0 + 280.0 * rng.random())
        elif a["cls"][i] == 7 and i % 2:
            own = sy.axis_rotation(Z, 180.0)
        pred[i] = rot[i] @ own @ sy.axis_rotation((1.0, 0.0, 0.0), small[i])
    cos = (np.einsum("nij,nij->n", pred, rot) - 1) / 2
    return dict(a, pred=pred, rot=rot, err=np.degrees(np.arccos(np.clip(cos, -1, 1))), small=small)


def write_table(path):
    path.write_text(json.dumps(dict(tolerance=0.02, models=SYMMETRIES)))
    return path


def test_with_symmetry_changes_the_error_of_symmetric_models_only():
    a = sym_arrays()
    small = a.pop("small")
    aware = hr.with_symmetry({run("dit"): a}, SYMMETRIES)[run("dit")]["err"]
    plain_classes = ~np.isin(a["cls"], (3, 7))
    assert np.allclose(aware[plain_classes], a["err"][plain_classes], atol=1e-6)
    assert np.allclose(aware[~plain_classes], small[~plain_classes], atol=1e-3)
    assert np.median(a["err"][a["cls"] == 3]) > 40 and np.median(aware[a["cls"] == 3]) < 10
    assert "err" in a and a["err"] is not aware                       # the plain arrays are left as they were


def test_reproduction_compares_the_two_evaluations_of_a_run():
    first, again = arrays(), arrays()
    again["err"] = first["err"].copy()
    again["err"][:36] += 5.0                                        # 36 of 1,440 images moved
    out = hr.reproduction({run("dit"): first, run("i2s"): first}, {run("dit"): again})
    assert set(out) == {run("dit")}
    row = out[run("dit")]
    assert row["first"] == pytest.approx(hr.main_value(first, "uniform", 10))
    assert row["again"] == pytest.approx(hr.main_value(again, "uniform", 10))
    assert row["moved"] == pytest.approx(36 / 1440)
    other = dict(again, src=again["src"][::-1].copy())
    with pytest.raises(ValueError, match="same validation images"):
        hr.reproduction({run("dit"): first}, {run("dit"): other})


def test_report_gets_a_symmetry_section_from_a_second_evaluation(tmp_path):
    (tmp_path / "runs").mkdir()
    campaign(tmp_path / "runs")
    for model, factor in zip(MODELS, [1.0, 1.3, 1.2, 1.15]):
        write(tmp_path / "runs" / "hsym-pack-t4x2-train-a-s01", run(model), arrays(factor))
        again = sym_arrays(factor)
        again.pop("small")
        write(tmp_path / "again" / "k", run(model), again)
    out = tmp_path / "report" / "highsym_training.md"
    args = ["--runs", str(tmp_path / "runs"), "--out", str(out), "--bootstrap", "300"]
    assert hr.main(args) == 0 and "Symmetry-aware" not in out.read_text()
    assert hr.main([*args, "--sym_evals", str(tmp_path / "again"), "--symmetries",
                    str(write_table(tmp_path / "symmetries.json"))]) == 0
    text = out.read_text()
    section = text[text.index("## Symmetry-aware error"):]
    for needle in ("bottle/01", "every turn about one axis", "diningtable/01", "2 poses", "bottle/05",
                   "val-`uniform`, 12 classes, symmetry-aware: **GATr-cos is the best", "The second evaluation",
                   "| bottle | diningtable |"):
        assert needle in section, needle
    aware = hr.with_symmetry({run("gatr_cos"): {k: v for k, v in sym_arrays(1.0).items() if k != "small"}}, SYMMETRIES)
    assert f"{hr.main_value(aware[run('gatr_cos')], 'uniform', 12):.2f}" in section
    assert f"{hr.main_value(arrays(1.0), 'uniform', 10):.2f}" in text[:text.index("## Symmetry-aware error")]
