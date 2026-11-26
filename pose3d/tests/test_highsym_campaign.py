"""The training campaign on high-symmetry-PASCAL3D+: which trainings a session runs, how a finished session is read,
the stop rules, the state on disk, and the runner that talks to Kaggle (faked here)."""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import highsym_campaign as hc  # noqa: E402
import highsym_recipes  # noqa: E402
from highsym_bench import parse_log  # noqa: E402
from highsym_pack import check_jobs  # noqa: E402

A, B = hc.CHAINS["a"], hc.CHAINS["b"]
GATR, DIT, I2S, WIG, WIG1 = ("hsym_gatr_cos_t4x2_s0", "hsym_dit_t4x2_s0", "hsym_i2s_t4x2_s0", "hsym_wignerd_t4x2_s0",
                             "hsym_wignerd_t4x2_s1")


def value(flags, name):
    return flags[flags.index(name) + 1]


def test_constants_are_the_specs():
    assert hc.N_EPOCHS == 100 and hc.FIRST_STOP == {"gatr_cos": 10, "dit": 16, "i2s": 10, "wignerd": 10}
    assert hc.EPOCH_S == {"gatr_cos": 1660, "dit": 1060, "i2s": 380, "wignerd": 405}
    assert (hc.MAX_HOURS, hc.QUOTA_MARGIN, hc.MIN_QUOTA, hc.QUOTA_CAP) == (10.5, 0.5, 1.5, 75.0)
    assert hc.EPOCH_TOLERANCE == 0.20 and hc.MIN_GRAD_SCALE == 1024
    assert A["account"] == "account3" and A["owner"] == "saudabubin" and A["spare"] == ("wignerd", 1)
    assert A["runs"] == [("gatr_cos", 0), ("dit", 0)] and B["runs"] == [("i2s", 0), ("wignerd", 0)]
    assert B["account"] == "account5" and B["owner"] == "avgurpetrovich" and B["spare"] is None


def test_segment_hours():
    assert hc.segment_hours(24.0) == 10.5 and hc.segment_hours(8.5) == 8.0
    assert hc.segment_hours(1.5) == 1.0 and hc.segment_hours(1.4) is None and hc.segment_hours(0.0) is None


def test_slug_and_timeout():
    assert hc.slug("a", 1) == "hsym-pack-t4x2-train-a-s01" and hc.slug("b", 12) == "hsym-pack-t4x2-train-b-s12"
    assert hc.tag("a", 1) == "train-a-s01"
    assert hc.pack_timeout(10.5) == 10.5 * 3600 + 3600 <= 11.6 * 3600      # inside Kaggle's 12 hours


def test_first_session_stops_early_and_has_no_resume():
    jobs = hc.session_jobs(A, {}, 10.5)
    assert [j["name"] for j in jobs] == [GATR, DIT] and [j["gpus"] for j in jobs] == [[0], [1]]
    gatr, dit = (j["flags"] for j in jobs)
    assert value(gatr, "--stop_after_epoch") == "10" and value(dit, "--stop_after_epoch") == "16"
    for flags, model in ((gatr, "gatr_cos"), (dit, "dit")):
        recipe = highsym_recipes.flags(model, "t4x2", 0, n_epochs=100)
        assert flags[:len(recipe)] == recipe and "--resume_from" not in flags
        assert "--epoch_checkpoint" in flags and value(flags, "--segment_hours") == "10.5"
        assert value(flags, "--step_timing") == "10" and value(flags, "--n_epochs") == "100"
    assert "--backbone_fp16_fallback" in gatr and "--backbone_fp16_fallback" not in dit


def test_later_sessions_resume_from_the_previous_kernel():
    progress = {GATR: dict(epochs_done=10, finished=False), DIT: dict(epochs_done=16, finished=False)}
    jobs = hc.session_jobs(A, progress, 8.0)
    assert [j["name"] for j in jobs] == [GATR, DIT]
    for job in jobs:
        assert value(job["flags"], "--resume_from") == f"@prev/{job['name']}.latest.pth"
        assert "--stop_after_epoch" not in job["flags"] and value(job["flags"], "--segment_hours") == "8"


def test_finished_run_leaves_and_the_spare_takes_its_gpu():
    progress = {GATR: dict(epochs_done=71, finished=False), DIT: dict(epochs_done=100, finished=True)}
    jobs = hc.session_jobs(A, progress, 10.5)
    assert [(j["name"], j["gpus"]) for j in jobs] == [(GATR, [0]), (WIG1, [1])]
    spare = jobs[1]["flags"]
    assert value(spare, "--seed") == "1" and "--resume_from" not in spare and "--stop_after_epoch" not in spare
    progress[WIG1] = dict(epochs_done=88, finished=False)
    again = hc.session_jobs(A, progress, 10.5)
    assert value(again[1]["flags"], "--resume_from") == f"@prev/{WIG1}.latest.pth"
    progress[WIG1] = dict(epochs_done=100, finished=True)
    assert [j["name"] for j in hc.session_jobs(A, progress, 10.5)] == [GATR]


def test_a_started_spare_is_finished_after_the_main_runs():
    done = {GATR: dict(epochs_done=100, finished=True), DIT: dict(epochs_done=100, finished=True)}
    assert hc.chain_done(A, done) and hc.session_jobs(A, done, 10.5) == []      # a spare that never began is dropped
    done[WIG1] = dict(epochs_done=97, finished=False)
    assert not hc.chain_done(A, done)
    (job,) = hc.session_jobs(A, done, 10.5)
    assert job["name"] == WIG1 and job["gpus"] == [0] and "--resume_from" in job["flags"]
    done[WIG1] = dict(epochs_done=100, finished=True)
    assert hc.chain_done(A, done)


def test_chain_b_has_no_spare():
    progress = {I2S: dict(epochs_done=100, finished=True), WIG: dict(epochs_done=98, finished=False)}
    assert [(j["name"], j["gpus"]) for j in hc.session_jobs(B, progress, 10.5)] == [(WIG, [1])]
    assert not hc.chain_done(B, progress)
    progress[WIG] = dict(epochs_done=100, finished=True)
    assert hc.chain_done(B, progress) and hc.session_jobs(B, progress, 10.5) == []


def test_jobs_pass_the_pack_check():
    for chain, progress in ((A, {}), (B, {}), (A, {GATR: dict(epochs_done=50, finished=False),
                                                    DIT: dict(epochs_done=100, finished=True)})):
        check_jobs(hc.session_jobs(chain, progress, 10.5), 2)


def log_of(epochs, losses, train_s, resumed=None, segment=True, final=False, scales=(65536,), n=100):
    lines = ["something the trainer printed"]
    if resumed:
        lines.append(f"RESUMED from /kaggle/input/notebooks/x/y/run.latest.pth at epoch {resumed} / {n}")
    for epoch, loss, seconds in zip(epochs, losses, train_s):
        lines += [f"GRAD_SCALE scale={scales[min(epoch - epochs[0], len(scales) - 1)]}",
                  f"EPOCH_CHECKPOINT epoch={epoch} path=/kaggle/working/run.latest.pth bytes=1",
                  f"EPOCH_TIMING epoch={epoch} train_s={seconds:.3f} val_loss_s=0.000 eval_s=0.000 total_s={seconds + 1:.3f}",
                  f"EPOCH_METRICS epoch={epoch} train_loss={loss} val_loss=nan mre=nan"]
    if segment:
        lines.append(f"SEGMENT_DONE: epochs {epochs[0]}..{epochs[-1]} of {n}; continue with --resume_from")
    if final:
        lines += ["HS_CHECKPOINT /kaggle/working/run.final.pth",
                  "HS_FINAL variant=all classes=10 median=3.000 class_mean=4.000 acc5=0.7 acc15=0.9 acc30=1.0 n=6545"]
    return "\n".join(lines) + "\n"


def row_of(name, log, rc=0):
    parsed = parse_log(log)
    return dict(name=name, gpus=[0], flags=[], rc=rc, wall_s=1.0, error=None, metrics=parsed["metrics"],
                epochs=parsed["epochs"], epoch_times=parsed["epoch_times"], startup=parsed["startup"])


def read(name, **kwargs):
    rc = kwargs.pop("rc", 0)
    log = log_of(**kwargs)
    return hc.read_job(row_of(name, log, rc), log)


def test_read_job_parses_a_real_log_excerpt():
    job = read(GATR, epochs=[11, 12, 13], losses=[0.5, 0.48, 0.47], train_s=[1900.0, 1650.0, 1670.0], resumed=11,
               scales=(65536, 8192, 16384))
    assert job["name"] == GATR and job["model"] == "gatr_cos" and job["rc"] == 0
    assert job["epochs_done"] == 13 and job["resumed_at"] == 11 and job["segment_done"] and not job["finished"]
    assert job["losses"] == {11: 0.5, 12: 0.48, 13: 0.47} and job["min_grad_scale"] == 8192 and not job["nonfinite"]
    assert job["epoch_s"] == 1660.0                                   # the median of the epochs after the session's first
    done = read(WIG1, epochs=[99, 100], losses=[0.2, 0.2], train_s=[400.0, 410.0], resumed=99, segment=False, final=True)
    assert done["finished"] and not done["segment_done"] and done["model"] == "wignerd" and done["epochs_done"] == 100
    assert done["epoch_s"] == 410.0
    crashed = hc.read_job(row_of(DIT, "Traceback ...\n", rc=1), "Traceback ...\n")
    assert crashed["epochs_done"] is None and crashed["epoch_s"] is None and crashed["min_grad_scale"] is None
    nan = read(I2S, epochs=[1, 2], losses=["nan", 0.4], train_s=[380.0, 380.0])
    assert nan["nonfinite"]


def clean_first():
    return [read(GATR, epochs=list(range(1, 11)), losses=[1.0 - 0.05 * i for i in range(10)], train_s=[2100.0] + [1660.0] * 9),
            read(DIT, epochs=list(range(1, 17)), losses=[2.0 - 0.05 * i for i in range(16)], train_s=[1300.0] + [1100.0] * 15)]


def test_judge_accepts_a_clean_session():
    assert hc.judge(clean_first(), {}, first_session=True) == []
    before = hc.advance({}, clean_first())
    assert before[GATR]["epochs_done"] == 10 and before[DIT]["epochs_done"] == 16 and not before[GATR]["finished"]
    later = [read(GATR, epochs=[11, 12], losses=[0.52, 0.5], train_s=[1700.0, 1650.0], resumed=11),
             read(DIT, epochs=[17, 18], losses=[1.18, 1.15], train_s=[1100.0, 1090.0], resumed=17)]
    assert hc.judge(later, before, first_session=False) == []
    after = hc.advance(before, later)
    assert after[GATR]["epochs_done"] == 12 and after[GATR]["losses"][-3:] == [0.55, 0.52, 0.5]


def reasons(jobs, before=None, first=False):
    return " | ".join(hc.judge(jobs, before or {}, first_session=first))


def test_judge_names_each_stop_rule():
    before = hc.advance({}, clean_first())
    resumed = dict(epochs=[11, 12], losses=[0.52, 0.5], train_s=[1700.0, 1650.0], resumed=11)
    assert "exit code 1" in reasons([read(GATR, rc=1, **resumed)], before)
    assert "not a number" in reasons([read(GATR, **{**resumed, "losses": [0.52, "nan"]})], before)
    killed = reasons([read(GATR, **{**resumed, "segment": False})], before)
    assert "SEGMENT_DONE" in killed and GATR in killed                 # Kaggle's time limit, not a planned end
    assert "epoch 11" in reasons([read(GATR, **{**resumed, "resumed": 1})], before)      # it began again from the start
    assert "epoch 11" in reasons([read(GATR, **{**resumed, "resumed": None})], before)   # it did not resume at all
    assert "resumed" in reasons([read(GATR, epochs=[1, 2], losses=[1.0, 0.9], train_s=[1700.0, 1650.0], resumed=5)], {})
    jump = reasons([read(GATR, **{**resumed, "losses": [0.9, 0.5]})], before)            # 0.55 -> 0.9 after 0.05 steps
    assert "loss" in jump and "0.9" in jump
    slow = [read(GATR, epochs=list(range(1, 11)), losses=[1.0] * 10, train_s=[2100.0] + [2100.0] * 9)]
    assert "forecast" in reasons(slow, first=True) and reasons(slow, first=False) == ""
    fast = [read(I2S, epochs=list(range(1, 11)), losses=[1.0] * 10, train_s=[300.0] * 10)]
    assert "forecast" in reasons(fast, first=True)
    scale = reasons([read(GATR, **{**resumed, "scales": (65536, 512)})], before)
    assert "GradScaler" in scale and "512" in scale
    assert reasons([read(DIT, epochs=[17, 18], losses=[1.18, 1.15], train_s=[1100.0, 1090.0], resumed=17,
                         scales=(65536, 512))], before) == ""           # the rule is GATr-cos's
    crashed = hc.read_job(row_of(DIT, "Traceback\n", rc=1), "Traceback\n")
    assert "exit code 1" in reasons([crashed], before)


def test_advance_keeps_what_a_crashed_session_did_not_change():
    before = hc.advance({}, clean_first())
    crashed = hc.read_job(row_of(DIT, "Traceback\n", rc=1), "Traceback\n")
    after = hc.advance(before, [crashed])
    assert after[DIT] == before[DIT] and after[GATR] == before[GATR]
    final = read(DIT, epochs=[99, 100], losses=[0.3, 0.3], train_s=[1100.0, 1100.0], resumed=99, segment=False, final=True)
    assert hc.advance(before, [final])[DIT]["finished"]


def test_state_round_trip_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / "deep" / "campaign.json"
    state = hc.new_state()
    assert set(state["chains"]) == {"a", "b"} and state["chains"]["a"] == dict(sessions=[], halted=[], progress={})
    hc.save_state(path, state)
    assert hc.load_state(path) == state and hc.load_state(tmp_path / "none.json") == hc.new_state()
    state["chains"]["a"]["halted"] = ["stopped"]

    def broken(obj, f, **kwargs):
        f.write('{"chains": ')
        raise OSError("disk full")

    monkeypatch.setattr(json, "dump", broken)
    with pytest.raises(OSError):
        hc.save_state(path, state)
    monkeypatch.undo()
    assert hc.load_state(path) == hc.new_state()                      # the file on disk is still the earlier one
    assert [p.name for p in path.parent.iterdir()] == ["campaign.json"]


def test_quota_spent_adds_the_sessions():
    state = hc.new_state()
    state["chains"]["a"]["sessions"] = [dict(quota_before=24.0, quota_after=19.1, hours=5.0),
                                        dict(quota_before=19.1, quota_after=None, hours=10.5)]
    state["chains"]["b"]["sessions"] = [dict(quota_before=22.6, quota_after=21.4, hours=1.5)]
    assert math.isclose(hc.quota_spent(state), 4.9 + 10.5 + 1.2)
