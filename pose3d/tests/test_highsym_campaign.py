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



REAL_CALL = hc.Kaggle._call                         # for the one test that fakes the process it starts


@pytest.fixture(autouse=True)
def no_real_kaggle(monkeypatch):
    """No test of this file may reach Kaggle or build a real kernel. On 2026-11-26 two tests called hc.main before the
    code they were written for existed (the red step), main ran a real pass and pushed a real session."""
    def refuse(*args, **kwargs):
        raise AssertionError("a test reached the real Kaggle wrapper or the real kernel generator")

    monkeypatch.setattr(hc.Kaggle, "_call", refuse)
    monkeypatch.setattr(hc, "make_kernel", refuse)


def test_tests_cannot_reach_kaggle(tmp_path):
    with pytest.raises(AssertionError, match="real Kaggle"):
        hc.Kaggle().quota("account3")
    with pytest.raises(AssertionError, match="real Kaggle"):
        hc.make_kernel("someone", "hsym-pack-t4x2-x", [], 1, None, tmp_path)
    # and main, should it get as far as a pass, only logs the refusals and pushes nothing
    path = tmp_path / "campaign.json"
    hc.save_state(path, hc.new_state())
    assert hc.main(["--state", str(path), "--once"]) == 0
    assert hc.load_state(path)["chains"]["a"]["sessions"] == []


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
    assert hc.pack_timeout(10.5) == 10.5 * 3600 + 4500 <= 11.8 * 3600      # room for GATr-cos's final evaluation, inside 12 h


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
    assert job["grad_scales"] == [65536, 8192, 16384]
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
    assert hc.judge(clean_first(), {}, 1) == ([], [])
    before = hc.advance({}, clean_first())
    assert before[GATR]["epochs_done"] == 10 and before[DIT]["epochs_done"] == 16 and not before[GATR]["finished"]
    later = [read(GATR, epochs=[11, 12], losses=[0.52, 0.5], train_s=[1700.0, 1650.0], resumed=11),
             read(DIT, epochs=[17, 18], losses=[1.18, 1.15], train_s=[1100.0, 1090.0], resumed=17)]
    assert hc.judge(later, before, 2) == ([], [])
    after = hc.advance(before, later)
    assert after[GATR]["epochs_done"] == 12 and after[GATR]["losses"][-3:] == [0.55, 0.52, 0.5]


def reasons(jobs, before=None, first=False, no=2):
    return " | ".join(hc.judge(jobs, before or {}, 1 if first else no)[0])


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
    jumped = [read(GATR, **{**resumed, "losses": [0.9, 0.5]})]                          # 0.55 -> 0.9 after 0.05 steps
    jump = reasons(jumped, before)
    assert "loss" in jump and "0.9" in jump
    # The loss rule halts at the first resume (the design's "second session"); later a resume is another draw of the
    # data order, so there it is a warning in the log and the chain goes on.
    halting, warned = hc.judge(jumped, before, 5)
    assert halting == [] and len(warned) == 1 and "0.9" in warned[0]
    assert "epoch 11" in reasons([read(GATR, **{**resumed, "resumed": 1})], before, no=5)   # the epoch check stays
    slow = [read(GATR, epochs=list(range(1, 11)), losses=[1.0] * 10, train_s=[2100.0] + [2100.0] * 9)]
    assert "forecast" in reasons(slow, first=True) and reasons(slow, first=False) == ""
    fast = [read(I2S, epochs=list(range(1, 11)), losses=[1.0] * 10, train_s=[300.0] * 10)]
    assert "forecast" in reasons(fast, first=True)
    scale = reasons([read(GATR, **{**resumed, "scales": (65536, 512)})], before)
    assert "GradScaler" in scale and "512" in scale
    # The very first epoch of a run is set aside: the check kernel of 2026-11-26 saw GATr-cos skip 3 of its first 20
    # steps (scale 8192), so epoch 1 may well go below the limit without anything being wrong later. It warns.
    early = [read(GATR, epochs=list(range(1, 11)), losses=[1.0 - 0.05 * i for i in range(10)],
                  train_s=[2100.0] + [1660.0] * 9, scales=(256, 16384))]
    halting, warned = hc.judge(early, {}, 1)
    assert halting == [] and len(warned) == 1 and "256" in warned[0] and "first epoch" in warned[0]
    later_low = [read(GATR, epochs=list(range(1, 11)), losses=[1.0 - 0.05 * i for i in range(10)],
                      train_s=[2100.0] + [1660.0] * 9, scales=(256, 16384, 512))]
    assert "512" in " ".join(hc.judge(later_low, {}, 1)[0])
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


def test_a_session_that_only_evaluated_finishes_the_run():
    """All 100 epochs were done, the final evaluation died; the next session resumes at "epoch 101", only evaluates
    and prints HS_FINAL without one EPOCH_METRICS line."""
    before = {DIT: dict(epochs_done=100, finished=False, losses=[0.3] * 100)}
    log = ("RESUMED from /kaggle/input/x/run.latest.pth at epoch 101 / 100\nHS_CHECKPOINT /kaggle/working/run.final.pth\n"
           "HS_FINAL variant=all classes=10 median=3.000 class_mean=4.000 acc5=0.7 acc15=0.9 acc30=1.0 n=6545\n")
    job = hc.read_job(row_of(DIT, log), log)
    assert job["epochs_done"] is None and job["finished"]
    assert hc.judge([job], before, 7) == ([], [])
    after = hc.advance(before, [job])
    assert after[DIT]["finished"] and after[DIT]["epochs_done"] == 100 and hc.chain_done(B, {I2S: after[DIT], WIG: after[DIT]})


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


def test_quota_spent_uses_the_clock_across_the_weekly_refresh():
    state = hc.new_state()
    # 8.5 h before, 27 h after: the quota was refilled while the session ran (7 hours on the clock).
    state["chains"]["a"]["sessions"] = [dict(quota_before=8.5, quota_after=27.0, hours=8.0, pushed_at=1000.0, closed_at=1000.0 + 7 * 3600),
                                        dict(quota_before=27.0, quota_after=None, hours=10.5, pushed_at=5000.0, closed_at=5000.0 + 5 * 3600),
                                        dict(quota_before=27.0, quota_after=None, hours=10.5, pushed_at=9000.0)]
    assert math.isclose(hc.quota_spent(state), 7.0 + 5.0 + 10.5)


# ---- the runner, with Kaggle faked ----------------------------------------------------------------------------------

class FakeKaggle:
    """Answers from tables; records every push. `outputs[ref]` is {job name: log} of a finished session."""

    def __init__(self, quota=None):
        self.quotas = dict(quota or {"account3": 24.0, "account5": 22.6})
        self.statuses, self.outputs, self.pushes, self.push_result, self.fetches = {}, {}, [], {}, []

    def quota(self, account):
        return self.quotas.get(account)

    def status(self, account, ref):
        return self.statuses.get(ref, "NOT_FOUND")

    def push(self, account, directory):
        ref = json.loads((Path(directory) / "kernel.json").read_text())["ref"]
        self.pushes.append((account, ref))
        ok, text, status = self.push_result.get(ref, (True, "Kernel version 1 successfully pushed.", "QUEUED"))
        if status:
            self.statuses[ref] = status
        return ok, text

    def fetch(self, account, ref, directory, pattern):
        self.fetches.append(ref)
        logs = self.outputs.get(ref)
        if logs is None:
            return
        Path(directory).mkdir(parents=True, exist_ok=True)
        rows = []
        for name, (log, rc) in logs.items():
            (Path(directory) / f"pack_{name}.log").write_text(log)
            rows.append(row_of(name, log, rc))
        (Path(directory) / "pack.json").write_text(json.dumps(rows))


def fake_make_kernel(calls):
    def make(owner, slug, jobs, timeout, resume_kernel, out):
        calls.append(dict(owner=owner, slug=slug, jobs=jobs, timeout=timeout, resume_kernel=resume_kernel))
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "kernel.json").write_text(json.dumps(dict(ref=f"{owner}/{slug}")))
        return out
    return make


@pytest.fixture
def world(tmp_path):
    kaggle, calls, saves = FakeKaggle(), [], []
    state = hc.new_state()

    def run(now=1000.0, **kwargs):
        return hc.step(state, kaggle, fake_make_kernel(calls), now, tmp_path / "runs",
                       save=lambda: saves.append(json.loads(json.dumps(state))), **kwargs)

    return dict(kaggle=kaggle, calls=calls, saves=saves, state=state, run=run, out=tmp_path / "runs")


REF_A1, REF_B1 = "saudabubin/hsym-pack-t4x2-train-a-s01", "avgurpetrovich/hsym-pack-t4x2-train-b-s01"
REF_A2 = "saudabubin/hsym-pack-t4x2-train-a-s02"
FIRST_A = {GATR: (log_of(list(range(1, 11)), [1.0 - 0.05 * i for i in range(10)], [2100.0] + [1660.0] * 9), 0),
           DIT: (log_of(list(range(1, 17)), [2.0 - 0.05 * i for i in range(16)], [1300.0] + [1100.0] * 15), 0)}


def test_first_step_pushes_one_session_per_chain(world):
    lines = world["run"]()
    assert world["kaggle"].pushes == [("account3", REF_A1), ("account5", REF_B1)]
    a, b = world["calls"]
    assert a["owner"] == "saudabubin" and a["slug"] == "hsym-pack-t4x2-train-a-s01" and a["resume_kernel"] is None
    assert a["timeout"] == hc.pack_timeout(10.5) and [j["name"] for j in a["jobs"]] == [GATR, DIT]
    assert b["owner"] == "avgurpetrovich" and [j["name"] for j in b["jobs"]] == [I2S, WIG]
    session = world["state"]["chains"]["a"]["sessions"][0]
    assert session["no"] == 1 and session["ref"] == REF_A1 and session["status"] == "QUEUED"
    assert session["hours"] == 10.5 and session["quota_before"] == 24.0 and session["jobs"] == [GATR, DIT]
    assert any("pushed" in line and REF_A1 in line for line in lines)


def test_running_session_is_only_polled(world):
    world["run"]()
    world["kaggle"].statuses[REF_A1] = world["kaggle"].statuses[REF_B1] = "RUNNING"
    world["run"](now=2000.0)
    assert len(world["kaggle"].pushes) == 2 and world["kaggle"].fetches == []
    assert world["state"]["chains"]["a"]["sessions"][0]["status"] == "RUNNING"


def test_complete_session_is_judged_and_the_next_one_resumes(world):
    world["run"](only="a")
    kaggle = world["kaggle"]
    kaggle.statuses[REF_A1], kaggle.outputs[REF_A1], kaggle.quotas["account3"] = "COMPLETE", FIRST_A, 19.0
    world["run"](now=20000.0, only="a")
    chain = world["state"]["chains"]["a"]
    first, second = chain["sessions"]
    assert first["status"] == "DONE" and first["quota_after"] == 19.0 and first["reasons"] == []
    assert chain["progress"][GATR]["epochs_done"] == 10 and chain["progress"][DIT]["epochs_done"] == 16
    assert chain["halted"] == [] and kaggle.pushes[-1] == ("account3", REF_A2)
    call = world["calls"][-1]
    assert call["resume_kernel"] == REF_A1 and second["hours"] == 10.5 and second["quota_before"] == 19.0
    assert all(any(f == f"@prev/{j['name']}.latest.pth" for f in j["flags"]) for j in call["jobs"])
    assert (world["out"] / "hsym-pack-t4x2-train-a-s01" / "pack.json").exists()


def test_stop_rule_halts_the_chain_and_not_the_other(world):
    world["run"]()
    kaggle = world["kaggle"]
    slow = dict(FIRST_A, **{GATR: (log_of(list(range(1, 11)), [1.0] * 10, [2400.0] * 10), 0)})
    kaggle.statuses[REF_A1], kaggle.outputs[REF_A1] = "COMPLETE", slow
    kaggle.statuses[REF_B1] = "RUNNING"
    lines = world["run"](now=20000.0)
    chain = world["state"]["chains"]["a"]
    assert chain["halted"] and "forecast" in chain["halted"][0] and len(chain["sessions"]) == 1
    assert any("HALT" in line and "forecast" in line for line in lines)
    assert world["state"]["chains"]["b"]["halted"] == []
    world["run"](now=30000.0)
    assert len(kaggle.pushes) == 2 and len(chain["sessions"]) == 1          # a halted chain is left alone


def test_error_status_halts_with_what_the_session_left(world):
    world["run"](only="a")
    kaggle = world["kaggle"]
    kaggle.statuses[REF_A1] = "ERROR"
    kaggle.outputs[REF_A1] = {GATR: (log_of([1, 2], [1.0, 0.9], [1700.0, 1660.0], segment=False), 1), DIT: FIRST_A[DIT]}
    world["run"](now=5000.0, only="a")
    chain = world["state"]["chains"]["a"]
    assert chain["halted"][0] == "kernel status ERROR" and any("exit code 1" in r for r in chain["halted"])
    assert chain["progress"][GATR]["epochs_done"] == 2 and chain["progress"][DIT]["epochs_done"] == 16
    assert len(kaggle.pushes) == 1


def test_a_session_without_output_is_asked_again_then_halts(world):
    world["run"](only="a")
    world["kaggle"].statuses[REF_A1] = "ERROR"                      # it died before the pack wrote anything
    for i in range(hc.FETCH_ATTEMPTS - 1):
        world["run"](now=5000.0 + i, only="a")
        assert world["state"]["chains"]["a"]["halted"] == []
    world["run"](now=6000.0, only="a")
    halted = world["state"]["chains"]["a"]["halted"]
    assert halted and "pack.json" in halted[-1] and world["kaggle"].fetches.count(REF_A1) == hc.FETCH_ATTEMPTS


def test_low_quota_waits_without_pushing(world):
    world["kaggle"].quotas = {"account3": 1.2, "account5": None}
    lines = world["run"]()
    assert world["kaggle"].pushes == [] and world["state"]["chains"]["a"]["sessions"] == []
    assert any("waiting" in line and "1.2" in line for line in lines)
    assert any("quota unknown" in line for line in lines)
    world["kaggle"].quotas["account3"] = 8.5
    world["run"](only="a")
    assert world["state"]["chains"]["a"]["sessions"][0]["hours"] == 8.0


def test_pushing_state_is_saved_before_the_push_and_not_pushed_twice(world):
    kaggle = world["kaggle"]
    original = kaggle.push

    def dies(account, directory):
        original(account, directory)                               # Kaggle took the kernel ...
        raise KeyboardInterrupt                                    # ... and the campaign was killed before it knew

    kaggle.push = dies
    with pytest.raises(KeyboardInterrupt):
        world["run"](only="a")
    assert world["saves"][-1]["chains"]["a"]["sessions"][0]["status"] == "PUSHING"   # on disk before the push
    kaggle.push = original
    world["state"]["chains"]["a"] = world["saves"][-1]["chains"]["a"]                # the restart reads the file
    kaggle.statuses[REF_A1] = "RUNNING"
    world["run"](now=2000.0, only="a")
    assert kaggle.pushes == [("account3", REF_A1)]
    assert world["state"]["chains"]["a"]["sessions"][0]["status"] == "RUNNING"


def test_push_that_never_reached_kaggle_is_repeated(world):
    kaggle = world["kaggle"]
    kaggle.push_result[REF_A1] = (False, "HTTPSConnectionPool: Max retries exceeded", None)
    world["run"](only="a")
    assert world["state"]["chains"]["a"]["sessions"][0]["status"] == "PUSHING"
    del kaggle.push_result[REF_A1]
    world["run"](now=2000.0, only="a")
    assert kaggle.pushes == [("account3", REF_A1)] * 2 and len(world["state"]["chains"]["a"]["sessions"]) == 1
    assert world["state"]["chains"]["a"]["sessions"][0]["status"] == "QUEUED"


def test_push_error_that_started_the_kernel_is_adopted(world):
    world["kaggle"].push_result[REF_A1] = (False, "Expecting value: line 1 column 1 (char 0)", "RUNNING")
    world["run"](only="a")
    assert world["state"]["chains"]["a"]["sessions"][0]["status"] == "RUNNING"
    world["run"](now=2000.0, only="a")
    assert world["kaggle"].pushes == [("account3", REF_A1)]


def test_unknown_status_changes_nothing(world):
    world["run"](only="a")
    world["kaggle"].statuses[REF_A1] = "UNKNOWN"
    before = json.dumps(world["state"], sort_keys=True)
    world["run"](now=2000.0, only="a")
    assert json.dumps(world["state"], sort_keys=True) == before and len(world["kaggle"].pushes) == 1
    world["state"]["chains"]["a"]["sessions"][0]["status"] = "PUSHING"       # even for a push it is not sure of
    world["run"](now=3000.0, only="a")
    assert len(world["kaggle"].pushes) == 1


def test_finished_chain_is_left_alone_and_the_quota_cap_halts_both(world):
    state = world["state"]
    state["chains"]["b"]["progress"] = {I2S: dict(epochs_done=100, finished=True, losses=[]),
                                        WIG: dict(epochs_done=100, finished=True, losses=[])}
    world["run"](only="b")
    assert world["kaggle"].pushes == []
    assert hc.campaign_over(state, only="b") and not hc.campaign_over(state)
    world["run"](only="a")
    kaggle = world["kaggle"]
    state["chains"]["a"]["sessions"][0]["quota_before"] = 100.0              # an absurd bill
    kaggle.statuses[REF_A1], kaggle.outputs[REF_A1], kaggle.quotas["account3"] = "COMPLETE", FIRST_A, 19.0
    world["run"](now=20000.0)
    assert all("quota" in state["chains"][c]["halted"][-1] for c in ("a", "b"))
    assert len(kaggle.pushes) == 1 and hc.campaign_over(state)


def test_dry_run_sends_nothing(tmp_path, capsys):
    assert hc.main(["--state", str(tmp_path / "s.json"), "--dry_run"]) == 0
    out = capsys.readouterr().out
    assert not (tmp_path / "s.json").exists()
    for text in ("hsym-pack-t4x2-train-a-s01", "hsym-pack-t4x2-train-b-s01", GATR, DIT, I2S, WIG, "--stop_after_epoch 16",
                 "gpus [0]", "gpus [1]", "account3", "account5"):
        assert text in out, text
    assert out.count("--stop_after_epoch 10") == 3


def test_kaggle_answers_are_read_conservatively():
    assert hc.parse_status('x has status "KernelWorkerStatus.RUNNING"') == "RUNNING"
    assert hc.parse_status('x has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"') == "CANCEL_ACKNOWLEDGED"
    missing = "Cannot access kernel 'a/b' (Permission 'kernels.get' was denied). The most likely cause is a wrong kernel slug."
    assert hc.parse_status(missing) == "MISSING"
    assert hc.parse_status("HTTPSConnectionPool(host='api.kaggle.com'): Max retries exceeded") == "UNKNOWN"
    assert hc.parse_status("") == "UNKNOWN"
    listed = "ref,title,author,lastRunTime,totalVotes\na/hsym-pack-t4x2-train-a-s01,t,A,2026,0\n"
    assert hc.listed(listed, "a/hsym-pack-t4x2-train-a-s01") is True
    assert hc.listed("ref,title,author,lastRunTime,totalVotes\na/other,t,A,2026,0\n", "a/hsym-pack-t4x2-train-a-s01") is False
    assert hc.listed("Not found\n", "a/hsym-pack-t4x2-train-a-s01") is False
    assert hc.listed("HTTPSConnectionPool: Max retries exceeded", "a/b") is None      # no answer: not "absent"
    quota = '[{"resource": "GPU", "used": "5.98h", "remaining": "24.02h", "total": "30.00h"}, {"resource": "TPU", "remaining": "20.00h"}]'
    assert hc.parse_quota(quota) == 24.02 and hc.parse_quota("SSLError") is None and hc.parse_quota("[]") is None


def test_status_says_not_found_only_when_the_listing_agrees(monkeypatch):
    answers = {}
    kaggle = hc.Kaggle(kg="kg.py")
    monkeypatch.setattr(kaggle, "_call", lambda account, *args, **kw: answers[args[1]])
    missing = (0, "Cannot access kernel 'a/b' (Permission 'kernels.get' was denied).")
    answers.update(status=missing, list=(0, "Not found\n"))
    assert kaggle.status("account3", "a/b") == "NOT_FOUND"
    answers["list"] = (0, "ref,title\na/b,t\n")
    assert kaggle.status("account3", "a/b") == "UNKNOWN"              # it exists: the status call was wrong
    answers["list"] = (1, "timeout")
    assert kaggle.status("account3", "a/b") == "UNKNOWN"
    answers["status"] = (0, 'a/b has status "KernelWorkerStatus.COMPLETE"')
    assert kaggle.status("account3", "a/b") == "COMPLETE"
    answers["push"] = (0, "Kernel version 1 successfully pushed.  Please check progress at https://...")
    assert kaggle.push("account3", "dir") == (True, answers["push"][1])
    answers["push"] = (0, "Kernel push error: Maximum batch GPU session count of 2 reached.")
    assert kaggle.push("account3", "dir")[0] is False


# ---- what the review of the runner found ----------------------------------------------------------------------------

def test_a_session_whose_log_is_not_fetched_is_not_judged(world):
    world["run"](only="a")
    kaggle = world["kaggle"]
    kaggle.statuses[REF_A1], kaggle.outputs[REF_A1] = "COMPLETE", FIRST_A
    fetch = kaggle.fetch

    def partial(account, ref, directory, pattern):
        fetch(account, ref, directory, pattern)
        (Path(directory) / f"pack_{DIT}.log").unlink()                # the download stopped after pack.json
    kaggle.fetch = partial
    lines = world["run"](now=5000.0, only="a")
    chain = world["state"]["chains"]["a"]
    assert chain["halted"] == [] and chain["sessions"][0]["status"] != "DONE" and chain["progress"] == {}
    assert any("not fetched" in line for line in lines)
    kaggle.fetch = fetch
    world["run"](now=6000.0, only="a")
    assert chain["sessions"][0]["status"] == "DONE" and chain["progress"][DIT]["epochs_done"] == 16


def test_a_finished_run_needs_its_arrays(world):
    world["state"]["chains"]["b"]["progress"] = {I2S: dict(epochs_done=98, finished=False, losses=[0.3] * 98),
                                                 WIG: dict(epochs_done=100, finished=True, losses=[])}
    world["state"]["chains"]["b"]["sessions"] = [dict(no=1, slug="hsym-pack-t4x2-train-b-s01", ref=REF_B1, status="DONE",
                                                      hours=10.5, quota_before=22.6, quota_after=12.0, jobs=[I2S, WIG],
                                                      epochs={I2S: 98, WIG: 100}, pushed_at=0.0, closed_at=1.0)]
    world["run"](only="b")
    ref = "avgurpetrovich/hsym-pack-t4x2-train-b-s02"
    kaggle = world["kaggle"]
    kaggle.statuses[ref] = "COMPLETE"
    kaggle.outputs[ref] = {I2S: (log_of([99, 100], [0.3, 0.3], [380.0, 380.0], resumed=99, segment=False, final=True), 0)}
    world["run"](now=5000.0, only="b")
    chain = world["state"]["chains"]["b"]
    assert chain["sessions"][1]["status"] != "DONE" and chain["halted"] == []      # HS_FINAL in the log, no npz yet
    (world["out"] / "hsym-pack-t4x2-train-b-s02" / f"{I2S}.hs_eval.npz").write_bytes(b"npz")
    world["run"](now=6000.0, only="b")
    assert chain["sessions"][1]["status"] == "DONE" and chain["progress"][I2S]["finished"] and hc.chain_done(B, chain["progress"])


def test_a_kernel_the_state_does_not_know_halts_instead_of_being_pushed_over(world):
    """A fresh state (a wrong --state path, say) while the first sessions are running on Kaggle."""
    world["kaggle"].statuses[REF_A1] = "RUNNING"
    lines = world["run"](only="a")
    chain = world["state"]["chains"]["a"]
    assert world["kaggle"].pushes == [] and chain["sessions"] == []
    assert chain["halted"] and "already exists" in chain["halted"][0] and REF_A1 in chain["halted"][0]
    assert any("HALT" in line for line in lines)


def test_no_answer_about_a_new_kernel_means_wait(world):
    world["kaggle"].statuses[REF_A1] = "UNKNOWN"
    lines = world["run"](only="a")
    assert world["kaggle"].pushes == [] and world["state"]["chains"]["a"] == dict(sessions=[], halted=[], progress={})
    assert any("no answer" in line for line in lines)


def test_the_next_session_mounts_the_last_one_that_left_checkpoints(world):
    world["run"](only="a")
    kaggle = world["kaggle"]
    kaggle.statuses[REF_A1], kaggle.outputs[REF_A1] = "COMPLETE", FIRST_A
    world["run"](now=20000.0, only="a")                               # session 2 pushed, resumes session 1
    kaggle.statuses[REF_A2] = "ERROR"                                 # it died before the pack wrote anything
    for i in range(hc.FETCH_ATTEMPTS):
        world["run"](now=30000.0 + i, only="a")
    chain = world["state"]["chains"]["a"]
    assert chain["halted"]
    chain["halted"] = []                                              # the user looked and lets it go on
    world["run"](now=40000.0, only="a")
    assert world["calls"][-1]["slug"] == "hsym-pack-t4x2-train-a-s03" and world["calls"][-1]["resume_kernel"] == REF_A1


def test_changed_training_code_halts_before_the_next_session(world):
    world["run"](only="a")
    assert world["state"]["commit"]                                   # the code of the first session is the campaign's
    kaggle = world["kaggle"]
    kaggle.statuses[REF_A1], kaggle.outputs[REF_A1] = "COMPLETE", FIRST_A
    world["run"](now=20000.0, only="a", code_changed=lambda pinned: ["pose3d/pose3d/engine/trainer.py"])
    chain = world["state"]["chains"]["a"]
    assert len(chain["sessions"]) == 1 and len(kaggle.pushes) == 1
    assert chain["halted"] and "trainer.py" in chain["halted"][0] and world["state"]["commit"] in chain["halted"][0]


def test_an_exception_in_one_chain_does_not_stop_the_other(world):
    def make(owner, slug, jobs, timeout, resume_kernel, out):
        if owner == "saudabubin":
            raise SystemExit(2)                                       # argparse's error inside the kernel generator
        return fake_make_kernel(world["calls"])(owner, slug, jobs, timeout, resume_kernel, out)

    lines = hc.step(world["state"], world["kaggle"], make, 1000.0, world["out"])
    assert world["kaggle"].pushes == [("account5", REF_B1)]
    assert any("ERROR chain a" in line and "SystemExit" in line for line in lines)
    assert world["state"]["chains"]["a"]["sessions"][0]["status"] == "PUSHING"       # looked at again on the next pass


def test_unanswered_status_is_logged_once_per_streak(world):
    world["run"](only="a")
    world["kaggle"].statuses[REF_A1] = "UNKNOWN"
    memo = {}
    first = world["run"](now=2000.0, only="a", memo=memo)
    second = world["run"](now=3000.0, only="a", memo=memo)
    assert any("no answer" in line and REF_A1 in line for line in first) and second == []
    world["kaggle"].statuses[REF_A1] = "RUNNING"
    world["run"](now=4000.0, only="a", memo=memo)
    world["kaggle"].statuses[REF_A1] = "UNKNOWN"
    assert any("no answer" in line for line in world["run"](now=5000.0, only="a", memo=memo))


def test_starting_needs_the_state_file_or_new(tmp_path, capsys):
    with pytest.raises(SystemExit):
        hc.main(["--state", str(tmp_path / "typo" / "campaign.json"), "--once"])
    assert "--new" in capsys.readouterr().err and not (tmp_path / "typo").exists()


def test_two_campaigns_cannot_share_a_state_file(tmp_path, capsys):
    path = tmp_path / "campaign.json"
    hc.save_state(path, hc.new_state())
    with hc.locked(path):
        with pytest.raises(SystemExit):
            hc.main(["--state", str(path), "--once"])
    assert "another" in capsys.readouterr().err
    with hc.locked(path):                                             # released: it can be taken again
        pass


def test_calls_tell_the_wrapper_when_to_give_up(monkeypatch):
    seen = {}

    def run(cmd, env=None, timeout=None, **kwargs):
        seen.update(env=env, timeout=timeout)
        from types import SimpleNamespace
        return SimpleNamespace(returncode=0, stdout="x", stderr="")

    import subprocess
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(hc.Kaggle, "_call", REAL_CALL)                # the real method, over a faked subprocess
    hc.Kaggle(kg="kg.py")._call("account3", "kernels", "status", "a/b", timeout=90)
    assert seen["env"]["KG_TIMEOUT"] == "90" and seen["timeout"] > 90      # kg.py ends the CLI itself, then we give up


def test_starting_without_the_kernel_generator_fails_at_once(tmp_path, capsys, monkeypatch):
    """The generator needs the project's Python (it imports torch): better an error at the start than a session that
    stays PUSHING while the log fills with the same exception."""
    path = tmp_path / "campaign.json"
    hc.save_state(path, hc.new_state())
    monkeypatch.setitem(sys.modules, "make_speed_kernel", None)        # `import make_speed_kernel` now fails
    with pytest.raises(SystemExit):
        hc.main(["--state", str(path), "--once"])
    assert "make_speed_kernel" in capsys.readouterr().err
