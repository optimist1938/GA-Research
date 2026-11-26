"""--step_timing (engine/timing.py): where the time of a training step, of start-up and of an evaluation goes;
--bench_steps."""
import copy
import sys
import time
from pathlib import Path

import pytest
import torch

from pose3d.config import parse_args
from pose3d.engine import timing, trainer
from pose3d.models import build_model
from pose3d.train import main, make_algebra

pytest.importorskip("open3d")                     # the mini dataset is built by the renderer
pytest.importorskip("e3nn")
pytest.importorskip("image2sphere")

from test_high_sym_build import cad  # noqa: F401,E402  (a fixture)
from test_high_sym_dataset import root  # noqa: F401,E402  (a fixture)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sym_recipes import MODEL  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def timer_off(monkeypatch):
    """TIMER and the start-up marks belong to the process: every test starts and leaves them off and empty."""
    monkeypatch.setattr(timing, "_marks", {})
    timing.configure(0, CPU)
    yield
    timing.configure(0, CPU)


GPU = torch.device("cuda")      # only named: torch.cuda.synchronize is replaced by a counter, no GPU is needed


@pytest.fixture
def syncs(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: calls.append(1))
    return calls


def test_disabled_timer_is_inert(syncs):
    timing.configure(0, GPU)
    loader = [1, 2, 3]
    assert timing.TIMER.batches(loader) is loader
    with timing.section("x"):
        pass
    timing.TIMER.end_step()
    assert not syncs and not timing.TIMER.enabled


def test_a_measured_step_synchronises_at_every_edge(syncs):
    timing.configure(1, GPU)
    for _ in timing.TIMER.batches([1, 2], skip=0):
        assert len(syncs) == 2                        # the wait for the batch, both edges
        with timing.section("x"):
            assert len(syncs) == 3
            with timing.section("y"):
                assert len(syncs) == 4
            assert len(syncs) == 5
        assert len(syncs) == 6
        timing.TIMER.end_step()
        assert len(syncs) == 7
        break


def test_first_and_plain_steps_never_synchronise(syncs):
    timing.configure(2, GPU)
    for index, _ in enumerate(timing.TIMER.batches([1, 2, 3], skip=1)):   # step 0: first, step 1: plain
        with timing.section("x"):
            pass
        timing.TIMER.end_step()
        if index == 1:
            break
    assert not syncs


def test_parts_add_up_to_the_measured_step(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(timing, "_now", lambda: clock[0])

    def tick(seconds):
        clock[0] += seconds

    def loader():
        for i in range(12):
            tick(1)                                   # the wait for the batch
            yield i

    timing.configure(2, CPU)
    for _ in timing.TIMER.batches(loader()):
        with timing.section("forward"):
            with timing.section("to_gpu"):
                tick(2)
            with timing.section("backbone"):
                tick(3)
            tick(5)                                   # the head
        with timing.section("backward"):
            tick(4)
        with timing.section("optim"):
            tick(5)
        timing.TIMER.end_step()
    tag, row = timing.parse_line(timing.TIMER.report("STEP_TIMING", epoch=1))
    assert tag == "STEP_TIMING" and row["epoch"] == 1 and row["steps"] == 12
    assert row["head_ms"] == 5000 and row["other_ms"] == 0 and row["measured"] == 3   # steps 6, 8, 10 (SKIP = 5)
    assert (row["wall_ms"], row["data_ms"], row["to_gpu_ms"], row["backbone_ms"]) == (20000, 1000, 2000, 3000)
    assert (row["backward_ms"], row["optim_ms"], row["data_max_ms"]) == (4000, 5000, 1000)
    assert row["plain_ms"] == 20000 and row["first_steps_s"] == 100                   # steps 7, 9, 11; steps 0-4
    assert timing.parse_line(timing.TIMER.report("STEP_TIMING", epoch=2))[1] == {"epoch": 2, "steps": 0,
                                                                                 "measured": 0, "first_steps_s": 0}


def test_report_round_trips():
    assert timing.parse_line("STEP_TIMING epoch=2 wall_ms=12.5 data_ms=0.3") == (
        "STEP_TIMING", {"epoch": 2.0, "wall_ms": 12.5, "data_ms": 0.3})
    assert timing.parse_line("Training on cuda epoch 1") is None
    assert timing.parse_line("COMPILED point=train modules=vector_field,condition_head unique_graphs=-1") == (
        "COMPILED", {"point": "train", "modules": "vector_field,condition_head", "unique_graphs": -1.0})


def test_parse_line_ignores_a_tail_glued_on_after_a_space():
    """Another rank's output landing after a timing line ends its fields; the fields before it are kept."""
    assert timing.parse_line("STEP_TIMING epoch=2 wall_ms=12.5 [rank1]: Recompiling function forward a=b") == (
        "STEP_TIMING", {"epoch": 2.0, "wall_ms": 12.5})


class Writes:
    """sys.stdout that records each write call (and its flushes) and passes it on."""

    def __init__(self, inner):
        self.inner, self.calls, self.flushes = inner, [], 0

    def write(self, text):
        self.calls.append(text)
        return self.inner.write(text)

    def flush(self):
        self.flushes += 1
        self.inner.flush()

    def __getattr__(self, name):
        return getattr(self.inner, name)


def test_a_timing_line_is_one_write_and_a_flush(monkeypatch):
    """print writes the text and the newline apart: another rank's output could land between them."""
    out = Writes(sys.stdout)
    monkeypatch.setattr(sys, "stdout", out)
    timing.emit("STEP_TIMING epoch=1 wall_ms=2.000")
    assert out.calls == ["STEP_TIMING epoch=1 wall_ms=2.000\n"] and out.flushes == 1


def build(flags):
    torch.manual_seed(0)
    cfg = parse_args(["--path_to_datasets=/tmp", "--encoder", "resnet50", "--no-pretrained_backbone",
                      "--i2s_eval_rec_level", "1", "--no-gatr_compile", *flags])
    return build_model(cfg, make_algebra(cfg.model.algebra_dim))


@pytest.mark.parametrize("recipe", ["dit", "gatr_cos", "i2s", "wignerd"])
def test_instrument_finds_the_backbone_and_keeps_the_state_dict(recipe):
    model = build(MODEL[recipe])
    keys = list(model.state_dict())
    timing.instrument(model)
    classes = [type(m) for m in model.modules()]
    timing.instrument(model)
    assert [type(m) for m in model.modules()] == classes and list(model.state_dict()) == keys
    assert [type(m) for m in copy.deepcopy(model).modules()] == classes            # the EMA copy is timed too

    flow = recipe in ("dit", "gatr_cos")
    img = torch.rand(2, 3, 224, 224)
    model.eval()
    timing.configure(1, CPU)
    for _ in timing.TIMER.batches([img], skip=0):                                  # one measured predict
        with timing.section("predict"):
            model.predict(img, n_samples=2) if flow else model.predict(img)
        timing.TIMER.end_step(images=2)
    row = timing.parse_line(timing.TIMER.report("EVAL_TIMING", n_samples=2))[1]
    assert row["backbone_ms"] > 0 and row["predict_ms"] >= row["backbone_ms"]
    own = {"field_ms", "medoid_ms"} if flow else {"net_ms"}
    assert {"field_ms", "medoid_ms", "net_ms"} & set(row) == own


def test_instrument_needs_an_encoder():
    with pytest.raises(ValueError):
        timing.instrument(torch.nn.Linear(2, 2))


def _cfg(*flags):
    cfg = parse_args(["--path_to_datasets=/tmp", *flags])
    cfg.device = CPU
    return cfg


def _batches(n):
    return [{"img": torch.randn(2, 3), "rot": torch.randn(2, 3), "name": "b"} for _ in range(n)]


class Step(torch.nn.Module):
    """A step module of its own (train_epoch's `step`): a linear map's squared error; it moves nothing to the device
    and keeps the batches it was given."""

    def __init__(self):
        super().__init__()
        self.net = torch.nn.Linear(3, 3)
        self.seen = []

    def forward(self, data):
        self.seen.append(data)
        return ((self.net(data["img"]) - data["rot"]) ** 2).mean()


def test_bench_steps_cuts_the_epoch():
    step = Step()
    optimizer = torch.optim.SGD(step.parameters(), lr=0.1)
    steps = []
    optimizer.register_step_post_hook(lambda *args: steps.append(1))
    trainer.train_epoch(step.net, _batches(10), optimizer, None, _cfg("--bench_steps", "3"), step=step)
    assert len(steps) == 3


class Tiny(torch.nn.Module):
    """The cheapest model the trainer and `instrument` take: an encoder at model.adapter.backbone and a head."""

    def __init__(self):
        super().__init__()
        self.adapter = torch.nn.Module()
        self.adapter.backbone = torch.nn.Linear(3, 3)
        self.head = torch.nn.Linear(3, 3)

    def compute_loss(self, img, rot, criterion):
        return ((self.head(self.adapter.backbone(img)) - rot) ** 2).mean()


def test_measured_training_steps_add_up():
    model = timing.instrument(Tiny())
    timing.configure(1, CPU)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trainer.train_epoch(model, _batches(10), optimizer, None, _cfg("--bench_steps", "7", "--step_timing", "1"))
    row = timing.parse_line(timing.TIMER.report("STEP_TIMING", epoch=1))[1]
    parts = ["data_ms", "to_gpu_ms", "backbone_ms", "head_ms", "backward_ms", "optim_ms"]
    assert row["steps"] == 7 and row["measured"] == 2                          # steps 5 and 6 (SKIP = 5)
    assert all(row[name] >= 0 for name in parts + ["other_ms"])
    assert row["other_ms"] == pytest.approx(row["wall_ms"] - sum(row[name] for name in parts), abs=0.01)


def test_a_measured_step_gets_the_batch_already_moved():
    """Under DDP the step module moves the batch inside its forward, which would count the copy in head; on a measured
    step train_epoch moves it first, under to_gpu, into a new dict. The other steps get the batch as it comes."""
    timing.configure(1, CPU)
    step, batches = Step(), _batches(10)
    optimizer = torch.optim.SGD(step.parameters(), lr=0.1)
    trainer.train_epoch(step.net, batches, optimizer, None, _cfg("--bench_steps", "7", "--step_timing", "1"), step=step)
    assert [seen is batch for seen, batch in zip(step.seen, batches)] == [True] * 5 + [False] * 2
    assert step.seen[6]["name"] == "b" and torch.equal(step.seen[6]["img"], batches[6]["img"])
    assert "to_gpu_ms" in timing.parse_line(timing.TIMER.report("STEP_TIMING", epoch=1))[1]   # Step moves nothing


TAGS = ("STARTUP", "STEP_TIMING", "EVAL_TIMING", "COMPILED", "EPOCH_TIMING", "EPOCH_METRICS")


@pytest.fixture(autouse=True)
def _outputs_in_tmp(tmp_path, monkeypatch):
    """A run on this dataset saves its final weights and arrays (engine/highsym_eval.py): not into the repository."""
    monkeypatch.setenv("POSE3D_OUT_DIR", str(tmp_path / "trainer_out"))


def _run_trainer(root, *flags):
    main(["--path_to_datasets=/tmp", "--dataset", "pascal_highsym", f"--highsym_dir={root}", "--no-ddp",
          "--num_workers", "0", "--batch_size", "4", "--model", "dit_flow", "--encoder", "resnet50",
          "--no-pretrained_backbone", "--n_epochs", "2", "--warmup_epochs", "0", "--eval_samples", "2",
          "--no-save_checkpoint", "--bench_steps", "2", *flags])


def test_trainer_prints_one_line_per_epoch(capsys, monkeypatch, root):  # noqa: F811
    monkeypatch.setenv("POSE3D_T0", str(time.time()))
    out = Writes(sys.stdout)
    monkeypatch.setattr(sys, "stdout", out)
    _run_trainer(root, "--step_timing", "1", "--n_epochs", "3", "--eval_every", "5")
    assert timing.TAGS == TAGS
    ours = [line for line in capsys.readouterr().out.splitlines() if line.split()[:1] and line.split()[0] in TAGS]
    # Every timing line, of the trainer and of the evaluation, is one write of the line and its newline.
    written = [text for text in out.calls if text.split()[:1] and text.split()[0] in TAGS]
    assert all(text.endswith("\n") and text.count("\n") == 1 for text in written)
    assert [text[:-1] for text in written] == ours
    rows = [timing.parse_line(line) for line in ours]
    # EPOCH_METRICS prints nan for what an epoch did not measure; every other line is free of it.
    assert all(rows) and not any("nan" in line for line in ours if not line.startswith("EPOCH_METRICS"))
    by_tag = {tag: [row for t, row in rows if t == tag] for tag in TAGS}
    assert len(by_tag["STEP_TIMING"]) == 3 and len(by_tag["STARTUP"]) == 1
    assert len(by_tag["COMPILED"]) >= 3
    # Epochs 1 and 3 with one sample; the final evaluation with two. On this dataset it is highsym_eval's, which
    # scores the weights the run reports (the EMA's here) once; the plain final evaluation also scored the last iterate.
    assert [r["n_samples"] for r in by_tag["EVAL_TIMING"]] == [1, 1, 2]

    # Epochs 1 and 3 are evaluated (the first and the last; --eval_every 5): validation loss and the one-sample
    # evaluation. Epoch 2 is not: both are 0.
    assert [r["epoch"] for r in by_tag["EPOCH_TIMING"]] == [1, 2, 3]
    assert [r["epoch"] for r in by_tag["EPOCH_METRICS"]] == [1, 2, 3]
    assert all(list(r) == ["epoch", "train_loss", "val_loss", "mre"] for r in by_tag["EPOCH_METRICS"])
    assert all("mem_mb" in r for r in by_tag["STEP_TIMING"])
    for r in by_tag["EPOCH_TIMING"]:
        assert list(r) == ["epoch", "train_s", "val_loss_s", "eval_s", "total_s"]
        evaluated = r["epoch"] != 2
        assert r["train_s"] > 0 and (r["val_loss_s"] > 0) == evaluated and (r["eval_s"] > 0) == evaluated
        assert r["total_s"] >= r["train_s"] + r["val_loss_s"] + r["eval_s"] - 0.003       # the %.3f rounding

    # Two steps an epoch, both among the first SKIP: nothing measured, so no parts.
    assert [(r["epoch"], r["steps"], r["measured"]) for r in by_tag["STEP_TIMING"]] == [(1, 2, 0), (2, 2, 0), (3, 2, 0)]
    assert all("wall_ms" not in r and r["first_steps_s"] > 0 for r in by_tag["STEP_TIMING"])
    # Ten validation images in batches of 4, 4, 2: the first batch alone, the other two measured.
    for r in by_tag["EVAL_TIMING"]:
        assert r["images"] == 10 and r["total_s"] >= r["first_batch_s"] > 0 and r["ms_per_img"] > 0
        assert r["predict_ms"] >= r["backbone_ms"] > 0 and r["field_ms"] > 0
    assert any(r["n_samples"] == 2 and r["medoid_ms"] > 0 for r in by_tag["EVAL_TIMING"])   # the final evaluation
    marks = by_tag["STARTUP"][0]
    assert list(marks) == ["rank_main", "data", "model", "first_step", "epoch1"]
    assert list(marks.values()) == sorted(marks.values())
    assert [r["point"] for r in by_tag["COMPILED"][:3]] == ["build", "train", "eval"]


def test_an_epoch_without_the_flag_reads_no_clock(capsys, monkeypatch, root):  # noqa: F811
    reads = []
    monkeypatch.setattr(timing, "_now", lambda: reads.append(1) or time.time())
    _run_trainer(root)
    printed = [line.split()[0] for line in capsys.readouterr().out.splitlines() if line.split()]
    assert not set(printed) & set(TAGS) and not reads


def test_epoch_line_and_its_clock(monkeypatch):
    clock = iter([10.0, 15.0, 17.5])
    monkeypatch.setattr(timing, "_now", lambda: next(clock))
    timing.configure(1, CPU)
    start = timing.clock()
    train_s = timing.clock() - start
    assert timing.parse_line(timing.epoch_line(3, train_s, 0.0, 0.0, timing.clock() - start)) == (
        "EPOCH_TIMING", {"epoch": 3, "train_s": 5.0, "val_loss_s": 0.0, "eval_s": 0.0, "total_s": 7.5})
    timing.configure(0, CPU)
    assert timing.clock() == 0.0                                  # off: no clock is read (the iterator is spent)


def test_metrics_line():
    tag, fields = timing.parse_line(timing.metrics_line(2, 0.5, None, 12.25))
    assert tag == "EPOCH_METRICS" and (fields["epoch"], fields["train_loss"], fields["mre"]) == (2.0, 0.5, 12.25)
    assert fields["val_loss"] != fields["val_loss"]                       # nan
    _, fields = timing.parse_line(timing.metrics_line(1, 0.5, 0.25, None))
    assert fields["val_loss"] == 0.25 and fields["mre"] != fields["mre"]
    assert "EPOCH_METRICS" in timing.TAGS
    # Nine significant digits (the short-training verdict compares differences of the order of 0.001); a tensor's
    # value and a float32 are read as floats.
    line = timing.metrics_line(3, 0.123456789, torch.tensor(1.0 / 3), 12.3456789012)
    assert line == "EPOCH_METRICS epoch=3 train_loss=0.123456789 val_loss=0.333333343 mre=12.3456789"
    assert timing.parse_line(line)[1]["train_loss"] == 0.123456789
    assert timing.metrics_line(1, None, None, None) == "EPOCH_METRICS epoch=1 train_loss=nan val_loss=nan mre=nan"


def test_scale_line():
    class Scaler:
        def get_scale(self):
            return 65536.0 / 8

    # The trainer prints it after an epoch's steps when the timer is on and a GradScaler exists (CUDA): the scale
    # starts at 65536 and halves at every step skipped for a non-finite gradient.
    assert timing.scale_line(Scaler()) == "GRAD_SCALE scale=8192"
    assert "GRAD_SCALE" not in timing.TAGS                                # a diagnostic line, the bench does not parse it


def test_peak_mem_mb(monkeypatch):
    assert timing.peak_mem_mb(CPU) == 0.0
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 3 * 2 ** 20)
    assert timing.peak_mem_mb(GPU) == 3.0


def test_metrics_lines_only_with_the_timer(capsys, monkeypatch, root):  # noqa: F811
    monkeypatch.setenv("POSE3D_T0", str(time.time()))
    _run_trainer(root)
    assert "EPOCH_METRICS" not in capsys.readouterr().out
