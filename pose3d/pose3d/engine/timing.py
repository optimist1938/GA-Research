"""Where the time of a training step, of start-up and of an evaluation goes (--step_timing N).

Off (N = 0) nothing here synchronises or reads a clock: `TIMER.batches` hands back the loader itself and `section`
is a null context. On, step `index` of an epoch is *measured* when index >= SKIP and index % N == 0: CUDA is
synchronised at both edges of each of its parts, so a part is the device's time rather than the launch time. The
other steps only read the clock at their two ends.

The lines below are parsed back by `parse_line` (a later script reads them from the Kaggle logs), so their format is
a contract: `TAG key=value ...`, no spaces inside a value, `_ms` milliseconds, `_s` and start-up marks seconds, floats
with three decimals (EPOCH_METRICS' values: 9 significant digits). Each is written by `emit` in one write of the line
and its newline, then flushed (print writes the newline apart, and another rank's output, TORCH_LOGS' on stderr, could
land between them); `parse_line` reads the key=value words up to the first word without `=`, so output glued on after
the line, past a space, is ignored.

    STEP_TIMING  once per training epoch (rank 0): medians over the measured steps
    EVAL_TIMING  once per evaluation (rank 0): medians over the measured batches
    STARTUP      once, after the first epoch: seconds from POSE3D_T0 to each start-up mark of rank 0
    COMPILED     the modules Module.compile() was applied to, and how many graphs dynamo has built
    EPOCH_TIMING once per epoch (rank 0): seconds of its training, its validation loss and its evaluation (0 when the
                 epoch is not evaluated) and of the whole epoch
    EPOCH_METRICS once per epoch (rank 0): the training loss, the validation loss and the median rotation error of the
                 epoch (nan when it was not measured)

COMPILED's modules= does not prove compiled execution: it lists the modules whose _compiled_call_impl is set, and that
attribute stays when dynamo hits its recompile limit and runs them eager. That nothing fell back to eager is concluded
from unique_graphs and from the bench's `recompiles` count and `hit_recompile_limit` (scripts/highsym_bench.py), not
from modules=.

What the parts hold:
  - to_gpu: on a measured step the trainer moves the batch's tensors to the device itself, under `to_gpu` and inside
    `forward`, before the step module runs (engine/trainer.py, train_epoch). Under DDP the move would otherwise happen
    in DDP's own forward, before _compute_loss, and land in head. Since to_gpu and backbone both sit inside forward,
    head = forward - to_gpu - backbone, and other = wall - (data + to_gpu + backbone + head + backward + optim).
  - head: under DDP it still holds DDP's per-forward work other than the input move (buffer broadcast, hooks).
  - net (EVAL_TIMING, the grid models): their encoder is model.net.encoder, so net_ms contains backbone_ms.
  - ms_per_img (EVAL_TIMING) is the time of all batches after the first, measured ones and their synchronisations
    included; an evaluation with fewer than 2 x N batches has every batch after the first measured, so there it is
    the synchronised time.
"""

import contextlib
import functools
import itertools
import operator
import os
import statistics
import sys
import time

import torch
from torch import nn

from pose3d.engine.distributed import all_reduce_max, all_reduce_sum

SKIP = 5                    # the first steps of an epoch (and the first batch of an evaluation) stay out of the medians
TAGS = ("STARTUP", "STEP_TIMING", "EVAL_TIMING", "COMPILED", "EPOCH_TIMING", "EPOCH_METRICS")
STEP_PARTS = ("data", "to_gpu", "backbone", "head", "backward", "optim", "other")     # disjoint, they add up to wall
EVAL_PARTS = ("data", "predict", "backbone", "field", "medoid", "net")                # predict holds the last four
_ENCODERS = ("net.encoder", "adapter.backbone", "adapter.adapter.backbone")
_INERT = contextlib.nullcontext()
_marks = {}                 # start-up mark -> seconds since POSE3D_T0, in the order they were made


def _now() -> float:
    """The one clock (tests replace it): wall-clock seconds, comparable with POSE3D_T0 across processes."""
    return time.time()


class StepTimer:
    """The process's timer (TIMER): the training loop, the evaluation loops and the instrumented modules share it.

    `batches` opens a step per batch and `end_step` closes it; `report` sums up the steps closed since the last report
    and forgets them."""

    def __init__(self):
        self.configure(0, "cpu")

    def configure(self, every: int, device) -> None:
        """Measure every `every`-th step (0: off) on `device`, which is synchronised when it is a GPU."""
        self.every = max(0, int(every))
        self.device = torch.device(device)
        self._kind = None           # of the open step: "first" (index < skip), "measured", "plain"; None: no step open
        self._start = 0.0
        self._parts = {}            # part -> seconds, of the open step when it is measured
        self._reset()

    @property
    def enabled(self) -> bool:
        return self.every > 0

    @property
    def measuring(self) -> bool:
        """Whether the open step is a measured one."""
        return self._kind == "measured"

    def _reset(self):
        self._steps = 0
        self._total = 0.0           # seconds of all steps
        self._first = 0.0           # seconds of the first `skip` steps
        self._images = 0
        self._first_images = 0
        self._plain = []            # seconds of each later step that was not measured
        self._measured = []         # {part: seconds, "wall": seconds} of each measured step

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def batches(self, loader, skip: int = SKIP, every: int = 0):
        """`loader` itself when off. On, its batches, each opening a step for `end_step` to close: step `index` is
        measured when index >= skip and index % every == 0 (every: the timer's own by default), and its wait for
        the batch is its part `data`."""
        if not self.enabled:
            return loader
        return self._timed_batches(loader, skip, every or self.every)

    def _timed_batches(self, loader, skip, every):
        batches = iter(loader)
        for index in itertools.count():
            self._kind = "first" if index < skip else "measured" if index % every == 0 else "plain"
            self._parts = {}
            if self._kind == "measured":
                self._sync()
            self._start = _now()
            try:
                batch = next(batches)
            except StopIteration:
                self._kind = None
                return
            if self._kind == "measured":
                self._sync()
                self._parts["data"] = _now() - self._start
            yield batch

    @contextlib.contextmanager
    def _section(self, name):
        self._sync()
        start = _now()
        yield
        self._sync()
        self._parts[name] = self._parts.get(name, 0.0) + _now() - start

    def end_step(self, images: int = 0) -> None:
        """Close the open step (nothing when off or when no step is open); `images`: its batch size, for
        EVAL_TIMING's ms_per_img."""
        if self._kind is None:
            return
        if self._kind == "measured":
            self._sync()
        wall = _now() - self._start
        self._steps += 1
        self._total += wall
        self._images += images
        if self._kind == "first":
            self._first += wall
            self._first_images += images
        elif self._kind == "measured":
            self._measured.append({**self._parts, "wall": wall})
        else:
            self._plain.append(wall)
        self._kind = None

    def report(self, tag: str, **extra) -> str:
        """The STEP_TIMING or EVAL_TIMING line (`extra` first) of the steps closed since the last report, which are
        then forgotten. Every rank must call it, since some fields are reduced over the ranks; rank 0 prints it."""
        if tag == "STEP_TIMING":
            fields = self._step_fields()
        elif tag == "EVAL_TIMING":
            fields = self._eval_fields()
        else:
            raise ValueError(f"report makes STEP_TIMING or EVAL_TIMING lines, not {tag}")
        self._reset()
        return _line(tag, **extra, **fields)

    def _step_fields(self):
        rows = [_disjoint_parts(step) for step in self._measured]
        fields = dict(steps=self._steps, measured=len(rows))
        if self._plain:
            fields["plain_ms"] = 1000 * statistics.fmean(self._plain)
        # Every rank joins the reduction, measured steps or not (the all-reduces only read .device of their cfg).
        (data_max,) = all_reduce_max([statistics.median(r["data"] for r in rows) if rows else 0.0], self)
        if rows:
            fields["wall_ms"] = 1000 * statistics.median(r["wall"] for r in rows)
            fields.update({f"{part}_ms": 1000 * statistics.median(r[part] for r in rows) for part in STEP_PARTS})
            fields["data_max_ms"] = 1000 * data_max
        fields["first_steps_s"] = self._first
        return fields

    def _eval_fields(self):
        # Times are the slowest rank's (the evaluation ends with it), images those of all ranks.
        total, first, rest = all_reduce_max([self._total, self._first, self._total - self._first], self)
        images, rest_images = all_reduce_sum([self._images, self._images - self._first_images], self)
        fields = dict(images=int(images), total_s=total, first_batch_s=first)
        if rest_images:
            fields["ms_per_img"] = 1000 * rest / rest_images
        for part in EVAL_PARTS:                       # the parts this model has
            if any(part in step for step in self._measured):
                fields[f"{part}_ms"] = 1000 * statistics.median(step.get(part, 0.0) for step in self._measured)
        return fields


def _disjoint_parts(step):
    """A measured step's STEP_PARTS and wall: head = forward - to_gpu - backbone, other = the rest of the wall."""
    parts = {name: step.get(name, 0.0) for name in ("data", "to_gpu", "backbone", "backward", "optim")}
    parts["head"] = step.get("forward", 0.0) - parts["to_gpu"] - parts["backbone"]
    parts["other"] = step["wall"] - sum(parts.values())
    parts["wall"] = step["wall"]
    return parts


TIMER = StepTimer()


def configure(every: int, device) -> None:
    TIMER.configure(every, device)


def section(name: str):
    """Time the block as part `name` of the measured step (repeated entries add up); a null context otherwise."""
    if not TIMER.measuring:
        return _INERT
    return TIMER._section(name)


def _format(value) -> str:
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def _line(tag: str, **fields) -> str:
    return " ".join([tag, *(f"{key}={_format(value)}" for key, value in fields.items())])


def emit(line: str) -> None:
    """Print a timing line: one write of the line and its newline, then a flush."""
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def parse_line(line: str, tags=TAGS):
    """(tag, {key: value}) of a line made here (or of another `TAG key=value ...` line whose tag is in `tags`), with
    every value that reads as a number a float; None for any other line. The fields end at the first word without
    `=`: the rest of the line (another process's output glued on) is ignored."""
    words = line.split()
    if not words or words[0] not in tags:
        return None
    fields = {}
    for word in words[1:]:
        key, sep, value = word.partition("=")
        if not sep:
            break
        try:
            fields[key] = float(value)
        except ValueError:
            fields[key] = value
    return words[0], fields


def mark(name: str) -> None:
    """Start-up mark `name`: seconds since POSE3D_T0, which train.main sets first thing unless its environment holds
    it (scripts/highsym_bench.py sets it when it starts the process, so the interpreter's start and the imports count).
    Under --ddp the parent sets it before torchrun re-executes the command, so the ranks count from the parent's
    start."""
    _marks[name] = _now() - float(os.environ["POSE3D_T0"])


def startup_line() -> str:
    """STARTUP rank_main=.. data=.. model=.. first_step=.. epoch1=.. (the marks made so far)."""
    return _line("STARTUP", **_marks)


def clock() -> float:
    """Seconds of the one clock with --step_timing on; 0.0 when off, without reading a clock (the trainer's epoch
    stopwatch: differences of two calls are 0 when off)."""
    return _now() if TIMER.enabled else 0.0


def epoch_line(epoch: int, train_s: float, val_loss_s: float, eval_s: float, total_s: float) -> str:
    """EPOCH_TIMING epoch=.. train_s=.. val_loss_s=.. eval_s=.. total_s=.."""
    return _line("EPOCH_TIMING", epoch=epoch, train_s=train_s, val_loss_s=val_loss_s, eval_s=eval_s, total_s=total_s)


def _significant(value) -> str:
    """`value` with 9 significant digits; nan for None."""
    return "nan" if value is None else f"{float(value):.9g}"


def metrics_line(epoch: int, train_loss, val_loss, mre) -> str:
    """EPOCH_METRICS epoch=.. train_loss=.. val_loss=.. mre=.., the three values with 9 significant digits (nan for one
    that was not measured): scripts/highsym_trial.py compares their differences, which are of the order of the 0.001
    that the other lines' three decimals would round away."""
    return _line("EPOCH_METRICS", epoch=epoch, train_loss=_significant(train_loss), val_loss=_significant(val_loss),
                 mre=_significant(mre))


def scale_line(scaler) -> str:
    """GRAD_SCALE scale=.. : the GradScaler's scale after an epoch's steps. It starts every epoch at 65536 and halves
    at each step skipped for a non-finite gradient (the fp16 backbone), so it also counts those steps. A diagnostic
    line, not in TAGS: the bench does not parse it."""
    return f"GRAD_SCALE scale={_significant(scaler.get_scale())}"


def peak_mem_mb(device) -> float:
    """The most memory tensors have held on `device` so far, in MiB (0 off a CUDA device)."""
    device = torch.device(device)
    return torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else 0.0


def _encoder(model):
    for path in _ENCODERS:
        try:
            module = operator.attrgetter(path)(model)
        except AttributeError:
            continue
        if isinstance(module, nn.Module):
            return module
    raise ValueError(f"{type(model).__name__} has no image encoder at model.{', model.'.join(_ENCODERS)}")


@functools.lru_cache(maxsize=None)
def _timed_class(cls, method: str, part: str):
    """`cls` with `method` run inside section(part), named like `cls`. Cached, so instrumenting twice changes
    nothing and a deep copy (the EMA weights) keeps the class."""
    inner = getattr(cls, method)

    def timed(self, *args, **kwargs):
        with section(part):
            return inner(self, *args, **kwargs)

    return type(cls.__name__, (cls,), {method: timed, "_timed_part": part,
                                       "__qualname__": cls.__qualname__, "__module__": cls.__module__})


def _time(obj, method: str, part: str):
    if getattr(type(obj), "_timed_part", None) is None:
        obj.__class__ = _timed_class(type(obj), method, part)


def instrument(model):
    """Time the parts of `model` (idempotent; parameters and state_dict keys stay): the image encoder (`backbone`:
    model.net.encoder, else model.adapter.backbone, else model.adapter.adapter.backbone; ValueError without one),
    model.vector_field (`field`), model.net (`net`) and the method model._medoid (`medoid`), where they exist.

    Each one's class becomes a subclass whose `__call__` (or `_medoid`) runs inside `section`. Not a forward hook:
    Module.compile() compiles _call_impl, hooks included, so a hook would sit inside the compiled region, while
    `__call__` stays outside it."""
    _time(_encoder(model), "__call__", "backbone")
    for attribute, part in (("vector_field", "field"), ("net", "net")):
        module = getattr(model, attribute, None)
        if isinstance(module, nn.Module):
            _time(module, "__call__", part)
    if hasattr(model, "_medoid"):
        _time(model, "_medoid", "medoid")
    return model


def _unique_graphs() -> int:
    """Graphs dynamo has built in this process; -1 when this torch keeps no such counter (it is private)."""
    try:
        from torch._dynamo.utils import counters
        return int(counters.get("stats", {}).get("unique_graphs", 0))
    except (ImportError, AttributeError, TypeError, ValueError):
        return -1


def compiled_line(model, point: str) -> str:
    """COMPILED point=<point> modules=<the modules of `model` Module.compile() was applied to, comma-separated; empty
    when none> unique_graphs=<dynamo's count, -1 when unknown>. modules= is not proof of compiled execution (see the
    module docstring)."""
    names = [name or "model" for name, module in model.named_modules()
             if getattr(module, "_compiled_call_impl", None) is not None]
    return _line("COMPILED", point=point, modules=",".join(names), unique_graphs=_unique_graphs())
