"""--epoch_checkpoint: the per-epoch checkpoint of any run, and a resume that continues bit for bit."""
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from pose3d.config import parse_args
from pose3d.engine import trainer
from pose3d.train import build_optimizer, build_scheduler


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Linear(3, 3)

    def compute_loss(self, img, rot, criterion):
        noise = torch.randn_like(img)          # makes the generator's state visible in the weights
        return ((self.net(img + noise) - rot) ** 2).mean()


class Items(torch.utils.data.Dataset):
    def __init__(self):
        g = torch.Generator().manual_seed(123)
        self.img, self.rot = torch.randn(8, 3, generator=g), torch.randn(8, 3, generator=g)

    def __len__(self):
        return 8

    def __getitem__(self, i):
        return {"img": self.img[i], "rot": self.rot[i]}


def _stub(monkeypatch):
    monkeypatch.setattr(trainer, "validate_epoch", lambda *a, **k: 0.0)
    monkeypatch.setattr(trainer, "calculate_evaluation_metrics", lambda *a, **k: (np.array([1.0, 2.0]), None))
    monkeypatch.setattr(trainer, "final_evaluation", lambda *a, **k: None)
    monkeypatch.setattr(trainer, "log_viz", lambda *a, **k: None)
    monkeypatch.setattr(trainer, "log_offline_sync", lambda *a, **k: None)


def run(tmp_path, monkeypatch, n_epochs, extra=()):
    _stub(monkeypatch)
    monkeypatch.setenv("POSE3D_OUT_DIR", str(tmp_path))
    cfg = parse_args(["--path_to_datasets=/tmp", "--no-ema", "--warmup_epochs", "0", "--no-ddp",
                      "--eval_every", "100", "--run_name", "ck", "--n_epochs", str(n_epochs), *extra])
    cfg.device = torch.device("cpu")
    torch.manual_seed(0)
    model = Tiny()
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    loader = DataLoader(Items(), batch_size=4, shuffle=True)
    trainer.train(model, loader, loader, optimizer, scheduler, None, None, cfg)
    return {k: v.clone() for k, v in model.state_dict().items()}


# Bit for bit only with num_workers=0, as here. With persistent workers (every recipe, and GpuBatches(persistent=True))
# a DataLoader draws its base seed when its first iterator is made: the resumed session's first epoch draws one that
# the straight run did not draw at that epoch, so from there the run is a statistically equivalent continuation, not
# the same one.
def test_resume_continues_bit_for_bit(tmp_path, monkeypatch):
    straight = run(tmp_path, monkeypatch, 2)
    assert not list(tmp_path.iterdir())
    run(tmp_path, monkeypatch, 2, ["--epoch_checkpoint", "--stop_after_epoch", "1"])
    resumed = run(tmp_path, monkeypatch, 2, ["--epoch_checkpoint", f"--resume_from={tmp_path}/ck.latest.pth"])
    assert all(torch.equal(straight[k], resumed[k]) for k in straight)


def test_resume_on_fewer_gpus_restores_the_first_cuda_states(tmp_path, monkeypatch):
    """A checkpoint saved by a session with 4 GPUs resumes on a machine with 2 (no GPU here: the device count and the
    setters are stand-ins, the setter raising IndexError past the last device as torch's does)."""
    run(tmp_path, monkeypatch, 2, ["--epoch_checkpoint", "--stop_after_epoch", "1"])
    state = torch.load(tmp_path / "ck.latest.pth", weights_only=False)
    state["cuda_rng"] = [torch.full((16,), k, dtype=torch.uint8) for k in range(4)]
    restored = []

    def set_rng_state(new_state, device="cuda"):
        index = device if isinstance(device, int) else torch.device(device).index or 0
        if index >= torch.cuda.device_count():
            raise IndexError("list index out of range")
        restored.append((index, int(new_state[0])))

    def set_rng_state_all(new_states):
        for index, new_state in enumerate(new_states):
            set_rng_state(new_state, index)

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "set_rng_state", set_rng_state)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", set_rng_state_all)
    with torch.random.fork_rng(devices=[]):                                   # the test's own generator is kept
        trainer._restore_rng(state, torch.device("cuda"))
        assert torch.equal(torch.get_rng_state(), state["torch_rng"])
        assert restored == [(0, 0), (1, 1)]
        restored.clear()
        trainer._restore_rng({**state, "cuda_rng": state["cuda_rng"][:1]}, torch.device("cuda"))   # fewer saved
        assert restored == [(0, 0)]


def test_checkpoint_is_written_atomically(tmp_path, monkeypatch):
    real_save = torch.save

    def broken_save(obj, path, *a, **k):
        Path(path).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", broken_save)
    with pytest.raises(OSError):
        run(tmp_path, monkeypatch, 2, ["--epoch_checkpoint"])
    assert not (tmp_path / "ck.latest.pth").exists()
    monkeypatch.setattr(torch, "save", real_save)


def test_no_checkpoint_without_the_flag(tmp_path, monkeypatch):
    run(tmp_path, monkeypatch, 2)
    assert list(tmp_path.iterdir()) == []


def test_epoch_checkpoint_line_and_content(tmp_path, monkeypatch, capsys):
    run(tmp_path, monkeypatch, 1, ["--epoch_checkpoint"])
    target = tmp_path / "ck.latest.pth"
    assert f"EPOCH_CHECKPOINT epoch=1 path={target} bytes={target.stat().st_size}" in capsys.readouterr().out
    state = torch.load(target, weights_only=False)
    assert state["next_epoch"] == 1 and {"model", "optimizer", "scheduler", "torch_rng", "cuda_rng"} <= set(state)


def test_native_stf_still_writes_its_checkpoint(tmp_path, monkeypatch, capsys):
    kaggle = tmp_path / "stf"
    kaggle.mkdir()
    monkeypatch.setenv("NATIVE_STF_CHECKPOINT_DIR", str(kaggle))
    run(tmp_path, monkeypatch, 1, ["--gatr_native_stf"])
    assert f"NATIVE_STF_CHECKPOINT epoch=1 path={kaggle / 'ck.latest.pth'}" in capsys.readouterr().out
    assert (kaggle / "ck.latest.pth").exists()
    assert not (tmp_path / "ck.latest.pth").exists()
