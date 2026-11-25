"""Flags of the high-symmetry speed work."""
import pytest

from pose3d.config import parse_args


def test_defaults_are_off():
    cfg = parse_args(["--path_to_datasets=/tmp"])
    assert cfg.run.dataset == "pascal" and not cfg.run.epoch_checkpoint
    assert (cfg.run.step_timing, cfg.run.bench_steps, cfg.run.bench_eval_images) == (0, 0, 0)
    assert cfg.data.highsym_dir is None and cfg.data.highsym_preload == "none" and not cfg.i2s.i2s_freeze_unused
    assert cfg.data.highsym_preload_dir is None


def test_highsym_flags_parse():
    cfg = parse_args(["--path_to_datasets=/tmp", "--dataset", "pascal_highsym", "--highsym_dir", "/x",
                      "--highsym_preload", "gpu", "--step_timing", "10", "--bench_steps", "150",
                      "--bench_eval_images", "128", "--epoch_checkpoint", "--run_name", "r"])
    assert cfg.run.dataset == "pascal_highsym" and cfg.data.highsym_preload == "gpu" and cfg.run.epoch_checkpoint


def test_epoch_checkpoint_needs_a_run_name():
    with pytest.raises(ValueError):
        parse_args(["--path_to_datasets=/tmp", "--epoch_checkpoint"])
