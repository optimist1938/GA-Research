"""--torch_compile and the backbone autocast of the non-GATr models (dit_flow, i2s_real, wignerd): same function,
same state_dict keys, and nothing changes for a recipe that does not pass the flag."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from sym_recipes import MODEL  # noqa: E402

from pose3d.config import parse_args  # noqa: E402
from pose3d.models import build_model
from pose3d.train import make_algebra

pytest.importorskip("e3nn")
pytest.importorskip("image2sphere")

MODELS = ["dit_flow", "i2s_real", "wignerd"]


def build(flags):
    torch.manual_seed(0)       # Image2Sphere draws non-persistent buffers at construction: same seed, same model
    cfg = parse_args(["--path_to_datasets=/tmp", "--encoder", "resnet50", "--no-pretrained_backbone",
                      "--i2s_eval_rec_level", "1", *flags])
    return build_model(cfg, make_algebra(cfg.model.algebra_dim))


def _wake_zero_layers(model):
    """DiT's read-out starts at zero (the velocity would not depend on the network at all)."""
    torch.manual_seed(1)
    for p in model.parameters():
        if p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.05)


def _features(model, img):
    """The network output with the global generator pinned: upstream Image2Sphere draws a random subset of its
    sphere points in every forward, evaluation included (models.Image2SphereProjector)."""
    torch.manual_seed(5)
    return model(img)


def _backbone_flags(model):
    owner = model.adapter if hasattr(model, "adapter") else model
    return bool(owner.bf16), bool(owner.fp16_fallback)


def test_backbone_autocast_dtype():
    from pose3d.models.clifford_flow import backbone_autocast_dtype

    cpu = torch.device("cpu")
    assert backbone_autocast_dtype(cpu, bf16=False, fp16_fallback=True) is None      # fp16 is a GPU fallback only
    assert backbone_autocast_dtype(cpu, bf16=True, fp16_fallback=False) is torch.bfloat16
    assert backbone_autocast_dtype(cpu, bf16=True, fp16_fallback=True) is torch.bfloat16
    assert backbone_autocast_dtype(cpu, bf16=False, fp16_fallback=False) is None


@pytest.mark.parametrize("model", MODELS)
def test_torch_compile_keeps_outputs_and_keys(model):
    base = ["--model", model, "--no-backbone_bf16"]
    ref, fast = build(base), build(base + ["--torch_compile"])
    assert list(ref.state_dict()) == list(fast.state_dict())
    _wake_zero_layers(ref)
    fast.load_state_dict(ref.state_dict())
    ref.eval(), fast.eval()
    img = torch.rand(2, 3, 224, 224)
    if model == "dit_flow":
        cond = ref.condition(img)
        R, t = torch.linalg.qr(torch.randn(2, 3, 3))[0], torch.rand(2)
        want, got = ref.velocity(R, t, cond), fast.velocity(R, t, fast.condition(img))
        assert want.abs().max() > 1e-4
    else:
        want, got = _features(ref, img), _features(fast, img)
    assert torch.allclose(want, got, atol=1e-4, rtol=1e-4)
    torch.manual_seed(0)
    a = ref.predict(img)
    torch.manual_seed(0)
    b = fast.predict(img)
    assert torch.allclose(a, b, atol=1e-4)


@pytest.mark.parametrize("model", MODELS)
def test_compiled_parts(model):
    ref, fast = build(["--model", model]), build(["--model", model, "--torch_compile"])
    parts = ((lambda m: (m.vector_field, m.condition_head)) if model == "dit_flow"
             else (lambda m: (m.net.encoder,)))
    assert all(p._compiled_call_impl is not None for p in parts(fast))
    assert all(p._compiled_call_impl is None for p in parts(ref))


@pytest.mark.parametrize("model", MODELS)
def test_backbone_autocast_follows_torch_compile(model):
    # An existing recipe (no --torch_compile) keeps its fp32 backbone, whatever backbone_bf16 says.
    assert _backbone_flags(build(["--model", model])) == (False, False)
    assert _backbone_flags(build(["--model", model, "--backbone_fp16_fallback"])) == (False, False)
    assert _backbone_flags(build(["--model", model, "--torch_compile"])) == (True, False)
    assert _backbone_flags(build(["--model", model, "--torch_compile", "--no-backbone_bf16",
                                  "--backbone_fp16_fallback"])) == (False, True)


def test_clifford_flow_gets_the_fp16_fallback():
    flags = ["--model", "clifford_flow", "--vector_field", "gatr", "--no-gatr_compile"]
    assert _backbone_flags(build(flags)) == (True, False)                            # as before this change
    assert _backbone_flags(build(flags + ["--backbone_fp16_fallback"])) == (True, True)


@pytest.mark.parametrize("model", MODELS)
def test_bf16_backbone_stays_close_to_fp32(model):
    """On the CPU bf16 is native, so --torch_compile runs the ResNet under bf16: same weights, nearby features."""
    ref, fast = build(["--model", model]), build(["--model", model, "--torch_compile"])
    _wake_zero_layers(ref)
    fast.load_state_dict(ref.state_dict())
    ref.eval(), fast.eval()
    img = torch.rand(2, 3, 224, 224)
    a, b = ((ref.condition(img), fast.condition(img)) if model == "dit_flow"
            else (_features(ref, img), _features(fast, img)))
    assert b.dtype == torch.float32
    assert not torch.equal(a, b)                                                     # the autocast is really on
    assert (a - b).norm() / a.norm() < 0.05


@pytest.mark.parametrize("model", ["i2s", "wignerd"])
def test_freeze_unused_leaves_no_parameter_without_a_gradient(model):
    flags = [*MODEL[model], "--no-torch_compile"]
    plain, frozen = build(flags), build([*flags, "--i2s_freeze_unused"])
    rot = torch.linalg.qr(torch.randn(2, 3, 3))[0]
    rot = rot * torch.linalg.det(rot).view(-1, 1, 1)
    for m in (plain, frozen):
        m.compute_loss(torch.rand(2, 3, 224, 224), rot).backward()
    assert [n for n, p in plain.named_parameters() if p.requires_grad and p.grad is None] == ["net.feature_sphere.bias"]
    assert [n for n, p in frozen.named_parameters() if p.requires_grad and p.grad is None] == []
    assert list(plain.state_dict()) == list(frozen.state_dict())


def test_autocast_only_flag_default_and_speed():
    from pose3d.models import _speed

    assert parse_args(["--path_to_datasets=/tmp"]).features.autocast_only is False

    def speed(*flags):
        return _speed(parse_args(["--path_to_datasets=/tmp", *flags]))

    assert speed("--torch_compile", "--autocast_only") == dict(
        compile=False, backbone_bf16=True, backbone_fp16_fallback=False)
    assert speed("--torch_compile", "--autocast_only", "--backbone_fp16_fallback") == dict(
        compile=False, backbone_bf16=True, backbone_fp16_fallback=True)
    assert speed("--autocast_only") == speed()


@pytest.mark.parametrize("model", MODELS)
def test_autocast_only_compiles_nothing(model):
    ref = build(["--model", model])
    fast = build(["--model", model, "--torch_compile", "--autocast_only"])
    assert not any(getattr(m, "_compiled_call_impl", None) is not None for m in fast.modules())
    assert list(ref.state_dict().keys()) == list(fast.state_dict().keys())
    assert _backbone_flags(fast) == (True, False)
