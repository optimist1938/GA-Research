"""The speed options of the GATr cloud field (GATr-cos): dense EquiLinear + torch.compile, same function, same keys."""
import pytest
import torch

from pose3d.models.gatr_denoiser import GATrCloudField, _ensure_xformers_stub

pytest.importorskip("einops")
_ensure_xformers_stub()
pytest.importorskip("gatr")

RECIPE = ["--path_to_datasets=/tmp", "--vector_field", "gatr", "--cond_tokens", "spherecloud",
          "--pose_tokens", "frame_pin", "--condition_head", "none", "--gatr_attention", "cosdir",
          "--no-pretrained_backbone", "--encoder", "resnet50"]


def _runs_compiled(module, *args):
    """Whether a call of `module` goes through torch.compile (hooks run inside the compiled call)."""
    seen = []
    handle = module.register_forward_hook(lambda m, i, o: seen.append(torch.compiler.is_compiling()))
    module(*args)
    handle.remove()
    return seen == [True]


@pytest.mark.parametrize("attention", ["dot", "cosdir"])
def test_cloud_field_fast_matches_eager(attention):
    kw = dict(cond_scalars=16, mv_channels=4, s_channels=16, num_blocks=2, num_heads=2, attention=attention)
    torch.manual_seed(0)
    ref = GATrCloudField(**kw)
    fast = GATrCloudField(**kw, dense_linear=True, compile=True)
    assert list(fast.state_dict()) == list(ref.state_dict())
    fast.load_state_dict(ref.state_dict())
    pose, t, cond = torch.randn(3, 3, 8), torch.rand(3), torch.randn(3, 20, 8 + 16)
    want = ref(pose, t, cond)
    assert want.abs().max() > 1e-3                                   # not a trivially zero read-out
    assert torch.allclose(want, fast(pose, t, cond), atol=1e-5)
    assert fast.compiled and not ref.compiled
    assert _runs_compiled(fast, pose, t, cond) and not _runs_compiled(ref, pose, t, cond)
    assert fast(pose[:2], t[:2], cond[:2]).shape == (2, 3)           # another batch size still runs


@pytest.mark.parametrize("axis_channel", [1, 2])
def test_axis_channel_fast_matches_eager(axis_channel):
    """FlowConfig.gatr_axis_channel (the optical-axis token copied into a 4th multivector channel of every token) under
    the speed options: same keys, same function; and the velocity depends on the axis token."""
    kw = dict(cond_scalars=16, mv_channels=4, s_channels=16, num_blocks=2, num_heads=2, attention="cosdir",
              axis_channel=axis_channel, content_gate=8, time_embed=4)
    torch.manual_seed(0)
    ref = GATrCloudField(**kw)
    torch.nn.init.normal_(ref.gate.weight, std=0.3)                  # open the zero-initialised content gate
    fast = GATrCloudField(**kw, dense_linear=True, compile=True)
    assert list(fast.state_dict()) == list(ref.state_dict())
    fast.load_state_dict(ref.state_dict())
    pose, t, cond = torch.randn(3, 3, 8), torch.rand(3), torch.randn(3, 20, 8 + 16)
    want = ref(pose, t, cond)
    assert torch.allclose(want, fast(pose, t, cond), atol=1e-5)
    moved = cond.clone()
    moved[:, -1, 1:4] = torch.randn(3, 3)
    assert (ref(pose, t, moved) - want).abs().max() > 1e-4


def test_cloud_field_gradients_match_eager():
    kw = dict(cond_scalars=16, mv_channels=4, s_channels=16, num_blocks=2, num_heads=2, attention="cosdir")
    torch.manual_seed(0)
    ref = GATrCloudField(**kw)
    fast = GATrCloudField(**kw, dense_linear=True, compile=True)
    fast.load_state_dict(ref.state_dict())
    pose, t, cond = torch.randn(3, 3, 8), torch.rand(3), torch.randn(3, 20, 8 + 16)
    grads = []
    for m in (ref, fast):
        m.zero_grad()
        m(pose, t, cond).square().sum().backward()
        grads.append(torch.cat([p.grad.flatten() for p in m.parameters()]))
    assert grads[0].abs().max() > 1e-4
    assert torch.allclose(grads[0], grads[1], atol=1e-4, rtol=1e-3)


def _build(extra=()):
    from pose3d.config import parse_args
    from pose3d.models import build_model
    from pose3d.train import make_algebra

    cfg = parse_args([*RECIPE, *extra])
    return build_model(cfg, make_algebra(cfg.model.algebra_dim))


def test_cliffordflow_passes_speed_flags_to_cloud_field():
    assert _build().vector_field.compiled
    assert not _build(["--no-gatr_dense_linear", "--no-gatr_compile"]).vector_field.compiled


@pytest.mark.parametrize("variant", [["--gatr_spherical_lmax", "2"], ["--gatr_spherical_attn_lmax", "2"],
                                     ["--gatr_attention", "dot", "--gatr_harmonic_attn_lmax", "2"],
                                     ["--gatr_pose_harmonics", "2"]])
def test_other_cloud_field_variants_keep_running_eager(variant):
    """Dense + compile were verified for the plain and the cosine-attention field only; the variants that add
    modules of their own are built as before."""
    assert not _build(variant).vector_field.compiled
