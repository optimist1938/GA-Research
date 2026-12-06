"""Harness: the real hirr-recipe models on CPU with the local ngon_bottom renders.

CPU scripts behind section 6.9 of pose3d/reports/gatr_ood_fix.md (run from pose3d/ with PYTHONPATH=.; like the sibling
h1_encoder_collapse/ they were run in a session scratchpad and keep its absolute paths: the local copy of the ngon_bottom
renders, the downloaded checkpoints H1 / F1 / DiT s120 / S2 / S4, and the token caches written by cache.py):
  diag1.py    encoder-collapse numbers of one checkpoint (image-dependent share, content ablations, swap test, R^2 of the
              content against the angle to the camera axis, the content gate).
  kappa.py    effective angular gain of the pose token's attention (logit regressed on the token direction), per head.
  cache.py    condition tokens of a frozen encoder for 240 train / 60 test views per shape.
  kread.py    kernel read-out analysis on cached tokens: what one linear read-out shared by all orders can recover of the
              turn through an attention kernel of gain kappa.
  ftrain.py   vector field alone trained on cached tokens (no ResNet in the loop).
  gradenc.py  gradient reaching the image encoder, GATr vs DiT, at initialisation and in the trained checkpoints.
"""
import math, sys, time, numpy as np, torch
sys.path.insert(0, "scripts")
import hirr_recipes
from pose3d.config import parse_args
DATA = "/tmp/claude-0/s/108400165043/scratchpad/data/ngon/ex/ngon_bottom"

def build(recipe="gatr_cos", extra=(), pretrained=True, seed=0):
    from clifford.algebra.cliffordalgebra import CliffordAlgebra
    from pose3d.models import build_model
    fl, _ = hirr_recipes.flags(recipe, "bottom", seed)
    fl = [*fl, "--path_to_datasets", ".", "--no-gatr_compile", *extra]
    if not pretrained: fl.append("--no-pretrained_backbone")
    cfg = parse_args(fl)
    torch.manual_seed(seed)
    return build_model(cfg, CliffordAlgebra((1, 1, 1))), cfg

_cache = {}
def load(shape, split="train", n=2000):
    k = (shape, split)
    if k not in _cache:
        with np.load(f"{DATA}/{split}/{shape}.npz") as f:
            _cache[k] = (torch.from_numpy(f["images"][:n]), torch.from_numpy(f["rots"][:n]))
    return _cache[k]

def batch(shapes, bs, gen, split="train", n=2000):
    """images (bs,3,224,224) float, rots (bs,3,3) with a random equivalent turn, order n (bs,)"""
    imgs, rots, ns = [], [], []
    for _ in range(bs):
        s = shapes[int(torch.randint(len(shapes), (), generator=gen))]
        im, R = load(s, split, n)
        i = int(torch.randint(len(im), (), generator=gen))
        order = int(s[3:])
        kk = int(torch.randint(order, (), generator=gen))
        a = 2 * math.pi * kk / order
        g = torch.tensor([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
        imgs.append(im[i]); rots.append(R[i] @ g); ns.append(order)
    x = torch.stack(imgs).float().div(255.0)[:, None].expand(-1, 3, -1, -1).contiguous()
    return x, torch.stack(rots), torch.tensor(ns)

CK = "/tmp/claude-0/s/108400165043/scratchpad/ckpt/"
CKPT = {"h1": ("gatr_cos", ["--pin_pose_encoding", "frame_both"], "h1/hirr_bottom_gatr_cosboth_s0.final.pth"),
        "f1": ("gatr_cos", ["--pin_pose_encoding", "frame_both"], "f1/ood_cosboth_s0.final.pth"),
        "s2": ("gatr_cos", ["--pin_pose_encoding", "frame_both", "--gatr_axis_channel", "2", "--gatr_content_gate"], "../out/s2/s2_cosboth_axch2_gate_t4x2_s0.final.pth"),
        "s4": ("gatr_cos", ["--pin_pose_encoding", "frame_both", "--gatr_content_gate", "--gatr_time_embed", "8", "--gatr_pooled_context"], "../out/s4/s4_cosboth_gate_time8_pooled_t4x2_s0.final.pth"),
        "h1v": ("gatr_cos", ["--pin_pose_encoding", "frame_both", "--gatr_attention", "cosvec"], "h1/hirr_bottom_gatr_cosboth_s0.final.pth"),
        "dit": ("dit_s120", [], "dit120/hirr_bottom_dit_s120_s0.pth")}

def load_ckpt(name, extra=()):
    rec, ex, path = CKPT[name]
    m, cfg = build(rec, [*ex, *extra], pretrained=True)
    sd = torch.load(CK + path, map_location="cpu", weights_only=False)["model"]
    sd = {k.replace("._orig_mod", ""): v for k, v in sd.items()}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print(name, "missing", [k for k in missing][:5], len(missing), "unexpected", unexpected[:5], len(unexpected))
    return m.eval()

def flow_sample(m, R1, t=None, gen=None):
    from pose3d.geometry.flow import geodesic_interpolate, relative_log
    from pose3d.geometry.rotor import matrix_to_rotor, random_rotor
    r1 = matrix_to_rotor(R1)
    r0 = random_rotor(len(R1))
    if t is None: t = torch.rand(len(R1))
    rt = geodesic_interpolate(r0, r1, t, m.algebra)
    return rt, t, relative_log(r0, r1, m.algebra)

def record_attention(m):
    """Patch every ScaledAttention so that .rec = softmax weights of the pose row (B, heads, T) and a split of logits."""
    from pose3d.models.cos_attention import ScaledAttention
    def attend(self, q, k, v_mv, v_s, valid, bias=None):
        width = q.shape[-1]
        lg = (q[:, :, :1] @ k.transpose(-1, -2)).squeeze(2) / math.sqrt(width)      # pose row (B, H, T)
        self.rec = lg.softmax(-1).detach()
        self.rec_logits = lg.detach()
        return ScaledAttention._orig_attend(self, q, k, v_mv, v_s, valid, bias)
    if not hasattr(ScaledAttention, "_orig_attend"):
        ScaledAttention._orig_attend = ScaledAttention.attend
    ScaledAttention.attend = attend
    return m.vector_field.angular_attention
