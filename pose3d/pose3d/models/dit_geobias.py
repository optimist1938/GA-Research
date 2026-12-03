"""DiT field with an explicit geometric attention bias: DiT's own logits plus s * cos(angle) between token directions.

What it tests. `dit_cosdir` sharpened a slice of DiT's learned q and k, which is an arbitrary mix of pose, content and
time, and DiT stopped learning (55.3 deg, cone at 90 deg). Here the angle is computed from known geometry, outside
the learned projections, and only that term is sharpened:

    logits(h, i, j) = <q_i, k_j> / sqrt(width)  +  s * <u_hi, u_hj>

    u_hi = R d_h      for the pose token (i = 0): R the current rotation, d_h a learned unit axis per head and block
    u_hi = x_i        for condition token i: its HEALPix hemisphere point (the optical-axis token: e3)

s is a fixed gain (default 30, GATr-cosdir's s0), not learned. DiT's own logits keep their usual scale, so content
cannot drown the angle. The bias depends on R and x only through dot products, so it is unchanged when the pose and
the points are rotated together; the rest of DiT stays non-equivariant. Projections, widths and the multi-query
layout are those of `dit_cosdir` (same parameter count plus 3 per head and block), so the two runs differ only in
which logit is sharpened.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from pose3d.models.dit_flow import DiTBlock, TimestepEmbedder, modulate


class GeometricBiasAttention(nn.Module):
    """Multi-query attention (as in dit_cosdir) whose logits get s * <u_i, u_j> added; u set by the field."""

    def __init__(self, width, heads, head_width, scale=30.0):
        super().__init__()
        self.heads, self.head_width = heads, head_width
        self.q = nn.Linear(width, heads * head_width)
        self.k = nn.Linear(width, head_width)
        self.v = nn.Linear(width, head_width)
        self.out = nn.Linear(heads * head_width, width)
        self.axis = nn.Parameter(torch.randn(heads, 3))                 # d_h, normalised in use
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.points = None                                              # (B, T-1, 3), set by the field
        self.rotation = None                                            # (B, 3, 3), set by the field

    def directions(self):
        """(B, heads, T, 3): R d_h for the pose token, x_j for the condition tokens."""
        d = F.normalize(self.axis, dim=-1)
        pose = torch.einsum("bij,hj->bhi", self.rotation, d).unsqueeze(2)
        points = F.normalize(self.points, dim=-1).unsqueeze(1).expand(-1, self.heads, -1, -1)
        return torch.cat((pose, points), dim=2)

    def forward(self, query, key, value, *, need_weights=False):
        b, t, _ = query.shape
        q = self.q(query).view(b, t, self.heads, self.head_width).transpose(1, 2)
        k = self.k(key).view(b, t, 1, self.head_width).transpose(1, 2).expand(-1, self.heads, -1, -1)
        v = self.v(value).view(b, t, 1, self.head_width).transpose(1, 2).expand(-1, self.heads, -1, -1)
        u = self.directions().to(q.dtype)
        bias = self.scale.to(q.dtype) * (u @ u.transpose(-1, -2))       # (B, heads, T, T)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=1 / math.sqrt(self.head_width))
        return self.out(out.transpose(1, 2).reshape(b, t, -1)), None


class DiTGeometricBiasField(nn.Module):
    """DiTDirectionCosineField with GeometricBiasAttention; reads the same frame-pin pose and sphere-cloud tokens."""

    def __init__(self, condition_width, *, dim, blocks, heads, mlp_ratio, scale=30.0, compile=False):
        super().__init__()
        from pose3d.models.gatr_denoiser import _import_gatr
        _import_gatr()
        from gatr.layers.attention.config import SelfAttentionConfig

        reference = SelfAttentionConfig(in_mv_channels=8, in_s_channels=32, num_heads=heads)
        head_width = 16 * reference.hidden_mv_channels + reference.hidden_s_channels   # as dit_cosdir
        self.pose_embed = nn.Linear(3 * 8, dim)
        self.condition_embed = nn.Linear(condition_width, dim)
        self.time_embed = TimestepEmbedder(dim)
        self.pooled_embed = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList(
            DiTBlock(dim, heads, mlp_ratio, attention=GeometricBiasAttention(dim, heads, head_width, scale))
            for _ in range(blocks)
        )
        self.norm_final = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.out = nn.Linear(dim, 3)
        nn.init.zeros_(self.final_modulation[-1].weight)
        nn.init.zeros_(self.final_modulation[-1].bias)

    def forward(self, pose, t, cond, R=None):
        if R is None:
            raise ValueError("DiTGeometricBiasField needs the rotation R")
        points = cond[..., 1:4]                                         # x_j; the optical-axis token holds e3
        for block in self.blocks:
            block.attn.points, block.attn.rotation = points, R.to(cond.dtype)
        cond_tokens = self.condition_embed(cond)
        context = self.time_embed(t) + self.pooled_embed(cond_tokens.mean(dim=1))
        tokens = torch.cat((self.pose_embed(pose.flatten(1)).unsqueeze(1), cond_tokens), dim=1)
        for block in self.blocks:
            tokens = block(tokens, context)
        for block in self.blocks:
            block.attn.points = block.attn.rotation = None
        shift, scale = self.final_modulation(context).chunk(2, dim=-1)
        return self.out(modulate(self.norm_final(tokens[:, 0]), shift, scale))
