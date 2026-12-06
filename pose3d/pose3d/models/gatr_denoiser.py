"""GATr (Geometric Algebra Transformer) as the Clifford Flow denoiser and condition head.

`GATrVectorField` is a drop-in replacement for the CGENN-style vector field of `CliffordFlow`:
same (B, 2 + n_cond_mv, 8) Cl(3,0) input, same (B, 8) output. The multivectors are embedded into
the projective algebra Cl(3,0,1) that GATr works in, the rotor / time / condition multivectors
become tokens of one sequence, and the velocity is read from the rotor token's rotation bivector.

`GATrConditionHead` replaces the condition head the same way: (B, n_in, 8) backbone multivectors
in, (B, n_out, 8) condition multivectors out.

https://github.com/Qualcomm-AI-research/geometric-algebra-transformer

The reference package hard-imports `xformers` (only used for optional attention masks, which
this model never passes). A stub is installed when it is missing, so torch is never replaced.

Two speed options compute the same function with the same parameters, so checkpoints load either
way: `dense_linear` runs every EquiLinear as one dense matmul (`use_dense_linears`), and `compile`
runs the forward through torch.compile on compile-friendly primitives (`gatr_fast_ops`).
Timings: pose3d/reports/flash_clifford.
"""

import functools
import sys
import types

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Cl(3,0) blade -> PGA Cl(3,0,1) blade, both in grade-major order:
#   1, e1, e2, e3, e12, e13, e23, e123  ->  1, e1..e3 (2-4), e12..e23 (8-10), e123 (14)
_PGA_INDEX = (0, 2, 3, 4, 8, 9, 10, 14)
_ROTATION_BIVECTOR = (8, 9, 10)  # e12, e13, e23 within the 16 PGA blades
_VECTOR = (2, 3, 4)              # e1, e2, e3 within the 16 PGA blades


def _ensure_xformers_stub():
    try:
        import xformers.ops  # noqa: F401
        return
    except ImportError:
        pass

    class AttentionBias:  # never instantiated: no attention mask is ever passed
        pass

    def memory_efficient_attention(*args, **kwargs):
        raise RuntimeError("xformers is not installed; GATr attention masks are unsupported")

    ops = types.ModuleType("xformers.ops")
    ops.AttentionBias = AttentionBias
    ops.memory_efficient_attention = memory_efficient_attention
    pkg = types.ModuleType("xformers")
    pkg.ops = ops
    sys.modules["xformers"], sys.modules["xformers.ops"] = pkg, ops


def _import_gatr():
    _ensure_xformers_stub()
    try:
        from gatr import GATr
    except ImportError as e:
        raise ImportError(
            "--vector_field gatr needs the GATr package: pip install --no-deps einops opt_einsum "
            "git+https://github.com/Qualcomm-AI-research/geometric-algebra-transformer.git"
        ) from e
    return GATr


@functools.lru_cache(maxsize=None)
def _dense_equilinear_class():
    from gatr.layers.linear import EquiLinear
    from gatr.primitives.linear import _compute_pin_equi_linear_basis

    class DenseEquiLinear(EquiLinear):
        """EquiLinear as ONE matmul over [multivector components, scalars]: same parameters, same map.

        GATr contracts the 9 Pin-equivariant basis maps with an einsum whose backward is slow (half
        of the vector field's training step). Here the coefficients are folded into a dense
        (16 out_mv + out_s, 16 in_mv + in_s) matrix on every call, so they stay trainable; the block
        layout is the one of gatr.utils.compile_linear.compile_equi_linear (frozen weights only).
        """

        def forward(self, multivectors, scalars=None):
            om, im, _ = self.weight.shape
            basis = _compute_pin_equi_linear_basis(self.weight.device, self.weight.dtype)
            mv_weight = torch.einsum("yxa,aij->yixj", self.weight, basis).reshape(16 * om, 16 * im)
            with_s = scalars is not None and self.s2mvs is not None
            n_s_out = self.mvs2s.out_features if self.mvs2s is not None else 0
            n_s_in = scalars.shape[-1] if with_s else 0

            weight = mv_weight.new_zeros(16 * om + n_s_out, 16 * im + n_s_in)
            bias = mv_weight.new_zeros(16 * om + n_s_out)
            weight[:16 * om, :16 * im] = mv_weight
            if self.bias is not None:  # exists only without input scalars; on the scalar components
                bias[:16 * om:16] = self.bias.flatten()
            if with_s:
                weight[:16 * om:16, 16 * im:] = self.s2mvs.weight
                if self.s2mvs.bias is not None:
                    bias[:16 * om:16] = self.s2mvs.bias
            if n_s_out:
                weight[16 * om:, :16 * im:16] = self.mvs2s.weight
                if self.mvs2s.bias is not None:
                    bias[16 * om:] = self.mvs2s.bias
                if self.s2s is not None and with_s:
                    weight[16 * om:, 16 * im:] = self.s2s.weight

            lead = multivectors.shape[:-2]
            inputs = multivectors.reshape(*lead, 16 * im)
            if with_s:
                inputs = torch.cat([inputs, scalars.expand(*lead, n_s_in)], dim=-1)
            out = F.linear(inputs, weight, bias)
            return out[..., :16 * om].reshape(*lead, om, 16), (out[..., 16 * om:] if n_s_out else None)

    return DenseEquiLinear


def use_dense_linears(module):
    """Swap every GATr EquiLinear in `module` (itself included) for DenseEquiLinear, in place.

    Only the class changes, so the parameters, state_dict keys and checkpoints stay the same."""
    from gatr.layers.linear import EquiLinear

    dense = _dense_equilinear_class()
    for m in module.modules():
        if type(m) is EquiLinear:
            m.__class__ = dense
    return module


_fast_ops_installed = False


def _compile(module):
    """module.compile(): unlike torch.compile(module) it keeps the state_dict keys unprefixed.

    Process-wide, once: GATr's primitives are swapped for the compile-friendly ones of
    gatr_fast_ops (same functions), and GATr's cached einsum paths, which do not trace, are
    switched off. Every GATr block, the EMA copy, train / eval mode and each batch shape get their
    own compiled frames, beyond torch's default limit of 8, after which dynamo silently runs the
    rest eager."""
    global _fast_ops_installed
    from gatr.utils.einsum import enable_cached_einsum

    from pose3d.models import gatr_fast_ops

    if not _fast_ops_installed:
        gatr_fast_ops.install()
        _fast_ops_installed = True
    enable_cached_einsum(False)
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
    module.compile()


class _Compilable(nn.Module):
    """The `compile` option, kept when the module is copied.

    nn.Module drops Module.compile()'s compiled call from its pickled / deep-copied state, so the
    EMA weights (a deepcopy, torch.optim.swa_utils.AveragedModel) would otherwise run eager."""

    def _set_compiled(self, compile: bool):
        self.compiled = bool(compile)
        if compile:
            _compile(self)

    def __setstate__(self, state):
        super().__setstate__(state)
        if self.__dict__.get("compiled"):
            _compile(self)

    def __call__(self, x, *args, **kwargs):
        if self.compiled:  # outside the compiled call: a cache miss inside it is a graph break
            from pose3d.models import gatr_fast_ops

            gatr_fast_ops.warm_caches(x.device, x.dtype)
        return super().__call__(x, *args, **kwargs)


class GATrVectorField(_Compilable):
    """(B, 2 + n_cond_mv, 8) Cl(3,0) multivectors -> (B, 1, 8), like TralaleroTralala.

    Token 0 carries the noisy rotor R_t, tokens 1.. the conditioning multivectors (token 1 is
    the time embedding, which the flow builds as a scalar multivector). Scalar channels tell the
    tokens apart: the time t, broadcast to every token, and a query flag that is 1 on token 0.

    With n_pose_tokens=3 the pose is the frame R e1, R e2, R e3 on tokens 0-2 (time on token 3),
    each with its own flag so the network knows which axis is which. With pose_channels=3 the frame
    is instead three multivector channels of token 0 (input (B, n, 3, 8)), so per-token geometric
    products can combine R e_i with image directions attention brings in, from the first block.

    `stf_blocks` (None: off, the reference recipe) switches on the STF track's input
    (pose3d/models/stf_track.py): the forward then takes `stf_features` (B, sum(stf_blocks)),
    rotation-invariant numbers built from the current rotor and the condition's symmetric
    traceless tensors. A learned `StfEmbed` maps them to `s_channels` more scalar channels, which
    are written onto the pose token 0 only (zero on every other token), the way its query flag is.
    This is how the velocity gets a dependence of degree l >= 2 on the rotor, which the
    multivector tokens alone cannot express. The velocity read-out is unchanged.
    """

    def __init__(self, n_cond_mv: int, mv_channels: int = 8, s_channels: int = 32,
                 num_blocks: int = 4, num_heads: int = 4, n_pose_tokens: int = 1,
                 pose_channels: int = 1, extra_scalars: int = 0, dense_linear: bool = False,
                 compile: bool = False, stf_blocks=None):
        super().__init__()
        self.extra_scalars = extra_scalars   # per-token scalars passed to forward (CliffordFlow's pose harmonics)
        # 1: the rotor token; 3: the frame R e1, R e2, R e3 (CliffordFlow pose_tokens='frame').
        # The time token follows the pose tokens; the query flag and the read-out stay on token 0.
        self.n_pose_tokens = n_pose_tokens
        self.pose_channels = pose_channels
        GATr = _import_gatr()
        self.stf_embed = None
        if stf_blocks:
            from pose3d.models.stf_track import StfEmbed
            self.stf_embed = StfEmbed(tuple(stf_blocks), s_channels)
        self.net = GATr(
            in_mv_channels=pose_channels, out_mv_channels=1, hidden_mv_channels=mv_channels,
            in_s_channels=1 + n_pose_tokens + extra_scalars + (s_channels if stf_blocks else 0),
            out_s_channels=None, hidden_s_channels=s_channels,
            attention={"num_heads": num_heads}, mlp={}, num_blocks=num_blocks,
        )
        self.register_buffer("_pga_index", torch.tensor(_PGA_INDEX), persistent=False)
        self.register_buffer("_rot_index", torch.tensor(_ROTATION_BIVECTOR), persistent=False)
        self.register_buffer("_vec_index", torch.tensor(_VECTOR), persistent=False)
        self.out = self.net.linear_out  # zeroed by CliffordFlow so the initial velocity is 0
        if dense_linear:
            use_dense_linears(self.net)
        self._set_compiled(compile)

    def forward(self, x, extra=None, stf_features=None):
        if (stf_features is None) != (self.stf_embed is None):
            raise ValueError("stf_features must be given exactly when the vector field was built with stf_blocks")
        if x.dim() == 3:
            x = x.unsqueeze(2)                     # (B, n, channels, 8)
        b, n, c, _ = x.shape
        pga = x.new_zeros(b, n, c, 16)
        pga[..., self._pga_index] = x
        scalars = x.new_zeros(b, n, 1 + self.n_pose_tokens)
        scalars[..., 0] = x[:, self.n_pose_tokens, 0, 0].unsqueeze(1)  # t: scalar part of the time token
        for i in range(self.n_pose_tokens):
            scalars[:, i, 1 + i] = 1.0
        if self.extra_scalars:
            scalars = torch.cat([scalars, extra.to(scalars.dtype)], dim=-1)
        if self.stf_embed is not None:
            stf = x.new_zeros(b, n, self.stf_embed.linear.out_features)
            stf[:, 0] = self.stf_embed(stf_features)   # the pose token only
            scalars = torch.cat([scalars, stf], dim=-1)
        out_mv, _ = self.net(pga, scalars=scalars)  # (B, n, 1, 16)
        query = out_mv[:, 0, 0]  # (B, 16)
        result = x.new_zeros(b, 1, x.shape[-1])
        if self.n_pose_tokens == 1 and self.pose_channels == 1:
            result[:, 0, 4:7] = query[:, self._rot_index]  # e12, e13, e23 of Cl(3,0)
        else:
            # Frame tokens carry no bivector part, so at the zero-initialised read-out a bivector
            # read-out sees almost no signal and training stalls at a saddle. Read the vector part
            # instead (token 0 is R e1 itself) and take its dual e123 w, still a bivector under
            # rotations: e12 = w3, e13 = -w2, e23 = w1.
            w = query[:, self._vec_index]
            result[:, 0, 4:7] = torch.stack([w[:, 2], -w[:, 1], w[:, 0]], dim=-1)
        return result


class _NormThenLinear(nn.Module):
    """EquiLayerNorm, then GATr's EquiLinear read-out, with the read-out's calling convention."""

    def __init__(self, norm, linear):
        super().__init__()
        self.norm, self.linear = norm, linear

    def forward(self, multivectors, scalars=None):
        multivectors, scalars = self.norm(multivectors, scalars=scalars)
        return self.linear(multivectors, scalars=scalars)


class SphericalActivation(nn.Module):
    """Spherical GATr's activation: high angular frequencies from each token's vectors, added back as a residual.

    GATr's features are scalars and multivectors, i.e. angular degree l <= 1 in each direction they carry. After every
    GATr block this layer, per token:
      1. mixes the token's grade-1 (polar vector, e1 e2 e3) channels into K vectors u_k and takes their directions
         n_k = u_k / |u_k|;
      2. computes the real spherical harmonics Y_l(n_k) of degrees l = 1..lmax (e3nn, unit norm per degree), all
         (lmax + 1)^2 - 1 components per direction, plus log(1 + |u_k|);
      3. maps them, with the token's LayerNorm-ed scalars, through an MLP to (a) a scalar update and (b) one
         coefficient per (vector channel, k), and adds both as residuals: s <- s + ds, vec_c <- vec_c + sum_k a_ck n_k.
    The harmonics are fed to the MLP as plain numbers in the fixed world frame, not as rotation invariants, so this
    layer is NOT equivariant: with it switched on the field loses GATr's O(3) equivariance (the turn / flip
    equivariance of the P1 flow). The MLP's last layer is zero-initialised: at step 0 Spherical GATr equals plain GATr.
    """

    def __init__(self, mv_channels: int, s_channels: int, lmax: int = 6, n_vectors: int = 4, hidden: int = 64):
        super().__init__()
        if lmax < 1 or n_vectors < 1:
            raise ValueError("SphericalActivation needs lmax >= 1 and n_vectors >= 1")
        self.lmax, self.k, self.mv_channels, self.s_channels = int(lmax), int(n_vectors), mv_channels, s_channels
        self.mix = nn.Linear(mv_channels, n_vectors, bias=False)
        n_feat = n_vectors * ((self.lmax + 1) ** 2 - 1) + n_vectors
        self.norm = nn.LayerNorm(n_feat + s_channels)
        self.mlp = nn.Sequential(nn.Linear(n_feat + s_channels, hidden), nn.SiLU(),
                                 nn.Linear(hidden, s_channels + mv_channels * n_vectors))
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def features(self, vec):
        """vec (..., C, 3) -> features (..., K ((lmax+1)^2 - 1) + K): Y_1..Y_lmax of each n_k, then log(1 + |u_k|);
        and the directions n (..., K, 3)."""
        from e3nn import o3
        u = self.mix(vec.transpose(-1, -2)).transpose(-1, -2)                      # (..., K, 3)
        r = u.norm(dim=-1)
        n = u / r.clamp(min=1e-6).unsqueeze(-1)
        y = o3.spherical_harmonics(list(range(1, self.lmax + 1)), n, normalize=True, normalization="norm")
        return torch.cat([y.flatten(-2), torch.log1p(r)], -1), n                  # y: (..., K, (lmax+1)^2 - 1)

    def forward(self, mv, s):
        vec = mv[..., list(_VECTOR)]                                               # (..., C, 3)
        feats, n = self.features(vec)
        out = self.mlp(self.norm(torch.cat([feats, s], -1)))
        ds, coef = out.split([self.s_channels, self.mv_channels * self.k], -1)
        dvec = torch.einsum("...ck,...kd->...cd", coef.unflatten(-1, (self.mv_channels, self.k)), n)
        mv = mv.clone()
        mv[..., list(_VECTOR)] = vec + dvec
        return mv, s + ds


class SphericalAttention(nn.Module):
    """Spherical-attention GATr's layer: high angular frequencies exchanged BETWEEN tokens, added back as a residual.

    After every GATr block, per token i:
      1. mix the token's grade-1 (polar vector) channels v_c into K vectors u_ik = sum_c W_kc v_ic and take their
         directions n_ik = u_ik / |u_ik|; compute y_ik = (Y_0, ..., Y_lmax)(n_ik), the real spherical harmonics (e3nn,
         unit norm per degree), (lmax + 1)^2 numbers (49 for lmax = 6). Unit length per degree: no input norm needed.
      2. self-attention over the tokens on these harmonics (H heads), so token i receives the harmonics of the
         directions of the tokens it attends to;
      3. a LayerNorm + MLP on the result (with the token's scalars) gives a scalar update ds and, per vector channel c
         and direction k, a coefficient a_ck; residual: s <- s + ds, v_c <- v_c + sum_k a_ck n_ik (equivariant), or
         a full multivector update (non-equivariant). The MLP's last layer starts at zero: step 0 is plain GATr.

    equivariant=True (exact O(3), like GATr): queries, keys and values mix the K channels with one weight per degree
    and head, q_i^l = sum_k Wq[h, l, k] y_ik^l, so score_ij = sum_l <q_i^l, k_j^l> is a sum of Legendre polynomials
    P_l of the angles between the two tokens' directions. The attention output o_i^{h,l} (2l+1 numbers per head and
    degree) enters the MLP only through invariants: its length |o_i^{h,l}| and its agreement <o_i^{h,l}, y_ik^l> with
    the token's own directions; those (H (lmax+1) (K+1) numbers) are LayerNorm-ed with the scalars.
    equivariant=False: the K (lmax+1)^2 raw components of each token are LayerNorm-ed and passed through a standard
    multi-head self-attention (with residual), LayerNorm again, then an MLP to ds and a full multivector update per
    channel (16 numbers). Not equivariant: the components are numbers in the fixed camera frame.
    """

    def __init__(self, mv_channels: int, s_channels: int, lmax: int = 6, n_vectors: int = 4, num_heads: int = 4,
                 equivariant: bool = True, hidden: int = 64):
        super().__init__()
        if lmax < 1 or n_vectors < 1:
            raise ValueError("SphericalAttention needs lmax >= 1 and n_vectors >= 1")
        self.lmax, self.k, self.h = int(lmax), int(n_vectors), int(num_heads)
        self.mv_channels, self.s_channels, self.equivariant = mv_channels, s_channels, bool(equivariant)
        self.mix = nn.Linear(mv_channels, n_vectors, bias=False)
        self.dim = (self.lmax + 1) ** 2
        deg = torch.cat([torch.full((2 * l + 1,), l) for l in range(self.lmax + 1)])
        self.register_buffer("_deg", deg, persistent=False)                         # degree of each component
        if self.equivariant:
            w = lambda: nn.Parameter(torch.randn(self.h, self.lmax + 1, self.k) / math.sqrt(self.k))
            self.wq, self.wk, self.wv = w(), w(), w()
            n_inv = self.h * (self.lmax + 1) * (self.k + 1)
            out = s_channels + mv_channels * n_vectors
        else:
            d = self.k * self.dim
            heads = max(h for h in range(1, self.h + 1) if d % h == 0)
            self.norm_in = nn.LayerNorm(d)
            self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
            n_inv = d
            out = s_channels + mv_channels * 16
        self.norm = nn.LayerNorm(n_inv + s_channels)
        self.mlp = nn.Sequential(nn.Linear(n_inv + s_channels, hidden), nn.SiLU(), nn.Linear(hidden, out))
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def harmonics(self, vec):
        """vec (B, N, C, 3) -> y (B, N, K, (lmax+1)^2) and the directions n (B, N, K, 3)."""
        from e3nn import o3
        u = self.mix(vec.transpose(-1, -2)).transpose(-1, -2)                      # (B, N, K, 3)
        n = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        y = o3.spherical_harmonics(list(range(self.lmax + 1)), n, normalize=True, normalization="norm")
        return y, n

    def _per_degree(self, w, y):
        """w (H, L+1, K), y (B, N, K, D) -> (B, H, N, D): channels mixed with one weight per head and degree."""
        return torch.einsum("hek,bnke->bhne", w[:, self._deg], y)

    def invariants(self, y):
        """The equivariant path up to the MLP input: (B, N, H (lmax+1) (K+1))."""
        q, k, v = (self._per_degree(w, y) for w in (self.wq, self.wk, self.wv))
        score = torch.einsum("bhie,bhje->bhij", q, k) / math.sqrt(self.lmax + 1)
        o = torch.einsum("bhij,bhje->bhie", score.softmax(-1), v)                  # (B, H, N, D)
        sizes = [2 * l + 1 for l in range(self.lmax + 1)]
        norms = torch.stack([blk.norm(dim=-1) for blk in o.split(sizes, -1)], -1)   # (B, H, N, L+1)
        prod = o.unsqueeze(3) * y.unsqueeze(1)                                      # (B, H, N, K, D)
        agree = torch.stack([blk.sum(-1) for blk in prod.split(sizes, -1)], -1)    # (B, H, N, K, L+1)
        b, _, n = norms.shape[:3]
        return torch.cat([norms.permute(0, 2, 1, 3).reshape(b, n, -1),
                          agree.permute(0, 2, 1, 3, 4).reshape(b, n, -1)], -1)

    def forward(self, mv, s):
        vec = mv[..., list(_VECTOR)]                                               # (B, N, C, 3)
        y, n = self.harmonics(vec)
        if self.equivariant:
            feats = self.invariants(y)
        else:
            x = self.norm_in(y.flatten(-2))
            feats = x + self.attn(x, x, x, need_weights=False)[0]
        out = self.mlp(self.norm(torch.cat([feats, s], -1)))
        ds, rest = out.split([self.s_channels, out.shape[-1] - self.s_channels], -1)
        mv = mv.clone()
        if self.equivariant:
            coef = rest.unflatten(-1, (self.mv_channels, self.k))
            mv[..., list(_VECTOR)] = vec + torch.einsum("...ck,...kd->...cd", coef, n)
        else:
            mv = mv + rest.unflatten(-1, (self.mv_channels, 16))
        return mv, s + ds


class GATrCloudField(_Compilable):
    """Pose + time + a direction cloud -> the spatial angular velocity as a bivector (P1).

    Token 0 is the pose as three multivector channels with the right parity under reflections:
    l = (R e1) e123, a bivector (axial), then R e2 and R e3 (vectors, polar). Two polar axes and one
    axial axis transform under a reflection F exactly as the axes of F R F do, so with GATr's
    Pin(3,0,1) equivariance the flow of a left-right flipped image is the flipped flow. The
    velocity is read from the bivector part (e12, e13, e23) of token 0's output: angular velocity is
    axial, so a bivector is its honest type (the frame_ch vector-dual read-out passes rotation tests
    but fails the flip test). l carries bivector signal at the input, so the zero-initialised
    read-out still gets a gradient from step 0.

    Tokens 1.. are the condition cloud, packed (B, n, 8 + cond_scalars): a Cl(3,0) multivector in
    channel 0 and per-token scalar channels. Every token also gets the flow time t and a pose flag.
    """

    def __init__(self, cond_scalars: int, mv_channels: int = 8, s_channels: int = 32,
                 num_blocks: int = 4, num_heads: int = 4, final_norm: bool = False, cond_mv: int = 8,
                 pose_lmax: int = 0, spherical_lmax: int = 0, spherical_vectors: int = 4,
                 spherical_attn_lmax: int = 0, spherical_attn_equivariant: bool = True,
                 harmonic_attn_lmax: int = 0, harmonic_attn_lmin: int = 2, attention: str = "dot",
                 cos_scale: float = 30.0, cos_max: float = 100.0,
                 time_embed: int = 0, content_gate: int = 0, pooled_context: int = 0, axis_scalars: int = 0,
                 axis_channel: int = 0, axis_pose_only: bool = False, dense_linear: bool = False, compile: bool = False):
        super().__init__()
        GATr = _import_gatr()
        self.cond_scalars = cond_scalars
        # Four optional invariant-scalar paths (reports/gatr_ood_fix.md, section 6.5; all 0 = off = the field as before).
        # Each adds only rotation-invariant scalars, so the field stays exactly equivariant.
        #   time_embed = K: every token also gets sin(pi k t), cos(pi k t), k = 1..K, of the flow time t (the plain
        #     field gets t as one raw scalar; DiT gets a sinusoidal embedding into every block).
        #   content_gate = G: the first G scalar channels of every condition token (the image content) are multiplied
        #     by g(t) = W phi(t) + b, one gate per channel, phi = the 8-frequency time features, W and b start at 0:
        #     the field starts blind to the image and opens the content per flow time (DiT's adaLN-Zero gates).
        #   pooled_context = G: the mean over the condition tokens of their first G (gated) scalar channels is given to
        #     every token (the pose token included) as G more scalars (DiT's pooled context).
        #   axis_scalars = K: every condition token gets cos(k theta_j), k = 1..K, theta_j the angle between its
        #     direction x_j and the axis token a (the LAST condition token, the optical axis e3 of the sphere cloud):
        #     where the token sits relative to the camera axis, as invariant scalars. The pose token gets the three
        #     inner products <R e_i, a>, i = 1..3 (the camera axis in the object's frame). Both are inner products of
        #     vectors the field already receives, so nothing is added but a shorter path.
        #   axis_channel (FlowConfig.gatr_axis_channel; no scalar is added): the multivector of the axis token a (the
        #     LAST condition token, the optical axis e3 of the sphere cloud) is copied, raw, into a 4th multivector
        #     channel of EVERY token, the pose token included. 1: as it is (a vector). 2: the vector plus its dual
        #     bivector a e123 (the frame_both layout of the pose axes). No inner product is precomputed: the field
        #     itself forms <x_j, a> and <R e_i, a> with its geometric products and attention. Turning the cloud, the
        #     axis token and the pose together turns the channel with them, so the field stays exactly equivariant.
        #     axis_pose_only (FlowConfig.gatr_axis_pose_only): the channel is written on the pose token only and is zero
        #     on the cloud tokens, so the cloud tokens' attention keys stay their own directions x_j.
        self.axis_channel = int(axis_channel)
        self.axis_pose_only = bool(axis_pose_only)
        if self.axis_pose_only and not self.axis_channel:
            raise ValueError("axis_pose_only needs axis_channel 1 or 2")
        if self.axis_channel not in (0, 1, 2):
            raise ValueError("axis_channel must be 0 (off), 1 (vector) or 2 (vector and dual bivector)")
        if self.axis_channel and cond_mv != 8:
            raise ValueError("axis_channel is written for the Cl(3,0) cloud tokens")
        self.time_embed, self.content_gate = int(time_embed), int(content_gate)
        self.pooled_context, self.axis_scalars = int(pooled_context), int(axis_scalars)
        if max(self.content_gate, self.pooled_context) > cond_scalars:
            raise ValueError("content_gate / pooled_context count scalar channels of a condition token")
        if (self.pooled_context or self.axis_scalars or self.content_gate) and cond_mv != 8:
            raise ValueError("content_gate / pooled_context / axis_scalars are written for the Cl(3,0) cloud tokens")
        self.n_extra = 2 * self.time_embed + self.pooled_context + (self.axis_scalars + 3 if self.axis_scalars else 0)
        if self.content_gate:
            self.gate = nn.Linear(16, self.content_gate)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        # pose_lmax = L > 0: every condition token also gets the (L+1)^2 real spherical harmonics Y_lm(u), l <= L, of
        # its vector part expressed in the current pose's frame, u = R^T x / |R^T x| (49 numbers for L = 6). They
        # are invariant under turning input and pose together, so the field stays exactly equivariant, and they give
        # it every angular frequency up to L in the pose from the first step (reports/frequency_hypothesis_ru.md).
        self.pose_lmax = int(pose_lmax)
        n_harm = (self.pose_lmax + 1) ** 2 if self.pose_lmax else 0
        self.n_harm = n_harm
        cond_scalars = cond_scalars + n_harm
        self.cond_mv = cond_mv   # 8: Cl(3,0) condition multivectors (embedded); 16: already PGA (PointGATrEncoder)
        self.net = GATr(
            in_mv_channels=3 + bool(self.axis_channel), out_mv_channels=1, hidden_mv_channels=mv_channels,
            in_s_channels=cond_scalars + 2 + self.n_extra, out_s_channels=None, hidden_s_channels=s_channels,
            attention={"num_heads": num_heads}, mlp={}, num_blocks=num_blocks,
        )
        if harmonic_attn_lmax:   # harmonics-aware attention (models/harmonic_attention.py); FlowConfig.gatr_harmonic_attn_*
            from pose3d.models.harmonic_attention import enable_harmonic_attention
            enable_harmonic_attention(self.net, harmonic_attn_lmax, harmonic_attn_lmin)
        if attention != "dot":   # optimist1938's scaled cosine attention (models/cos_attention.py); FlowConfig.gatr_attention
            from pose3d.models.cos_attention import replace_attention
            if harmonic_attn_lmax:
                raise ValueError("cosine attention and harmonics-aware attention replace the same layer; pick one")
            self.angular_attention = replace_attention(self.net, mode=attention, scale=cos_scale, max_scale=cos_max,
                                                        fused=True)   # FlowConfig.gatr_cos_scale / gatr_cos_max
            assert len(self.angular_attention) == num_blocks
        self.register_buffer("_pga_index", torch.tensor(_PGA_INDEX), persistent=False)
        self.register_buffer("_rot_index", torch.tensor(_ROTATION_BIVECTOR), persistent=False)
        # Spherical GATr (spherical_lmax = L > 0): a SphericalActivation with harmonics up to degree L after every
        # GATr block, added as a residual; 0 is plain GATr, bit for bit.
        self.spherical = (nn.ModuleList([SphericalActivation(mv_channels, s_channels, spherical_lmax, spherical_vectors)
                                         for _ in range(num_blocks)]) if spherical_lmax else None)
        # Spherical-attention GATr (spherical_attn_lmax = L > 0): a SphericalAttention after every GATr block instead.
        if spherical_attn_lmax:
            if spherical_lmax:
                raise ValueError("spherical_lmax and spherical_attn_lmax are alternatives: set one")
            self.spherical = nn.ModuleList([SphericalAttention(mv_channels, s_channels, spherical_attn_lmax,
                                                               spherical_vectors, num_heads, spherical_attn_equivariant)
                                            for _ in range(num_blocks)])
        if final_norm:
            # GATr goes from its last block straight to linear_out, so a token's output can be switched off by
            # shrinking its hidden state, which also shrinks its gradients. On SYMSOL P1 did exactly that to
            # the polyhedra and never recovered (reports/symsol_p1_stall.md); DiT's read-out is normalised
            # (norm_final). An equivariant LayerNorm before the read-out removes that route.
            from gatr.layers.layer_norm import EquiLayerNorm
            self.net.linear_out = _NormThenLinear(EquiLayerNorm(), self.net.linear_out)
            self.out = self.net.linear_out.linear
        else:
            self.out = self.net.linear_out  # zeroed by CliffordFlow so the initial velocity is 0
        # The speed options of GATrVectorField (module docstring): same function, same state_dict keys.
        if dense_linear:
            use_dense_linears(self.net)
        self._set_compiled(compile)

    def forward(self, pose, t, cond, R=None):
        """pose (B, 3, 8) Cl(3,0), t (B,), cond (B, n, 8 + cond_scalars) -> (B, 3) e12, e13, e23.
        R (B, 3, 3), the pose as a matrix, is needed with pose_lmax."""
        b, n = cond.shape[:2]
        if self.pose_lmax:
            from e3nn import o3
            vec = cond[..., 2:5] if self.cond_mv == 16 else cond[..., 1:4]      # the token's vector part
            y = torch.einsum("bji,bnj->bni", R.to(vec.dtype), vec)               # R^T x: the pose's own frame
            u = y / y.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            harm = o3.spherical_harmonics(list(range(self.pose_lmax + 1)), u, normalize=True,
                                          normalization="component")
            cond = torch.cat([cond, harm], dim=-1)
        mv = pose.new_zeros(b, 1 + n, 3 + bool(self.axis_channel), 16)
        mv[:, 0, :3, self._pga_index] = pose
        if self.axis_channel:   # the axis token's multivector on every token (channel 3)
            axis = cond[:, -1:, :8].to(pose.dtype)
            if self.axis_channel == 2:   # plus the dual bivector of its vector part: (a3, -a2, a1) on e12, e13, e23
                axis = axis.clone()
                axis[..., 4], axis[..., 5], axis[..., 6] = cond[:, -1:, 3], -cond[:, -1:, 2], cond[:, -1:, 1]
            if self.axis_pose_only:
                mv[:, :1, 3, self._pga_index] = axis
            else:
                mv[:, :, 3, self._pga_index] = axis
        if self.cond_mv == 16:
            mv[:, 1:, 0] = cond[..., :16]
        else:
            mv[:, 1:, 0, self._pga_index] = cond[..., :8]
        width = self.cond_scalars + self.n_harm
        scalars = pose.new_zeros(b, 1 + n, width + self.n_extra + 2)
        content = cond[..., self.cond_mv:]
        if self.content_gate:   # the image content times a zero-initialised gate per channel and flow time
            gate = self.gate(self._time_features(t, 8).to(content.dtype))
            content = torch.cat([content[..., :self.content_gate] * gate.unsqueeze(1),
                                 content[..., self.content_gate:]], dim=-1)
        scalars[:, 1:, :width] = content
        at = width
        if self.time_embed:
            scalars[..., at:at + 2 * self.time_embed] = self._time_features(t, self.time_embed).to(pose.dtype).unsqueeze(1)
            at += 2 * self.time_embed
        if self.pooled_context:
            scalars[..., at:at + self.pooled_context] = content[..., :self.pooled_context].mean(dim=1, keepdim=True)
            at += self.pooled_context
        if self.axis_scalars:
            x = torch.nn.functional.normalize(cond[..., 1:4].float(), dim=-1)
            theta = torch.acos((x * x[:, -1:]).sum(-1).clamp(-1.0, 1.0))               # angle to the axis token, (B, n)
            k = torch.arange(1, self.axis_scalars + 1, device=theta.device, dtype=theta.dtype)
            scalars[:, 1:, at:at + self.axis_scalars] = torch.cos(theta.unsqueeze(-1) * k).to(pose.dtype)
            at += self.axis_scalars
            scalars[:, 0, at:at + 3] = torch.einsum("bji,bj->bi", R.float(), x[:, -1]).to(pose.dtype)   # <R e_i, a>
        scalars[..., -2] = t.to(pose.dtype).unsqueeze(1)
        scalars[:, 0, -1] = 1.0
        if self.spherical is None:
            out_mv, _ = self.net(mv, scalars=scalars)   # (B, 1 + n, 1, 16)
        else:
            out_mv = self._spherical_forward(mv, scalars)
        return out_mv[:, 0, 0][:, self._rot_index]

    @staticmethod
    def _time_features(t, k):
        """(B,) flow times in [0, 1] -> (B, 2k): sin(pi j t), cos(pi j t), j = 1..k."""
        arg = math.pi * t.float().unsqueeze(-1) * torch.arange(1, k + 1, device=t.device, dtype=torch.float32)
        return torch.cat([arg.sin(), arg.cos()], dim=-1)

    def _spherical_forward(self, mv, scalars):
        """GATr.forward with a SphericalActivation after every block (gatr.nets.GATr.forward, no checkpointing)."""
        from gatr.utils.tensors import construct_reference_multivector
        net = self.net
        reference_mv = construct_reference_multivector("data", mv)
        add_mv, add_s = net._construct_reinserted_channels(mv, scalars)
        h_mv, h_s = net.linear_in(mv, scalars=scalars)
        for block, act in zip(net.blocks, self.spherical):
            h_mv, h_s = block(h_mv, scalars=h_s, reference_mv=reference_mv, additional_qk_features_mv=add_mv,
                              additional_qk_features_s=add_s, attention_mask=None)
            h_mv, h_s = act(h_mv, h_s)
        out_mv, _ = net.linear_out(h_mv, scalars=h_s)
        return out_mv


class PointGATrEncoder(nn.Module):
    """A point cloud (B, N, 3) -> n_out condition tokens, GATr's own way (the 8.95 recipe's condition head on
    real geometry): every point is a token with two multivector channels, the point itself as a PGA trivector
    (gatr.interface.embed_point, how the GATr paper embeds positions) and x_i as a vector (the plane through the
    centre normal to x_i, so inner products see where the point sits relative to the centre), plus |x_i| as a
    scalar; n_out query tokens carry no geometry (zero multivectors) and a learned scalar embedding each. GATr runs
    over points + queries; the queries' outputs are the condition, packed (B, n_out, 16 + out_scalars). Queries
    and scalars are rotation invariant, so the encoder is exactly equivariant to turning the cloud.
    """

    def __init__(self, n_out: int = 32, mv_channels: int = 8, s_channels: int = 32, num_blocks: int = 2,
                 num_heads: int = 4, query_dim: int = 8, out_scalars: int = 8):
        super().__init__()
        GATr = _import_gatr()
        self.n_out, self.out_scalars = n_out, out_scalars
        self.net = GATr(
            in_mv_channels=2, out_mv_channels=1, hidden_mv_channels=mv_channels,
            in_s_channels=1 + query_dim, out_s_channels=out_scalars, hidden_s_channels=s_channels,
            attention={"num_heads": num_heads}, mlp={}, num_blocks=num_blocks,
        )
        self.query = nn.Parameter(torch.randn(n_out, query_dim))
        self.register_buffer("_vec_index", torch.tensor(_VECTOR), persistent=False)

    @property
    def width(self) -> int:
        return 16 + self.out_scalars

    def forward(self, points):                      # (B, N, 3)
        from gatr.interface import embed_point
        b, n, _ = points.shape
        mv = points.new_zeros(b, n + self.n_out, 2, 16)
        mv[:, :n, 0] = embed_point(points)
        mv[:, :n, 1, self._vec_index] = points
        scalars = points.new_zeros(b, n + self.n_out, self.query.shape[1] + 1)
        scalars[:, :n, 0] = points.norm(dim=-1)
        scalars[:, n:, 1:] = self.query.to(points.dtype)
        out_mv, out_s = self.net(mv, scalars=scalars)
        return torch.cat([out_mv[:, n:, 0], out_s[:, n:]], dim=-1)


class GATrConditionHead(_Compilable):
    """(B, n_in, 8) Cl(3,0) multivectors -> (B, n_out, 8), like TralaleroTralala.

    The n_in inputs are tokens, followed by n_out learned query multivectors; the output is read
    from the query positions, which is how GATr (no cross-attention) maps n_in tokens to n_out.
    The inputs are chunks of the pooled backbone vector, so which chunk is which matters; GATr
    treats tokens as an unordered set, hence every token also gets a learned scalar embedding.
    """

    def __init__(self, n_in: int, n_out: int, mv_channels: int = 8, s_channels: int = 32,
                 num_blocks: int = 4, num_heads: int = 4, token_dim: int = 16,
                 dense_linear: bool = False, compile: bool = False):
        super().__init__()
        GATr = _import_gatr()
        self.net = GATr(
            in_mv_channels=1, out_mv_channels=1, hidden_mv_channels=mv_channels,
            in_s_channels=token_dim, out_s_channels=None, hidden_s_channels=s_channels,
            attention={"num_heads": num_heads}, mlp={}, num_blocks=num_blocks,
        )
        self.n_in, self.n_out = n_in, n_out
        self.query = nn.Parameter(0.1 * torch.randn(n_out, 8))
        self.token_embedding = nn.Parameter(torch.randn(n_in + n_out, token_dim))
        self.register_buffer("_pga_index", torch.tensor(_PGA_INDEX), persistent=False)
        if dense_linear:
            use_dense_linears(self.net)
        self._set_compiled(compile)

    def forward(self, x):
        b = x.shape[0]
        tokens = torch.cat([x, self.query.to(x.dtype).expand(b, -1, -1)], dim=1)
        pga = x.new_zeros(b, self.n_in + self.n_out, 16)
        pga[..., self._pga_index] = tokens
        scalars = self.token_embedding.to(x.dtype).expand(b, -1, -1)
        out_mv, _ = self.net(pga.unsqueeze(2), scalars=scalars)  # (B, n_in + n_out, 1, 16)
        return out_mv[:, self.n_in:, 0][..., self._pga_index]
