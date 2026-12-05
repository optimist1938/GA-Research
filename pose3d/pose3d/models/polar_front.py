"""Polar front end: an image roll becomes a cyclic shift, so the token cloud turns with the image (equivariance benchmark).

Why. Only an in-plane roll (a rotation about the optical axis e3) acts on a 2D image. The square-grid front ends of this
repository are equivariant to 90 degree turns only: SphereLift (models/so3fourier_head.py) and image2sphere's orthographic
projector lift a 7x7 ResNet map whose cells are permuted by a 90 degree turn and by nothing finer. A model trained on
rolls in [-theta, theta] has therefore never seen the features of a 60 degree roll, whatever its head
(reports/equivariance_benchmark.md).

What. The image is resampled on a polar grid before the backbone (`polar_warp`):

    P(i, j) = image(c + r_i (cos phi_j, sin phi_j)),   r_i = r_max (i + 0.5) / H,   phi_j = 2 pi j / W

(rows i = radius, columns j = angle; c the image centre; (cos, sin) along (image columns, image rows) = (e1, e2), the
camera frame of datasets/symsol.py). Rolling the image by alpha (e1 towards e2) is then P'(i, j) = P(i, j - alpha W / 2 pi):
a cyclic shift of the columns. Every convolution and max-pool of the backbone is made to pad the angle axis circularly
and the radius axis with zeros (`make_polar`), so a shift of the input by a multiple of the backbone's stride S shifts
the feature map (B, C, K, M), M = W / S, by whole cells. With W = 448 and S = 16 (ResNet with a dilated last stage) one
cell is 360 / 28 = 12.86 degrees; rolls in between are equivariant only up to the backbone's aliasing (measured in
tests/test_polar_front.py).

Each feature cell (k, m) gets a fixed unit direction on the upper hemisphere (`polar_directions`):

    x_km = (sin b_k cos p_m, sin b_k sin p_m, cos b_k),   sin b_k = coverage * r_k / r_max,   p_m = 2 pi S m / W

with r_k the radius of the cell's centre row (the receptive-field centre of a stride-S net sits at input row S k).
A shift of the map by one cell permutes the cells, moves each feature vector with its cell and maps x_km to
R_z(2 pi / M) x_km, exactly: the same structure SphereLift has for a 90 degree turn, now for every multiple of 12.86 deg.

Users: PolarCloudHead (GATr-cos and DiT-geobias tokens, packed as SphereCloudHead) and PolarS2Projector (the Wigner-D
trunk's image -> sphere step, models/wignerd.py with --polar_front).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def polar_sampling_grid(height: int, width: int, r_max: float = 1.0) -> torch.Tensor:
    """(1, H, W, 2) grid for F.grid_sample (x = image column, y = image row, both in [-1, 1]); align_corners=False."""
    r = r_max * (torch.arange(height, dtype=torch.float64) + 0.5) / height
    phi = 2 * math.pi * torch.arange(width, dtype=torch.float64) / width
    rr, pp = torch.meshgrid(r, phi, indexing="ij")
    return torch.stack([rr * torch.cos(pp), rr * torch.sin(pp)], -1).unsqueeze(0).float()


def polar_warp(img: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """(B, C, h, w) image -> (B, C, H, W) polar image; outside the image reads 0 (r_max <= 1 stays inside)."""
    return F.grid_sample(img, grid.to(img.dtype).expand(img.shape[0], -1, -1, -1), mode="bilinear",
                         padding_mode="zeros", align_corners=False)


def _pad_hook(pad_h: int, pad_w: int, value: float):
    def hook(module, args):
        x = args[0]
        if pad_w:
            x = F.pad(x, (pad_w, pad_w, 0, 0), mode="circular")
        if pad_h:
            x = F.pad(x, (0, 0, pad_h, pad_h), value=value)
        return (x,) + tuple(args[1:])
    return hook


def make_polar(module: nn.Module) -> nn.Module:
    """Pad every Conv2d / MaxPool2d of `module` circularly along the width (angle) and with zeros along the height
    (radius), in place. Implemented as a forward pre-hook plus padding=0, so parameter names and pretrained weights are
    unchanged. Returns `module`."""
    for sub in module.modules():
        if getattr(sub, "_polar", False):
            continue
        if isinstance(sub, nn.Conv2d):
            ph, pw = sub.padding if isinstance(sub.padding, tuple) else (sub.padding, sub.padding)
            if isinstance(ph, str):
                raise ValueError("make_polar needs integer conv padding")
            if ph or pw:
                if sub.padding_mode != "zeros":
                    raise ValueError("make_polar expects zero-padded convolutions")
                sub.padding = (0, 0)
                sub.register_forward_pre_hook(_pad_hook(ph, pw, 0.0))
        elif isinstance(sub, nn.MaxPool2d):
            p = sub.padding if isinstance(sub.padding, tuple) else (sub.padding, sub.padding)
            if p[0] or p[1]:
                sub.padding = 0
                # -inf as max-pool's own implicit padding (inputs follow a ReLU, so 0 would do as well)
                sub.register_forward_pre_hook(_pad_hook(p[0], p[1], float("-inf")))
        sub._polar = True
    return module


def polar_directions(k: int, m: int, height: int, width: int, r_max: float = 1.0,
                     coverage: float = 0.9) -> torch.Tensor:
    """(K * M, 3) unit directions of the cells of a (K, M) polar feature map, row-major like fmap.flatten(2)."""
    stride_h, stride_w = height // k, width // m
    r = r_max * (stride_h * torch.arange(k, dtype=torch.float64) + 0.5) / height
    sin_b = (coverage * r / r_max).clamp(max=1.0)
    cos_b = torch.sqrt(1 - sin_b ** 2)
    phi = 2 * math.pi * stride_w * torch.arange(m, dtype=torch.float64) / width
    sb, pp = torch.meshgrid(sin_b, phi, indexing="ij")
    cb = cos_b[:, None].expand(-1, m)
    return torch.stack([sb * torch.cos(pp), sb * torch.sin(pp), cb], -1).reshape(-1, 3)


def roll_image(img: torch.Tensor, alpha: float, fill: float = 0.0) -> torch.Tensor:
    """The image turned by alpha radians about its centre, from e1 (columns) towards e2 (rows): R -> R_z(alpha) R.
    Corners that come from outside read `fill` (0: SYMSOL's background is black) through a 0/1 mask."""
    c, s = math.cos(alpha), math.sin(alpha)
    # output pixel p reads input pixel R_z(-alpha) p
    theta = torch.tensor([[c, s, 0.0], [-s, c, 0.0]], dtype=img.dtype, device=img.device)
    grid = F.affine_grid(theta.expand(img.shape[0], -1, -1), list(img.shape), align_corners=False)
    out = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    mask = F.grid_sample(torch.ones_like(img[:, :1]), grid, mode="bilinear", padding_mode="zeros",
                         align_corners=False)
    return out + fill * (1 - mask)


def rot_z(alpha: float, dtype=torch.float32) -> torch.Tensor:
    c, s = math.cos(alpha), math.sin(alpha)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=dtype)


class PolarBackbone(nn.Module):
    """polar_warp + a backbone made polar by make_polar. Input (B, 3, h, w) image, output (B, C, K, M)."""

    def __init__(self, backbone: nn.Module, height: int = 112, width: int = 448, r_max: float = 1.0):
        super().__init__()
        self.backbone = make_polar(backbone)
        self.height, self.width, self.r_max = height, width, r_max
        self.register_buffer("grid", polar_sampling_grid(height, width, r_max), persistent=False)

    def forward(self, img):
        return self.backbone(polar_warp(img, self.grid))


class PolarCloudHead(nn.Module):
    """A polar feature map as a GATr cloud, packed like SphereCloudHead: (B, K * M + 1, 8 + scalars + 1).

    Token (k, m): vector part x_km (polar_directions), scalars ReLU(1x1 conv of the cell's features); then the
    optical-axis token e3 with its flag. A roll by a multiple of 2 pi / M permutes the cell tokens and turns their
    vector parts by R_z, so GATrCloudField stays exactly equivariant to it; DiT-geobias reads the same tokens but
    embeds the direction components linearly (not equivariant: the control).
    """

    def __init__(self, c_in: int, scalars: int = 64, k: int = 7, m: int = 28, height: int = 112, width: int = 448,
                 r_max: float = 1.0, coverage: float = 0.9):
        super().__init__()
        self.scalars, self.k, self.m = scalars, k, m
        self.proj = nn.Conv2d(c_in, scalars, 1)
        self.register_buffer("points", polar_directions(k, m, height, width, r_max, coverage).float(),
                             persistent=False)
        self.n_points = k * m

    @property
    def n_tokens(self) -> int:
        return self.n_points + 1

    @property
    def width(self) -> int:
        return 8 + self.scalars + 1

    def forward(self, fmap):
        b, _, h, w = fmap.shape
        if (h, w) != (self.k, self.m):
            raise ValueError(f"PolarCloudHead expects a {self.k}x{self.m} polar map, got {h}x{w}")
        sig = torch.relu(self.proj(fmap)).flatten(2)                       # (B, scalars, K * M)
        out = sig.new_zeros(b, self.n_tokens, self.width)
        out[:, :self.n_points, 1:4] = self.points.to(sig.dtype)
        out[:, :self.n_points, 8:8 + self.scalars] = sig.transpose(1, 2)
        out[:, self.n_points, 3] = 1.0                                      # the optical axis e3
        out[:, self.n_points, 8 + self.scalars] = 1.0                       # its flag
        return out


class PolarS2Projector(nn.Module):
    """Polar feature map -> spherical-harmonic coefficients (B, C_out, (lmax + 1)^2): the image -> sphere step of the
    Image2Sphere / Wigner-D trunk, on the polar cells instead of the orthographic square-grid projection.

        psi_c(l, n) = sum_km  a_k  Y_ln(x_km)  f_c(k, m),     f = 1x1 conv of the backbone features

    a_k is the solid angle of ring k (sin b_k db_k, normalised; times `gain`), Y e3nn's real spherical harmonics of the
    camera-frame direction x_km, the frame the rotation labels and Wigner targets live in. A shift of
    the map by one cell turns x_km by R_z(2 pi / M), so psi turns by the Wigner matrix D(R_z) of each degree: the S2 and
    SO(3) group convolutions that follow keep that equivariance.
    """

    def __init__(self, c_in: int, c_out: int, lmax: int, k: int = 7, m: int = 28, height: int = 112,
                 width: int = 448, r_max: float = 1.0, coverage: float = 0.9, gain: float = 1.0):
        super().__init__()
        from e3nn import o3

        self.k, self.m = k, m
        self.conv = nn.Conv2d(c_in, c_out, 1)
        pts = polar_directions(k, m, height, width, r_max, coverage)          # (K M, 3), camera frame
        y = o3.spherical_harmonics(list(range(lmax + 1)), pts, normalize=True, normalization="component")
        # ring weights: solid angle between ring boundaries (midpoints in sin b), per cell of the ring
        sin_b = pts.new_tensor(polar_directions(k, 1, height, width, r_max, coverage)[:, :2].norm(dim=-1))
        beta = torch.asin(sin_b.clamp(max=1.0))
        edges = torch.cat([beta.new_zeros(1), (beta[1:] + beta[:-1]) / 2,
                           (beta[-1:] + (beta[-1:] - beta[-2:-1]) / 2)])
        area = torch.cos(edges[:-1]) - torch.cos(edges[1:])
        a = (area / area.sum()).repeat_interleave(m) / m                     # (K M,)
        # gain: image2sphere's projector sums over its 20 sampled points / sqrt(20), i.e. sqrt(20) x a mean; the same
        # scale here keeps the S2 convolution's input where its initialisation expects it.
        self.register_buffer("Y", (gain * y * a[:, None]).float(), persistent=False)  # (K M, (lmax + 1)^2)

    def forward(self, fmap):
        b, _, h, w = fmap.shape
        if (h, w) != (self.k, self.m):
            raise ValueError(f"PolarS2Projector expects a {self.k}x{self.m} polar map, got {h}x{w}")
        return self.conv(fmap).flatten(2) @ self.Y                          # (B, C_out, (lmax + 1)^2)
