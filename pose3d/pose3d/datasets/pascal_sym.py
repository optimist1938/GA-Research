"""PASCAL3D+ photographs with an exact in-plane roll: the symmetrised PASCAL3D+ 10 % study
(docs/superpowers/specs/2026-11-23-pascal-sym-10pct-design.md).

On an object-centred crop of a photograph one rotation acts exactly: the roll of the camera about its optical axis.
The picture turns about its centre by theta and the label R becomes Rz(theta) R (`roll_matrix`). It is built into
Image2Sphere's camera solve (`image2sphere.pascal_dataset.get_desired_camera`), so the crop is ONE homography of the
original photograph (the corners show real content, not black) and the label comes out of the same solve.

Two differences from Image2Sphere's crop, in both arms of the study:

* framing: the focal length is set by the circle circumscribed about the box, not by the box's extent along the
  axes, so the object's scale does not depend on theta (upstream's zoom changes by up to sqrt(2) under a roll);
* `oob`: when the crop reaches beyond the photograph, the straight border of the photograph is visible in it and
  gives the original orientation away. That is a property of the data; every sample carries the flag.
"""
import io

import numpy as np
import torch

import image2sphere.pascal_dataset as _p

from pose3d.datasets.packed import _decode

CLASS_NAMES = ('aeroplane', 'bicycle', 'boat', 'bottle', 'bus', 'car', 'chair',
               'diningtable', 'motorbike', 'sofa', 'train', 'tvmonitor')


def roll_matrix(theta: float) -> np.ndarray:
    """The label of a crop rolled by theta is roll_matrix(theta) @ (the upright crop's label)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def _covering_axis(backproj: np.ndarray) -> np.ndarray:
    """Unit centre of the smallest spherical cap that holds the four box rays (upstream's optical axis).

    Three departures from calling upstream's get_minimum_covering_sphere directly, none of which moves the axis of an
    ordinary box: (1) upstream shuffles the points with numpy's global generator; it is pinned for the call and put
    back, so the axis is the same on every call and nobody else's random draws move; (2) repeated rays (a box of zero
    width or height) are dropped first, upstream's solve is singular on them; (3) the result is normalised: when two
    rays support the cap upstream returns their midpoint, which is shorter than 1 and makes its label slightly
    non-orthonormal, here the crop camera is an exact rotation."""
    points = np.unique(np.round(backproj.transpose(), 12), axis=0)
    state = np.random.get_state()
    np.random.seed(0)
    try:
        z, _ = _p.get_minimum_covering_sphere(points)
    except np.linalg.LinAlgError:
        z = points.mean(axis=0)
    finally:
        np.random.set_state(state)
    z = np.asarray(z, dtype=np.float64)
    norm = np.linalg.norm(z)
    return z / norm if norm > 0 else np.array([0.0, 0.0, 1.0])


def roll_camera(img_size: int, backproj: np.ndarray, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """(extrinsic change 4x4, intrinsic 3x3) of the crop camera rolled by theta about the optical axis.

    theta = 0 is upstream's get_desired_camera with desired_up = (1, 0, 0), except for the focal length (module
    docstring). A box without extent has no scale: the focal length is then non-finite and roll_crop flags it."""
    z = _covering_axis(backproj)
    up = np.array([1.0, 0.0, 0.0])
    y0 = up - np.dot(up, z) * z
    y0 /= np.linalg.norm(y0)
    x0 = -np.cross(y0, z)
    c, s = np.cos(theta), np.sin(theta)
    R = np.stack([c * y0 + s * x0, -s * y0 + c * x0, z], axis=0)       # rows [y, x, z], as upstream
    bp = R @ backproj
    bp = bp / bp[2:3]
    radius = np.max(np.hypot(bp[0], bp[1]))                             # the circumscribed circle: no theta in it
    f = 1.0 / radius if radius > 1e-5 else np.inf                       # under 1/30 of a pixel: a point, no scale
    intrinsic = np.array([[img_size * f / 2, 0.0, img_size / 2],
                          [0.0, img_size * f / 2, img_size / 2],
                          [0.0, 0.0, 1.0]])
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = R
    return extrinsic, intrinsic


def back_projection(shape_hw, bbox, principal_point, angle, cam, distance):
    """(intrinsic 3x3, extrinsic 4x4, the four box corners as unit rays 3x4) of the photograph's own camera."""
    intrinsic, extrinsic = _p.get_camera_parameters(np.asarray(cam, dtype=float), np.asarray(principal_point, dtype=float),
                                                    np.asarray(angle, dtype=float), tuple(shape_hw), distance)
    return intrinsic, extrinsic, _p.get_back_proj_bbx(list(map(float, bbox)), intrinsic)


def roll_crop(img: np.ndarray, shape_hw, bbox, principal_point, angle, cam, distance, theta: float,
              img_size: int = 224) -> tuple[np.ndarray, torch.Tensor, bool]:
    """(crop HxWx3 float32 in 0..1, label 3x3 float32, oob) of the object rolled by theta.

    img: the photograph, HxWx3 uint8; the rest are the PASCAL3D+ annotation fields, as in packed._warp_to_224
    (no flip, no box jitter). oob: the crop shows something outside the photograph (filled with 0)."""
    import cv2

    H, W = shape_hw
    intrinsic, extrinsic, backproj = back_projection(shape_hw, bbox, principal_point, angle, cam, distance)
    change, intrinsic_new = roll_camera(img_size, backproj, theta)
    rot = torch.from_numpy((change @ extrinsic)[:3, :3]).to(torch.float32)
    P = intrinsic_new @ change[:3, :3] @ np.linalg.inv(intrinsic)
    if not np.isfinite(P).all() or abs(P[2, 2]) < 1e-12 or abs(np.linalg.det(P / P[2, 2])) < 1e-12:
        return np.zeros((img_size, img_size, 3), dtype=np.float32), rot, True      # a box without extent
    P = P / P[2, 2]
    Pinv = np.linalg.inv(P)                                             # crop pixel -> photograph pixel
    corners = np.array([[0.0, 0.0, 1.0], [img_size - 1.0, 0.0, 1.0], [0.0, img_size - 1.0, 1.0],
                        [img_size - 1.0, img_size - 1.0, 1.0]]).T
    src = Pinv @ corners
    with np.errstate(divide="ignore", invalid="ignore"):
        src = src[:2] / src[2]
    oob = bool(not np.isfinite(src).all() or (src < 0).any() or (src[0] > W - 1).any() or (src[1] > H - 1).any())
    crop = cv2.warpPerspective(img.astype(np.float32) / 255, Pinv, (img_size, img_size),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=0)
    if not np.isfinite(crop).all():
        crop, oob = np.nan_to_num(crop, nan=0.0, posinf=0.0, neginf=0.0), True
    return np.clip(crop, 0.0, 1.0), rot, oob


def read_annotation(annot_path: str) -> dict:
    """The first object of a PASCAL3D+ annotation file, the fields Image2Sphere reads (Pascal3DReal.__getitem__)."""
    from scipy.io import loadmat

    obj = loadmat(annot_path)['record']['objects'][0][0][0][0]
    view = obj['viewpoint']
    px = view['px'][0][0][0][0]
    return dict(bbox=np.array(obj['bbox'][0], dtype=float),
                angle=np.array([view['azimuth'][0][0][0][0], view['elevation'][0][0][0][0], view['theta'][0][0][0][0]],
                               dtype=float),
                cam=np.array([view['focal'][0][0][0][0], view['viewport'][0][0][0][0]], dtype=float),
                principal_point=np.array([px, px], dtype=float),          # upstream reads px twice
                distance=float(view['distance'][0][0][0][0]),
                cls=CLASS_NAMES.index(obj['class'][0]))


def read_sample(img_path: str, annot_path: str) -> dict:
    """read_annotation plus `img`, the photograph as HxWx3 uint8 (grey files repeated to three channels)."""
    with open(img_path, 'rb') as f:
        img = _decode(f.read())
    return dict(read_annotation(annot_path), img=np.ascontiguousarray(img[:, :, :3]))
