"""Ray-cast renders of a mesh: untextured, lit from the camera, on black.

Camera: pinhole, the axes of the PASCAL3D+ labels of this repository (x right, y down, z forward). A model point X
goes to R (X - c) + (0, 0, DISTANCE r), c and r being the model's bounding sphere, and the focal length puts the
silhouette of that sphere at FOCAL_SHARE of the half width. So the model is always whole and inside the circle
inscribed in the frame, and turning the camera about its axis turns the picture: the label of the picture turned
counter-clockwise by theta is roll_matrix(theta) @ R (datasets/pascal_sym.py).

Rays are cast in the frame of the model, so one Embree scene serves every rotation of a model.
"""
from functools import lru_cache

import numpy as np

from pose3d.tools.high_sym.mesh import bounding_sphere

FOCAL_SHARE = 0.9       # the bounding sphere's silhouette, as a share of the half width of the frame
DISTANCE = 4.0          # camera to the centre of the sphere, in radii
AMBIENT = 0.25          # brightness = AMBIENT + (1 - AMBIENT) |n . v|
SUPERSAMPLING = 3       # rays per pixel, along each axis


def focal(size: int) -> float:
    """Focal length in pixels of a `size` x `size` frame."""
    return FOCAL_SHARE * size / 2 * float(np.sqrt(DISTANCE ** 2 - 1))


@lru_cache(maxsize=4)
def _pixel_directions(size: int, ss: int) -> np.ndarray:
    """Camera-frame directions (z = 1) through the centres of an (ss size) x (ss size) grid, row by row."""
    n, f = size * ss, focal(size) * ss
    offset = (np.arange(n) + 0.5 - n / 2) / f
    u, v = np.meshgrid(offset, offset)
    return np.stack([u.ravel(), v.ravel(), np.ones(n * n)], axis=1)


def project(verts: np.ndarray, centre: np.ndarray, radius: float, R: np.ndarray, size: int = 224) -> np.ndarray:
    """Pixel coordinates (u, v), Nx2, of model points in the render of rotation R."""
    p = (np.asarray(verts, dtype=np.float64) - centre) @ np.asarray(R, dtype=np.float64).T
    p[:, 2] += DISTANCE * radius
    return focal(size) * p[:, :2] / p[:, 2:3] + size / 2


class Scene:
    """One model, ready to be rendered in any rotation."""

    def __init__(self, verts: np.ndarray, faces: np.ndarray):
        import open3d as o3d

        self._o3d = o3d
        self.centre, self.radius = bounding_sphere(verts)
        if not self.radius > 0:
            raise ValueError("a mesh without extent cannot be rendered")
        self._scene = o3d.t.geometry.RaycastingScene()
        self._scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(verts - self.centre, dtype=np.float32)),
                                  o3d.core.Tensor(np.ascontiguousarray(faces, dtype=np.uint32)))

    def _cast(self, R: np.ndarray, size: int, ss: int) -> tuple[np.ndarray, np.ndarray]:
        """(hit, |n . v|) per ray of the supersampled grid."""
        R = np.asarray(R, dtype=np.float64)
        directions = _pixel_directions(size, ss) @ R                    # R^T d, as rows
        origin = -R.T @ np.array([0.0, 0.0, DISTANCE * self.radius])
        rays = np.empty((len(directions), 6), dtype=np.float32)
        rays[:, :3], rays[:, 3:] = origin, directions
        out = self._scene.cast_rays(self._o3d.core.Tensor(rays))
        hit = np.isfinite(out["t_hit"].numpy())
        where = np.flatnonzero(hit)                                     # shading only where the model is: most rays miss
        normals, towards = out["primitive_normals"].numpy()[where], rays[where, 3:]
        with np.errstate(invalid="ignore", divide="ignore"):
            cos = np.abs(np.einsum("ij,ij->i", normals, towards)) / (np.linalg.norm(normals, axis=1)
                                                                     * np.linalg.norm(towards, axis=1))
        shade = np.zeros(len(rays), dtype=np.float32)
        shade[where] = np.where(np.isfinite(cos), cos, 0.0)             # a face without a normal: ambient only
        return hit, shade

    def render(self, R: np.ndarray, size: int = 224, ss: int = SUPERSAMPLING) -> np.ndarray:
        """uint8 size x size: 0 off the model, AMBIENT + (1 - AMBIENT) |n . v| on it, `ss` x `ss` rays per pixel."""
        hit, cos = self._cast(R, size, ss)
        value = np.where(hit, AMBIENT + (1 - AMBIENT) * cos, 0.0)
        value = value.reshape(size, ss, size, ss).mean(axis=(1, 3))
        return np.rint(255 * value).astype(np.uint8)

    def mask(self, R: np.ndarray, size: int = 224) -> np.ndarray:
        """bool size x size: the ray through the centre of the pixel meets the model."""
        return self._cast(R, size, 1)[0].reshape(size, size)
