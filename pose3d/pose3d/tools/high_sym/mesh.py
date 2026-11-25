"""PASCAL3D+ CAD models: the OFF reader and the sphere every render is framed by."""
import numpy as np


def read_off(path: str) -> tuple[np.ndarray, np.ndarray]:
    """(vertices float64 Nx3, triangles int64 Mx3) of an OFF file. Polygons become fans of triangles; whatever follows
    the indices of a face (colours) is ignored; the counts may stand on the line of the OFF keyword."""
    with open(path) as f:
        lines = [line.split("#", 1)[0].strip() for line in f]
    lines = [line for line in lines if line]
    if not lines or not lines[0].startswith("OFF"):
        raise ValueError(f"{path}: not an OFF file")
    head = lines[0][3:].split()
    body = lines[1:]
    if not head:
        head, body = body[0].split(), body[1:]
    n_verts, n_faces = int(head[0]), int(head[1])
    if len(body) < n_verts + n_faces:
        raise ValueError(f"{path}: OFF header promises {n_verts} vertices and {n_faces} faces, the file is shorter")
    verts = np.array([line.split()[:3] for line in body[:n_verts]], dtype=np.float64).reshape(n_verts, 3)
    faces = []
    for line in body[n_verts:n_verts + n_faces]:
        tokens = line.split()
        corners = [int(t) for t in tokens[1:1 + int(tokens[0])]]
        faces.extend([corners[0], corners[i], corners[i + 1]] for i in range(1, len(corners) - 1))
    faces = np.array(faces, dtype=np.int64).reshape(-1, 3)
    if faces.size and (faces.min() < 0 or faces.max() >= n_verts):
        raise ValueError(f"{path}: a face refers to a vertex that does not exist")
    return verts, faces


def bounding_sphere(verts: np.ndarray) -> tuple[np.ndarray, float]:
    """(centre, radius) of a sphere that holds every vertex: the centre of the axis-aligned box, the farthest vertex.
    Not the smallest sphere; it only has to be the same for every rotation of the model."""
    verts = np.asarray(verts, dtype=np.float64)
    centre = (verts.min(axis=0) + verts.max(axis=0)) / 2
    return centre, float(np.linalg.norm(verts - centre, axis=1).max())
