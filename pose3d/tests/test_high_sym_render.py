"""OFF reader, bounding sphere and the ray-cast renderer of the high-symmetry PASCAL3D+ dataset."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pose3d.tools.high_sym import mesh as hm

OFF = """OFF
5 5 0
0 0 0
1 0 0
0 2 0
0 0 3
1 2 0
3 0 1 3
3 0 2 3
3 1 2 3
4 0 1 4 2
3 1 4 2
"""


def write_off(tmp_path, text=OFF, name="solid.off"):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def rotations(n, seed=0):
    return Rotation.random(n, random_state=np.random.default_rng(seed)).as_matrix()


@pytest.fixture
def scene(tmp_path):
    pytest.importorskip("open3d")
    from pose3d.tools.high_sym import render as hr

    return hr.Scene(*hm.read_off(write_off(tmp_path)))


def test_read_off_triangulates_and_accepts_joined_header(tmp_path):
    verts, faces = hm.read_off(write_off(tmp_path))
    assert verts.shape == (5, 3) and verts.dtype == np.float64
    assert faces.dtype == np.int64 and faces.shape == (6, 3)             # 4 triangles + a quad as a fan of 2
    assert [0, 1, 4] in faces.tolist() and [0, 4, 2] in faces.tolist()
    joined = OFF.replace("OFF\n5 5 0", "OFF 5 5 0")
    v2, f2 = hm.read_off(write_off(tmp_path, joined, "joined.off"))
    assert np.array_equal(v2, verts) and np.array_equal(f2, faces)


def test_read_off_rejects_another_format(tmp_path):
    with pytest.raises(ValueError, match="OFF"):
        hm.read_off(write_off(tmp_path, "ply\n", "bad.off"))


def test_bounding_sphere_contains_every_vertex(tmp_path):
    verts, _ = hm.read_off(write_off(tmp_path))
    centre, radius = hm.bounding_sphere(verts)
    dist = np.linalg.norm(verts - centre, axis=1)
    assert np.allclose(centre, [0.5, 1.0, 1.5])
    assert dist.max() <= radius + 1e-12 and np.isclose(dist.max(), radius)


def test_focal_puts_the_sphere_at_090_of_the_half_width():
    pytest.importorskip("open3d")
    from pose3d.tools.high_sym import render as hr

    # the silhouette of a sphere of radius r at distance 4 r has the angular radius asin(1 / 4)
    edge = hr.focal(224) * np.tan(np.arcsin(1 / hr.DISTANCE))
    assert np.isclose(edge, 0.9 * 112) and hr.FOCAL_SHARE == 0.9 and hr.DISTANCE == 4.0


def test_render_shape_dtype_and_background(scene):
    img = scene.render(rotations(1)[0])
    assert img.shape == (224, 224) and img.dtype == np.uint8
    assert img[0, 0] == img[0, -1] == img[-1, 0] == img[-1, -1] == 0
    inside = img[scene.mask(rotations(1)[0])]
    assert inside.size > 500 and np.median(inside) >= 62                 # 0.25 * 255 = 64 at grazing incidence


def test_object_stays_inside_the_inscribed_circle(scene):
    yy, xx = np.mgrid[:224, :224]
    outside = np.hypot(xx + 0.5 - 112, yy + 0.5 - 112) > 112
    for R in rotations(20, seed=1):
        mask = scene.mask(R)
        assert mask.any() and not (mask & outside).any()
        assert (scene.render(R)[outside] == 0).all()


def ellipsoid_off(tmp_path, n_lat=24, n_lon=48, axes=(1.0, 0.6, 0.35), name="ellipsoid.off"):
    """A closed, smooth, asymmetric mesh: an ellipsoid with the half axes `axes` on a latitude-longitude grid."""
    lat, lon = np.linspace(0, np.pi, n_lat), np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    verts = [(axes[0] * np.sin(a) * np.cos(b), axes[1] * np.sin(a) * np.sin(b), axes[2] * np.cos(a))
             for a in lat for b in lon]
    faces = [(i * n_lon + j, i * n_lon + (j + 1) % n_lon, (i + 1) * n_lon + (j + 1) % n_lon, (i + 1) * n_lon + j)
             for i in range(n_lat - 1) for j in range(n_lon)]
    text = f"OFF\n{len(verts)} {len(faces)} 0\n" + "".join("%.17g %.17g %.17g\n" % v for v in verts)
    return write_off(tmp_path, text + "".join("4 %d %d %d %d\n" % f for f in faces), name)


def test_projected_vertices_fall_in_the_mask(scene, tmp_path):
    """The label R places the model where the picture shows it. On a smooth mesh every vertex projects into the mask
    grown by a pixel; the needle tips of the five-vertex solid are thinner than a pixel, so they only stay near it."""
    import cv2
    from pose3d.tools.high_sym import render as hr

    def share_inside(sc, verts, R, label, grow):
        """Share of the vertices that the rotation `label` projects into the grown mask of the render of R."""
        centre, radius = hm.bounding_sphere(verts)
        uv = np.clip(np.floor(hr.project(verts, centre, radius, label)).astype(int), 0, 223)
        kernel = np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)
        return cv2.dilate(sc.mask(R).astype(np.uint8), kernel).astype(bool)[uv[:, 1], uv[:, 0]].mean()

    smooth_verts, smooth_faces = hm.read_off(ellipsoid_off(tmp_path))
    smooth = hr.Scene(smooth_verts, smooth_faces)
    needle_verts, _ = hm.read_off(write_off(tmp_path))
    other = Rotation.from_euler("y", 90, degrees=True).as_matrix()     # the long axis where the short one was
    wrong = []
    for R in rotations(20, seed=2):
        assert share_inside(smooth, smooth_verts, R, R, grow=1) >= 0.99
        assert share_inside(scene, needle_verts, R, R, grow=4) == 1.0
        wrong.append(share_inside(smooth, smooth_verts, R, R @ other, grow=1))
    assert np.mean(wrong) < 0.9                                        # another label does not fit the picture


def test_camera_roll_by_90_turns_the_picture_counter_clockwise(scene):
    from pose3d.datasets.pascal_sym import roll_matrix

    for R in rotations(5, seed=3):
        img = scene.render(R)
        rolled = scene.render(roll_matrix(np.pi / 2) @ R)
        assert np.abs(rolled.astype(int) - np.rot90(img, 1).astype(int)).max() <= 1
        assert np.abs(rolled.astype(int) - img.astype(int)).max() > 30   # and it is not the same picture


def test_degenerate_face_gives_finite_shading(tmp_path):
    pytest.importorskip("open3d")
    from pose3d.tools.high_sym import render as hr

    degenerate = OFF.replace("5 5 0", "5 6 0") + "3 0 0 1\n"              # a face of zero area
    verts, faces = hm.read_off(write_off(tmp_path, degenerate, "degenerate.off"))
    clean = hr.Scene(*hm.read_off(write_off(tmp_path)))
    broken = hr.Scene(verts, faces)
    for R in rotations(5, seed=4):
        assert np.array_equal(broken.mask(R), clean.mask(R))
        assert np.abs(broken.render(R).astype(int) - clean.render(R).astype(int)).max() <= 1


def test_render_depends_only_on_mesh_and_rotation(scene, tmp_path):
    from pose3d.tools.high_sym import render as hr

    R = rotations(1, seed=5)[0]
    again = hr.Scene(*hm.read_off(write_off(tmp_path)))
    assert np.array_equal(scene.render(R), scene.render(R))
    assert np.array_equal(scene.render(R), again.render(R))


def test_supersampling_smooths_the_silhouette(scene):
    R = rotations(1, seed=6)[0]
    hard, soft = scene.render(R, ss=1), scene.render(R, ss=3)
    levels = lambda im: len(np.unique(im[(im > 0) & (im < 60)]))         # values only a partly covered pixel can take
    assert levels(soft) > levels(hard)
