"""Rotational symmetries of a CAD model and the rotation error that counts them (pose3d/tools/high_sym/symmetry.py)."""
import json

import numpy as np
import pytest

pytest.importorskip("open3d")                     # distances to a mesh, and the renderer of the convention test

from pose3d.tools.high_sym import symmetry as sy  # noqa: E402
from pose3d.tools.high_sym.render import Scene  # noqa: E402
from test_high_sym_build import cad  # noqa: E402,F401  (a fixture: two ellipsoids)

Z = np.array([0.0, 0.0, 1.0])


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    verts = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return verts, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


def join(*meshes):
    verts, faces, n = [], [], 0
    for v, f in meshes:
        verts.append(v)
        faces.append(f + n)
        n += len(v)
    return np.vstack(verts), np.vstack(faces)


def lathe(profile, n):
    """The surface swept by the polyline `profile` of (radius, height) turned about z, as an n-gon."""
    angles = 2 * np.pi * np.arange(n) / n
    verts = np.array([[r * np.cos(a), r * np.sin(a), z] for r, z in profile for a in angles])
    faces = []
    for i in range(len(profile) - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            faces += [(a, b, a + n), (b, b + n, a + n)]
    return verts, np.array(faces)


BOTTLE = [(0.0, 0.0), (0.3, 0.0), (0.3, 1.2), (0.1, 1.6), (0.1, 2.0), (0.0, 2.0)]
CYLINDER = [(0.0, -1.0), (0.4, -1.0), (0.4, 1.0), (0.0, 1.0)]


def table(half_x, half_y):
    legs = [box((sx * half_x - 0.05, sy * half_y - 0.05, 0.0), (sx * half_x + 0.05, sy * half_y + 0.05, 0.7))
            for sx in (-1, 1) for sy in (-1, 1)]
    return join(box((-half_x - 0.1, -half_y - 0.1, 0.7), (half_x + 0.1, half_y + 0.1, 0.8)), *legs)


def turn(axis, degrees):
    return sy.axis_rotation(np.asarray(axis, float), degrees)


def parallel(a, b):
    return abs(float(np.dot(a, b))) == pytest.approx(1.0, abs=1e-4)


def test_a_bottle_turns_freely_about_its_axis_and_does_not_flip():
    s = sy.find_symmetry(*lathe(BOTTLE, 48))
    assert s["kind"] == "axial" and parallel(s["axis"], Z) and s["flip"] is False
    assert s["accepted"] <= sy.TOLERANCE


def test_a_cylinder_also_flips_end_over_end():
    s = sy.find_symmetry(*lathe(CYLINDER, 48))
    assert s["kind"] == "axial" and parallel(s["axis"], Z) and s["flip"] is True


def test_a_rectangular_table_has_a_half_turn_and_a_square_one_quarter_turns():
    rect, square = sy.find_symmetry(*table(1.0, 0.5)), sy.find_symmetry(*table(0.6, 0.6))
    assert rect["kind"] == "finite" and len(rect["group"]) == 2
    assert np.allclose(rect["group"][1], turn(Z, 180), atol=1e-6)
    assert square["kind"] == "finite" and len(square["group"]) == 4
    assert rect["rejected"] > sy.TOLERANCE                      # the quarter turn of the rectangular one


def test_a_box_has_three_half_turns():
    s = sy.find_symmetry(*box((-1.5, -1.0, -0.5), (1.5, 1.0, 0.5)))
    assert s["kind"] == "finite" and len(s["group"]) == 4
    assert all(np.allclose(g @ g, np.eye(3), atol=1e-6) for g in s["group"])


def test_a_handle_breaks_the_symmetry():
    s = sy.find_symmetry(*join(lathe(BOTTLE, 48), box((0.3, -0.05, 0.4), (0.5, 0.05, 1.0))))
    assert s["kind"] == "none" and len(s["group"]) == 1 and np.allclose(s["group"][0], np.eye(3))
    assert s["rejected"] > sy.TOLERANCE


def test_a_coarse_prism_keeps_its_own_turns_only():
    s = sy.find_symmetry(*lathe([(0.0, 0.0), (1.0, 0.0), (0.6, 1.0), (0.0, 1.0)], 6))
    assert s["kind"] == "finite" and len(s["group"]) == 6


def test_a_model_a_little_off_the_coordinate_axes_has_its_symmetry_once():
    """Tilted by 0.3 degrees, the half turn holds about the coordinate axis and about the principal axis next to it:
    one symmetry, not two generators of an endless group."""
    verts, faces = table(1.0, 0.5)
    s = sy.find_symmetry(verts @ turn((1, 0, 0), 0.3).T, faces)
    assert s["kind"] == "finite" and len(s["group"]) == 2


def test_a_symmetry_must_hold_about_the_centre_the_render_turns_the_model_about():
    """The render turns a model about the centre of its bounding box: a table with a leaf on one side has that centre
    off its axis, so the half turn about the centre moves the model."""
    lopsided = join(table(1.0, 0.5), box((1.1, -0.6, 0.7), (1.6, 0.6, 0.72)))
    assert sy.find_symmetry(*lopsided)["kind"] == "none"


def test_symmetric_poses_render_the_same_picture():
    """The convention the error rests on: the pose R g of a model with the symmetry g gives the picture of R."""
    verts, faces = table(1.0, 0.5)
    g = sy.find_symmetry(verts, faces)["group"][1]
    R = turn((1.0, 2.0, 0.5), 37.0) @ turn(Z, 20.0)
    scene = Scene(verts, faces)
    same = np.abs(scene.render(R @ g).astype(float) - scene.render(R).astype(float))
    other = np.abs(scene.render(g @ R).astype(float) - scene.render(R).astype(float))
    assert same.mean() < 0.05 and other.mean() > 20 * max(same.mean(), 0.01)


def test_error_of_an_axial_model_is_the_tilt_of_its_axis():
    s = dict(kind="axial", axis=[0.0, 0.0, 1.0], flip=False, group=[np.eye(3).tolist()])
    rot = np.stack([turn((1, 2, 3), 50.0), turn((0, 1, 0), 110.0)])
    spun = rot @ np.stack([turn(Z, 77.0), turn(Z, -160.0)])
    assert np.allclose(sy.symmetric_error(spun, rot, s), 0.0, atol=1e-4)
    tilted = rot @ turn((1, 0, 0), 10.0) @ turn(Z, 123.0)
    assert np.allclose(sy.symmetric_error(tilted, rot, s), 10.0, atol=1e-4)
    upside_down = rot @ turn((1, 0, 0), 180.0)
    assert np.allclose(sy.symmetric_error(upside_down, rot, s), 180.0, atol=1e-3)
    assert np.allclose(sy.symmetric_error(upside_down, rot, dict(s, flip=True)), 0.0, atol=1e-3)
    assert np.allclose(sy.symmetric_error(rot @ turn((1, 0, 0), 170.0), rot, dict(s, flip=True)), 10.0, atol=1e-3)


def test_error_of_a_finite_group_is_the_distance_to_the_nearest_equal_pose():
    half = dict(kind="finite", group=[np.eye(3).tolist(), turn(Z, 180).tolist()])
    rot = np.stack([turn((1, 2, 3), 50.0), turn((0, 1, 0), 110.0)])
    assert np.allclose(sy.symmetric_error(rot @ turn(Z, 180.0), rot, half), 0.0, atol=1e-3)
    assert np.allclose(sy.symmetric_error(rot @ turn(Z, 170.0), rot, half), 10.0, atol=1e-3)
    assert np.allclose(sy.symmetric_error(rot @ turn(Z, 60.0), rot, half), 60.0, atol=1e-3)
    assert sy.symmetric_error(turn(Z, 180.0) @ rot, rot, half).min() > 30.0     # a turn of the camera is no symmetry
    none = dict(kind="none", group=[np.eye(3).tolist()])
    assert np.allclose(sy.symmetric_error(rot @ turn(Z, 170.0), rot, none), 170.0, atol=1e-3)


def test_errors_take_each_image_s_own_model():
    table_ = {"bottle/01": dict(kind="axial", axis=[0.0, 0.0, 1.0], flip=False, group=[np.eye(3).tolist()]),
              "bottle/05": dict(kind="none", group=[np.eye(3).tolist()]),
              "diningtable/01": dict(kind="finite", group=[np.eye(3).tolist(), turn(Z, 180).tolist()])}
    rot = np.stack([turn((1, 2, 3), 50.0)] * 4)
    pred = rot @ turn(Z, 180.0)
    arrays = dict(pred=pred, rot=rot, cls=np.array([3, 3, 7, 5]), cad=np.array([1, 5, 1, 2]))
    err = sy.errors(arrays, table_)
    assert np.allclose(err, [0.0, 180.0, 0.0, 180.0], atol=1e-3)           # car/02 is not in the table: plain error
    assert sy.symmetric(arrays, table_).tolist() == [True, False, True, False]


def test_table_of_a_cad_directory_is_written_and_read_back(cad, tmp_path):  # noqa: F811
    out = tmp_path / "symmetries.json"
    assert sy.main(["--cad_dir", cad, "--out", str(out)]) == 0
    saved = sy.load_table(out)
    assert set(saved) == {"aeroplane/01", "car/02"} and json.loads(out.read_text())["tolerance"] == sy.TOLERANCE
    assert saved["car/02"]["kind"] == "finite" and len(saved["car/02"]["group"]) == 4      # an ellipsoid of three axes
