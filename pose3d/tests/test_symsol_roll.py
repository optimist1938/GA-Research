"""datasets/symsol_roll.py: roll window, equivalents and d_min on synthetic poses."""

import numpy as np

from pose3d.datasets.symsol_roll import binned_report, d_min, expand_equivalents, in_window, roll_deg


def rz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def ry(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1.0, 0], [-np.sin(a), 0, np.cos(a)]])


def test_roll_is_axis_azimuth_and_camera_roll_adds():
    base = ry(60) @ rz(17)                 # axis tilted 60 deg towards e1: roll 0
    for phi in (10.0, 50.0, -120.0):
        r = rz(phi) @ base                 # a camera roll by phi
        assert abs(roll_deg(r[None], "cone")[0] - phi) < 1e-6
    flipped = rz(120) @ base @ np.diag([1.0, -1.0, -1.0])     # the cylinder's end-over-end equivalent
    assert abs(roll_deg(flipped[None], "cyl")[0] - 120.0) < 1e-6


def test_window_and_dmin():
    base = ry(60)
    train = np.stack([rz(p) @ base for p in np.linspace(-30, 30, 61)])
    assert in_window(train, "cone", 30).all()
    test = np.stack([rz(p) @ base for p in (0.0, 45.0, 180.0)])
    dm = d_min(test, train, "cone")
    # the axes lie on a cone of half-angle 60 deg about e3: chord angle between azimuths 30 and 45 deg
    a = lambda p: np.array([np.sin(np.radians(60)) * np.cos(np.radians(p)), np.sin(np.radians(60)) * np.sin(np.radians(p)), 0.5])
    assert dm[0] < 1e-3 and abs(dm[1] - np.degrees(np.arccos(a(30) @ a(45)))) < 1e-3
    # a 180 deg roll is not a symmetry of a tilted cylinder: unseen for both shapes
    assert d_min(test[2:], train, "cyl")[0] > 45 and d_min(test[2:], train, "cone")[0] > 90
    # but the flipped label of a training pose is seen for the cylinder
    assert d_min(train[:1] @ np.diag([1.0, -1.0, -1.0]), train, "cyl")[0] < 1e-3


def test_equivalents_keep_the_axis():
    r = (rz(33) @ ry(70))[None]
    eq = expand_equivalents(r, "cyl")[0]
    assert eq.shape == (720, 3, 3)
    ax = eq[:, :, 2] @ r[0, :, 2]
    assert np.allclose(np.abs(ax), 1, atol=1e-5) and (ax < 0).sum() == 360


def test_binned_report():
    rep = binned_report(np.array([1.0, 50.0, 3.0]), np.array([0, 0, 1]), np.array([2.0, 30.0, 60.0]), ["cone", "cyl"])
    assert rep["cone/0-5"]["n"] == 1 and rep["all/ood"]["n"] == 2 and rep["all/ood"]["median"] == 26.5


def test_unshard_restores_the_dataset_order():
    """DDP: rank r scores views r, r + world, ... and the ranks' parts are concatenated in rank order."""
    from pose3d.datasets.symsol_roll import unshard
    for n, world in [(10, 2), (11, 2), (7, 3), (5, 1), (1, 2)]:
        full = np.arange(n) * 1.5
        joined = np.concatenate([full[r::world] for r in range(world)])
        assert np.array_equal(unshard(joined, world), full)
    assert unshard([3, 1, 2], 1).tolist() == [3, 1, 2]
