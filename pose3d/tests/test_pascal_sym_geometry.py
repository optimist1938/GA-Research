"""The in-plane roll of datasets/pascal_sym.py is an exact group action: the label turns by Rz(theta), the picture
turns about its centre by the same angle, and the object's scale does not depend on theta."""
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
import skimage.transform

pytest.importorskip("image2sphere")
pytest.importorskip("cv2")

import image2sphere.pascal_dataset as upstream  # noqa: E402

from pose3d.datasets.pascal_sym import back_projection, read_sample, roll_camera, roll_crop, roll_matrix  # noqa: E402

MINI = str(Path(__file__).parent / "data" / "pascal3d_mini")
THETAS = [0.3, 1.2, 2.5, 4.0, 5.9]
# Which way the picture turns on the screen when theta grows: index into (+theta, -theta) of
# skimage.transform.rotate, whose positive angle is counter-clockwise. Found by the first run of
# test_image_is_the_rotated_upright_crop and fixed here: 0 = the crop of roll theta is the upright crop turned
# counter-clockwise by theta.
IMAGE_ROLL_SIGN_INDEX = 0


class Sample(NamedTuple):
    img: np.ndarray
    shape_hw: tuple
    bbox: np.ndarray
    principal_point: np.ndarray
    angle: np.ndarray
    cam: np.ndarray
    distance: float

    def with_bbox(self, bbox):
        return self._replace(bbox=np.array(bbox, dtype=float))


@pytest.fixture(scope="module")
def real():
    return upstream.Pascal3DReal(MINI, train=False, use_warp=False)


@pytest.fixture(params=[0, 1])
def index(request):
    return request.param


@pytest.fixture
def sample(real, index):
    s = read_sample(real.img_paths[index], real.annot_paths[index])
    return Sample(s["img"], s["img"].shape[:2], s["bbox"], s["principal_point"], s["angle"], s["cam"], s["distance"])


def test_fixture_has_two_real_photos(real):
    assert len(real) == 2


def test_roll_matrix():
    m = roll_matrix(0.7)
    assert np.allclose(m, [[np.cos(0.7), np.sin(0.7), 0], [-np.sin(0.7), np.cos(0.7), 0], [0, 0, 1]])
    assert np.allclose(roll_matrix(0.3) @ roll_matrix(0.4), m)


def test_label_is_exact_roll(sample):
    _, r0, _ = roll_crop(*sample, theta=0.0)
    assert np.allclose(r0.numpy() @ r0.numpy().T, np.eye(3), atol=1e-5) and np.linalg.det(r0.numpy()) > 0.999
    for th in THETAS:
        _, r, _ = roll_crop(*sample, theta=th)
        assert np.allclose(r.numpy() @ r0.numpy().T, roll_matrix(th), atol=1e-5)


def test_scale_does_not_depend_on_theta(sample):
    bp = back_projection(*sample[1:])[2]
    f0 = roll_camera(224, bp, 0.0)[1][0, 0]
    assert all(abs(roll_camera(224, bp, th)[1][0, 0] - f0) < 1e-9 * f0 for th in THETAS)
    # ... and the whole box stays inside the crop at every angle (framing by its circumscribed circle).
    for th in [0.0, *THETAS]:
        extrinsic, intrinsic = roll_camera(224, bp, th)
        px = intrinsic @ extrinsic[:3, :3] @ bp
        px = px[:2] / px[2]
        assert px.min() > -1e-6 and px.max() < 224 + 1e-6
        assert np.hypot(px[0] - 112, px[1] - 112).max() == pytest.approx(112, abs=1e-6)


def test_image_is_the_rotated_upright_crop(sample):
    c0, _, _ = roll_crop(*sample, theta=0.0)
    yy, xx = np.mgrid[:224, :224]
    disc = np.hypot(xx - 112, yy - 112) <= 100
    for th in [0.5, 1.5708, 2.2]:
        c, _, _ = roll_crop(*sample, theta=th)
        errs = [np.abs(skimage.transform.rotate(c0, np.degrees(s * th), order=1, center=(112, 112)) - c)[disc].mean()
                for s in (+1, -1)]
        assert min(errs) < 0.03 and max(errs) > 2 * min(errs), errs
        assert int(np.argmin(errs)) == IMAGE_ROLL_SIGN_INDEX      # the same direction at every theta


def test_upright_label_is_image2spheres(real, sample, index):
    crop, r0, _ = roll_crop(*sample, theta=0.0)
    assert crop.shape == (224, 224, 3) and crop.dtype == np.float32 and 0.0 <= crop.min() and crop.max() <= 1.0
    assert np.allclose(r0.numpy(), real[index]["rot"].numpy(), atol=1e-5)


def test_crop_is_deterministic(sample):
    a, ra, _ = roll_crop(*sample, theta=1.1)
    np.random.seed(123)                                           # upstream's sphere search shuffles with numpy's RNG
    state = np.random.get_state()[1].copy()
    b, rb, _ = roll_crop(*sample, theta=1.1)
    assert np.array_equal(a, b) and np.array_equal(ra.numpy(), rb.numpy())
    assert np.array_equal(np.random.get_state()[1], state)        # ... and the global RNG is left alone


def test_out_of_bounds_flag(sample):
    h, w = sample.shape_hw
    inside = sample.with_bbox([w / 2 - 20, h / 2 - 20, w / 2 + 20, h / 2 + 20])
    assert not roll_crop(*inside, theta=0.0)[2] and not roll_crop(*inside, theta=0.8)[2]
    assert roll_crop(*sample.with_bbox([0, 0, w - 1, h - 1]), theta=0.0)[2]       # the whole photo: its circle pokes out


@pytest.mark.parametrize("bbox", [[0, 0, 50, 40], [10, 10, 10, 60], [-30, -20, 80, 90], [20, 20, 20, 20]])
def test_edge_and_degenerate_boxes_do_not_crash(sample, bbox):
    crop, rot, oob = roll_crop(*sample.with_bbox(bbox), theta=1.0)
    assert crop.shape == (224, 224, 3) and np.isfinite(rot.numpy()).all() and np.isfinite(crop).all()
    assert isinstance(oob, bool)
    if bbox == [20, 20, 20, 20]:
        assert oob                                                # a point has no scale: flagged, not crashed


# ---- the disc aperture: nothing outside the photograph is ever shown, so no straight border gives the roll away ----

def test_aperture_radius_does_not_depend_on_theta(sample):
    from pose3d.datasets.pascal_sym import aperture_radius

    r0 = aperture_radius(*sample[1:], theta=0.0)
    assert 0.0 <= r0 <= 112.0
    assert all(abs(aperture_radius(*sample[1:], theta=th) - r0) < 1e-6 for th in THETAS)


def test_aperture_hides_everything_outside_the_photograph(sample):
    from pose3d.datasets.pascal_sym import aperture_radius

    radius = aperture_radius(*sample[1:])
    white = sample._replace(img=np.full_like(sample.img, 255))          # a white photograph: black = outside it
    yy, xx = np.mgrid[:224, :224]
    dist = np.hypot(xx - 112, yy - 112)
    for th in [0.0, 0.7, 2.9]:
        crop, _, _ = roll_crop(*white, theta=th, aperture=True)
        assert np.all(crop[dist > radius] == 0)                         # masked outside the disc
        assert np.all(crop[dist <= radius - 1] == 1)                    # and no border inside it
    if radius < 111:                                                    # the plain crop does show the border
        assert (roll_crop(*white, theta=0.7)[0][dist <= 112] == 0).any()


def test_with_the_aperture_the_whole_picture_turns(sample):
    c0, _, _ = roll_crop(*sample, theta=0.0, aperture=True)
    for th in [0.5, 2.2]:
        c, _, _ = roll_crop(*sample, theta=th, aperture=True)
        turned = skimage.transform.rotate(c0, np.degrees(th), order=1, center=(112, 112))
        assert np.abs(turned - c).mean() < 0.02                         # every pixel, corners included
