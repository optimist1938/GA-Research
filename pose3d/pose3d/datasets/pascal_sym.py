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
  gives the original orientation away; every sample carries the flag. On the real pack that is 85 % of the upright
  crops and 93 % of the rolled ones (objects fill their photographs: the box is 44 % of the photograph's area at the
  median), so the flag alone leaves almost nothing;
* `aperture` (optional): the crop is shown through the largest disc about its centre that stays inside the
  photograph (at most the inscribed disc of the crop), black outside. The disc does not depend on theta, so the
  rolled picture is the upright picture turned, every pixel of it, and nothing in it tells the roll. The price is
  content: the median disc has 0.70 of the full radius.
"""
import io
import os
import tempfile
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

import image2sphere.pascal_dataset as _p

from pose3d.datasets.packed import _decode, _raw, _read_bin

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


def _crop_homography(shape_hw, bbox, principal_point, angle, cam, distance, theta, img_size):
    """(P, label): P maps photograph pixels to crop pixels (None for a box without extent)."""
    intrinsic, extrinsic, backproj = back_projection(shape_hw, bbox, principal_point, angle, cam, distance)
    change, intrinsic_new = roll_camera(img_size, backproj, theta)
    rot = torch.from_numpy((change @ extrinsic)[:3, :3]).to(torch.float32)
    P = intrinsic_new @ change[:3, :3] @ np.linalg.inv(intrinsic)
    if not np.isfinite(P).all() or abs(P[2, 2]) < 1e-12 or abs(np.linalg.det(P / P[2, 2])) < 1e-12:
        return None, rot
    return P / P[2, 2], rot


def roll_label(shape_hw, bbox, principal_point, angle, cam, distance, theta: float = 0.0,
               img_size: int = 224) -> torch.Tensor:
    """The label of roll_crop (3x3 float32) without the photograph."""
    return _crop_homography(shape_hw, bbox, principal_point, angle, cam, distance, theta, img_size)[1]


def aperture_radius(shape_hw, bbox, principal_point, angle, cam, distance, theta: float = 0.0,
                    img_size: int = 224) -> float:
    """Radius, in crop pixels, of the largest disc about the crop centre that stays inside the photograph, capped at
    the crop's inscribed disc. One pixel is held back for the bilinear footprint. The same for every theta."""
    P, _ = _crop_homography(shape_hw, bbox, principal_point, angle, cam, distance, theta, img_size)
    if P is None:
        return 0.0
    H, W = shape_hw
    corners = P @ np.array([[0.0, 0.0, 1.0], [W - 1.0, 0.0, 1.0], [W - 1.0, H - 1.0, 1.0], [0.0, H - 1.0, 1.0]]).T
    if not np.isfinite(corners).all() or (np.abs(corners[2]) < 1e-12).any() or len(set(np.sign(corners[2]))) > 1:
        return 0.0                                                      # the photograph wraps around the crop camera
    corners = (corners[:2] / corners[2]).T                              # the photograph's outline in the crop
    centre = np.array([img_size / 2, img_size / 2])
    signed = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        edge = b - a
        signed.append((edge[0] * (centre - a)[1] - edge[1] * (centre - a)[0]) / max(np.linalg.norm(edge), 1e-12))
    signed = np.array(signed)
    if not (np.all(signed > 0) or np.all(signed < 0)):
        return 0.0                                                      # the crop centre is outside the photograph
    return float(np.clip(np.abs(signed).min() - 1.0, 0.0, img_size / 2))


def roll_crop(img: np.ndarray, shape_hw, bbox, principal_point, angle, cam, distance, theta: float,
              img_size: int = 224, aperture: bool = False) -> tuple[np.ndarray, torch.Tensor, bool]:
    """(crop HxWx3 float32 in 0..1, label 3x3 float32, oob) of the object rolled by theta.

    img: the photograph, HxWx3 uint8; the rest are the PASCAL3D+ annotation fields, as in packed._warp_to_224
    (no flip, no box jitter). oob: the crop square reaches beyond the photograph (filled with 0). aperture: black
    outside the disc of aperture_radius (module docstring)."""
    import cv2

    H, W = shape_hw
    P, rot = _crop_homography(shape_hw, bbox, principal_point, angle, cam, distance, theta, img_size)
    if P is None:
        return np.zeros((img_size, img_size, 3), dtype=np.float32), rot, True      # a box without extent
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
    crop = np.clip(crop, 0.0, 1.0)
    if aperture:
        radius = aperture_radius(shape_hw, bbox, principal_point, angle, cam, distance, 0.0, img_size)
        yy, xx = np.mgrid[:img_size, :img_size]
        crop = crop * (np.hypot(xx - img_size / 2, yy - img_size / 2) <= radius)[:, :, None].astype(np.float32)
    return crop, rot, oob


def read_annotation(annot_path: str) -> dict:
    """The first object of a PASCAL3D+ annotation file: the fields Image2Sphere reads (Pascal3DReal.__getitem__) and
    `cad`, the 1-based number of its CAD model (CAD/<class>/<cad>.off)."""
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
                cls=CLASS_NAMES.index(obj['class'][0]), cad=int(obj['cad_index'][0][0]))


def read_sample(img_path: str, annot_path: str) -> dict:
    """read_annotation plus `img`, the photograph as HxWx3 uint8 (grey files repeated to three channels)."""
    with open(img_path, 'rb') as f:
        img = _decode(f.read())
    return dict(read_annotation(annot_path), img=np.ascontiguousarray(img[:, :, :3]))


# ---- the packed photographs ------------------------------------------------------------------------------------
# One record per photograph, the layout of real/real_train.idx.npy in the Kaggle dataset pascal3d-synth-pack; the
# JPEG bytes sit in the .bin next to it at [off, off + len).
PACK_DTYPE = np.dtype([('cls', 'u1'), ('off', '<u8'), ('len', '<u4'), ('w', '<u2'), ('h', '<u2'), ('bbox', '<f8', (4,)),
                       ('az', '<f8'), ('el', '<f8'), ('th', '<f8'), ('focal', '<f8'), ('viewport', '<f8'),
                       ('px', '<f8'), ('dist', '<f8'), ('name', 'S40')])
VAL_PACK = "pascal_val"      # stem of the packed PASCAL3D+ validation photographs (pack_val)
SPLIT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits", "pascal_train10_seed0.npz")


def write_pack(pairs, out_dir: str, stem: str) -> str:
    """Pack (image path, annotation path) pairs into <out_dir>/real/<stem>.idx.npy + .bin (the bytes of the image
    files, untouched). Returns out_dir."""
    os.makedirs(os.path.join(out_dir, "real"), exist_ok=True)
    idx = np.zeros(len(pairs), dtype=PACK_DTYPE)
    offset = 0
    with open(os.path.join(out_dir, "real", f"{stem}.bin"), "wb") as out:
        for record, (img_path, annot_path) in zip(idx, pairs):
            a = read_annotation(annot_path)
            with open(img_path, "rb") as f:
                raw = f.read()
            with Image.open(io.BytesIO(raw)) as im:
                w, h = im.size
            out.write(raw)
            record['cls'], record['off'], record['len'], record['w'], record['h'] = a['cls'], offset, len(raw), w, h
            record['bbox'] = a['bbox']
            record['az'], record['el'], record['th'] = a['angle']
            record['focal'], record['viewport'] = a['cam']
            record['px'], record['dist'] = a['principal_point'][0], a['distance']
            record['name'] = os.path.basename(img_path).encode()[:40]
            offset += len(raw)
    np.save(os.path.join(out_dir, "real", f"{stem}.idx.npy"), idx)
    return out_dir


def listed_paths(pascal_root: str, mode: str):
    """(image paths, annotation paths) of Image2Sphere's PASCAL3D+ set: mode 'train' or 'test' (Pascal3DReal).

    Upstream asks os.path.exists for every PASCAL VOC id, about 70,000 calls for the validation set, which takes many
    minutes on a lazily fetched mount; directory listings answer the same question."""
    listing, exists = {}, os.path.exists

    def fast_exists(path):
        directory, name = os.path.split(path)
        if directory not in listing:
            try:
                listing[directory] = set(os.listdir(directory))
            except OSError:
                listing[directory] = None
        return listing[directory] is not None and name in listing[directory]

    os.path.exists = fast_exists
    try:
        return _p.get_image_annotation_paths(os.path.join(pascal_root, 'PASCAL3D+_release1.1'), mode=mode)
    finally:
        os.path.exists = exists


def val_paths(pascal_root: str):
    """(image paths, annotation paths) of Image2Sphere's PASCAL3D+ validation set (Pascal3DReal(train=False))."""
    return listed_paths(pascal_root, 'test')


def pack_val(pascal_root: str, out_dir: str) -> str:
    """Pack the validation photographs once (python -m pose3d.datasets.pascal_sym pack_val ROOT OUT), so that the DDP
    ranks do not each scan the PASCAL3D+ tree. PascalSymVal reads the result when it is given OUT as pascal_root."""
    return write_pack(list(zip(*val_paths(pascal_root))), out_dir, VAL_PACK)


class _Pack:
    """Records + bytes of one packed set; photographs are decoded on access."""

    def __init__(self, root: str, stem: str):
        self.idx = np.load(os.path.join(root, "real", f"{stem}.idx.npy"))
        self.buf, _ = _read_bin([os.path.join(root, "real", f"{stem}.bin")])

    def __len__(self):
        return len(self.idx)

    def photo(self, i: int) -> np.ndarray:
        r = self.idx[i]
        return np.ascontiguousarray(_decode(_raw(self.buf, int(r['off']), int(r['off']) + int(r['len'])))[:, :, :3])

    def fields(self, i: int) -> dict:
        r = self.idx[i]
        return dict(bbox=np.array(r['bbox'], dtype=float), principal_point=np.array([r['px'], r['px']], dtype=float),
                    angle=np.array([r['az'], r['el'], r['th']], dtype=float),
                    cam=np.array([r['focal'], r['viewport']], dtype=float), distance=float(r['dist']), cls=int(r['cls']))


def _view(img, fields, theta, img_size, aperture=False):
    crop, rot, oob = roll_crop(img, img.shape[:2], fields['bbox'], fields['principal_point'], fields['angle'],
                               fields['cam'], fields['distance'], theta, img_size, aperture)
    return torch.from_numpy(crop).permute(2, 0, 1).contiguous(), rot, oob


def split_indices(classes: np.ndarray, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(train, held-out) indices, both sorted: a stratified sample of max(1, round(fraction * n_c)) images of every
    class c, drawn with a generator that depends on (seed, c) only."""
    classes = np.asarray(classes).astype(np.int64)
    chosen = []
    for c in np.unique(classes):
        members = np.flatnonzero(classes == c)
        k = max(1, int(round(fraction * len(members))))
        chosen.append(np.random.default_rng([int(seed), int(c)]).choice(members, size=min(k, len(members)), replace=False))
    train = np.sort(np.concatenate(chosen))
    return train, np.setdiff1d(np.arange(len(classes)), train)


def load_split() -> tuple[np.ndarray, int]:
    """The committed 10 % split of the Kaggle real pack: (train indices, length of the index it was drawn from)."""
    saved = np.load(SPLIT_FILE)
    return saved["train"], int(saved["n_total"])


class PascalSymTrain(Dataset):
    """`views_per_epoch` views of the photographs `indices` of a real pack: view i shows photograph
    indices[i % len(indices)], rolled by a fresh uniform angle when `roll`, upright otherwise.

    The photographs are decoded once, here (a few thousand of them at most: 10 % of the pack). The angle comes from
    torch's generator, which every DataLoader worker seeds differently; numpy's is shared by forked workers."""

    def __init__(self, pack_dir: str, indices: np.ndarray, roll: bool, views_per_epoch: int, img_size: int = 224,
                 aperture: bool = False):
        pack = _Pack(pack_dir, "real_train")
        self.indices = np.asarray(indices, dtype=np.int64)
        self.roll, self.views_per_epoch, self.img_size = bool(roll), int(views_per_epoch), img_size
        self.aperture = bool(aperture)
        self.photos = [pack.photo(int(i)) for i in self.indices]
        self.fields = [pack.fields(int(i)) for i in self.indices]
        self.num_classes, self.class_names = 12, CLASS_NAMES

    def __len__(self):
        return self.views_per_epoch

    def __getitem__(self, i):
        j = i % len(self.indices)
        theta = float(2 * np.pi * torch.rand(())) if self.roll else 0.0
        img, rot, _ = _view(self.photos[j], self.fields[j], theta, self.img_size, self.aperture)
        return dict(img=img, rot=rot, cls=torch.tensor((self.fields[j]['cls'],), dtype=torch.long))


class PascalSymVal(Dataset):
    """Validation: part A, the held-out photographs `heldout` of the real pack `pack_dir`, then part B, Image2Sphere's
    PASCAL3D+ validation set. Either part may be absent (pack_dir / heldout None, pascal_root None).

    pascal_root: the PASCAL3D+ root, or a directory written by pack_val. With `roll` every photograph has ONE angle,
    fixed by (angle_seed, part, its index in its source), so every model and every run scores the same pictures.
    Items: img, rot, cls (1,), part (0 = A, 1 = B), theta (radians), oob, aperture (the disc's radius as a share of
    the full one; 1 without the aperture), src (the photograph's index in its source: (part, src) names it)."""

    def __init__(self, pack_dir, heldout, pascal_root, roll: bool, img_size: int = 224, angle_seed: int = 0,
                 aperture: bool = False):
        self.roll, self.img_size, self.angle_seed = bool(roll), img_size, int(angle_seed)
        self.aperture = bool(aperture)
        self.pack = _Pack(pack_dir, "real_train") if pack_dir is not None and heldout is not None else None
        self.heldout = np.asarray(heldout, dtype=np.int64) if self.pack is not None else np.zeros(0, dtype=np.int64)
        self.val_pack, self.val_files = None, ([], [])
        if pascal_root is not None:
            if os.path.exists(os.path.join(pascal_root, "real", f"{VAL_PACK}.idx.npy")):
                self.val_pack = _Pack(pascal_root, VAL_PACK)
            else:
                self.val_files = val_paths(pascal_root)
        self.n_b = len(self.val_pack) if self.val_pack is not None else len(self.val_files[0])
        self.num_classes, self.class_names = 12, CLASS_NAMES

    def __len__(self):
        return len(self.heldout) + self.n_b

    def theta(self, part: int, source_index: int) -> float:
        if not self.roll:
            return 0.0
        return float(2 * np.pi * np.random.default_rng([self.angle_seed, part, source_index]).random())

    def __getitem__(self, i):
        if i < len(self.heldout):
            part, source = 0, int(self.heldout[i])
            img, fields = self.pack.photo(source), self.pack.fields(source)
        else:
            part, source = 1, i - len(self.heldout)
            if self.val_pack is not None:
                img, fields = self.val_pack.photo(source), self.val_pack.fields(source)
            else:
                fields = read_sample(self.val_files[0][source], self.val_files[1][source])
                img = fields.pop("img")
        theta = self.theta(part, source)
        share = 1.0
        if self.aperture:
            share = aperture_radius(img.shape[:2], fields['bbox'], fields['principal_point'], fields['angle'],
                                    fields['cam'], fields['distance'], 0.0, self.img_size) / (self.img_size / 2)
        img, rot, oob = _view(img, fields, theta, self.img_size, self.aperture)
        return dict(img=img, rot=rot, cls=torch.tensor((fields['cls'],), dtype=torch.long),
                    part=torch.tensor(part, dtype=torch.long), theta=torch.tensor(theta, dtype=torch.float32),
                    oob=torch.tensor(oob, dtype=torch.bool), aperture=torch.tensor(share, dtype=torch.float32),
                    src=torch.tensor(source, dtype=torch.long))


# ---- configuration -> datasets and loaders ------------------------------------------------------------------------

def val_root(cfg) -> str:
    """Where part B is read from: the validation photographs packed once per run (pack_val), reused by every
    dataset of this process and, through the environment variable POSE3D_SYM_VAL_PACK, by the DDP ranks it starts."""
    packed = os.environ.get("POSE3D_SYM_VAL_PACK")
    if not packed or not os.path.exists(os.path.join(packed, "real", f"{VAL_PACK}.idx.npy")):
        t0 = time.time()
        packed = pack_val(cfg.run.path_to_datasets, tempfile.mkdtemp(prefix="pose3d_sym_val_"))
        os.environ["POSE3D_SYM_VAL_PACK"] = packed
        print(f"pascal_sym: packed the PASCAL3D+ validation photographs into {packed} in {time.time() - t0:.0f}s",
              flush=True)
    return packed


def _split(cfg):
    f, d = cfg.features, cfg.data
    if f.use_warp or f.use_synth:
        raise ValueError("--pascal_sym is its own augmentation (the roll): pass --no-use_warp --no-use_synth")
    if not d.synth_pack_dir:
        raise ValueError("--pascal_sym reads the real photographs from the pack: pass --synth_pack_dir "
                         "(Kaggle dataset syfry5suvzovvakmuj/pascal3d-synth-pack)")
    classes = np.load(os.path.join(d.synth_pack_dir, "real", "real_train.idx.npy"))["cls"]
    train, heldout = split_indices(classes, d.pascal_train_fraction, d.pascal_split_seed)
    if d.pascal_train_fraction == 0.1 and d.pascal_split_seed == 0:
        saved, n_total = load_split()
        if n_total == len(classes) and not np.array_equal(saved, train):
            raise RuntimeError(f"the 10 % split drawn here differs from the committed one ({SPLIT_FILE}): the pack "
                               "or numpy's generator changed, and runs would no longer share their training images")
    return train, heldout


def sym_datasets(cfg):
    """(training set, monitor set) of a --pascal_sym run. The monitor set is part B alone (PASCAL3D+ val), in the
    arm's own mode; the whole validation set is scored once, at the end (sym_final_loaders)."""
    d = cfg.data
    train, _ = _split(cfg)
    roll, aperture = d.pascal_roll == "uniform", d.pascal_aperture == "disc"
    train_set = PascalSymTrain(d.synth_pack_dir, train, roll, d.pascal_views_per_epoch, aperture=aperture)
    monitor = PascalSymVal(None, None, val_root(cfg), roll, aperture=aperture)
    print(f"pascal_sym: {len(train)} training photographs ({d.pascal_views_per_epoch} views per epoch, "
          f"roll {d.pascal_roll}, aperture {d.pascal_aperture}), monitor {len(monitor)}", flush=True)
    return train_set, monitor


def sym_final_loaders(cfg) -> dict:
    """{"upright": loader, "roll": loader} over the whole validation set (held-out 90 % of the pack + PASCAL3D+ val),
    whatever the arm the model was trained in. Under DDP each rank gets a strided shard, as create_dataloaders does.

    POSE3D_SYM_EVAL_LIMIT=n keeps the first n samples of each part: smoke runs only."""
    from torch.utils.data import DataLoader, Subset

    from pose3d.datasets.pascal import _num_workers

    d = cfg.data
    _, heldout = _split(cfg)
    limit = int(os.environ.get("POSE3D_SYM_EVAL_LIMIT", "0") or 0)
    loaders = {}
    for name, roll in (("upright", False), ("roll", True)):
        ds = PascalSymVal(d.synth_pack_dir, heldout, val_root(cfg), roll, aperture=d.pascal_aperture == "disc")
        if limit > 0:
            n_a = len(ds.heldout)
            keep = list(range(min(limit, n_a))) + list(range(n_a, n_a + min(limit, ds.n_b)))
            print(f"WARNING: POSE3D_SYM_EVAL_LIMIT={limit}: scoring {len(keep)} of {len(ds)} validation images "
                  f"({name})", flush=True)
            ds = Subset(ds, keep)
        if cfg.world_size > 1:
            ds = Subset(ds, range(cfg.rank, len(ds), cfg.world_size))
        loaders[name] = DataLoader(ds, batch_size=cfg.per_gpu_batch_size, num_workers=_num_workers(cfg),
                                   pin_memory=True, shuffle=False)
    return loaders


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 4 and sys.argv[1] == "pack_val":
        t0 = time.time()
        out = pack_val(sys.argv[2], sys.argv[3])
        print(f"packed {len(np.load(os.path.join(out, 'real', VAL_PACK + '.idx.npy')))} validation photographs into "
              f"{out} in {time.time() - t0:.0f}s", flush=True)
    else:
        sys.exit("usage: python -m pose3d.datasets.pascal_sym pack_val PASCAL_ROOT OUT_DIR")
