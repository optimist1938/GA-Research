"""Build the high-symmetry PASCAL3D+ dataset: every annotated object rendered from its own CAD model, once in the
annotated pose (`orig`) and N_UNIFORM times in rotations drawn from the Haar measure on SO(3) (`uniform`).

    python -m pose3d.tools.high_sym.build --samples data_cache/highsym/hs_samples.npy \\
        --real_idx data_cache/real_train.idx.npy --cad data_cache/highsym --out data_cache/highsym --owner USER

Result: <out>/dataset with index.npy (INDEX_DTYPE, one row per image), images.bin (their JPEG bytes, one after
another), preview/, README.md, dataset-metadata.json, SHA256.txt. Rendering is resumable: finished shards under
<out>/shards are kept. Design: docs/superpowers/specs/2026-11-25-high-symmetry-pascal3d-design.md.
"""
import argparse
import hashlib
import json
import os
import time

import cv2
import numpy as np
from scipy import stats
from scipy.spatial.transform import Rotation

from pose3d.datasets import pascal_sym as ps
from pose3d.tools.high_sym import samples as hs
from pose3d.tools.high_sym.mesh import bounding_sphere, read_off

N_UNIFORM = 4
JPEG_QUALITY = 95
SIZE = 224
SEED_PREFIX = "hs-pascal3d/v1"
VARIANTS = ("orig", "uniform")
TITLE, SLUG = "high-symmetry-PASCAL3D+", "high-symmetry-pascal3d"
INDEX_DTYPE = np.dtype([('off', '<u8'), ('len', '<u4'), ('cls', 'u1'), ('cad', 'u1'), ('split', 'u1'), ('train10', '?'),
                        ('variant', 'u1'), ('view', 'u1'), ('src', '<u4'), ('rot', '<f4', (3, 3)), ('name', 'S40')])
# The symmetrised PASCAL3D+ study: objects per split and the 10 % of the training objects, per class.
FULL_OBJECTS = (18371, 1309)
TRAIN10_PER_CLASS = (199, 88, 204, 137, 115, 544, 104, 73, 69, 61, 112, 131)
# Geometry checks. A model vertex must project into the picture of the model (any pixel above 0) grown by VERTEX_GROW
# pixels, for VERTEX_SHARE of the vertices: parts thinner than the ray grid (bicycle spokes) leave no pixel of their
# own. A stored picture and the render of its label differ by JPEG only: mean absolute difference up to 0.4 grey
# levels on the real models, while a label 1 degree off gives 0.5 - 4.
VERTEX_GROW, VERTEX_SHARE, RERENDER_DIFF = 2, 0.99, 0.8


# ---- rotations ------------------------------------------------------------------------------------------------------

def view_seed(class_name: str, name: str, k: int) -> int:
    """Seed of uniform view k of the object `name` of a class: the same whatever the order of the build."""
    digest = hashlib.sha256(f"{SEED_PREFIX}/{class_name}/{name}/{k}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def uniform_rotation(class_name: str, name: str, k: int) -> np.ndarray:
    """Rotation of uniform view k, a draw from the Haar measure on SO(3), 3x3 float32."""
    rng = np.random.default_rng(view_seed(class_name, name, k))
    return Rotation.random(random_state=rng).as_matrix().astype(np.float32)


def haar_angle_cdf(angle):
    """Distribution function of the rotation angle (0..pi) of a Haar-distributed rotation."""
    angle = np.asarray(angle, dtype=np.float64)
    return (angle - np.sin(angle)) / np.pi


# ---- rows -----------------------------------------------------------------------------------------------------------

def _key(rows):
    return list(zip(rows["cls"].tolist(), rows["name"].tolist()))


def align(samples: np.ndarray, real_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(samples, train10): the training rows in the order of the real pack of the symmetrised study, so that a row's
    number within its split is that study's `src`; train10 marks the committed 10 % split (never a validation row)."""
    train, val = samples[samples["split"] == 0], samples[samples["split"] == 1]
    where = {key: i for i, key in enumerate(_key(train))}
    if len(where) != len(train):
        raise ValueError("the sample table lists a training object twice")
    wanted = _key(real_idx)
    missing = [key for key in wanted if key not in where]
    if missing or len(wanted) != len(train):
        shown = ", ".join(f"{ps.CLASS_NAMES[c]}/{n.decode()}" for c, n in missing[:5])
        raise ValueError(f"the sample table and the real pack list different training objects: the pack has "
                         f"{len(wanted)}, the table {len(train)}; in the pack only: {shown or 'none'}")
    chosen, n_total = ps.load_split()
    if n_total != len(real_idx):
        raise ValueError(f"the committed split was drawn from a pack of {n_total} photographs, this one has {len(real_idx)}")
    aligned = np.concatenate([train[[where[key] for key in wanted]], val])
    train10 = np.zeros(len(aligned), dtype=bool)
    train10[chosen] = True
    return aligned, train10


def plan_rows(samples: np.ndarray, train10: np.ndarray) -> np.ndarray:
    """One row per image, `off` and `len` still zero: per split, per object, the orig view then the uniform ones."""
    rows = np.zeros(len(samples) * (1 + N_UNIFORM), dtype=INDEX_DTYPE)
    src = np.concatenate([np.arange((samples["split"] == s).sum()) for s in (0, 1)])
    if not (np.diff(samples["split"].astype(int)) >= 0).all():
        raise ValueError("the sample table must list the training objects before the validation ones")
    for i, sample in enumerate(samples):
        mine = rows[i * (1 + N_UNIFORM):(i + 1) * (1 + N_UNIFORM)]
        for field in ("cls", "cad", "split", "name"):
            mine[field] = sample[field]
        mine["train10"], mine["src"] = bool(train10[i]), src[i]
        mine["variant"], mine["view"] = [0] + [1] * N_UNIFORM, [0] + list(range(N_UNIFORM))
        mine["rot"][0] = hs.orig_rotation(sample)
        name, class_name = sample["name"].decode(), ps.CLASS_NAMES[int(sample["cls"])]
        for k in range(N_UNIFORM):
            mine["rot"][1 + k] = uniform_rotation(class_name, name, k)
    return rows


# ---- rendering and packing ------------------------------------------------------------------------------------------

def model_path(cad_dir: str, cls: int, cad: int) -> str:
    return os.path.join(cad_dir, "CAD", ps.CLASS_NAMES[int(cls)], f"{int(cad):02d}.off")


class _Models:
    """Render scenes, one per CAD model, made on first use."""

    def __init__(self, cad_dir: str):
        self.cad_dir, self.scenes, self.meshes = cad_dir, {}, {}

    def mesh(self, cls, cad):
        key = (int(cls), int(cad))
        if key not in self.meshes:
            self.meshes[key] = read_off(model_path(self.cad_dir, *key))
        return self.meshes[key]

    def scene(self, cls, cad):
        from pose3d.tools.high_sym.render import Scene

        key = (int(cls), int(cad))
        if key not in self.scenes:
            self.scenes[key] = Scene(*self.mesh(*key))
        return self.scenes[key]


def encode(img: np.ndarray) -> bytes:
    ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return data.tobytes()


def decode(raw: bytes) -> np.ndarray:
    """uint8 HxW of one image of images.bin."""
    return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def versions() -> dict:
    """The libraries the pixels depend on."""
    import open3d
    import scipy

    return dict(open3d=open3d.__version__, opencv=cv2.__version__, numpy=np.__version__, scipy=scipy.__version__)


def signature(rows: np.ndarray, cad_dir: str) -> dict:
    """Everything besides the rows that decides the bytes of a shard: constants, libraries, the model files."""
    from pose3d.tools.high_sym import render

    models = {}
    for cls, cad in sorted({(int(c), int(k)) for c, k in zip(rows["cls"], rows["cad"])}):
        path = model_path(cad_dir, cls, cad)
        models[f"{ps.CLASS_NAMES[cls]}/{cad:02d}"] = _sha256(path) if os.path.exists(path) else "missing"
    return dict(seed_prefix=SEED_PREFIX, size=SIZE, jpeg_quality=JPEG_QUALITY, n_uniform=N_UNIFORM,
                render=dict(focal_share=render.FOCAL_SHARE, distance=render.DISTANCE, ambient=render.AMBIENT,
                            supersampling=render.SUPERSAMPLING), versions=versions(), models=models)


def _differences(old: dict, new: dict, prefix: str = "") -> list[str]:
    keys = sorted(set(old) | set(new))
    out = []
    for key in keys:
        a, b = old.get(key), new.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            out += _differences(a, b, f"{prefix}{key}/")
        elif a != b:
            out.append(f"{prefix}{key}")
    return out


def _claim_shards(shard_dir: str, rows: np.ndarray, cad_dir: str) -> None:
    """Shards are reused only when they were rendered from the same inputs: the signature beside them says so."""
    path, current = os.path.join(shard_dir, "signature.json"), signature(rows, cad_dir)
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        changed = _differences(saved, current)
        if changed:
            raise RuntimeError(f"the shards in {shard_dir} were rendered from other inputs (differs: "
                               f"{', '.join(changed[:8])}); remove that directory to render again")
        return
    if any(name.endswith(".npy") for name in os.listdir(shard_dir)):
        raise RuntimeError(f"the shards in {shard_dir} have no signature.json, so what they were rendered from is "
                           f"unknown; remove that directory to render again")
    with open(path + ".tmp", "w") as f:
        json.dump(current, f, indent=1)
    os.replace(path + ".tmp", path)


def _render_shard(rows: np.ndarray, models: _Models, stem: str) -> None:
    """Render `rows` into <stem>.bin and <stem>.npy (offsets within the shard); the .npy appears last."""
    rows = rows.copy()
    offset = 0
    with open(stem + ".bin.tmp", "wb") as out:
        for row in rows:
            try:
                scene = models.scene(row["cls"], row["cad"])
            except FileNotFoundError as e:
                raise RuntimeError(f"{row['name'].decode()}: its CAD model {ps.CLASS_NAMES[int(row['cls'])]}/"
                                   f"{int(row['cad']):02d}.off is missing ({e.filename})") from e
            data = encode(scene.render(row["rot"].astype(np.float64), SIZE))
            out.write(data)
            row["off"], row["len"] = offset, len(data)
            offset += len(data)
    os.replace(stem + ".bin.tmp", stem + ".bin")
    with open(stem + ".npy.tmp", "wb") as f:
        np.save(f, rows)
    os.replace(stem + ".npy.tmp", stem + ".npy")


def build(samples: np.ndarray, train10: np.ndarray, cad_dir: str, out_dir: str, shard_rows: int = 2000,
          limit: int = 0) -> str:
    """Render every row (the first `limit` when given) and write <out_dir>/dataset/index.npy + images.bin.

    Rows are rendered in shards of `shard_rows` under <out_dir>/shards; a shard that is complete is not rendered
    again, so an interrupted build continues where it stopped and ends with the same bytes. Shards rendered from
    other model files, constants or library versions (shards/signature.json) are refused."""
    rows = plan_rows(samples, train10)
    shard_dir, dataset = os.path.join(out_dir, "shards"), os.path.join(out_dir, "dataset")
    os.makedirs(shard_dir, exist_ok=True)
    os.makedirs(dataset, exist_ok=True)
    _claim_shards(shard_dir, rows, cad_dir)                 # the models of every row, whatever the limit
    if limit:
        rows = rows[:limit]
    models, stems, t0, done = _Models(cad_dir), [], time.time(), 0
    for start in range(0, len(rows), shard_rows):
        part = rows[start:start + shard_rows]
        stem = os.path.join(shard_dir, f"{start:07d}_{len(part):05d}")
        stems.append(stem)
        if os.path.exists(stem + ".npy") and os.path.exists(stem + ".bin"):
            saved = np.load(stem + ".npy")
            if all(np.array_equal(saved[f], part[f]) for f in INDEX_DTYPE.names if f not in ("off", "len")):
                continue
        _render_shard(part, models, stem)
        done += len(part)
        print(f"rendered rows {start}..{start + len(part) - 1} of {len(rows)}: {done} images in {time.time() - t0:.0f}s "
              f"({1e3 * (time.time() - t0) / done:.1f} ms each)", flush=True)
    index, offset = [], 0
    with open(os.path.join(dataset, "images.bin.tmp"), "wb") as out:
        for stem in stems:
            part = np.load(stem + ".npy")
            with open(stem + ".bin", "rb") as f:
                data = f.read()
            if len(data) != int(part["len"].astype(np.int64).sum()):
                raise RuntimeError(f"{stem}: the bytes do not match the index of the shard")
            part["off"] += offset
            offset += len(data)
            out.write(data)
            index.append(part)
    os.replace(os.path.join(dataset, "images.bin.tmp"), os.path.join(dataset, "images.bin"))
    np.save(os.path.join(dataset, "index.npy"), np.concatenate(index))
    return dataset


# ---- checks ---------------------------------------------------------------------------------------------------------

def _need(condition, name: str, detail="") -> None:
    if not condition:
        raise AssertionError(f"check failed: {name}" + (f" ({detail})" if detail else ""))


def _uniformity(rots: np.ndarray) -> tuple[float, float]:
    """(p-value of the rotation angle against Haar, norm of the mean rotation matrix)."""
    rots = rots.astype(np.float64)
    angle = np.arccos(np.clip((np.trace(rots, axis1=1, axis2=2) - 1) / 2, -1, 1))
    return float(stats.kstest(angle, haar_angle_cdf).pvalue), float(np.linalg.norm(rots.mean(axis=0)))


def checks(dataset_dir: str, samples: np.ndarray, train10: np.ndarray, cad_dir: str, n_geometry: int = 500,
           full: bool = False, seed: int = 0) -> dict:
    """Every check of the design before upload; AssertionError naming the check that fails, else the numbers.

    samples, train10: the aligned table and the flags the dataset was built from. full: also require the sizes of
    the whole dataset (18,371 + 1,309 objects, the 1,837 objects of the 10 % split) and the absolute uniformity
    thresholds. Geometry is checked on `n_geometry` random rows plus one row per model and variant; those last are
    also rendered again and compared with the stored picture, upright and after a camera roll of 90 degrees."""
    from pose3d.tools.high_sym.render import project

    index = np.load(os.path.join(dataset_dir, "index.npy"))
    size = os.path.getsize(os.path.join(dataset_dir, "images.bin"))
    per_object = 1 + N_UNIFORM
    report = dict(rows=len(index), bytes=size)

    # counts
    _need(len(index) == per_object * len(samples), "rows", f"{len(index)} rows for {len(samples)} objects")
    for split in (0, 1):
        for cls in range(12):
            objects = int(((samples["split"] == split) & (samples["cls"] == cls)).sum())
            mine = index[(index["split"] == split) & (index["cls"] == cls)]
            _need((mine["variant"] == 0).sum() == objects and (mine["variant"] == 1).sum() == N_UNIFORM * objects,
                  "rows per split, class and variant", f"split {split}, {ps.CLASS_NAMES[cls]}")
    _need(np.array_equal(index["train10"], np.repeat(np.asarray(train10, dtype=bool), per_object)),
          "train10 marks exactly the objects of the split, in every view")
    _need(not index["train10"][index["split"] == 1].any(), "train10 only marks training objects")
    objects10 = index[(index["variant"] == 0) & index["train10"]]
    report.update(objects_train=int((samples["split"] == 0).sum()), objects_val=int((samples["split"] == 1).sum()),
                  objects_train10=len(objects10),
                  train10_per_class=np.bincount(objects10["cls"].astype(int), minlength=12).tolist())
    if full:
        _need((report["objects_train"], report["objects_val"]) == FULL_OBJECTS, "objects of the whole dataset",
              f"{report['objects_train']} + {report['objects_val']}")
        _need(tuple(report["train10_per_class"]) == TRAIN10_PER_CLASS, "the 10 % split per class",
              str(report["train10_per_class"]))

    # bytes
    off, length = index["off"].astype(np.int64), index["len"].astype(np.int64)
    _need((length > 0).all() and off[0] == 0 and np.array_equal(off[1:], (off + length)[:-1])
          and off[-1] + length[-1] == size, "offsets cover images.bin exactly")

    # models
    models = _Models(cad_dir)
    for cls, cad in sorted({(int(c), int(k)) for c, k in zip(index["cls"], index["cad"])}):
        _need(os.path.exists(model_path(cad_dir, cls, cad)), "every row has its CAD model",
              f"{ps.CLASS_NAMES[cls]}/{cad:02d}.off")

    # labels
    rot = index["rot"].astype(np.float64)
    _need(np.abs(rot @ rot.transpose(0, 2, 1) - np.eye(3)).max() < 1e-4 and np.abs(np.linalg.det(rot) - 1).max() < 1e-4,
          "every label is a rotation")
    planned = plan_rows(samples, train10)
    for field in ("cls", "cad", "split", "variant", "view", "src", "name"):
        _need(np.array_equal(index[field], planned[field]), f"column {field} follows the sample table")
    orig = index["variant"] == 0
    _need(np.array_equal(index["rot"][orig], planned["rot"][orig]), "orig labels are the upright labels of the study")
    _need(np.array_equal(index["rot"][~orig], planned["rot"][~orig]), "uniform labels are the seeded Haar draws")

    # uniformity
    for name, chosen, absolute in (("uniform", ~orig, 0.02), ("uniform_train10", ~orig & index["train10"], 0.05)):
        if not chosen.any():
            continue
        p, norm = _uniformity(index["rot"][chosen])
        n = int(chosen.sum())
        report.update({f"{name}_n": n, f"{name}_ks_p": p, f"{name}_mean_norm": norm})
        _need(p > 0.01, f"{name}: rotation angles follow Haar", f"p = {p:.4f}")
        _need(norm < 3 * np.sqrt(3 / n), f"{name}: the mean rotation vanishes", f"{norm:.4f} for n = {n}")
        if full:
            _need(norm < absolute, f"{name}: the mean rotation is below {absolute}", f"{norm:.4f}")

    # geometry: the picture shows the model in the pose of its label
    rng = np.random.default_rng(seed)
    random_rows = rng.choice(len(index), size=min(n_geometry, len(index)), replace=False)
    groups = index["cls"].astype(np.int64) * 1000 + index["cad"].astype(np.int64) * 10 + index["variant"]
    exact = set(np.unique(groups, return_index=True)[1].tolist())       # one row per model and variant
    chosen = sorted(set(random_rows.tolist()) | exact)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    outside = np.hypot(xx + 0.5 - SIZE / 2, yy + 0.5 - SIZE / 2) > SIZE / 2
    inside_share, render_diff, roll_diff, failed = [], [], [], {}

    def fail(name, row, value):
        failed.setdefault(name, []).append((int(row), float(value)))

    with open(os.path.join(dataset_dir, "images.bin"), "rb") as f:
        for i in chosen:
            row = index[i]
            f.seek(int(row["off"]))
            img = decode(f.read(int(row["len"])))
            if img is None or img.shape != (SIZE, SIZE):
                fail("every image decodes to 224 x 224", i, 0)
                continue
            if img[outside].max() > 8:
                fail("the model stays inside the inscribed circle", i, img[outside].max())
            verts, _ = models.mesh(row["cls"], row["cad"])
            centre, radius = bounding_sphere(verts)
            uv = np.clip(np.floor(project(verts, centre, radius, row["rot"].astype(np.float64), SIZE)).astype(int),
                         0, SIZE - 1)
            grown = cv2.dilate((img > 0).astype(np.uint8), np.ones((2 * VERTEX_GROW + 1,) * 2, np.uint8)).astype(bool)
            inside_share.append(float(grown[uv[:, 1], uv[:, 0]].mean()))
            if inside_share[-1] < VERTEX_SHARE:
                fail("projected vertices fall in the picture of the model", i, inside_share[-1])
            if i in exact:
                scene = models.scene(row["cls"], row["cad"])
                again = scene.render(row["rot"].astype(np.float64), SIZE).astype(int)
                render_diff.append(float(np.abs(again - img).mean()))
                if render_diff[-1] >= RERENDER_DIFF:
                    fail("the image is the render of its label", i, render_diff[-1])
                rolled = scene.render(ps.roll_matrix(np.pi / 2) @ row["rot"].astype(np.float64), SIZE).astype(int)
                roll_diff.append(float(np.abs(rolled - np.rot90(img, 1)).mean()))
                if roll_diff[-1] >= RERENDER_DIFF:
                    fail("a camera roll of 90 degrees turns the picture by 90 degrees", i, roll_diff[-1])
    report.update(geometry_rows=len(chosen), rerendered_rows=len(render_diff),
                  vertices_in_mask_min=min(inside_share, default=0.0),
                  vertices_in_mask_mean=float(np.mean(inside_share)) if inside_share else 0.0,
                  render_mean_abs_diff_max=max(render_diff, default=0.0),
                  roll90_mean_abs_diff_max=max(roll_diff, default=0.0))
    if failed:
        lines = [f"{name}: {len(rows)} rows, e.g. " + ", ".join(f"row {r} ({v:.4g})" for r, v in rows[:10])
                 for name, rows in failed.items()]
        raise AssertionError("check failed: " + "; ".join(lines))
    return report


# ---- previews, README, metadata -------------------------------------------------------------------------------------

def previews(dataset_dir: str, grid: int = 8) -> list[str]:
    """preview/<class>_<variant>.jpg: the first grid x grid validation images of every class and variant."""
    index = np.load(os.path.join(dataset_dir, "index.npy"))
    os.makedirs(os.path.join(dataset_dir, "preview"), exist_ok=True)
    written = []
    with open(os.path.join(dataset_dir, "images.bin"), "rb") as f:
        for cls in sorted(set(index["cls"].tolist())):
            for variant, variant_name in enumerate(VARIANTS):
                rows = index[(index["split"] == 1) & (index["cls"] == cls) & (index["variant"] == variant)][:grid * grid]
                if not len(rows):
                    continue
                sheet = np.zeros((grid * SIZE, grid * SIZE), dtype=np.uint8)
                for n, row in enumerate(rows):
                    f.seek(int(row["off"]))
                    y, x = divmod(n, grid)
                    sheet[y * SIZE:(y + 1) * SIZE, x * SIZE:(x + 1) * SIZE] = decode(f.read(int(row["len"])))
                path = os.path.join(dataset_dir, "preview", f"{ps.CLASS_NAMES[cls]}_{variant_name}.jpg")
                cv2.imwrite(path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
                written.append(path)
    return written


README = """# high-symmetry-PASCAL3D+

Renders of the PASCAL3D+ CAD models in which nothing but the object tells its orientation, with rotations that are
uniform over SO(3). Built for the question "does an equivariant pose estimator win once the data are symmetric?".

## What is in it

Every annotated object of PASCAL3D+ ({n_train:,} training + {n_val:,} validation objects, the lists and the
first-object convention of Image2Sphere) is rendered from its own CAD model (the `cad_index` of its annotation;
PASCAL3D+ has 79 models in 12 classes) in five poses, {rows:,} images in all:

| variant | images per object | rotation (the label) |
|---|---|---|
| `orig` | 1 | the pose of the annotation: the upright label of the 224-pixel crop of the photograph |
| `uniform` | {n_uniform} | independent draws from the Haar measure on SO(3) |

`orig` is the asymmetric control in the same image domain: objects stand the way they do in photographs.
`train10` marks the {n_train10:,} training objects of the 10 % split of the companion study on photographs.

## The picture

224 x 224, one channel, JPEG quality {quality}. The model is untextured and lit from the camera: brightness
0.25 + 0.75 |n . v| (n the face normal, v the direction to the camera), black background. Pinhole camera, axes
x right, y down, z forward; a model point X goes to R (X - c) + (0, 0, 4 r), where c, r are the model's bounding
sphere, and the focal length ({focal:.1f} px) puts that sphere at 0.9 of the half width. No translation, no scale.

So the model is always whole and inside the circle inscribed in the frame, and turning the camera about its axis by
theta turns the picture counter-clockwise by theta while the label becomes [[c, s, 0], [-s, c, 0], [0, 0, 1]] R.

## Files

* `index.npy` - one row per image: `off`, `len` (its bytes in `images.bin`), `cls` (0..11: {classes}), `cad`
  (1-based model number), `split` (0 train, 1 val), `train10`, `variant` (0 orig, 1 uniform), `view` (0 for orig,
  0..{last_view} for uniform), `src` (number of the object within its split), `rot` (3 x 3 float32), `name`
  (file name of the photograph the object comes from).
* `images.bin` - the JPEG files, one after another.
* `preview/<class>_<variant>.jpg` - contact sheets of the first 64 validation images.
* `SHA256.txt` - digests of the files above.

```python
import cv2, numpy as np
index = np.load("index.npy")
blob = np.memmap("images.bin", dtype=np.uint8, mode="r")
row = index[(index["split"] == 1) & (index["variant"] == 1)][0]
image = cv2.imdecode(np.asarray(blob[row["off"]:row["off"] + row["len"]]), cv2.IMREAD_GRAYSCALE)   # 224 x 224 uint8
rotation = row["rot"]
```

In the GA-Research repository: `pose3d.datasets.pascal_highsym.HighSymPascal(root, split, variant, train10)`.

## Limits

* Another domain than photographs: 79 coarse models, no texture, no background. Numbers are not comparable with
  results on PASCAL3D+ photographs.
* Some models have symmetries of their own (a bottle about its axis, a table under a half turn). Their label is
  ambiguous and the error of any estimator is bounded from below; the dataset has no symmetry-aware metric.
* Few shapes per class (4 to 10), and the same model appears in the training and the validation part.
* Rotations are seeded by class, photograph name and view (`{seed_prefix}/<class>/<name>/<k>`), so the labels can
  be drawn again from the PASCAL3D+ release. The pixels also depend on the libraries that drew them: Open3D
  {open3d} (Embree ray casting), OpenCV {opencv} (JPEG), NumPy {numpy}, SciPy {scipy}.
* The CAD models come from PASCAL3D+ and are under the terms of that dataset.
"""


def finish(dataset_dir: str, owner: str) -> None:
    """README.md, dataset-metadata.json (a private Kaggle dataset of `owner`) and SHA256.txt."""
    from pose3d.tools.high_sym.render import focal

    index = np.load(os.path.join(dataset_dir, "index.npy"))
    objects = index[index["variant"] == 0]
    text = README.format(n_train=int((objects["split"] == 0).sum()), n_val=int((objects["split"] == 1).sum()),
                         rows=len(index), n_uniform=N_UNIFORM, n_train10=int(objects["train10"].sum()),
                         quality=JPEG_QUALITY, focal=focal(SIZE), classes=", ".join(ps.CLASS_NAMES),
                         last_view=N_UNIFORM - 1, seed_prefix=SEED_PREFIX, **versions())
    with open(os.path.join(dataset_dir, "README.md"), "w") as f:
        f.write(text)
    with open(os.path.join(dataset_dir, "dataset-metadata.json"), "w") as f:
        json.dump({"title": TITLE, "id": f"{owner}/{SLUG}", "licenses": [{"name": "other"}]}, f, indent=2)
    lines = []
    for folder, _, files in sorted(os.walk(dataset_dir)):
        for name in sorted(files):
            path = os.path.join(folder, name)
            relative = os.path.relpath(path, dataset_dir)
            if relative in ("SHA256.txt", "dataset-metadata.json") or name.endswith(".tmp"):
                continue
            lines.append(f"{_sha256(path)}  {relative}")
    with open(os.path.join(dataset_dir, "SHA256.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True, help="hs_samples.npy (pose3d.tools.high_sym.samples)")
    ap.add_argument("--real_idx", required=True, help="real_train.idx.npy of the real pack (the order of the 10 % split)")
    ap.add_argument("--cad", required=True, help="directory that holds CAD/<class>/<NN>.off")
    ap.add_argument("--out", required=True)
    ap.add_argument("--owner", required=True, help="Kaggle user name for dataset-metadata.json")
    ap.add_argument("--limit", type=int, default=0, help="render only the first rows (a speed probe)")
    ap.add_argument("--shard_rows", type=int, default=2000)
    a = ap.parse_args(argv)
    samples, train10 = align(np.load(a.samples), np.load(a.real_idx))
    t0 = time.time()
    dataset = build(samples, train10, a.cad, a.out, a.shard_rows, a.limit)
    print(f"BUILD {time.time() - t0:.0f}s -> {dataset}", flush=True)
    if a.limit:
        return
    report = checks(dataset, samples, train10, a.cad, full=True)
    print("CHECKS", json.dumps(report), flush=True)
    previews(dataset)
    finish(dataset, a.owner)
    print("FILES", {n: os.path.getsize(os.path.join(dataset, n)) for n in sorted(os.listdir(dataset))
                    if os.path.isfile(os.path.join(dataset, n))}, flush=True)


if __name__ == "__main__":
    main()
