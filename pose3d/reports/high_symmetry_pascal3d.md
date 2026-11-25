# high-symmetry-PASCAL3D+: the dataset of CAD renders

Built 2026-11-25 (branch `pascal-sym`, code 27ad9a5). Design:
`docs/superpowers/specs/2026-11-25-high-symmetry-pascal3d-design.md`. The dataset's own description is its
`README.md` (written by `pose3d.tools.high_sym.build.finish`).

![orig and uniform rows of six classes](high_symmetry_pascal3d_preview.jpg)

Six classes, two rows each: `orig` (the pose of the annotation) above `uniform` (a rotation uniform over SO(3)).

## What it is

Every annotated object of PASCAL3D+ rendered from its own CAD model, untextured, lit from the camera, on black:
once in the pose of its annotation (`orig`) and four times in independent Haar-uniform rotations (`uniform`).
The object is always whole, inside the circle inscribed in the frame, at one fixed scale per model; nothing but the
object tells its orientation.

| | objects | images |
|---|---|---|
| training | 18,371 | 91,855 (18,371 orig + 73,484 uniform) |
| validation | 1,309 | 6,545 (1,309 orig + 5,236 uniform) |
| all | 19,680 | 98,400 |
| of the training objects, the 10 % split of the study on photographs (`train10`) | 1,837 | 9,185 |

Files: `index.npy` 9.6 MB (98,400 rows), `images.bin` 579.3 MB (JPEG, 5.9 kB per image on average, 1.6 - 13.2 kB),
24 contact sheets under `preview/`, `README.md`, `SHA256.txt`.

| class | models | faces per model, min - max | training objects | validation objects | models without validation objects |
|---|---|---|---|---|---|
| aeroplane | 8 | 7,106 - 69,160 | 1,990 | 228 | 2, 8 |
| bicycle | 6 | 3,815 - 37,746 | 881 | 88 | 5, 6 |
| boat | 6 | 6,002 - 30,766 | 2,041 | 130 | none |
| bottle | 8 | 2,226 - 13,958 | 1,368 | 91 | none |
| bus | 6 | 3,898 - 54,796 | 1,150 | 125 | none |
| car | 10 | 5,020 - 273,158 | 5,444 | 185 | none |
| chair | 10 | 355 - 57,884 | 1,036 | 96 | none |
| diningtable | 6 | 172 - 11,916 | 732 | 7 | 2, 3, 4, 5 |
| motorbike | 5 | 3,470 - 237,006 | 693 | 90 | none |
| sofa | 6 | 368 - 7,003 | 608 | 27 | 6 |
| train | 4 | 4,487 - 56,263 | 1,118 | 100 | none |
| tvmonitor | 4 | 108 - 1,992 | 1,310 | 142 | none |

All 79 CAD models of PASCAL3D+ are used. The 10 % split per class: 199 / 88 / 204 / 137 / 115 / 544 / 104 / 73 /
69 / 61 / 112 / 131, the same objects as in `pose3d/datasets/splits/pascal_train10_seed0.npz`.

## How it was built

1. **Sample table.** Kaggle CPU kernel `samson12345423/hs-pascal3d-samples` (4 minutes, no accelerator) read the
   annotation of every object of Image2Sphere's training and validation lists: 19,680 rows. The training rows are
   in the order of the real pack of the photograph study and equal it in every shared field (image size, box,
   azimuth, elevation, in-plane angle, focal, viewport, principal point, distance).
2. **CAD models.** 79 `.off` files (about 80 MB) downloaded from the dataset `syfry5suvzovvakmuj/pascal3d`
   (`scripts/fetch_highsym_cad.py`).
3. **Rendering.** Locally on 22 CPU threads by ray casting (Open3D 0.19.0 / Embree), 3 x 3 rays per pixel:
   98,400 images in 63 minutes, 38 ms each (`python -m pose3d.tools.high_sym.build`). OpenCV 4.12.0 for JPEG,
   NumPy 2.2.6, SciPy 1.17.0 for the Haar draws.
4. **Checks, contact sheets, README** by the same command.

Reader for training code: `pose3d.datasets.pascal_highsym.HighSymPascal(root, split, variant, train10)`; items
have the format of the crops of the photograph study (float32 3 x 224 x 224 in 0..1, rotation 3 x 3, class).

## Checks before the upload

`build.checks(..., full=True)` on the finished dataset:

| check | result |
|---|---|
| rows per split, class and variant | 98,400, as in the table above |
| `train10` | equal, row by row, to the committed split; 1,837 objects |
| offsets | cover `images.bin` exactly |
| labels | every one a rotation; `orig` = the upright labels of the photograph study, `uniform` = the seeded draws |
| uniformity, all 78,720 uniform rotations | angle against Haar: Kolmogorov-Smirnov p = 0.38; norm of the mean rotation 0.0062 (limit 0.02) |
| uniformity, the 7,348 of the 10 % split | p = 0.72; norm 0.0197 (limit 0.05) |
| picture inside the inscribed circle | 656 of 656 rows |
| model vertices projected with the label fall in the picture (grown by 2 px) | minimum 0.9938 of the vertices, mean 0.99996 (limit 0.99) |
| stored picture = render of its label, one row per model and variant (158 rows) | mean absolute difference at most 0.36 grey levels (limit 0.8) |
| camera roll of 90 degrees = picture turned by 90 degrees, the same 158 rows | at most 0.36 grey levels (limit 0.8) |

Independent of the repository's code, the fresh-context reviewer projected the CAD vertices of the two fixture
objects with the official PASCAL3D+ projection, through the crop of the photograph study, and compared with the
renderer: proper fit to 1.9 px and 3.8 px rms, mirrored fit 15 px and 25 px. The pictures are not mirrored and not
turned by 180 degrees. The two objects also look like their photographs (a propeller plane from the front left, a
pickup from the rear right).

One criterion of the design was changed on the evidence. "99 % of the vertices within 1 px of the mask" does not
hold for bicycle/04: about 1.5 % of its vertices sit on parts thinner than the ray grid (minimum 0.983 on the rows
checked). The check now counts any pixel above 0 and grows the picture by 2 px; the exact comparison with a second
render of every model, which the design did not have, is the stronger test.

## On Kaggle

Private datasets, title `high-symmetry-PASCAL3D+`, slug `high-symmetry-pascal3d` (a `+` cannot stand in a slug);
one copy per account, because a private dataset is visible to its owner only:

| dataset | uploaded | check after the upload |
|---|---|---|
| `samson12345423/high-symmetry-pascal3d` | 2026-11-25 10:36 UTC, 28 files, 579,261,921 bytes of images | `index.npy` and `README.md` downloaded back are byte-identical to the local files; CPU kernel `samson12345423/hs-pascal3d-canary`: `HS_CANARY OK n=98400 sha=9425a4ec3879c14e` |
| `syfry5suvzovvakmuj/high-symmetry-pascal3d` | 2026-11-25 11:03 UTC, the same 28 files (identical `SHA256.txt`) | `index.npy` downloaded back is byte-identical; CPU kernel `syfry5suvzovvakmuj/hs-pascal3d-canary`: `HS_CANARY OK n=98400 sha=9425a4ec3879c14e` |

The canary kernel mounts the dataset, compares the SHA256 of `index.npy` and `images.bin` with `SHA256.txt`, and
reads 25 random images of every split and variant through the repository's reader (shape, value range, the label a
rotation). `isPrivate` is true in the dataset's metadata. Attach it to a kernel with
`"dataset_sources": ["<owner>/high-symmetry-pascal3d"]`; it mounts at
`/kaggle/input/datasets/<owner>/high-symmetry-pascal3d`.

## Limits

* Another image domain than photographs: 79 coarse models, no texture, no background. Errors on these images are
  not comparable with errors on PASCAL3D+ photographs.
* Models with symmetries of their own: a bottle is symmetric about its axis, a round table too, a rectangular table
  under a half turn. Their labels are ambiguous, so
  the error of any estimator on them is bounded from below, and the dataset has no symmetry-aware metric. On the
  uniform variant this affects bottle (1,459 objects) and diningtable (739) the most.
* Few shapes per class (4 to 10) and the same model on both sides of the split; nine models have no validation
  object at all (table above). A model can memorise the shapes; what it cannot memorise is the pose.
* The frame is fitted to the bounding sphere of the model so that the scale does not depend on the rotation. Long or
  flat models therefore fill little of it: for aeroplane/08 and boat/02 only about 3 % of the rays meet the model.
* JPEG works on an upright 8 x 8 grid: a faint cue of the image axes that no rotation of the object removes.
* The `orig` pose keeps the rotation of the annotation but not its translation or scale: the object is centred.
* One photograph gives one object (the first of its annotation), as in Image2Sphere.
* Validation is small for some classes: 7 dining tables, 27 sofas.

## Not done here

Training and evaluation of the four models on this dataset, and a `--dataset` switch in the trainer: a separate
step with its own design.
