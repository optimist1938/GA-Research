# high-symmetry-PASCAL3D+ (датасет CAD-рендеров) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** построить 98 400 рендеров CAD-моделей PASCAL3D+ (19 680 объектов × [1 исходная поза + 4 равномерных по SO(3)]) и загрузить их приватным датасетом Kaggle «high-symmetry-PASCAL3D+».

**Architecture:** таблицу объектов (класс, номер CAD-модели, поля аннотации) снимает CPU-ядро Kaggle; 79 файлов `.off` скачиваются из датасета `pascal3d`; рендер идёт локально на CPU лучами (Open3D / Embree) в системе координат объекта, по одной сцене на модель; результат — `index.npy` + `images.bin` + листы предпросмотра; загрузка через `gpu_pool/kg.py`.

**Tech Stack:** Python 3.12, NumPy, SciPy, OpenCV, Open3D 0.19 (только для рендера, в отдельной папке), PyTorch (читающий датасет), pytest, Kaggle API через `kg.py`.

**Spec:** `docs/superpowers/specs/2026-11-25-high-symmetry-pascal3d-design.md`

## Global Constraints

- Все пути ниже относительно `pose3d/` в worktree ветки `pascal-sym`.
- Python: `PY=~/.cache/pypoetry/virtualenvs/3d-pose-estimation-exps-BNRy7XCQ-py3.12/bin/python`, запуск из `pose3d/` с `PYTHONPATH=.:$HOME/.cache/pascal-sym-pydeps`. Окружение проекта не меняется: новые пакеты ставятся только `pip install --target ~/.cache/pascal-sym-pydeps`.
- Kaggle только через `python3 /home/bebra/GA-Research/.claude/worktrees/pose-pe/gpu_pool/kg.py <account> ...` (`account2` = `samson12345423`, `account1` = `syfry5suvzovvakmuj`). Файлы с токенами не читать.
- Датасет и ядра приватные. Ядра без GPU (`enable_gpu: false`): GPU-квота не тратится.
- Заголовок датасета `high-symmetry-PASCAL3D+`, slug `high-symmetry-pascal3d`.
- Числа спека: 18 371 train + 1 309 val объектов; 5 изображений на объект; 224×224, серый JPEG качества 95; d = 4r; сфера занимает 0.9 полуширины кадра; 3×3 луча на пиксель; яркость 0.25 + 0.75·|n·v|, фон 0.
- Коммиты только локальные, в `pascal-sym`. `git push` не выполняется.
- Рабочие данные (не в git): `data_cache/highsym/` — `hs_samples.npy`, `CAD/<класс>/NN.off`, `shards/`, `dataset/`.
- Полный набор тестов идёт 20 минут; для задачи достаточно её файлов тестов, полный набор — один раз в конце (задача 7).

## Отступления от спека (осознанные)

- Затравка поворота: `SHA256("hs-pascal3d/v1/<класс>/<имя>/<k>")` — с классом, потому что одно имя снимка может встречаться в двух классах (спек исправлен).
- Ограничивающая сфера: центр — середина осевого габаритного бокса вершин, радиус — наибольшее расстояние до вершины (не минимальная сфера; условие «объект внутри круга» выполняется).
- `train10` в читающем классе трёхзначный (`None` — все, `True` — 10 %, `False` — остальные 90 %): для валидации «90 % train + val», как на этапе 1.

## Review Focus

- Вырожденные грани `.off` (нулевая площадь) дают нормаль NaN: пиксель должен получить конечную яркость, а не NaN / 0 внутри силуэта.
- `cad_index` вне диапазона или отсутствующий файл модели: сборка обязана упасть с именем объекта, а не пропустить строку.
- Прерванная сборка: повторный запуск не должен оставить в `images.bin` смещения, не совпадающие с `index.npy`.
- Одинаковое имя снимка в двух классах: разные затравки, разные строки.
- Читающий класс: серый JPEG отдаётся как 3 канала float32 в 0..1 той же формы, что у `roll_crop` этапа 1.

---

### Task 1: Open3D в отдельной папке, чтение `.off`, рендер

**Files:**
- Create: `pose3d/tools/high_sym/__init__.py`, `pose3d/tools/high_sym/mesh.py`, `pose3d/tools/high_sym/render.py`
- Test: `tests/test_high_sym_render.py`

**Interfaces:**
- Produces:
  - `mesh.read_off(path) -> (verts float64 Nx3, faces int64 Mx3)` (многоугольники триангулируются веером; заголовок `OFF` может стоять в одной строке со счётчиками).
  - `mesh.bounding_sphere(verts) -> (centre float64 (3,), radius float)`.
  - `render.FOCAL_SHARE = 0.9`, `render.DISTANCE = 4.0`, `render.focal(size) -> float` = `0.9 * size/2 * sqrt(15)`.
  - `render.Scene(verts, faces)` с методами `render(R, size=224, ss=3) -> np.uint8 (size, size)` и `mask(R, size=224) -> bool (size, size)`.
  - `render.project(verts, centre, radius, R, size=224) -> float64 Nx2` (пиксельные координаты u, v).

- [ ] **Step 1: Open3D.** `$PY -m pip install --target ~/.cache/pascal-sym-pydeps --no-deps open3d==0.19.0`, затем `$PY -c "import open3d as o3d; o3d.t.geometry.RaycastingScene()"`. Если импорт требует недостающих пакетов — доставить их туда же по одному. Expected: без исключений. Если Open3D не заработает за разумное число попыток — `trimesh` + `embreex` туда же, интерфейс `Scene` тот же (записать решение).

- [ ] **Step 2: тесты (сначала они).** Вспомогательная функция теста пишет `.off` несимметричного тела (например, тетраэдр с вершинами (0,0,0), (1,0,0), (0,2,0), (0,0,3) плюс один четырёхугольник). `pytest.importorskip("open3d")` только для тестов рендера.

```python
def test_read_off_triangulates_and_accepts_joined_header(tmp_path): ...   # 'OFF 4 4 0' в одной строке; квадрат -> 2 треугольника
def test_bounding_sphere_contains_every_vertex(): ...                     # |v - c| <= r + 1e-12, r == max
def test_focal_puts_the_sphere_at_090_of_the_half_width(): ...            # точка на краю силуэта сферы -> 0.9 * 112 от центра
def test_render_shape_dtype_and_background(): ...                         # (224, 224) uint8; углы кадра == 0; внутри силуэта >= 62
def test_object_stays_inside_the_inscribed_circle():                      # 20 случайных R: mask вне круга радиуса 112 пуста
def test_projected_vertices_fall_in_the_mask():                           # 20 случайных R: >= 99 % вершин в mask, расширенной на 1 px
def test_camera_roll_by_90_turns_the_picture_counter_clockwise():
    img = scene.render(R); rolled = scene.render(roll_matrix(np.pi / 2) @ R)
    assert np.abs(rolled.astype(int) - np.rot90(img, 1).astype(int)).max() <= 1
def test_degenerate_face_gives_finite_shading(): ...                      # грань нулевой площади в сетке: нет NaN, силуэт не дырявый
def test_render_depends_only_on_mesh_and_rotation(): ...                  # два вызова дают равные массивы
```

`roll_matrix` — из `pose3d.datasets.pascal_sym`.

- [ ] **Step 3:** `$PY -m pytest tests/test_high_sym_render.py -q` → Expected: FAIL (модулей нет).

- [ ] **Step 4: реализация.** Лучи считаются в системе объекта: начало `o = c - R.T @ (0, 0, DISTANCE * r)`, направление `R.T @ ((u - size/2)/f, (v - size/2)/f, 1)`, центры пикселей `u = j + 0.5`; при `ss = 3` сетка `3*size`, фокус `3*f`, затем среднее по блокам 3×3 и округление. Попадание: яркость `0.25 + 0.75 * |n·v|` по нормали грани (`primitive_normals`), нефинитная нормаль → 0.25; промах → 0. Одна `RaycastingScene` на `Scene`.

- [ ] **Step 5:** `$PY -m pytest tests/test_high_sym_render.py -q` → Expected: все PASS.

- [ ] **Step 6: Commit** — `git add pose3d/tools/high_sym tests/test_high_sym_render.py && git commit -m "High-symmetry PASCAL3D+: OFF reader and ray-cast renderer"`.

### Task 2: таблица объектов и ядро Kaggle для неё

**Files:**
- Modify: `pose3d/datasets/pascal_sym.py` (`read_annotation` возвращает ещё `cad`; новая `roll_label`)
- Create: `pose3d/tools/high_sym/samples.py`, `scripts/make_highsym_kernel.py`
- Test: `tests/test_high_sym_samples.py`

**Interfaces:**
- Consumes: `pascal_sym.read_annotation`, `val_paths`, `_crop_homography`, `CLASS_NAMES`; `scripts/make_sym_kernel.py`: `code_archive`, `notebook`, `CODE`, `DEPS`, `DATA`, `DATASETS`, `OWN_DEPS`, `IMAGE`.
- Produces:
  - `pascal_sym.read_annotation(path)["cad"]: int` (1-based `cad_index` первого объекта).
  - `pascal_sym.roll_label(shape_hw, bbox, principal_point, angle, cam, distance, theta=0.0, img_size=224) -> torch.Tensor 3x3 float32` — та же матрица, что вторым значением возвращает `roll_crop`.
  - `samples.SAMPLE_DTYPE` = поля `split u1` (0 train, 1 val), `cls u1`, `cad u1`, `w <u2`, `h <u2`, `bbox <f8 (4,)`, `az, el, th, focal, viewport, px, dist <f8`, `name S40`.
  - `samples.sample_table(pairs, split) -> np.ndarray[SAMPLE_DTYPE]` (`pairs` — список (путь снимка, путь аннотации); размер снимка читается заголовком через PIL).
  - `samples.train_paths(pascal_root)`, CLI `python -m pose3d.tools.high_sym.samples --pascal ROOT --out hs_samples.npy` (train в порядке `get_image_annotation_paths(mode='train')`, затем val в порядке `val_paths`).
  - `samples.orig_rotation(row) -> np.float32 3x3` = `roll_label` по полям строки (`principal_point = (px, px)`).
  - `scripts/make_highsym_kernel.py --kind samples|canary --owner USER --out DIR [--dataset OWNER/SLUG] [--code git|stub]` → `DIR/kernel-metadata.json` + ноутбук; `enable_gpu: false`, `enable_internet: false`, `is_private: true`, slug `hs-pascal3d-samples` / `hs-pascal3d-canary`.

- [ ] **Step 1: тесты.** На `tests/data/pascal3d_mini`:

```python
def test_read_annotation_returns_the_cad_index(): ...          # целое >= 1 для каждой аннотации фикстуры, равно obj['cad_index']
def test_roll_label_equals_roll_crop_label(): ...               # theta in (0, 0.7): torch.equal с roll_crop(...)[1]
def test_sample_table_rows_match_the_annotations(): ...         # поля строки == read_annotation, w/h == размер снимка, name == basename
def test_orig_rotation_is_the_upright_label(): ...              # == roll_crop(img, ..., theta=0)[1]
def test_samples_kernel_is_private_cpu_offline(tmp_path): ...   # --code stub: метаданные без GPU, приватные; ноутбук зовёт pose3d.tools.high_sym.samples
def test_canary_kernel_mounts_the_dataset(tmp_path): ...        # --dataset samson12345423/high-symmetry-pascal3d попадает в dataset_sources
```

- [ ] **Step 2:** `$PY -m pytest tests/test_high_sym_samples.py -q` → Expected: FAIL.
- [ ] **Step 3: реализация.** Ячейка заголовка ядра своя (без проверки CUDA); остальное переиспользуется из `make_sym_kernel`. Ядро `samples` в конце копирует `hs_samples.npy` в `/kaggle/working` и удаляет распакованный код; ядро `canary` — задача 6.
- [ ] **Step 4:** `$PY -m pytest tests/test_high_sym_samples.py tests/test_pascal_sym_geometry.py tests/test_pascal_sym_data.py -q` → Expected: PASS.
- [ ] **Step 5: Commit** — `"High-symmetry PASCAL3D+: sample table and its Kaggle kernel"`.
- [ ] **Step 6: запуск ядра.** `python3 scripts/make_highsym_kernel.py --kind samples --owner samson12345423 --out <scratch>/hs-samples`, `kg.py account2 kernels push -p <scratch>/hs-samples`; дождаться `COMPLETE`; `kg.py account2 kernels output samson12345423/hs-pascal3d-samples -p data_cache/highsym --file-pattern 'hs_samples\.npy$'`.
- [ ] **Step 7: сверка.** Expected: 19 680 строк (18 371 + 1 309); пары (класс, имя) уникальны внутри split; строки train совпадают с `data_cache/real_train.idx.npy` по (класс, имя) и по всем общим полям; `cad >= 1`. Результат — в журнал задачи 7.

### Task 3: CAD-модели

**Files:**
- Create: `scripts/fetch_highsym_cad.py`
- Test: `tests/test_high_sym_samples.py` (дополнить)

**Interfaces:**
- Produces: `fetch_highsym_cad.needed(samples) -> list[(class_name, cad)]` (отсортированный список различных пар); CLI `python3 scripts/fetch_highsym_cad.py --samples data_cache/highsym/hs_samples.npy --out data_cache/highsym --account account1` качает `PASCAL3D+_release1.1/CAD/<класс>/<NN>.off` командой `kg.py <account> datasets download syfry5suvzovvakmuj/pascal3d -f ... -p ...`, пропуская уже скачанные; итог `data_cache/highsym/CAD/<класс>/<NN>.off`.

- [ ] **Step 1: тест** `test_needed_lists_each_model_once()` (таблица из 5 строк с повторами → отсортированные различные пары). Expected сначала FAIL, после реализации PASS.
- [ ] **Step 2: запуск.** Expected: число файлов равно `len(needed(samples))` (не больше 79); каждый читается `read_off`, вершины конечны, радиус сферы > 0. Вывести таблицу: класс, модель, вершин, граней, объектов train / val.
- [ ] **Step 3: Commit** — `"High-symmetry PASCAL3D+: fetch the CAD models"`.

### Task 4: сборка датасета

**Files:**
- Create: `pose3d/tools/high_sym/build.py`
- Test: `tests/test_high_sym_build.py`

**Interfaces:**
- Consumes: `mesh.read_off`, `mesh.bounding_sphere`, `render.Scene`, `samples.SAMPLE_DTYPE`, `samples.orig_rotation`, `pascal_sym.load_split`, `CLASS_NAMES`, `data_cache/real_train.idx.npy` (порядок train этапа 1).
- Produces:
  - `build.N_UNIFORM = 4`, `build.JPEG_QUALITY = 95`.
  - `build.INDEX_DTYPE` = `off <u8`, `len <u4`, `cls u1`, `cad u1`, `split u1`, `train10 ?`, `variant u1` (0 orig, 1 uniform), `view u1`, `src <u4`, `rot <f4 (3,3)`, `name S40`.
  - `build.view_seed(class_name: str, name: str, k: int) -> int` (первые 8 байт SHA256 строки `hs-pascal3d/v1/<класс>/<имя>/<k>`).
  - `build.uniform_rotation(class_name, name, k) -> np.float32 3x3` (`scipy.spatial.transform.Rotation.random` с генератором от `view_seed`).
  - `build.align(samples, real_idx) -> (samples, train10: bool (len(samples),))` — строки train переставляются в порядок `real_train.idx.npy` (сопоставление по (класс, имя); несовпадение множеств — исключение), val остаётся в порядке `val_paths`; `train10` истинно для индексов `load_split()` (у val всегда False). После этого номер строки внутри split равен `src` этапа 1.
  - `build.plan_rows(samples, train10) -> np.ndarray[INDEX_DTYPE]` — `off`/`len` нулевые; порядок: split, объект (`src` = номер внутри split), затем orig, uniform 0..3.
  - `build.build(samples, train10, cad_dir, out_dir, shard_rows=2000, limit=0) -> out_dir/dataset` — пишет `shards/NNNNN.npy` + `.bin` (готовый кусок пропускается; кусок пишется во временные файлы и переименовывается), затем склеивает `index.npy`, `images.bin`.
  - `build.checks(dataset_dir, samples, cad_dir, n_geometry=500) -> dict` — все проверки раздела 6 спека «перед загрузкой» (счётчики, включая 1 837 объектов `train10` с поклассовыми числами этапа 1 на полном наборе; равномерность; геометрия; крен на 90°; метки `orig`); исключение `AssertionError` с названием проверки при провале.
  - `build.previews(dataset_dir)` → `preview/<класс>_<orig|uniform>.jpg` (8×8 картинок, первые 64 строки val этого класса и варианта).
  - `build.finish(dataset_dir, owner)` → `README.md` (состав, формат, пример чтения, ограничения раздела 8 спека), `dataset-metadata.json` (`{"title": "high-symmetry-PASCAL3D+", "id": "<owner>/high-symmetry-pascal3d", "licenses": [{"name": "other"}]}`), `SHA256.txt`.
  - CLI: `python -m pose3d.tools.high_sym.build --samples F --real_idx F --cad DIR --out DIR --owner USER [--limit N]` (`align` → `build` → `checks` → `previews` → `finish`).

- [ ] **Step 1: тесты** на маленьком наборе: 2 синтетические модели `.off` в `tmp_path/CAD/aeroplane/01.off`, `.../car/02.off`; таблица из 6 объектов (4 train, 2 val), поля аннотаций — из фикстуры `pascal3d_mini`.

```python
def test_view_seed_differs_between_classes_and_views(): ...
def test_uniform_rotation_is_a_rotation_and_repeatable(): ...          # R Rᵀ = I, det = +1, повторный вызов равен
def test_uniform_rotations_follow_haar():                              # 4000 затравок: KS угла против (θ - sin θ)/π, p > 0.01; |mean R| < 0.05
def test_plan_rows_counts_and_order(): ...                             # 6 объектов -> 30 строк; у каждого orig + 4 uniform; orig rot == orig_rotation
def test_align_reorders_train_and_flags_the_committed_split(): ...    # перемешанная таблица + подделанный real_idx и подменённый load_split; лишнее имя -> исключение
def test_build_writes_decodable_images_and_consistent_offsets(tmp_path): ...   # каждый кусок images.bin декодируется в (224, 224); off монотонны; len > 0
def test_build_resumes_after_an_interruption(tmp_path): ...            # limit, затем полный запуск: результат побайтно равен сборке за один раз
def test_build_fails_on_a_missing_model(tmp_path): ...                 # cad=9 без файла -> исключение с именем объекта
def test_checks_pass_on_a_fresh_build_and_catch_a_corrupted_label(tmp_path): ...   # испортить rot одной строки -> AssertionError
def test_finish_writes_private_metadata_and_hashes(tmp_path): ...      # title, id; SHA256.txt совпадает с файлами
```

Тесты, которым нужен рендер, — с `pytest.importorskip("open3d")`.

- [ ] **Step 2:** `$PY -m pytest tests/test_high_sym_build.py -q` → Expected: FAIL.
- [ ] **Step 3: реализация.** Кодирование `cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])`. Сцены кэшируются по (класс, модель). Проверка равномерности в `checks` считается по всем строкам `uniform` и отдельно по строкам с `train10`.
- [ ] **Step 4:** `$PY -m pytest tests/test_high_sym_build.py tests/test_high_sym_render.py -q` → Expected: PASS.
- [ ] **Step 5: Commit** — `"High-symmetry PASCAL3D+: dataset builder and its checks"`.

### Task 5: читающий класс

**Files:**
- Create: `pose3d/datasets/pascal_highsym.py`
- Test: `tests/test_high_sym_dataset.py`

**Interfaces:**
- Consumes: формат `index.npy` / `images.bin` задачи 4.
- Produces: `HighSymPascal(root, split: "train"|"val", variant: "orig"|"uniform", train10: bool | None = None)`; `len`; элемент `dict(img: float32 3x224x224 в 0..1, rot: float32 3x3, cls: long (1,), src: long, view: long)`; атрибуты `num_classes = 12`, `class_names`. Модуль не импортирует `image2sphere` и `open3d`.

- [ ] **Step 1: тесты** (датасет строится `build.build` на `tmp_path`, как в задаче 4):

```python
def test_selection_by_split_variant_and_train10(): ...     # длины: train/uniform = 4 * n_train; train10=True / False делят train
def test_item_matches_the_index_row(): ...                  # rot, cls, src, view; img.shape == (3, 224, 224), три канала равны, 0 <= img <= 1
def test_item_has_the_format_of_the_stage1_crops(): ...     # dtype и форма как у roll_crop(...)[0] после permute
def test_unknown_split_or_variant_is_an_error(): ...
```

- [ ] **Step 2:** FAIL → **Step 3:** реализация (`np.load` индекса, `np.memmap` байтов, `cv2.imdecode(..., cv2.IMREAD_GRAYSCALE)`) → **Step 4:** `$PY -m pytest tests/test_high_sym_dataset.py -q` PASS.
- [ ] **Step 5: Commit** — `"High-symmetry PASCAL3D+: dataset reader"`.

### Task 6: полная сборка, просмотр, загрузка

**Files:**
- Modify: `scripts/make_highsym_kernel.py` (ячейка `canary`), `tests/test_high_sym_samples.py`

**Interfaces:**
- Consumes: всё выше.
- Produces: датасеты `samson12345423/high-symmetry-pascal3d` и `syfry5suvzovvakmuj/high-symmetry-pascal3d` (приватные); ядро `hs-pascal3d-canary` печатает `HS_CANARY OK n=<строк> sha=<первые 16 знаков SHA256 index.npy>`.

- [ ] **Step 1: проба скорости.** `python -m pose3d.tools.high_sym.build ... --limit 2000`; Expected: время на изображение и прогноз полной сборки. Если прогноз больше 6 часов — остановиться и вынести варианты пользователю.
- [ ] **Step 2: полная сборка** (в фоне, журнал в файл). Expected: `index.npy` 98 400 строк, `images.bin`, `checks` без ошибок — вывод `checks` сохранить для журнала.
- [ ] **Step 3: просмотр.** `previews`, открыть глазами минимум 6 листов (3 класса × 2 варианта): объекты целые, не обрезаны, `orig` выглядит как обычные позы PASCAL, `uniform` — произвольные. Несоответствие — стоп и разбор.
- [ ] **Step 4: ячейка canary** (тест сначала: `test_canary_cell_reads_through_the_repository_reader`): монтирует датасет, читает 100 случайных элементов через `HighSymPascal`, сверяет `SHA256.txt`, печатает строку `HS_CANARY OK ...`. Commit — `"High-symmetry PASCAL3D+: canary kernel"`.
- [ ] **Step 5: загрузка на account2.** `finish(dataset_dir, "samson12345423")`; `kg.py account2 datasets create -p data_cache/highsym/dataset --dir-mode zip` (без `--public`). Если датасет с таким slug уже существует — `datasets version -m "..."`. Дождаться `kg.py account2 datasets status samson12345423/high-symmetry-pascal3d` = `ready`.
- [ ] **Step 6: проверка после загрузки.** Скачать `index.npy` и `SHA256.txt` обратно (`datasets download -f`), сравнить с локальными; запустить ядро `canary` на account2; Expected: `HS_CANARY OK n=98400 sha=<тот же>`. Убедиться, что датасет приватный (`datasets list --mine`, столбец / метаданные).
- [ ] **Step 7: копия на account1.** `finish(dataset_dir, "syfry5suvzovvakmuj")`, те же шаги 5–6 для account1 (CPU-ядро квоту GPU не тратит).

### Task 7: журнал и закрытие

**Files:**
- Create: `reports/high_symmetry_pascal3d.md`, `reports/high_symmetry_pascal3d_preview.jpg`

- [ ] **Step 1: журнал:** что в датасете (счётчики по split / классу / варианту, размер файлов), как построен (версии, время сборки), результаты `checks` числами, таблица CAD-моделей из задачи 3, ссылки на ядра и датасеты, ограничения из раздела 8 спека, один лист предпросмотра картинкой.
- [ ] **Step 2: полный набор тестов:** `$PY -m pytest -q -p no:cacheprovider` → Expected: 0 failed.
- [ ] **Step 3: Commit** — `"Report: high-symmetry-PASCAL3D+ dataset"`.
