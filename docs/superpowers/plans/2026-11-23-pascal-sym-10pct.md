# PASCAL3D+ sym 10 % (этап 1 + шаг 0) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** обучить DiT, Wigner-D, I2S и GATr-cos на 10 % PASCAL3D+ в двух ветках (случайный крен / вертикально), оценить на 90 % train + исходном val и получить таблицу FF / FT / TF / TT; до обучений ускорить все четыре модели через `torch.compile`.

**Architecture:** новая ветка `pascal-sym` от `main` форка chagrygoris. Крен встраивается в расчёт камеры image2sphere отдельной функцией `roll_crop` (точный поворот вокруг оптической оси, кадрирование по описанной окружности bbox). Данные и финальная оценка живут в двух новых модулях (`datasets/pascal_sym.py`, `engine/sym_eval.py`), существующий путь Pascal не меняется. Ускорение: существующие `gatr_dense_linear` / `gatr_compile` доводятся до `GATrCloudField`, остальным моделям добавляется `--torch_compile` и autocast бэкбона.

**Tech Stack:** Python 3.12, PyTorch, GATr 1.4.2, e3nn, image2sphere, OpenCV, pytest, Kaggle kernels (офлайн).

**Spec:** `docs/superpowers/specs/2026-11-23-pascal-sym-10pct-design.md` (в основном checkout; скопировать в ветку в задаче 1).

## Global Constraints

- Все пути ниже относительно `pose3d/` в worktree ветки `pascal-sym`.
- Python для тестов: `~/.cache/pypoetry/virtualenvs/3d-pose-estimation-exps-BNRy7XCQ-py3.12/bin/python` (далее `$PY`), запуск из `pose3d/` с `PYTHONPATH=.`.
- Train: 10 % реальных train-снимков, стратифицированно по 12 классам, сид разбиения 0. Синтетика не используется.
- Val = остальные 90 % train (часть A) + исходный Pascal val, 1 309 снимков (часть B).
- Протокол: 40 эпох × 22 500 обращений, batch 64, AdamW, lr 1e-4 × sqrt(batch/32), cosine, warmup 0, без EMA, ResNet-50 ImageNet, сид 0.
- В отчёт идёт только последняя эпоха. Никакого выбора эпохи или гиперпараметров по val.
- Декодеры: потоки — медоид из 32 сэмплов, 20 шагов Эйлера; I2S и Wigner-D — argmax, `--i2s_eval_rec_level 5`.
- Существующие рецепты не должны измениться: все новые флаги по умолчанию выключены, кроме случаев, где это оговорено.
- Коммиты только локальные, в ветку `pascal-sym`. `git push` не выполняется без отдельной просьбы пользователя.
- Kaggle: приватные кернелы, офлайн, образ `gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461`, не больше 2 GPU-сессий на аккаунт. Токены не читать, работать через `gpu_pool/kg.py <account> ...`.
- Если прогноз времени или квоты не укладывается (задача 6), работа останавливается и варианты выносятся пользователю. Val молча не урезается.
- Каталог результатов: `sym_eval.out_dir(cfg)` = переменная `POSE3D_OUT_DIR`, иначе `/kaggle/working` (если существует и `platform == "kaggle"`), иначе текущий каталог.

## Отступления от спека (осознанные)

- `--warmup_epochs 0` для всех моделей: спек расписание разогрева не фиксировал; взято из рецепта GATr-cos на SYMSOL I 10 %.
- Вместо «одного прохода бэкбона по val» — оценка раз в `--eval_every 5` эпох на части B (1 309 снимков): при такой частоте второй проход стоит секунды.
- «Признаки бэкбона считаются один раз на снимок» уже выполняется: `CliffordFlow.predict` и `DiTFlow.predict` вызывают бэкбон один раз и размножают условие через `repeat_interleave`. Отдельной задачи нет.
- Тайминг-кернел меряет шаги на синтетическом батче, а не 3 эпохи на данных; время настоящей эпохи сверяется дымовым кернелом (задача 11, шаг 1).
- Флаг `--pascal_heldout_val` не вводится (часть A входит в val всегда при `--pascal_sym`).

## Review Focus

1. bbox у края снимка или вырожденный (нулевая ширина / высота): `roll_crop` возвращает конечные значения и `oob=True`, не падает. Тест в задаче 7.
2. Воркеры DataLoader получают одинаковый θ, если брать его из numpy: θ берётся из `torch.rand`. Тест в задаче 8.
3. Класс с малым числом снимков: в train10 должны быть все 12 классов, минимум 1 снимок на класс. Тест в задаче 8.
4. Под DDP массивы ошибок и меток (`err`, `cls`, `part`, `theta`, `oob`) остаются попарно согласованными после сборки с рангов. Тест в задаче 10.
5. Финальная оценка не помещается в 12-часовую сессию Kaggle: чекпойнт сохраняется до финальной оценки, есть режим `--sym_eval_only`. Тест в задаче 10.

---

### Task 1: ветка, окружение, базовые тесты

**Files:**
- Create: worktree `.claude/worktrees/pascal-sym` (ветка `pascal-sym`)
- Create: `pose3d/tests/data/pascal3d_mini/` (из ветки `pascal-points`)
- Create: `docs/superpowers/specs/2026-11-23-pascal-sym-10pct-design.md`, `docs/superpowers/plans/2026-11-23-pascal-sym-10pct.md` (копии из основного checkout)

- [ ] **Step 1:** добавить remote и создать worktree.

```bash
git remote add chagrygoris https://github.com/chagrygoris/GA-Research.git
git fetch chagrygoris main
git worktree add .claude/worktrees/pascal-sym -b pascal-sym chagrygoris/main
```

- [ ] **Step 2:** в worktree: `git checkout pascal-points -- pose3d/tests/data/pascal3d_mini`; скопировать спек и план в `docs/superpowers/`.
- [ ] **Step 3:** установить GATr в `$PY`. Wheel `gatr-1.4.2-py3-none-any.whl` лежит в ячейке `GATR_WHEELS` ноутбука кернела `syfry5suvzovvakmuj/pascal-full-gatr-cosdir-h8-l4x4` (`gpu_pool/kg.py account1 kernels pull ... -m`); раскодировать base64 в файл, `pip install --no-deps`.
- [ ] **Step 4:** базовые тесты.

Run: `PYTHONPATH=. $PY -m pytest -q tests/test_spherecloud.py tests/test_cos_attention.py tests/test_dit_flow.py tests/test_wignerd.py tests/test_gatr_denoiser.py`
Expected: все PASS, ни один не `skipped` из-за отсутствия gatr / e3nn / image2sphere. Число пройденных тестов записать: это база для задач 2–4.

- [ ] **Step 5:** commit `Add pascal-sym spec, plan and the pascal3d_mini fixture`.

---

### Task 2: GATr-cos: dense + compile для `GATrCloudField`

**Files:**
- Modify: `pose3d/models/gatr_denoiser.py` (класс `GATrCloudField`)
- Modify: `pose3d/models/clifford_flow.py` (места, где `GATrCloudField` получает `**gatr_plain`)
- Test: `tests/test_cloud_field_fast.py`

**Interfaces:**
- Produces: `GATrCloudField(..., dense_linear: bool = False, compile: bool = False)`; наследует `_Compilable`, атрибут `.compiled`. Ключи `state_dict` не меняются.

- [ ] **Step 1: тест.** По образцу `test_compiled_vector_field_matches_eager_and_its_copy_stays_compiled` и помощников `_gatr_pair`, `_runs_compiled` из `tests/test_gatr_denoiser.py`:

```python
@pytest.mark.parametrize("attention", ["dot", "cosdir"])
def test_cloud_field_fast_matches_eager(attention):
    kw = dict(cond_scalars=16, mv_channels=4, s_channels=16, num_blocks=2, num_heads=2, attention=attention)
    ref = GATrCloudField(**kw)
    fast = GATrCloudField(**kw, dense_linear=True, compile=True)
    fast.load_state_dict(ref.state_dict())                      # ключи совпадают
    pose, t, cond = torch.randn(3, 3, 8), torch.rand(3), torch.randn(3, 20, 8 + 16)
    assert torch.allclose(ref(pose, t, cond), fast(pose, t, cond), atol=1e-5)
    assert _runs_compiled(fast, pose) and not _runs_compiled(ref, pose)
    assert fast(pose[:2], t[:2], cond[:2]).shape == (2, 3)      # другой batch не ломает вызов

def test_cliffordflow_passes_speed_flags_to_cloud_field():
    cfg = parse_args(["--path_to_datasets=/tmp", "--vector_field", "gatr", "--cond_tokens", "spherecloud",
                      "--pose_tokens", "frame_pin", "--condition_head", "none", "--gatr_attention", "cosdir",
                      "--no-pretrained_backbone", "--encoder", "resnet50"])
    assert build_model(cfg, make_algebra(cfg.model.algebra_dim)).vector_field.compiled
    off = parse_args([..., "--no-gatr_dense_linear", "--no-gatr_compile"])   # те же флаги + два выключателя
    assert not build_model(off, ...).vector_field.compiled
```

- [ ] **Step 2:** Run `PYTHONPATH=. $PY -m pytest -q tests/test_cloud_field_fast.py`. Expected: FAIL (`unexpected keyword argument 'dense_linear'`).
- [ ] **Step 3: реализация.** `GATrCloudField(_Compilable)`: после сборки сети и замены внимания — `use_dense_linears(self.net)` при `dense_linear`, в конце `__init__` — `self._set_compiled(compile)`. В `CliffordFlow.__init__` ветки с `GATrCloudField` получают `**gatr` вместо `**gatr_plain`; остальные потребители `gatr_plain` не трогаются. Если компиляция ломается на `import` внутри `ScaledAttention.forward` или на индексации списками, вынести импорт на уровень модуля и заменить списки индексов буферами, не меняя формулу.
- [ ] **Step 4:** Run тот же тест + `tests/test_spherecloud.py tests/test_cos_attention.py`. Expected: PASS.
- [ ] **Step 5:** commit `GATrCloudField: honour gatr_dense_linear and gatr_compile`.

---

### Task 3: DiT, I2S, Wigner-D: `--torch_compile` и autocast бэкбона

**Files:**
- Modify: `pose3d/config.py` (`Features`)
- Modify: `pose3d/models/__init__.py` (`_dit_flow`, `_i2s_real`, `_wignerd`)
- Modify: `pose3d/models/dit_flow.py`, `pose3d/models/i2s_real.py`, `pose3d/models/clifford_flow.py` (`ImageToMultivectors._backbone`)
- Test: `tests/test_model_speed_flags.py`

**Interfaces:**
- Produces: флаги `Features.torch_compile: bool = False`, `Features.backbone_fp16_fallback: bool = False`.
- Produces: `DiTFlow(..., compile: bool = False, backbone_bf16: bool = False, backbone_fp16_fallback: bool = False)`; `I2SReal(..., compile: bool = False, backbone_bf16: bool = False, backbone_fp16_fallback: bool = False)` (`WignerD` наследует).
- Produces: `clifford_flow.backbone_autocast_dtype(device, bf16: bool, fp16_fallback: bool) -> torch.dtype | None`: `bfloat16`, если `bf16` и `_native_bf16(device)`; `float16`, если `fp16_fallback`, `device.type == "cuda"` и bf16 не родной; иначе `None`.

- [ ] **Step 1: тест.**

```python
def test_backbone_autocast_dtype():
    cpu = torch.device("cpu")
    assert backbone_autocast_dtype(cpu, bf16=False, fp16_fallback=True) is None
    assert backbone_autocast_dtype(cpu, bf16=True, fp16_fallback=False) is torch.bfloat16

@pytest.mark.parametrize("model", ["dit_flow", "i2s_real", "wignerd"])
def test_torch_compile_keeps_outputs_and_keys(model):
    base = ["--path_to_datasets=/tmp", "--model", model, "--encoder", "resnet50", "--no-pretrained_backbone",
            "--no-backbone_bf16"]
    ref = build(base); fast = build(base + ["--torch_compile"])
    assert list(ref.state_dict()) == list(fast.state_dict())
    fast.load_state_dict(ref.state_dict()); ref.eval(); fast.eval()
    img = torch.rand(2, 3, 224, 224)
    torch.manual_seed(0); a = ref.predict(img)
    torch.manual_seed(0); b = fast.predict(img)
    assert torch.allclose(a, b, atol=1e-4)
```

- [ ] **Step 2:** Run. Expected: FAIL (`unrecognized arguments: --torch_compile`).
- [ ] **Step 3: реализация.**
  - `DiTFlow`: при `compile` — `self.vector_field.compile()` и `self.condition_head.compile()` (метод `Module.compile()`, а не `torch.compile(module)`: ключи `state_dict` остаются без префикса).
  - `I2SReal`: при `compile` — `.compile()` только у ResNet-энкодера; e3nn-голова остаётся eager.
  - Бэкбон во всех трёх моделях и в `ImageToMultivectors._backbone` идёт под `torch.autocast(dtype=backbone_autocast_dtype(...))`, `channels_last`, выход приводится к `float()`. При `None` поведение прежнее.
  - `Features.backbone_bf16` (уже есть, по умолчанию True) теперь передаётся и в `_dit_flow`, `_i2s_real`, `_wignerd`.
- [ ] **Step 4:** Run тест + `tests/test_dit_flow.py tests/test_wignerd.py tests/test_i2s_symsol.py`. Expected: PASS.
- [ ] **Step 5:** commit `--torch_compile and backbone autocast for dit_flow, i2s_real, wignerd`.

---

### Task 4: трейнер: `--eval_every`, fused AdamW, GradScaler по необходимости

**Files:**
- Modify: `pose3d/config.py` (`TrainConfig`), `pose3d/train.py` (`build_optimizer`), `pose3d/engine/trainer.py` (`train_epoch`, `train`)
- Test: `tests/test_trainer_speed.py`

**Interfaces:**
- Produces: `TrainConfig.eval_every: int = 1`; `trainer.should_evaluate(epoch: int, n_epochs: int, cfg) -> bool`.

- [ ] **Step 1: тест.**

```python
def test_should_evaluate():
    cfg = parse_args(["--path_to_datasets=/tmp", "--eval_every", "5"])
    assert [e for e in range(12) if should_evaluate(e, 12, cfg)] == [0, 4, 9, 11]
    cfg1 = parse_args(["--path_to_datasets=/tmp"])
    assert all(should_evaluate(e, 12, cfg1) for e in range(12))        # по умолчанию как раньше

def test_adamw_is_fused_only_on_cuda():
    cfg = parse_args(["--path_to_datasets=/tmp"]); cfg.device = torch.device("cpu")
    assert not build_optimizer(torch.nn.Linear(2, 2), cfg).defaults.get("fused")
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3: реализация.**
  - `should_evaluate`: первая эпоха, последняя, и каждая `eval_every`-я; прежнее условие для `gatr_native_stf` / `gatr_harmonic_attn_lmax` сохраняется (оценка, только если оба условия разрешают).
  - В `train()` при `not should_evaluate(...)` пропускаются и `validate_epoch`, и MRE; в метриках `val_loss` отсутствует.
  - `build_optimizer`: `AdamW(..., fused=cfg.device.type == "cuda")`.
  - `train_epoch`: `GradScaler` включён, только если где-то идёт fp16 (`POSE3D_AMP=fp16` или `backbone_autocast_dtype(...) is torch.float16`); иначе обычный `backward()`.
- [ ] **Step 4:** Run тест + `tests/test_config_fields.py`. Expected: PASS.
- [ ] **Step 5:** commit `Trainer: --eval_every, fused AdamW, GradScaler only with fp16`.

---

### Task 5: рецепты и генератор кернелов; канарейка

**Files:**
- Create: `pose3d/scripts/sym_recipes.py`, `pose3d/scripts/make_sym_kernel.py`, `pose3d/scripts/kernel_assets/gatr_wheels.json`
- Test: `tests/test_sym_recipes.py`

**Interfaces:**
- Produces: `sym_recipes.flags(model: str, arm: str, seed: int = 0, fast: bool = True) -> list[str]`, `sym_recipes.run_name(model, arm, seed) -> str` = `psym10_{model}_{arm}_s{seed}`; `MODELS = ("gatr_cos", "dit", "i2s", "wignerd")`, `ARMS = ("roll", "upright")`.
- Produces: `make_sym_kernel.py --kind canary|timing|smoke|train|eval --model M --arm A --owner USER --accel t4x2|l4x4 --out DIR` пишет `kernel-metadata.json` и ноутбук.

Флаги (точные значения):

```
COMMON  = --dataset pascal --pascal_sym --pascal_train_fraction 0.1 --pascal_views_per_epoch 22500
          --encoder resnet50 --no-use_warp --no-use_synth --no-ema --no-pre_cache --fixed_val_noise
          --batch_size 64 --n_epochs 40 --optimizer adamw --lr 1e-4 --lr_scaling sqrt --lr_schedule cosine
          --warmup_epochs 0 --eval_every 5 --i2s_eval_rec_level 5 --ddp --sync_bn --seed <seed>
ARM     = roll: --pascal_roll uniform ; upright: --pascal_roll none
gatr_cos= --model clifford_flow --vector_field gatr --condition_head none --cond_tokens spherecloud
          --pose_tokens frame_pin --gatr_mv_channels 16 --gatr_s_channels 128 --gatr_heads 8
          --no-gatr_zero_readout --gatr_attention cosdir
dit     = --model dit_flow + архитектурные флаги (--dit_*, --n_cond_mv, --n_time_samples) кернела
          syfry5suvzovvakmuj/resnet-dit-seed1
i2s     = --model i2s_real + --grad_clip из AdamW-рецепта notebooks/i2s-symsol-runner.ipynb
wignerd = --model wignerd + флаги --lmax, --wigner_loss_weights, --wigner_loss_reduction, --grad_clip из
          notebooks/wignerd-runner-offline.ipynb
FAST    = --torch_compile (dit, i2s, wignerd); у gatr_cos dense / compile включены по умолчанию
fast=False добавляет --no-gatr_dense_linear --no-gatr_compile --no-backbone_bf16 и не добавляет --torch_compile
```

- [ ] **Step 1:** скачать исходники двух кернелов (`resnet-dit-seed1` на account1; `saudic/bottom5-gatr-cosdir-h8-constlr-e120-t4x2` на account4 ради метаданных T4×2) и вписать найденные флаги DiT, Wigner-D и `machine_shape` в `sym_recipes.py` / генератор как константы с комментарием об источнике.
- [ ] **Step 2: тест.**

```python
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("arm", ARMS)
def test_recipe_parses(model, arm):
    cfg = parse_args(["--path_to_datasets=/tmp", *flags(model, arm)])
    assert cfg.model.encoder == "resnet50" and cfg.train.n_epochs == 40 and cfg.train.batch_size == 64
    assert cfg.data.pascal_roll == ("uniform" if arm == "roll" else "none")
    assert not cfg.features.ema and not cfg.features.use_synth and not cfg.features.use_warp

def test_run_name():
    assert run_name("gatr_cos", "roll", 0) == "psym10_gatr_cos_roll_s0"
```

  Тест начнёт проходить после задачи 9 (флаги `--pascal_*`); до неё проверяется только `test_run_name`.
- [ ] **Step 3: генератор.** Ноутбук по образцу `pascal-full-gatr-cosdir-h8-l4x4`: ячейка проверки GPU (`assert torch.cuda.is_available()`, печать имён GPU), код репозитория как base64 от `git archive HEAD pose3d gpu_pool`, wheels GATr из `kernel_assets/gatr_wheels.json`, прогрев пакета данных, запуск команды с `WANDB_MODE=offline PACKED_MMAP=1`, лог в `/kaggle/working/<run>.log`. Источники данных: `syfry5suvzovvakmuj/ga-research-offline-deps`, `syfry5suvzovvakmuj/pascal3d-synth-pack`, `syfry5suvzovvakmuj/pascal3d`. `l4x4`: `machine_shape NvidiaL4` + competition `gemma-4-developer-agent`. `canary`: печатает GPU, наличие трёх датасетов, наличие ImageNet-весов ResNet-50 в офлайн-кэше torchvision и `real/real_train.idx.npy`; копирует `real_train.idx.npy` в `/kaggle/working`.
- [ ] **Step 4:** канарейка на account1, account2, avgurpetrovich, saudic, обе конфигурации `--accel`.

Run: `python3 gpu_pool/kg.py <account> kernels push -p <dir>`; затем `kernels status` до `COMPLETE`, `kernels output`.
Expected: для каждого аккаунта известны тип и число GPU, все датасеты видны, веса ResNet-50 найдены. Если весов нет — добавить в источники `samson12345423/ga-research-offline-deps-native-bottom2` и повторить. `real_train.idx.npy` сохранить в `pose3d/data_cache/` (в `.gitignore`).
- [ ] **Step 5:** commit `Sym recipes and Kaggle kernel generator`.

---

### Task 6: измерение скорости и проверка бюджета (точка остановки)

**Files:**
- Create: `pose3d/scripts/time_models.py`
- Create: `pose3d/reports/pascal_sym_speed.md`

**Interfaces:**
- Produces: строки лога `TIMING model=<m> mode=<base|fast> gpus=<n> train_step_ms=<x> predict_ms_per_img=<y> compile_s=<z> max_abs_diff=<d>`.

- [ ] **Step 1:** `time_models.py --models gatr_cos dit i2s wignerd --steps 30 --warmup 5`: строит модель по `flags(model, "roll", fast=...)`, синтетический батч (64 изображения 3×224×224, случайные повороты), меряет шаг обучения (forward + backward + optimizer) и `predict` на 64 изображениях с `n_samples=32` для потоков; `max_abs_diff` — расхождение `predict` base против fast при одинаковых весах и сиде. Отдельной строкой меряется режим `--backbone_fp16_fallback`, если на GPU нет родного bf16.
- [ ] **Step 2:** локальная проверка на CPU с `--steps 2 --warmup 1 --models dit`. Expected: две строки `TIMING`, код возврата 0.
- [ ] **Step 3:** кернел `--kind timing` на каждой конфигурации GPU, которую дала канарейка. Дождаться `COMPLETE`, забрать лог.
- [ ] **Step 4:** записать таблицу в `reports/pascal_sym_speed.md` и посчитать прогноз для каждого из 8 прогонов:
  `часы = (14 062 × train_step_ms + 2 × 17 840 × predict_ms_per_img) / 3.6e6 + compile_s / 3600`.
- [ ] **Step 5: правила приёмки.**
  - Оптимизация остаётся включённой в `FAST`, только если `train_step_ms` или `predict_ms_per_img` улучшились не меньше чем на 5 % и `max_abs_diff ≤ 1e-3` (fp32) либо, для autocast, медиана расхождения предсказаний ≤ 0.1°. Иначе флаг убирается из рецепта, причина пишется в отчёт.
  - Если прогноз одного прогона > 10 ч или сумма по 8 прогонам > 90 ч: **остановиться и показать пользователю таблицу с вариантами** (меньше сэмплов в финальной оценке, оценка отдельным кернелом `--kind eval`, другой GPU).
- [ ] **Step 6:** commit `Speed measurements for the four sym recipes`.

---

### Task 7: геометрия крена: `roll_crop`

**Files:**
- Create: `pose3d/datasets/pascal_sym.py`
- Test: `tests/test_pascal_sym_geometry.py`

**Interfaces:**
- Produces:

```python
def roll_camera(img_size: int, backproj: np.ndarray, theta: float) -> tuple[np.ndarray, np.ndarray]
    # (extrinsic 4x4, intrinsic 3x3)
def roll_crop(img: np.ndarray, shape_hw: tuple[int, int], bbox, principal_point, angle, cam, distance,
              theta: float, img_size: int = 224) -> tuple[np.ndarray, torch.Tensor, bool]
    # (кроп HxWx3 float32 в 0..1, rot 3x3 float32, oob)
def roll_matrix(theta: float) -> np.ndarray      # [[c, s, 0], [-s, c, 0], [0, 0, 1]]
```

Алгоритм `roll_camera` (сигнатура и тесты его не определяют):

```python
z, _ = _p.get_minimum_covering_sphere(backproj.transpose())
up = np.array([1.0, 0.0, 0.0])
y0 = up - np.dot(up, z) * z; y0 /= np.linalg.norm(y0)
x0 = -np.cross(y0, z)
c, s = np.cos(theta), np.sin(theta)
R = np.stack([c * y0 + s * x0, -s * y0 + c * x0, z], axis=0)       # порядок строк [y, x, z], как в image2sphere
bp = R @ backproj; bp = bp / bp[2:3]
f = 1.0 / np.max(np.hypot(bp[0], bp[1]))                           # описанная окружность: не зависит от theta
intrinsic = [[img_size * f / 2, 0, img_size / 2], [0, img_size * f / 2, img_size / 2], [0, 0, 1]]
```

`roll_crop` повторяет `_warp_to_224` из `datasets/packed.py` без отражения и сдвига bbox, с `roll_camera` вместо `get_desired_camera`, backend cv2 (`warpPerspective`, `BORDER_CONSTANT`, 0). `oob = True`, если хотя бы один из четырёх углов кропа, отображённых через `Pinv`, лежит вне `[0, W-1] × [0, H-1]`, либо результат содержит не-конечные числа.

- [ ] **Step 1: тесты** (образцы — два снимка фикстуры `tests/data/pascal3d_mini`, аннотации читаются как в `Pascal3DReal.__getitem__`).

```python
THETAS = [0.3, 1.2, 2.5, 4.0, 5.9]

def test_label_is_exact_roll(sample):
    _, r0, _ = roll_crop(*sample, theta=0.0)
    for th in THETAS:
        _, r, _ = roll_crop(*sample, theta=th)
        assert np.allclose(r.numpy() @ r0.numpy().T, roll_matrix(th), atol=1e-5)

def test_scale_does_not_depend_on_theta(sample):
    f0 = roll_camera(224, backproj(sample), 0.0)[1][0, 0]
    assert all(abs(roll_camera(224, backproj(sample), th)[1][0, 0] - f0) < 1e-9 * f0 for th in THETAS)

def test_image_is_the_rotated_upright_crop(sample):
    c0, _, _ = roll_crop(*sample, theta=0.0)
    disc = central_disc_mask(224, radius=100)
    for th in [0.5, 1.5708, 2.2]:
        c, _, _ = roll_crop(*sample, theta=th)
        errs = [np.abs(skimage.transform.rotate(c0, np.degrees(s * th), order=1) - c)[disc].mean() for s in (+1, -1)]
        assert min(errs) < 0.03 and max(errs) > 2 * min(errs)
        assert int(np.argmin(errs)) == IMAGE_ROLL_SIGN_INDEX      # один и тот же знак для всех theta

def test_upright_matches_image2sphere_up_to_zoom(sample):
    _, r0, _ = roll_crop(*sample, theta=0.0)
    assert np.allclose(r0.numpy(), Pascal3DReal(MINI, train=False, use_warp=False)[sample.index]["rot"].numpy(), atol=1e-5)

@pytest.mark.parametrize("bbox", [[0, 0, 50, 40], [10, 10, 10, 60], [-30, -20, 80, 90]])
def test_edge_and_degenerate_boxes_do_not_crash(sample, bbox):
    crop, rot, oob = roll_crop(*sample.with_bbox(bbox), theta=1.0)
    assert crop.shape == (224, 224, 3) and np.isfinite(rot.numpy()).all()
    assert oob or np.isfinite(crop).all()
```

  `IMAGE_ROLL_SIGN_INDEX` — константа модуля теста; её значение (0 или 1) определяется первым прогоном и фиксируется вместе с комментарием о направлении поворота картинки на экране.
- [ ] **Step 2:** Run `PYTHONPATH=. $PY -m pytest -q tests/test_pascal_sym_geometry.py`. Expected: FAIL (`No module named pose3d.datasets.pascal_sym`).
- [ ] **Step 3:** реализовать три функции.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** commit `pascal_sym: exact in-plane roll in the camera solve`.

---

### Task 8: разбиение и датасеты

**Files:**
- Modify: `pose3d/datasets/pascal_sym.py`
- Create: `pose3d/datasets/splits/pascal_train10_seed0.npz`
- Test: `tests/test_pascal_sym_data.py`

**Interfaces:**
- Consumes: `roll_crop` (задача 7); `real/real_train.idx.npy` и `real/real_train.bin` пакета (поля записи: `off, len, bbox, px, az, el, th, focal, viewport, dist, cls`; главная точка `(px, px)`, как в `PackedReal`).
- Produces:

```python
def split_indices(classes: np.ndarray, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]
    # (train, heldout): отсортированы, не пересекаются, вместе = arange(len(classes));
    # в классе берётся max(1, round(fraction * n_c)) снимков, rng = np.random.default_rng([seed, class])
class PascalSymTrain(Dataset):
    def __init__(self, pack_dir: str, indices: np.ndarray, roll: bool, views_per_epoch: int, img_size: int = 224)
    # len == views_per_epoch; i -> снимок indices[i % len(indices)]; theta = 2*pi*torch.rand(()) при roll, иначе 0
    # снимки декодируются один раз в __init__; возвращает dict(img, rot, cls[1]); атрибуты .indices, .roll
class PascalSymVal(Dataset):
    def __init__(self, pack_dir: str | None, heldout: np.ndarray | None, pascal_root: str | None, roll: bool,
                 img_size: int = 224, angle_seed: int = 0)
    # порядок: часть A (pack, heldout), затем часть B (Pascal3DReal(train=False), декодирование как upstream)
    # theta = 2*pi*np.random.default_rng([angle_seed, part, source_index]).random() при roll, иначе 0
    # возвращает dict(img, rot, cls[1], part (0 = A, 1 = B), theta float32 рад, oob bool); атрибут .roll
```

Файл разбиения: `splits/pascal_train10_seed0.npz` с массивами `train` (индексы) и `n_total` (длина индекса пакета, для которого он посчитан).

- [ ] **Step 1: тесты.** Помощник `make_mini_pack(tmp_path, n)` собирает пакет из `n` копий двух снимков фикстуры (dtype записи: `off <i8, len <i8, bbox <f8 (4,), px, az, el, th, focal, viewport, dist <f8, cls <i8`).

```python
def test_split_is_a_stratified_partition():
    classes = np.repeat(np.arange(12), [5, 40, 77, 100, 250, 13, 9, 1000, 31, 64, 128, 3])
    tr, ho = split_indices(classes, 0.1, 0)
    assert len(np.intersect1d(tr, ho)) == 0 and np.array_equal(np.sort(np.concatenate([tr, ho])), np.arange(len(classes)))
    counts = np.bincount(classes[tr], minlength=12)
    assert counts.tolist() == [1, 4, 8, 10, 25, 1, 1, 100, 3, 6, 13, 1]
    assert np.array_equal(tr, split_indices(classes, 0.1, 0)[0])            # детерминировано
    assert not np.array_equal(tr, split_indices(classes, 0.1, 1)[0])

def test_train_views_and_roll(tmp_path):
    ds = PascalSymTrain(make_mini_pack(tmp_path, 4), np.array([0, 3, 5]), roll=True, views_per_epoch=10)
    assert len(ds) == 10 and ds[0]["img"].shape == (3, 224, 224) and ds[0]["cls"].shape == (1,)
    assert not torch.allclose(ds[0]["rot"], ds[3]["rot"])                  # тот же снимок, другой угол
    up = PascalSymTrain(make_mini_pack(tmp_path, 4), np.array([0, 3, 5]), roll=False, views_per_epoch=10)
    assert torch.allclose(up[0]["rot"], up[3]["rot"]) and torch.allclose(up[0]["img"], up[3]["img"])

def test_workers_draw_different_angles(tmp_path):
    ds = PascalSymTrain(make_mini_pack(tmp_path, 4), np.array([0]), roll=True, views_per_epoch=8)
    rots = torch.cat([b["rot"] for b in DataLoader(ds, batch_size=2, num_workers=2)])
    assert len({tuple(r.flatten().round(decimals=4).tolist()) for r in rots}) == 8

def test_val_parts_and_fixed_angles(tmp_path):
    kw = dict(pack_dir=make_mini_pack(tmp_path, 4), heldout=np.array([1, 2, 4]), pascal_root=MINI)
    v = PascalSymVal(**kw, roll=True)
    assert len(v) == 3 + 2 and [int(v[i]["part"]) for i in range(5)] == [0, 0, 0, 1, 1]
    assert torch.equal(v[1]["img"], PascalSymVal(**kw, roll=True)[1]["img"])   # угол фиксирован
    u = PascalSymVal(**kw, roll=False)
    assert all(float(u[i]["theta"]) == 0.0 for i in range(5)) and float(v[0]["theta"]) != 0.0
    assert u[0]["oob"].dtype == torch.bool

def test_committed_split_matches_the_function():
    idx = pathlib.Path("data_cache/real_train.idx.npy")
    if not idx.exists(): pytest.skip("pack index not downloaded")
    tr, _ = split_indices(np.load(idx)["cls"], 0.1, 0)
    saved = np.load("pose3d/datasets/splits/pascal_train10_seed0.npz")
    assert np.array_equal(tr, saved["train"]) and int(saved["n_total"]) == len(np.load(idx))
    assert set(np.load(idx)["cls"][tr]) == set(range(12))
```

- [ ] **Step 2:** Run. Expected: FAIL (`cannot import name 'split_indices'`).
- [ ] **Step 3:** реализовать; сгенерировать `splits/pascal_train10_seed0.npz` из `data_cache/real_train.idx.npy` (получен в задаче 5).
- [ ] **Step 4:** Run. Expected: PASS, `test_committed_split_matches_the_function` не `skipped`.
- [ ] **Step 5:** commit `pascal_sym: stratified 10 % split, train and held-out val datasets`.

---

### Task 9: флаги и подключение к загрузчикам

**Files:**
- Modify: `pose3d/config.py` (`DataConfig`), `pose3d/datasets/pascal.py` (`create_dataloaders`), `pose3d/datasets/pascal_sym.py`
- Test: `tests/test_pascal_sym_wiring.py`, `tests/test_sym_recipes.py` (из задачи 5)

**Interfaces:**
- Produces: `DataConfig.pascal_sym: bool = False`, `pascal_roll: Literal["none", "uniform"] = "none"`, `pascal_train_fraction: float = 0.1`, `pascal_views_per_epoch: int = 22500`, `pascal_split_seed: int = 0`. Флаг `--pascal_heldout_val` из спека не вводится: часть A всегда входит в val при `--pascal_sym`.
- Produces: `pascal_sym.sym_datasets(cfg) -> tuple[PascalSymTrain, PascalSymVal]` (val для наблюдения: только часть B, в режиме своей ветки); `pascal_sym.sym_final_loaders(cfg) -> dict[str, DataLoader]` с ключами `"upright"`, `"roll"` (val целиком, под DDP — страйдовые шарды, как в `create_dataloaders`).

- [ ] **Step 1: тест.**

```python
def test_sym_datasets_follow_the_flags(tmp_path, monkeypatch):
    cfg = parse_args([f"--path_to_datasets={MINI}", "--pascal_sym", "--pascal_roll", "uniform",
                      "--pascal_views_per_epoch", "6", f"--synth_pack_dir={make_mini_pack(tmp_path, 20)}",
                      "--no-use_warp", "--no-use_synth", "--no-ddp"])
    train, monitor = sym_datasets(cfg)
    assert len(train) == 6 and len(monitor) == 2 and train.roll and monitor.roll
    finals = sym_final_loaders(cfg)
    assert set(finals) == {"upright", "roll"} and len(finals["roll"].dataset) == 40 - len(train.indices) + 2

def test_pascal_sym_rejects_warp_and_synth():
    with pytest.raises(ValueError):
        sym_datasets(parse_args(["--path_to_datasets=/tmp", "--pascal_sym"]))     # use_warp / use_synth включены по умолчанию
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** реализовать. В `create_dataloaders` ветка `cfg.data.pascal_sym` стоит перед обычным Pascal; путь к пакету — тот же `cfg.data.synth_pack_dir`, которым пользуется `_train_dataset`. Если `fraction == 0.1`, `seed == 0` и длина индекса пакета равна `n_total` из `splits/pascal_train10_seed0.npz`, а разбиение с файлом расходится — `RuntimeError`. `sym_final_loaders` читает `POSE3D_SYM_EVAL_LIMIT=<n>`: при заданном значении оба варианта val обрезаются до первых `n` образцов каждой части (только для дымовых прогонов; в лог пишется предупреждение).
- [ ] **Step 4:** Run оба теста. Expected: PASS, включая все 8 параметризаций `test_recipe_parses`.
- [ ] **Step 5:** commit `--pascal_sym flags and dataloader wiring`.

---

### Task 10: финальная оценка на двух вариантах val

**Files:**
- Create: `pose3d/engine/sym_eval.py`
- Modify: `pose3d/engine/metrics.py`, `pose3d/engine/trainer.py` (`train`), `pose3d/train.py` (`main`), `pose3d/config.py` (`RunConfig`)
- Test: `tests/test_sym_eval.py`

**Interfaces:**
- Consumes: `sym_final_loaders(cfg)` (задача 9).
- Produces:

```python
# metrics.py
def evaluate_fields(model, loader, cfg, n_samples: int, fields: tuple[str, ...]) -> dict[str, np.ndarray]
    # ключи "err" + fields; каждый массив собирается с рангов через gather_errors в одном порядке
# sym_eval.py
THETA_BINS = 12                                   # по 30 градусов
def sym_report(a: dict[str, np.ndarray]) -> dict[str, float]
    # ключи f"{subset}/{metric}": subset in all, A, B, inb (oob == False);
    # metric in median, class_mean_median, acc15, acc30, n; плюс f"theta{k:02d}/median", k = 0..11
def final_sym_evaluation(model, cfg, run) -> dict[str, dict[str, float]]
    # для variant in ("upright", "roll"): np.savez(<out>/<run_name>.sym_eval_<variant>.npz, err, cls, part, theta, oob)
    # и строка лога "SYM_FINAL variant=<v> subset=<s> median=<..> class_mean=<..> acc15=<..> acc30=<..> n=<..>"
```

- Produces: `RunConfig.sym_eval_only: bool = False`.

- [ ] **Step 1: тесты.**

```python
def _arrays():
    return dict(err=np.array([2., 4., 6., 8., 50., 70.]), cls=np.array([0, 0, 1, 1, 2, 2]),
                part=np.array([0, 0, 0, 1, 1, 1]), theta=np.deg2rad([10., 40., 100., 200., 300., 350.]),
                oob=np.array([False, False, True, False, False, True]))

def test_sym_report_values():
    r = sym_report(_arrays())
    assert r["all/median"] == 7.0 and r["all/n"] == 6
    assert r["all/class_mean_median"] == pytest.approx((3 + 7 + 60) / 3)
    assert r["A/median"] == 4.0 and r["B/median"] == 50.0
    assert r["inb/n"] == 4 and r["inb/median"] == 6.0
    assert r["all/acc15"] == pytest.approx(4 / 6) and r["all/acc30"] == pytest.approx(4 / 6)
    assert r["theta00/median"] == 2.0 and r["theta11/median"] == 70.0

def test_sym_report_is_order_invariant():
    a = _arrays(); p = np.random.default_rng(0).permutation(6)
    assert sym_report({k: v[p] for k, v in a.items()}) == sym_report(a)

def test_evaluate_fields_keeps_arrays_paired(monkeypatch):
    # model.predict возвращает GT, повёрнутый на угол, равный номеру образца в градусах;
    # gather_errors подменён на "склейку двух рангов в обратном порядке"
    out = evaluate_fields(fake_model, loader, cfg, n_samples=1, fields=("cls", "part", "theta", "oob", "idx"))
    assert len({len(v) for v in out.values()}) == 1
    assert np.allclose(out["err"], out["idx"], atol=1e-3)

def test_checkpoint_is_written_before_the_final_evaluation(tmp_path, monkeypatch):
    # final_sym_evaluation подменён на функцию, бросающую RuntimeError
    with pytest.raises(RuntimeError):
        train(model, train_loader, val_loader, optimizer, scheduler, criterion, None, cfg)
    assert (tmp_path / f"{cfg.run.run_name}.pre_eval.pth").exists()          # POSE3D_OUT_DIR = tmp_path
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** реализовать. В `train()` при `cfg.data.pascal_sym`: на ранге 0 сохранить `<run_name>.pre_eval.pth` (тот же формат, что `form_checkpoint`), затем вместо `final_evaluation` вызвать `final_sym_evaluation`. В `main()` при `--sym_eval_only`: загрузить `--path_to_checkpoint`, вызвать `final_sym_evaluation`, выйти без обучения.
- [ ] **Step 4:** Run тест + локальный сквозной прогон на CPU:

Run: `PYTHONPATH=. $PY -m pose3d --path_to_datasets tests/data/pascal3d_mini --synth_pack_dir <mini pack> --pascal_sym --pascal_roll uniform --pascal_views_per_epoch 8 --model dit_flow --encoder resnet50 --no-pretrained_backbone --no-use_warp --no-use_synth --no-ema --no-pre_cache --no-ddp --batch_size 4 --n_epochs 1 --eval_samples 2 --platform colab`
Expected: в выводе 8 строк `SYM_FINAL` (2 варианта × 4 подмножества), созданы два файла `.sym_eval_*.npz` и `.pre_eval.pth`.
- [ ] **Step 5:** commit `Final evaluation on upright and rolled held-out val`.

---

### Task 11: дымовой кернел и восемь обучений

**Files:**
- Create: `pose3d/reports/pascal_sym_runs.md` (журнал: кернел, аккаунт, GPU, время, статус)

- [ ] **Step 1:** дымовой кернел `--kind smoke` (GATr-cos, ветка `roll`, 1 эпоха, `--pascal_views_per_epoch 640`, `--eval_samples 4`, `POSE3D_SYM_EVAL_LIMIT=128`: по 128 образцов из частей A и B).
  Expected: `COMPLETE`, в логе 8 строк `SYM_FINAL`, строка о том, что поле скомпилировано, в output оба `.npz`. Время эпохи сверить с прогнозом задачи 6 (расхождение больше 30 % — разобраться до запуска основных прогонов).
- [ ] **Step 2:** запустить 8 кернелов `--kind train` (`psym10_{gatr_cos,dit,i2s,wignerd}_{roll,upright}_s0`). Распределение: оба прогона GATr-cos — на самую быструю конфигурацию по задаче 6; не больше 2 сессий на аккаунт; на saudic не больше 1 (аккаунт делится с коллегой).
- [ ] **Step 3:** следить через `KG_TIMEOUT=45 python3 gpu_pool/kg.py <account> kernels logs -f <owner/slug>` не чаще раза в 20 минут; каждое событие писать в `pascal_sym_runs.md`.
- [ ] **Step 4:** если кернел упал после сохранения `.pre_eval.pth` — доделать оценку кернелом `--kind eval` (`--sym_eval_only`) с этим кернелом в `kernel_sources`; если упал раньше — найти причину по логу (superpowers:systematic-debugging) и перезапустить.
- [ ] **Step 5:** забрать outputs (16 файлов `.npz`, логи) в `pose3d/runs/pascal_sym/` (в `.gitignore`).
  Expected: для каждой из 8 моделей есть оба варианта, в каждом `len(err) == 17 840` (точное число = `len(heldout) + 1 309`).
- [ ] **Step 6:** commit журнала `Sym runs log`.

---

### Task 12: отчёт

**Files:**
- Create: `pose3d/scripts/sym_report.py`, `pose3d/reports/pascal_sym_10pct.md`
- Test: `tests/test_sym_report_script.py`

**Interfaces:**
- Consumes: `sym_report` (задача 10), файлы `<run_name>.sym_eval_<variant>.npz`.
- Produces: `sym_report.verdict(table: dict) -> dict` с ключами `gap_ff`, `gap_tt`, `delta`, `best_other_ff`, `best_other_tt`, `status`.

Правила (из спека, §6): метрика — `all/class_mean_median`; FF = ветка `upright` на `val-upright`, TT = `roll` на `val-roll`, FT = `upright` на `val-roll`, TF = `roll` на `val-upright`; `gap = GATr-cos − min(остальные три)`; `delta = gap_ff − gap_tt`; `status = "confirmed"` при `delta > 1.0`, `"rejected"` при `delta < -1.0`, иначе `"needs_seeds"`.

- [ ] **Step 1: тест.**

```python
def test_verdict():
    t = {"gatr_cos": dict(FF=12.0, TT=14.0), "dit": dict(FF=10.0, TT=15.0),
         "i2s": dict(FF=11.0, TT=16.0), "wignerd": dict(FF=10.5, TT=15.5)}
    v = verdict(t)
    assert v["gap_ff"] == 2.0 and v["gap_tt"] == -1.0 and v["delta"] == 3.0 and v["status"] == "confirmed"
    t["gatr_cos"]["TT"] = 16.5
    assert verdict(t)["status"] == "needs_seeds"                     # delta = 0.5
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** реализовать скрипт: `--inputs pose3d/runs/pascal_sym --out reports/pascal_sym_10pct.md`. Отчёт содержит: таблицу 4 модели × FF / FT / TF / TT (class-mean median, медиана, acc@15, acc@30); те же числа по частям A и B и без `oob`; долю `oob`; кривые «ошибка от θ» (PNG) для обеих веток; `verdict`; список оговорок (один сид, крен только SO(2), кадрирование отличается от стандартного Pascal).
- [ ] **Step 4:** Run тест, затем скрипт на реальных outputs. Expected: PASS; отчёт создан, числа в таблице совпадают со строками `SYM_FINAL` логов (проверить на двух прогонах вручную).
- [ ] **Step 5:** при `status == "needs_seeds"`: запустить сиды 1 и 2 для GATr-cos и лучшей из остальных моделей в обеих ветках (8 прогонов), пересчитать отчёт со средним и разбросом по сидам.
- [ ] **Step 6:** commit `Report: symmetrised PASCAL3D+ 10 %`.
