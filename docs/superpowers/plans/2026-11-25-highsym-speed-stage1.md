# Ускорение перед обучением на high-symmetry-PASCAL3D+, этап 1 (диагноз) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** тренер читает high-symmetry-PASCAL3D+, умеет продолжать прогон с поэпоховой контрольной точки и раскладывает время шага, старта и оценки по частям; серия коротких прогонов D0–D3 на Kaggle даёт таблицу «до» и называет причину расхождения прогноза этапа 1.

**Architecture:** новый датасет `pascal_highsym` входит в `create_dataloaders` двумя путями — обычный `DataLoader` и весь набор в uint8 на GPU (`GpuBatches`), с побитово одинаковыми батчами. Замер — модуль `engine/timing.py` (глобальный таймер, ничего не делающий, пока не включён флагом) плюс скрипт `highsym_bench.py`, который гоняет настоящий `python -m pose3d` по списку конфигураций и собирает строки таймеров в `bench.json`. Ядра Kaggle собирает `make_speed_kernel.py` из частей `make_sym_kernel.py`.

**Tech Stack:** Python 3.12, PyTorch 2.10 (DDP, `Module.compile()`), NumPy, OpenCV, pytest, Kaggle API через `gpu_pool/kg.py`.

**Spec:** `docs/superpowers/specs/2026-11-25-highsym-speed-design.md` (разделы 3–5). ТЗ: `docs/tasks/2026-11-25-speed-optimization-tz.md` — ограничения раздела 6 и справка раздела 9 действуют целиком.

## Global Constraints

- Все пути ниже относительно `pose3d/` в worktree `/home/bebra/GA-Research/.claude/worktrees/pascal-sym` (ветка `pascal-sym`).
- Тесты: из `pose3d/`, `PY=~/.cache/pypoetry/virtualenvs/3d-pose-estimation-exps-BNRy7XCQ-py3.12/bin/python`, `PYTHONPATH=.:$HOME/.cache/pascal-sym-pydeps $PY -m pytest ...`. Для задачи достаточно её файлов тестов; полный набор (448 passed, 1 skipped до этой работы, 11–20 минут) — один раз, в задаче 8.
- Сначала падающий тест, потом код. Локально GPU нет: всё, что требует GPU, меряется на Kaggle.
- Каждое новое поведение — за флагом, по умолчанию выключенным. Команды `sym_recipes.flags(...)` и остальных рецептов не меняются; `scripts/sym_recipes.py` не редактируется.
- Протокол не трогать: ResNet-50 ImageNet, batch 64, AdamW, lr 1e-4 × sqrt(batch / 32), cosine, без warmup и EMA; потоки — 32 выборки, 20 шагов Эйлера, медоид; сеточные модели — argmax на уровне 5.
- Числа датасета: обучение 18 371 + 73 484 = 91 855; проверка 1 309 + 5 236 = 6 545; 224×224, один канал.
- Git: только локальные коммиты в `pascal-sym`; `git push` не выполняется. Сообщения коммитов на английском, в конце `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`.
- Kaggle: только `python3 /home/bebra/GA-Research/.claude/worktrees/pose-pe/gpu_pool/kg.py <аккаунт> ...`; файлы токенов не читать; ядра и датасеты приватные, офлайн, образ `make_sym_kernel.IMAGE`; не больше 2 GPU-сессий на аккаунт. Аккаунты: `account3` = `saudabubin`, `account4` = `saudic`, `account5` = `avgurpetrovich`, `account6` = `keemly`, `account1` = `syfry5suvzovvakmuj`, `account2` = `samson12345423`.
- Копии датасета разрешены только на `account3`, `account4`, `account5`.
- Квота этапа: не больше 8 ч; ядро не длиннее 40 минут. Перед каждым ядром и после него — `kg.py <аккаунт> quota --format json`, остаток записывается в журнал (задача 9). Если квота этапа исчерпана — остановиться и показать пользователю, что измерено.
- `kernels push` может вернуть ошибку при запустившемся ядре: перед повтором — `kernels status`. Вывод качать только по шаблону: `kernels output ... --file-pattern 'bench.*json|canary.*json'`.

## Отступления от спека (осознанные)

- Таймеры бэкбона, поля и медоида ставятся не правкой кода моделей, а снаружи — `timing.instrument(model)` подменяет класс модуля на подкласс с обёрнутым `__call__` (тот же приём, что `i2s_real._autocast_class`). Причина: у Image2Sphere и Wigner-D энкодер вызывается внутри пакета `image2sphere`, а обёртка `__call__` лежит снаружи скомпилированного `_call_impl`. Включается только при `--step_timing > 0`.
- Из видов ядер спека здесь делаются `canary` и `bench`; `equal` и `epoch` относятся к этапам 2 и 3.
- «Оценка потоков: один ранг против всех» и «один GPU против DDP» — одна конфигурация `one_gpu`: она даёт и шаг без DDP, и оценку одним рангом.
- При `--resume_from` в прогоне с `--epoch_checkpoint` ранг 0 восстанавливает состояние генератора из контрольной точки. Под DDP остальные ранги стартуют с `seed + rank`, поэтому продолжение под DDP совпадает с непрерывным прогоном статистически, не побитово; побитовое равенство проверяется тестом в одном процессе.

## Review Focus

- `--highsym_preload gpu` обязан расходовать глобальный генератор так же, как `DataLoader` (одно целое на каждый `iter`): иначе шум потоков разойдётся между путями и сравнения «с опцией / без» потеряют смысл. Тест — задача 3.
- Последний неполный батч и шард проверки под DDP: каждое изображение проверки ровно в одном ранге, сумма по рангам 6 545 (в тесте — размер мини-набора). Тест — задача 2.
- `--highsym_dir` не задан и подходящих каталогов ноль или больше одного: понятная ошибка с перечнем найденного, а не чтение первого попавшегося. Тест — задача 2.
- Контрольная точка, недописанная из-за убитой сессии: в каталоге не должно остаться `<run>.latest.pth` половинного размера (запись через временный файл). Тест — задача 4.
- Таймер выключен: `train_epoch` и оценка не вызывают `torch.cuda.synchronize` и не меняют порядок батчей. Тест — задача 5.

---

### Task 1: флаги и чтение поля `variant`

**Files:**
- Modify: `pose3d/config.py` (`RunConfig`, `DataConfig`, `I2SConfig`), `pose3d/tools/high_sym/reader.py`
- Test: `tests/test_highsym_wiring.py` (новый), `tests/test_high_sym_dataset.py`

**Interfaces:**
- Produces (флаги, у каждого комментарий в стиле `config.py`):
  - `RunConfig.dataset` — в `Literal` добавлено `"pascal_highsym"`;
  - `RunConfig.epoch_checkpoint: bool = False`, `RunConfig.step_timing: int = 0`, `RunConfig.bench_steps: int = 0`, `RunConfig.bench_eval_images: int = 0`;
  - `DataConfig.highsym_dir: Optional[str] = None`, `DataConfig.highsym_preload: Literal["none", "gpu"] = "none"`, `DataConfig.highsym_preload_dir: Optional[str] = None`;
  - `I2SConfig.i2s_freeze_unused: bool = False`.
  - `HighSymPascal.__getitem__` отдаёт ещё `variant`: `torch.long`, скаляр, 0 — `orig`, 1 — `uniform`.
- `parse_args` бросает `ValueError`, если `--epoch_checkpoint` задан без `--run_name`.

- [ ] **Step 1: тесты.**

```python
def test_defaults_are_off():
    cfg = parse_args(["--path_to_datasets=/tmp"])
    assert cfg.run.dataset == "pascal" and not cfg.run.epoch_checkpoint
    assert (cfg.run.step_timing, cfg.run.bench_steps, cfg.run.bench_eval_images) == (0, 0, 0)
    assert cfg.data.highsym_dir is None and cfg.data.highsym_preload == "none" and not cfg.i2s.i2s_freeze_unused

def test_highsym_flags_parse():
    cfg = parse_args(["--path_to_datasets=/tmp", "--dataset", "pascal_highsym", "--highsym_dir", "/x",
                      "--highsym_preload", "gpu", "--step_timing", "10", "--bench_steps", "150",
                      "--bench_eval_images", "128", "--epoch_checkpoint", "--run_name", "r"])
    assert cfg.run.dataset == "pascal_highsym" and cfg.data.highsym_preload == "gpu" and cfg.run.epoch_checkpoint

def test_epoch_checkpoint_needs_a_run_name():
    with pytest.raises(ValueError):
        parse_args(["--path_to_datasets=/tmp", "--epoch_checkpoint"])
```

В `tests/test_high_sym_dataset.py` добавить: `HighSymPascal(root, "train", "orig")[0]["variant"] == 0`, у `"uniform"` — 1, `dtype == torch.long`, форма `()`.

- [ ] **Step 2:** запустить оба файла, убедиться, что новые тесты падают.
- [ ] **Step 3:** добавить поля и проверку; в `reader.py` — поле `variant` из `VARIANTS.index(variant)`.
- [ ] **Step 4:** `tests/test_highsym_wiring.py tests/test_high_sym_dataset.py tests/test_config_fields.py tests/test_sym_recipes.py` — PASS.
- [ ] **Step 5:** коммит `Config: flags of the high-symmetry speed work; HighSymPascal items carry the variant`.

### Task 2: датасет в `create_dataloaders` (обычный загрузчик)

**Files:**
- Create: `pose3d/datasets/highsym.py`
- Modify: `pose3d/datasets/pascal.py` (`create_dataloaders`), `pose3d/engine/trainer.py:384` (имена классов в финальной таблице)
- Test: `tests/test_highsym_wiring.py`

**Interfaces:**
- Consumes: флаги задачи 1; `HighSymPascal(root, split, variant, train10=None)`.
- Produces:
  - `highsym.find_root(cfg) -> str`: `cfg.data.highsym_dir`, иначе единственный каталог под `/kaggle/input`, где рядом лежат `index.npy` и `images.bin`; ноль или несколько — `FileNotFoundError` с перечнем найденного. Корень поиска — аргумент `search="/kaggle/input"` (для теста).
  - `highsym.highsym_datasets(cfg) -> (train, val)`: `ConcatDataset` из `orig` и `uniform` для `train` и для `val`; при `cfg.run.bench_eval_images = M > 0` проверка — первые M изображений каждого варианта.
  - В `create_dataloaders` ветка `cfg.run.dataset == "pascal_highsym"` перед веткой `pascal_sym`; дальше общий код (сэмплер, шард, `DataLoader`) без изменений.
  - Финальная таблица по классам для `pascal_highsym` печатает имена `PASCAL3D_CLASSES`.

- [ ] **Step 1: тесты** (мини-набор — фикстура `root` из `tests/test_high_sym_dataset.py`: 4 + 16 обучающих, 2 + 8 проверочных).

```python
def _cfg(root, *extra):
    return parse_args(["--path_to_datasets=/tmp", "--dataset", "pascal_highsym", f"--highsym_dir={root}",
                       "--no-ddp", "--num_workers", "0", "--batch_size", "4", *extra])

def test_sizes_and_variant(root):
    train, val = highsym_datasets(_cfg(root))
    assert len(train) == 20 and len(val) == 10
    assert sorted(int(val[i]["variant"]) for i in range(10)) == [0, 0] + [1] * 8

def test_create_dataloaders_reads_highsym(root):
    train_loader, val_loader = create_dataloaders(_cfg(root))
    batch = next(iter(train_loader))
    assert batch["img"].shape == (4, 3, 224, 224) and batch["rot"].shape == (4, 3, 3) and batch["cls"].shape == (4, 1)
    assert sum(len(b["img"]) for b in val_loader) == 10

def test_bench_eval_images_keeps_the_first_of_each_variant(root):
    _, val = highsym_datasets(_cfg(root, "--bench_eval_images", "1"))
    assert [int(val[i]["variant"]) for i in range(len(val))] == [0, 1]

def test_ddp_shards_cover_the_validation_set_once(root):
    seen = []
    for rank in range(3):
        cfg = _cfg(root); cfg.world_size, cfg.rank = 3, rank; cfg.train.batch_size = 6
        _, val_loader = create_dataloaders(cfg)
        seen += [(int(v), int(s), int(w)) for b in val_loader for v, s, w in zip(b["variant"], b["src"], b["view"])]
    assert len(seen) == 10 and len(set(seen)) == 10

def test_find_root(tmp_path, root):
    assert find_root(_cfg(root)) == str(root)
    cfg = parse_args(["--path_to_datasets=/tmp", "--dataset", "pascal_highsym"])
    with pytest.raises(FileNotFoundError):
        find_root(cfg, search=str(tmp_path / "empty"))
    # два каталога с index.npy + images.bin под одним корнем -> FileNotFoundError, в сообщении оба пути
```

- [ ] **Step 2:** убедиться, что падают.
- [ ] **Step 3:** написать `datasets/highsym.py` и ветку в `create_dataloaders`.
- [ ] **Step 4:** `tests/test_highsym_wiring.py tests/test_pascal_sym_wiring.py` — PASS.
- [ ] **Step 5:** коммит `Trainer reads high-symmetry-PASCAL3D+ (--dataset pascal_highsym)`.

### Task 3: весь датасет на GPU (`--highsym_preload gpu`)

**Files:**
- Create: `pose3d/datasets/highsym_gpu.py`
- Modify: `pose3d/datasets/pascal.py` (`create_dataloaders`), `pose3d/engine/distributed.py` (`maybe_relaunch`)
- Test: `tests/test_highsym_gpu.py` (новый)

**Interfaces:**
- Consumes: `highsym.highsym_datasets(cfg)`, `find_root(cfg)`.
- Produces:
  - `highsym_gpu.FIELDS = ("rot", "cls", "src", "view", "variant")`.
  - `highsym_gpu.prepare(cfg) -> str`: декодирует обучение и проверку (после `bench_eval_images`) один раз, пул потоков (`cv2.imdecode` отпускает GIL); пишет в каталог `cfg.data.highsym_preload_dir` или `$POSE3D_PRELOAD_DIR`, иначе `/dev/shm/pose3d_highsym_<pid>`: `train.u8.npy`, `val.u8.npy` (uint8, `(N, 224, 224)`) и `train.npz`, `val.npz` с полями `FIELDS`; возвращает каталог. Порядок строк — порядок `ConcatDataset`.
  - `highsym_gpu.GpuBatches(images, fields, sampler, batch_size, dataset)`: `images` — uint8 `(N, 224, 224)` на устройстве, `fields` — словарь тензоров на устройстве; атрибуты `sampler`, `dataset`, `batch_size`; `__len__` = `ceil(len(sampler) / batch_size)`; `__iter__` сначала расходует одно целое из глобального генератора (`torch.empty((), dtype=torch.int64).random_()`, как `_BaseDataLoaderIter`), затем отдаёт словари: `img` float32 `(B, 3, 224, 224)` = `uint8 / 255` на три канала, остальные поля в формах обычного загрузчика (`cls` — `(B, 1)`).
  - `highsym_gpu.loaders(cfg) -> (train, val)`: читает каталог `prepare`, переносит на `cfg.device` (или CPU, если `cfg.device is None`) кусками по 4096 изображений; обучение — полный массив и тот же сэмплер, что строит `create_dataloaders` (`DistributedSampler(..., drop_last=True)` под DDP, иначе `RandomSampler`); проверка — срез `[rank::world_size]` и `SequentialSampler`.
  - `maybe_relaunch`: при `pascal_highsym` и `highsym_preload == "gpu"` родитель вызывает `prepare(cfg)` и добавляет рангам `--highsym_preload_dir=<каталог>`. В одном процессе `create_dataloaders` вызывает `prepare` сам, если каталог не задан.

- [ ] **Step 1: тесты.**

```python
def _both(root, *extra):
    flags = ["--path_to_datasets=/tmp", "--dataset", "pascal_highsym", f"--highsym_dir={root}", "--no-ddp",
             "--num_workers", "0", "--batch_size", "4", *extra]
    return parse_args(flags), parse_args([*flags, "--highsym_preload", "gpu"])

def test_batches_and_rng_use_match_the_dataloader(root, tmp_path, monkeypatch):
    monkeypatch.setenv("POSE3D_PRELOAD_DIR", str(tmp_path / "pre"))
    plain, fast = _both(root)
    for which in (0, 1):                                   # train (shuffled), val (in order)
        torch.manual_seed(5); a = list(create_dataloaders(plain)[which]); ra = torch.rand(3)
        torch.manual_seed(5); b = list(create_dataloaders(fast)[which]); rb = torch.rand(3)
        assert len(a) == len(b) and torch.equal(ra, rb)
        for x, y in zip(a, b):
            assert set(x) == set(y)
            assert all(torch.equal(x[k], y[k]) and x[k].dtype == y[k].dtype for k in x)

def test_second_epoch_reshuffles_like_the_dataloader(root, tmp_path, monkeypatch): ...   # два iter() подряд, оба пути равны

def test_ddp_sampler_and_shards(root, tmp_path, monkeypatch):
    # world_size 2: для rank 0 и 1 батчи обоих путей равны; set_epoch(1) меняет порядок одинаково;
    # проверочные (variant, src, view) двух рангов — 10 разных

def test_prepare_writes_uint8_once(root, tmp_path, monkeypatch):
    # train.u8.npy: dtype uint8, shape (20, 224, 224); второй вызов prepare с тем же каталогом не декодирует заново

def test_bench_eval_images_applies_to_the_preloaded_validation_set(root, tmp_path, monkeypatch): ...   # M=1 -> 2 изображения
```

- [ ] **Step 2:** убедиться, что падают.
- [ ] **Step 3:** написать `highsym_gpu.py`, ветку в `create_dataloaders`, вызов в `maybe_relaunch`.
- [ ] **Step 4:** `tests/test_highsym_gpu.py tests/test_highsym_wiring.py` — PASS.
- [ ] **Step 5:** коммит `High-symmetry PASCAL3D+ held on the GPU (--highsym_preload gpu), batches equal to the loader's`.

### Task 4: чекпойнт по эпохам и продолжение

**Files:**
- Modify: `pose3d/engine/trainer.py` (блок `gatr_native_stf`, строки 239–251; блок `resume_from`, строки 181–191)
- Test: `tests/test_epoch_checkpoint.py` (новый)

**Interfaces:**
- Produces:
  - `trainer.save_epoch_checkpoint(model, optimizer, scheduler, ema, cfg, next_epoch: int, directory: Path) -> Path`: пишет `<directory>/<cfg.run.run_name>.latest.pth` через файл `.partial` и `os.replace`; содержимое — как у нынешнего блока `gatr_native_stf` (`model`, `optimizer`, `scheduler`, `config`, `next_epoch`, `torch_rng`, `cuda_rng`, при EMA — `ema`).
  - `train()`: ранг 0 вызывает её после каждой эпохи, если `cfg.flow.gatr_native_stf` (каталог `$NATIVE_STF_CHECKPOINT_DIR` или `/kaggle/working`, строка `NATIVE_STF_CHECKPOINT ...` как раньше) или `cfg.run.epoch_checkpoint` (каталог `sym_eval.out_dir(cfg)`, строка `EPOCH_CHECKPOINT epoch=<n> path=<p> bytes=<size>`).
  - При `--resume_from` и `cfg.run.epoch_checkpoint` ранг 0 восстанавливает `torch_rng` (и `cuda_rng` на GPU). Без флага продолжение ведёт себя как раньше.

- [ ] **Step 1: тесты.** Модель — `torch.nn.Linear` в обёртке с `compute_loss(img, rot, criterion)` и шумом из `torch.randn` (чтобы восстановление генератора было видно); загрузчик — `DataLoader` с `shuffle=True` над 8 случайными примерами; `cfg` — как `tests/test_trainer_speed.py::_cfg` с `--no-ema --warmup_epochs 0 --no-ddp --eval_every 100 --run_name ck`, оценка и финальная оценка заглушены `monkeypatch`, `POSE3D_OUT_DIR=tmp_path`.

```python
def test_resume_continues_bit_for_bit(tmp_path, monkeypatch):
    straight = run(n_epochs=2)                                              # веса после двух эпох подряд
    run(n_epochs=2, extra=["--epoch_checkpoint", "--stop_after_epoch", "1"])
    resumed = run(n_epochs=2, extra=["--epoch_checkpoint", f"--resume_from={tmp_path}/ck.latest.pth"])
    assert all(torch.equal(straight[k], resumed[k]) for k in straight)

def test_checkpoint_is_written_atomically(tmp_path, monkeypatch):
    # torch.save подменён так, что бросает после частичной записи: ck.latest.pth не существует (или остался прежним)

def test_no_checkpoint_without_the_flag(tmp_path, monkeypatch): ...        # каталог пуст после прогона

def test_native_stf_still_writes_its_checkpoint(tmp_path, monkeypatch):    # NATIVE_STF_CHECKPOINT_DIR, строка в выводе
```

- [ ] **Step 2:** убедиться, что падают.
- [ ] **Step 3:** вынести запись в `save_epoch_checkpoint`, добавить вызов по флагу и восстановление генератора.
- [ ] **Step 4:** `tests/test_epoch_checkpoint.py tests/test_trainer_speed.py tests/test_native_stf.py` — PASS.
- [ ] **Step 5:** коммит `Per-epoch checkpoint behind --epoch_checkpoint; resume restores rank 0's RNG`.

### Task 5: таймеры (`--step_timing N`) и короткие прогоны (`--bench_steps`)

**Files:**
- Create: `pose3d/engine/timing.py`
- Modify: `pose3d/engine/trainer.py` (`_compute_loss`, `train_epoch`, `train`), `pose3d/engine/metrics.py` (`_evaluation_errors`), `pose3d/engine/distributed.py`, `pose3d/train.py` (`main`, `instantiate`)
- Test: `tests/test_step_timing.py` (новый)

**Interfaces:**
- Produces в `engine/timing.py`:
  - `SKIP = 5` — первые шаги эпохи (и первый батч оценки) в медианы не входят.
  - `TIMER` — единственный экземпляр `StepTimer`; `configure(every: int, device)`; `TIMER.enabled` (`every > 0`).
  - `TIMER.batches(loader)` — при выключенном таймере возвращает сам `loader`; иначе генератор: перед каждым `next` решает, измеряемый ли шаг (`index >= SKIP and index % every == 0`), и пишет время ожидания в часть `data`.
  - `section(name)` — контекст; вне измеряемого шага ничего не делает; на измеряемом вызывает `torch.cuda.synchronize(device)` (на CPU — нет) на входе и выходе и прибавляет время к части `name` (повторные входы суммируются: поле вызывается 20 раз за предсказание).
  - `TIMER.end_step()` — закрывает шаг: общее время шага (измеряемого — с синхронизацией, обычного — без).
  - `TIMER.report(tag, **extra) -> str` и сброс: строка `STEP_TIMING k=v ...` или `EVAL_TIMING k=v ...`; `parse_line(line) -> (tag, dict) | None` — обратное преобразование (числа — `float`).
  - `mark(name)` — отметка старта: секунды от `float(os.environ["POSE3D_T0"])`; `startup_line() -> str` — `STARTUP rank_main=.. data=.. model=.. first_step=.. epoch1=..`.
  - `instrument(model)` — идемпотентно: энкодер (`model.net.encoder`, иначе `model.adapter.backbone`, иначе `model.adapter.adapter.backbone`; не найден — `ValueError`) получает часть `backbone`; `model.vector_field`, если есть, — `field`; `model.net`, если есть, — `net`; метод `model._medoid`, если есть, — `medoid`. Подмена — подкласс с обёрнутым `__call__`, ключи `state_dict` не меняются.
  - `compiled_line(model, point: str) -> str` — `COMPILED point=<p> modules=<имена через запятую, у которых _compiled_call_impl не None> unique_graphs=<счётчик dynamo или -1>`.
- Строка эпохи (ранг 0, медианы измеряемых шагов, мс): `STEP_TIMING epoch=<n> steps=<k> measured=<m> plain_ms=<среднее обычных шагов> wall_ms=<медиана измеряемых> data_ms to_gpu_ms backbone_ms head_ms backward_ms optim_ms other_ms data_max_ms first_steps_s`. Здесь `head = forward − to_gpu − backbone`, `other = wall − сумма частей`, `data_max_ms` — максимум `data_ms` по рангам, `first_steps_s` — сумма первых `SKIP` шагов.
- Строка оценки: `EVAL_TIMING n_samples=<k> images=<n> total_s first_batch_s ms_per_img data_ms predict_ms backbone_ms field_ms medoid_ms net_ms` (`ms_per_img` — время без первого батча, делённое на число изображений без первого батча, по всем рангам вместе; частей, которых у модели нет, в строке нет).
- Изменения тренера: части `to_gpu` (в `_compute_loss` вокруг переносов), `forward`, `backward`, `optim` в `train_epoch`; `--bench_steps N` обрывает эпоху после N шагов; `main` выставляет `os.environ.setdefault("POSE3D_T0", str(time.time()))` первой строкой и при `step_timing > 0` вызывает `configure`, `instrument`, печатает `COMPILED` после `build_step`, после первого шага обучения и после первой оценки, `STARTUP` — после первой эпохи.
- `distributed.all_reduce_max(values, cfg) -> list[float]` — по образцу `all_reduce_sum`.

- [ ] **Step 1: тесты** (всё на CPU; время подменяется счётчиком через `monkeypatch.setattr(timing, "_now", ...)`, чтобы числа были точными).

```python
def test_disabled_timer_is_inert(monkeypatch):
    calls = []; monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: calls.append(1))
    timing.configure(0, torch.device("cpu"))
    loader = [1, 2, 3]
    assert timing.TIMER.batches(loader) is loader
    with timing.section("x"): pass
    assert not calls and not timing.TIMER.enabled

def test_parts_add_up_to_the_measured_step(monkeypatch):
    # every=2, 12 шагов по фиктивным часам: data 1, to_gpu 2, backbone 3, forward 10, backward 4, optim 5
    row = timing.parse_line(timing.TIMER.report("STEP_TIMING", epoch=1))[1]
    assert row["head_ms"] == 5000 and row["other_ms"] == 0 and row["measured"] == 3   # шаги с номерами 6, 8, 10 (SKIP = 5)

def test_report_round_trips():
    assert timing.parse_line("STEP_TIMING epoch=2 wall_ms=12.5 data_ms=0.3") == ("STEP_TIMING", {"epoch": 2.0, "wall_ms": 12.5, "data_ms": 0.3})
    assert timing.parse_line("Training on cuda epoch 1") is None

@pytest.mark.parametrize("flags", [MODEL["dit"], MODEL["gatr_cos"], MODEL["i2s"], MODEL["wignerd"]])
def test_instrument_finds_the_backbone_and_keeps_the_state_dict(flags):
    # build_model(..., --no-pretrained_backbone); ключи state_dict до и после instrument равны; повторный вызов ничего не меняет;
    # измеряемый predict на 2 изображениях даёт часть backbone > 0, у потоков ещё field и medoid (n_samples=2), у сеточных — net

def test_bench_steps_cuts_the_epoch():
    # train_epoch над списком из 10 батчей и --bench_steps 3 делает 3 шага оптимизатора

def test_trainer_prints_one_line_per_epoch(capsys, root):
    # настоящий main(): pascal_highsym на мини-наборе, dit_flow без весов, --n_epochs 2 --step_timing 1 --bench_steps 2
    # в выводе 2 строки STEP_TIMING, >= 2 строки EVAL_TIMING, 1 строка STARTUP, >= 3 строки COMPILED, все разбираются parse_line
```

- [ ] **Step 2:** убедиться, что падают.
- [ ] **Step 3:** написать `engine/timing.py`, затем вставки в тренер, оценку и `main`.
- [ ] **Step 4:** `tests/test_step_timing.py tests/test_trainer_speed.py tests/test_model_speed_flags.py tests/test_highsym_wiring.py` — PASS.
- [ ] **Step 5:** коммит `Step, start-up and evaluation timers behind --step_timing; --bench_steps for short runs`.

### Task 6: заморозка неиспользуемого параметра (`--i2s_freeze_unused`)

**Files:**
- Modify: `pose3d/models/i2s_real.py`, `pose3d/models/wignerd.py`, `pose3d/models/__init__.py` (`_i2s_real`, `_wignerd`)
- Test: `tests/test_model_speed_flags.py`

**Interfaces:**
- Produces: параметр конструктора `freeze_unused: bool = False` у `I2SReal` и `WignerD`; при `True` — `net.feature_sphere.bias.requires_grad_(False)`. Ключи `state_dict` прежние.

- [ ] **Step 1: тест.**

```python
@pytest.mark.parametrize("model", ["i2s", "wignerd"])                    # ключи sym_recipes.MODEL
def test_freeze_unused_leaves_no_parameter_without_a_gradient(model):
    flags = [*MODEL[model], "--encoder", "resnet50", "--no-pretrained_backbone"]
    plain, frozen = build(flags), build([*flags, "--i2s_freeze_unused"])      # build — помощник этого файла
    rot = torch.linalg.qr(torch.randn(2, 3, 3))[0]; rot = rot * torch.linalg.det(rot).view(-1, 1, 1)
    for m in (plain, frozen):
        m.compute_loss(torch.rand(2, 3, 224, 224), rot).backward()
    assert [n for n, p in plain.named_parameters() if p.requires_grad and p.grad is None] == ["net.feature_sphere.bias"]
    assert [n for n, p in frozen.named_parameters() if p.requires_grad and p.grad is None] == []
    assert list(plain.state_dict()) == list(frozen.state_dict())
```

- [ ] **Step 2:** убедиться, что падает. Если первое утверждение даёт другой список — остановиться и записать, какие параметры на самом деле без градиента: это меняет конфигурацию `freeze_unused` в D2.
- [ ] **Step 3:** добавить параметр и проводку из `cfg.i2s.i2s_freeze_unused`.
- [ ] **Step 4:** `tests/test_model_speed_flags.py tests/test_wignerd.py tests/test_i2s_symsol.py` — PASS.
- [ ] **Step 5:** коммит `Image2Sphere trunk: --i2s_freeze_unused freezes the parameter that takes no part in the forward`.

### Task 7: `highsym_bench.py` и `make_speed_kernel.py`

**Files:**
- Create: `scripts/highsym_bench.py`, `scripts/make_speed_kernel.py`
- Test: `tests/test_highsym_bench.py` (новый)

**Interfaces:**
- Consumes: строки `STARTUP`, `STEP_TIMING`, `EVAL_TIMING`, `COMPILED` и `timing.parse_line` (задача 5); `sym_recipes.MODEL`, `TRAIN`, `SPEED`, `MODELS`; из `make_sym_kernel` — `IMAGE`, `ACCEL`, `OWN_DEPS`, `HEADER`, `CODE`, `DEPS`, `code_archive`, `notebook`.
- Produces в `highsym_bench.py`:
  - `recipe(model) -> list[str]`: `MODEL[model] + TRAIN + SPEED[model] + ["--dataset", "pascal_highsym", "--no-use_warp", "--no-use_synth", "--no-pre_cache"]`.
  - `BENCH = ["--n_epochs", "2", "--eval_every", "1", "--step_timing", "10"]` плюс `--bench_steps <steps>` и `--bench_eval_images <images>` (по умолчанию 150 и 128).
  - `configs(series: str, n_gpus: int, steps: int, images: int) -> list[dict]` с ключами `label`, `model`, `flags`:
    - `d1` — `base` для четырёх моделей;
    - `d2-<model>` — `base`, `preload_gpu` (`--highsym_preload gpu`), `workers1`, `workers2`, `workers8` (`--num_workers k`), `one_gpu` (`--num_gpus 1 --batch_size <64 // n_gpus>`), `no_syncbn` (`--no-sync_bn`), `no_compile` (GATr-cos: `--no-gatr_compile`; остальные: рецепт без `--torch_compile`), `no_autocast` (`--no-backbone_bf16`), для `i2s` и `wignerd` ещё `freeze_unused` (`--no-ddp_find_unused --i2s_freeze_unused`);
    - при `n_gpus == 1` конфигурации `one_gpu` и `no_syncbn` не выдаются.
  - `parse_log(text) -> dict`: `startup`, `epochs` (список строк `STEP_TIMING`), `evals` (список `EVAL_TIMING`), `compiled` (список), `recompiles` (число строк журнала dynamo о перекомпиляции), `hit_recompile_limit` (bool).
  - `main`: `--series`, `--root` (каталог датасета), `--out`, `--steps`, `--images`, `--timing_every` (по умолчанию 10, значение `--step_timing`), `--only <label> ...` (оставить только эти конфигурации), `--extra <флаги>` (дописать к каждой конфигурации; они побеждают рецепт), `--timeout` (1500 с на конфигурацию), `--synthetic` (в конце запустить `scripts/time_models.py` и приложить его строки `TIMING`), `--dry_run` (только напечатать команды). Каждая конфигурация — подпроцесс `python -u -m pose3d --path_to_datasets=/tmp --platform=kaggle --run_name=bench_<label> ...` с окружением ячейки `RUN` из `make_sym_kernel.py` плюс `TORCH_LOGS=recompiles`; лог — в `<out>/bench_<model>_<label>.log`; сбой или тайм-аут записывается (`rc`, `error`) и не останавливает серию. Итог — `<out>/bench.json` (список словарей: `label`, `model`, `flags`, `rc`, `wall_s` и поля `parse_log`) и по строке `BENCH model=.. label=.. step_ms=.. data_ms=.. backbone_ms=.. head_ms=.. backward_ms=.. optim_ms=.. other_ms=.. eval_ms_per_img=.. final_ms_per_img=.. start_s=..` (числа второй эпохи; `eval` — оценка с одной выборкой, `final` — с 32).
- Produces в `make_speed_kernel.py`: `main(argv) -> Path` с `--kind canary|bench`, `--series`, `--owner`, `--accel t4x2|l4x4|rtx`, `--out`, `--code git|stub`, а также `--steps`, `--images`, `--timing_every`, `--only`, `--synthetic`, которые передаются в `highsym_bench.py`. `rtx` = `("NvidiaRtxPro6000", ["arc-prize-2026-arc-agi-3"], 1, "RTX")`. Источники: `syfry5suvzovvakmuj/ga-research-offline-deps`, `<owner>/ga-research-offline-deps-native-bottom2`, `<owner>/high-symmetry-pascal3d`. Метаданные — как у `make_sym_kernel` (`is_private: true`, `enable_internet: false`, `docker_image: IMAGE`). Slug: `hsym-canary-<accel>`, `hsym-bench-<series>-<accel>`.
  - `canary` пишет `/kaggle/working/canary.json`: GPU, `nproc`, память, версия torch, найденные веса ResNet-50, каталог датасета и число строк `index.npy` по `split` и `variant` (ожидаются 18 371 / 73 484 / 1 309 / 5 236); отсутствие датасета записывается в отчёт, а не роняет ядро; отсутствие весов роняет его на проверке ячейки `DEPS` с её сообщением — это и есть ответ.
  - `bench` запускает `scripts/highsym_bench.py --series <имя> --root <каталог> --out /kaggle/working`, затем удаляет код и колёса из вывода.

- [ ] **Step 1: тесты.**

```python
@pytest.mark.parametrize("series", ["d1", "d2-gatr_cos", "d2-dit", "d2-i2s", "d2-wignerd"])
def test_every_config_parses_and_keeps_the_protocol(series):
    for c in configs(series, n_gpus=4, steps=150, images=128):
        cfg = parse_args(["--path_to_datasets=/tmp", *c["flags"]])
        assert cfg.run.dataset == "pascal_highsym" and cfg.run.bench_steps == 150 and cfg.run.step_timing == 10
        assert cfg.train.lr == 1e-4 and cfg.train.optimizer == "adamw" and cfg.model.encoder == "resnet50"
        if c["label"] != "one_gpu":
            assert cfg.train.batch_size == 64

def test_labels():
    assert [c["label"] for c in configs("d1", 4, 150, 128)] == ["base"] * 4
    labels = [c["label"] for c in configs("d2-i2s", 4, 150, 128)]
    assert labels == ["base", "preload_gpu", "workers1", "workers2", "workers8", "one_gpu", "no_syncbn", "no_compile", "no_autocast", "freeze_unused"]
    assert "one_gpu" not in [c["label"] for c in configs("d2-dit", 1, 150, 128)]

def test_one_gpu_keeps_the_per_gpu_batch():
    c = next(c for c in configs("d2-dit", 4, 150, 128) if c["label"] == "one_gpu")
    cfg = parse_args(["--path_to_datasets=/tmp", *c["flags"]])
    assert cfg.train.batch_size == 16 and cfg.distributed.num_gpus == 1

def test_parse_log():
    text = "noise\nSTARTUP rank_main=3.0 data=9.5\nSTEP_TIMING epoch=1 wall_ms=200\nSTEP_TIMING epoch=2 wall_ms=120\nEVAL_TIMING n_samples=32 ms_per_img=4.2\n"
    got = parse_log(text)
    assert got["startup"]["data"] == 9.5 and [e["wall_ms"] for e in got["epochs"]] == [200, 120] and got["evals"][0]["n_samples"] == 32

def test_a_failing_config_does_not_stop_the_series(tmp_path, monkeypatch): ...   # подпроцесс подменён: rc=1 у первой; bench.json содержит обе записи

@pytest.mark.parametrize("kind,accel", [("canary", "t4x2"), ("canary", "rtx"), ("bench", "t4x2"), ("bench", "l4x4")])
def test_kernel_is_private_and_offline(tmp_path, kind, accel):
    out = make_speed_kernel.main(["--kind", kind, "--series", "d1", "--owner", "saudic", "--accel", accel, "--out", str(tmp_path), "--code", "stub"])
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["is_private"] and not meta["enable_internet"] and meta["docker_image"] == IMAGE
    assert "saudic/high-symmetry-pascal3d" in meta["dataset_sources"] and "saudic/ga-research-offline-deps-native-bottom2" in meta["dataset_sources"]
```

- [ ] **Step 2:** убедиться, что падают.
- [ ] **Step 3:** написать оба скрипта.
- [ ] **Step 4:** `tests/test_highsym_bench.py tests/test_sym_recipes.py` — PASS; локальный прогон на CPU: `$PY scripts/highsym_bench.py --series d1 --root data_cache/highsym/dataset --steps 2 --images 2 --out /tmp/...` с `--extra --no-ddp --no-sync_bn --no-pretrained_backbone` хотя бы для `dit`: `bench.json` содержит обе эпохи и три оценки.
- [ ] **Step 5:** коммит `Bench runner and kernel generator for the high-symmetry speed work`.

### Task 8: полный набор тестов

- [ ] **Step 1:** `PYTHONPATH=.:$HOME/.cache/pascal-sym-pydeps $PY -m pytest -q` из `pose3d/`. Expected: все прежние 448 passed, 1 skipped плюс новые тесты; ни одного failed.
- [ ] **Step 2:** `git status --short pose3d` пуст (ядро берёт код из `git archive HEAD`).

### Task 9: D0 — копии датасета и проверка аккаунтов

**Files:**
- Create: `reports/highsym_speed_journal.md` (журнал: дата, аккаунт, ядро, железо, время работы, остаток квоты до и после, что получено)

- [ ] **Step 1: копии датасета** на `account3`, `account4`, `account5` (только они). Для каждого: скопировать `data_cache/highsym/dataset` во временный каталог, заменить в `dataset-metadata.json` поле `id` на `<пользователь>/high-symmetry-pascal3d`, `kg.py <аккаунт> datasets create -p <каталог> --dir-mode zip` (без `--public`), дождаться `datasets status` = `ready`, сверить `datasets files` с `SHA256.txt`. Обрыв соединения — повторить после проверки статуса.
- [ ] **Step 2: квота** — `kg.py <аккаунт> quota --format json` для шести аккаунтов, в журнал.
- [ ] **Step 3: проверочные ядра** `--kind canary`: `account3` — `l4x4` и `rtx`; `account4` — `t4x2`; `account5` — `t4x2` и `rtx`. Забрать `canary.json`. `account6` ядром не проверяется: копии датасета на нём нет и согласия на неё нет; в журнал — остаток квоты и есть ли у него `ga-research-offline-deps-native-bottom2` (`kg.py account6 datasets list --mine`).
- [ ] **Step 4: решение по железу в журнал:** какие аккаунты дают T4×2, L4×4, RTX Pro 6000; где есть веса ResNet-50; сходятся ли числа строк датасета. Если на аккаунте с T4×2 нет весов — остановиться и спросить пользователя (копия датасета весов — отдельное согласие).

### Task 10: D1 и D2 на T4×2

- [ ] **Step 0: проба.** Одно ядро `--kind bench --series d1 --only dit --steps 20 --images 32 --tag smoke` на T4×2: первый настоящий прогон под torchrun и DDP на CUDA. В логе проверить: в `STEP_TIMING` есть `data_max_ms`; у `base` `to_gpu_ms > 0`; `other_ms / wall_ms <= 0.1`; нет строк `BENCH_LEFTOVER`; `bench.json` разбирается. Перед каждым `kernels push` — тот же набор аргументов локально через `highsym_bench.py --dry_run`.
- [ ] **Step 1: D1.** `make_speed_kernel.py --kind bench --series d1 --accel t4x2 --steps 60` на аккаунте с наибольшим остатком и отдельным ядром `--series synthetic` (синтетика на том же железе); `kernels push`, дождаться конца, забрать `bench.json` и логи конфигураций (`--file-pattern 'bench.*json|bench_.*log'`). Проверки: у всех четырёх моделей `rc == 0`; сумма частей шага сходится с `wall_ms` в пределах 10 % (`other_ms / wall_ms <= 0.1`); цена таймеров на уровне эпохи `(wall_ms − plain_ms) / (N · plain_ms) <= 0.03` при N = `--timing_every` (10). Сырое отношение `wall_ms / plain_ms` от N не зависит и поводом для повтора не служит.
- [ ] **Step 2: D2.** Четыре ядра `d2-<model>` (`--steps 60` для `gatr_cos`, 150 для остальных), по два одновременно на аккаунт, на разных аккаунтах параллельно. Ядро, не уложившееся в 40 минут, делится по конфигурациям через `--only`.
- [ ] **Step 3: журнал и таблица.** В `reports/highsym_speed.md` — раздел «T4×2, до»: шаг, изображений в секунду, время эпохи (1 435 шагов), старт, оценка в мс на изображение; разложение шага и оценки; таблица перемен D2 (абсолютное время и разница с `base`); синтетика из того же ядра рядом. Коэффициент списания квоты T4×2 — из журнала.
- [ ] **Step 4:** коммит `Report: high-symmetry speed, T4 x 2 baseline and ablations`.

### Task 11: D3 на L4×4 и воспроизведение этапа 1

Начинать, когда выполнено одно из двух: D0 показал L4×4 на `account3`; наступило 2026-11-28 00:00 UTC (квота `account1`, `account2` обновилась). До этого этап не блокирует задачи 1–10.

- [ ] **Step 1: D1 и D2 на L4×4** — те же серии с `--accel l4x4 --steps 150`. При списании квоты в 2.0–2.6 раза на L4 укладываться в остаток бюджета этапа: если после D1 прогноз D2 его превышает, из D2 остаются `preload_gpu`, `one_gpu`, `no_compile`, `freeze_unused`.
- [ ] **Step 2: воспроизведение этапа 1** на его данных: `make_sym_kernel.py --kind smoke --model gatr_cos --arm roll --accel l4x4 --extra --step_timing 10 --bench_steps 150 --n_epochs 2 --eval_every 1 --pascal_views_per_epoch 22500 --eval_samples 32 --env TORCH_LOGS=recompiles` и то же для `i2s`. Сравнить с таблицей раздела 4 ТЗ: шаг 235 и 203 мс, оценка 52–66 и 0.6–1.3 мс на изображение.
- [ ] **Step 3: объяснение расхождения.** В `reports/highsym_speed.md` — раздел «Расхождение этапа 1»: для каждого подозрения ТЗ (откат скомпилированного поля под DDP или при переходе обучение → оценка; цена `find_unused_parameters`; процессы загрузчика; компиляция в каждом ранге) и для трёх наблюдений спека (аддитивный разрыв; один процесс-загрузчик на ранг; оценка потоков медленнее некомпилированной синтетики) — число, которое его подтверждает или снимает, и из какой конфигурации оно взято. Подозрение без числа считается непроверенным и так и записывается.
- [ ] **Step 4:** коммит `Report: high-symmetry speed, L4 x 4 baseline and the stage-1 gap`.

### Task 12: остановка 1

- [ ] **Step 1:** в `reports/highsym_speed.md` — раздел «Что ускорять»: кандидаты раздела 6 спека, упорядоченные по измеренной доле их части в шаге и в оценке, с отметкой «доля меньше 5 % — не меряется»; расход квоты этапа из журнала; что не удалось измерить и почему.
- [ ] **Step 2:** коммит `Report: high-symmetry speed, stage 1 summary`.
- [ ] **Step 3:** показать пользователю таблицу «до», причину расхождения этапа 1 и предложенный порядок ускорений. Этап 2 без его ответа не начинать.
