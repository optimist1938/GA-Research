# Ускорение перед обучением на high-symmetry-PASCAL3D+, этап 2 (ускорения) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** каждая опция скорости из отчёта этапа 1 (раздел 5) либо принята по правилам спека (замер ≥ 5 % и больше шума, равенство или короткое обучение), либо отвергнута с числом; принятые сведены в `scripts/highsym_recipes.py` по модели и по типу железа.

**Architecture:** главная опция — раскладка `solo`: вместо одного обучения под DDP на всех GPU сессии — по одному независимому обучению на GPU с общим batch 64 в одном процессе. Тренер для этого не меняется (один видимый GPU = один процесс), меняется запуск: `highsym_bench.py` учится запускать группу процессов одновременно и считать изображения в секунду на сессию. Остальные опции — флаги поверх выбранной раскладки. Равенство проверяет `highsym_equal.py`, короткое обучение — пара `highsym_pack.py` (несколько обучений в одном ядре) и `highsym_trial.py` (вердикт по трём прогонам).

**Tech Stack:** Python 3.12, PyTorch 2.10 (DDP, SyncBatchNorm, `Module.compile()`, autocast), pytest, Kaggle API через `gpu_pool/kg.py`.

**Spec:** `docs/superpowers/specs/2026-11-25-highsym-speed-design.md` (разделы 6 и 8). ТЗ: `docs/tasks/2026-11-25-speed-optimization-tz.md`. Замеры этапа 1: `pose3d/reports/highsym_speed.md`, журнал `pose3d/reports/highsym_speed_journal.md`.

## Global Constraints

- Все пути ниже относительно `pose3d/` в worktree `/home/bebra/GA-Research/.claude/worktrees/pascal-sym` (ветка `pascal-sym`).
- Тесты: из `pose3d/`, `PY=~/.cache/pypoetry/virtualenvs/3d-pose-estimation-exps-BNRy7XCQ-py3.12/bin/python`, `PYTHONPATH=.:$HOME/.cache/pascal-sym-pydeps $PY -m pytest ...`. Для задачи достаточно её файлов тестов; полный набор (546 passed, 1 skipped на e0c85ea, около 20 минут) — в задаче 8.
- Сначала падающий тест, потом код. Локально GPU нет: всё, что требует GPU, меряется на Kaggle.
- Каждое новое поведение — за флагом, по умолчанию выключенным. `scripts/sym_recipes.py` не редактируется; команды серий `d1` и `d2-*` в `highsym_bench.py` не меняются.
- Протокол не трогать: ResNet-50 ImageNet, общий batch 64, AdamW, lr 1e-4 × sqrt(batch / 32), cosine, без warmup и EMA; потоки — 32 выборки, 20 шагов Эйлера, медоид; сеточные модели — argmax на уровне 5.
- Git: только локальные коммиты в `pascal-sym`; `git push` не выполняется. Сообщения коммитов на английском, в конце строка `Co-Authored-By:` с моделью, которая писала коммит.
- Kaggle: только `python3 /home/bebra/GA-Research/.claude/worktrees/pose-pe/gpu_pool/kg.py <аккаунт> ...`; файлы токенов не читать; ядра и датасеты приватные, офлайн, образ `make_sym_kernel.IMAGE`; не больше 2 GPU-сессий на аккаунт. T4×2: `account3` = `saudabubin`, `account4` = `saudic`, `account5` = `avgurpetrovich`. L4×4: `account1` = `syfry5suvzovvakmuj`, `account2` = `samson12345423`, квота с 2026-11-28 00:00 UTC. Копий датасета на L4-аккаунтах не требуется: он там свой.
- Перед каждым ядром и после него — `kg.py <аккаунт> quota --format json`, остаток в журнал. Перед каждым `kernels push` — тот же набор аргументов локально через `--dry_run`. `kernels push` может вернуть ошибку при запустившемся ядре: перед повтором — `kernels status`. Вывод качать только по шаблону (`--file-pattern`).
- Ядро замера — не длиннее 40 минут; ядро короткого обучения — не длиннее 110 минут (предел ТЗ — 2 ч).
- Списание: T4×2 — 1.0 ч квоты за час сессии, L4×4 — 3.0.

## Что меряется и что нет

Измеряется (в порядке ожидаемой отдачи):

| опция | флаги | где | проверка результата |
|---|---|---|---|
| раскладка `solo` | `--num_gpus 1`, по процессу на GPU | T4×2, L4×4, все модели | равенство: статистики BatchNorm и градиент (задача 5) |
| `fp16` | `--backbone_fp16_fallback` | T4×2, все модели | короткое обучение (задача 11) |
| `eager` | `--autocast_only` (новый): автокаст бэкбона без компиляции | обе, Image2Sphere и Wigner-D | равенство предсказаний (задача 5) |
| `fp16_eager` | оба флага | T4×2, Image2Sphere и Wigner-D | как `fp16` |
| `nccl_p2p` | `--nccl_p2p` | L4×4, только модели, оставшиеся на DDP | точная опция, меняет транспорт |
| `preload_gpu` | `--highsym_preload gpu` | только если в новой раскладке ожидание данных ≥ 5 % шага | побитовое равенство батчей проверено на этапе 1 |
| `fused`, `no_scaler` | задача 14, условная | L4×4, только если доля оптимизатора ≥ 5 % шага | веса после 20 шагов |

Отвергается без замера по правилу экономии спека (доля части меньше 5 %), с числом в отчёте: `--i2s_freeze_unused` и компиляция трансформеров DiT (замерены на этапе 1), накопление loss на GPU (`other` 0.6–1.9 мс шага), режим и кэш компиляции (старт — меньше 2 % прогона), все опции оценки (оценка — 1–4 % прогона на 100 эпох; порог спека для них — 10 %).

## Отступления от спека (осознанные)

- **Равенство для `solo` — не «предсказания на одних весах».** Траектории обучения в двух раскладках различаются, как при другом сиде: другой порядок батчей и другой шум. Проверяется то, что опция меняет: на одних весах и одних 64 изображениях выход пути условия, градиент и накопленные статистики BatchNorm у одного процесса совпадают с DDP + SyncBN в пределах 1e-3. Плюс тест: `lr`, число шагов в эпохе и расписание в обеих раскладках одинаковы.
- **Оценка в `solo` идёт на одном GPU батчами по 64**, а не шардами по рангам. Набор изображений тот же; шум, достающийся каждому изображению у потоков, другой — как он уже различается между T4×2 (ранги по 32) и L4×4 (по 16). В `solo` оценка одинакова на любом железе.
- **Image2Sphere:** пакет `image2sphere` в обучении раз за проход выбирает случайное подмножество точек сферы. Под DDP каждый ранг тянет своё, в `solo` оно одно на шаг — как в исходном Image2Sphere на одном GPU. Математическое ожидание градиента то же.
- **Автокаст всей сети для GATr-cos (`POSE3D_AMP`) не меряется.** В коде записан совет авторов lgatr: смешанная точность вредит алгебре мультивекторов (`clifford_flow.py:151`); проверка стоила бы около 3 ч квоты при слабой статистике на двух сидах. Идёт в отчёт как предложение.
- **Таблицы перемен этапа 1 на L4×4 для трёх моделей (D3) не доснимаются:** расхождение этапа 1 объяснено, а вопрос о раскладке решает прямой замер `solo`.
- **Критерий короткого обучения берётся из спека дословно** (опция не дальше от первого сида базы, чем второй сид базы, по каждой метрике и эпохе). Он двусторонний и на двух сидах шумный; в отчёт идут все числа, а не только вердикт.

## Бюджет квоты

Спек даёт этапу 12 ч. Оценка по ядрам (± 25 %):

| блок | T4×2, ч | L4×4, ч |
|---|---|---|
| проба | 0.15 | — |
| раскладка, 4 модели | 1.65 | 3.85 |
| равенство | 0.2 | 0.3 |
| опции поверх раскладки | 2.2 | 1.3 |
| короткое обучение `fp16`: DiT, Image2Sphere, Wigner-D | 2.5 | — |
| короткое обучение `fp16`: GATr-cos | 2.0–2.5 | — |
| условная задача 14 | — | 0.5 |
| итого | 8.7–9.2 | 5.95 |

Всего 14.7–15.2 ч. Этап 1 израсходовал 3.9 ч из 8; с его остатком потолок этапа 2 — 16.1 ч, общий предел ТЗ в 25 ч не меняется. **Нужно решение пользователя: разрешить ли этот остаток.** Без него порядок отсечения: короткое обучение GATr-cos (его `fp16` тогда остаётся предложением), затем задача 14, затем `eager` на L4×4.

Если потолок достигнут раньше конца — остановиться и показать пользователю, что измерено и что осталось.

## Review Focus

- Процессы раскладки `solo` обязаны попасть на разные GPU и не запустить DDP: у процесса k в окружении `CUDA_VISIBLE_DEVICES=k`, во флагах `--num_gpus 1`. Тест — задача 4; на GPU — проба в задаче 9.
- Один процесс группы упал (например, не хватило памяти GPU): в замере остальные останавливаются и конфигурация считается несостоявшейся, иначе уцелевшие дадут число «одного на пустой машине». В пачке обучений наоборот — остальные доходят до конца. Тесты — задачи 4 и 6.
- У повтора нет числа (сбой, таймаут): вердикт приёмки — `not measured`, а не исключение и не `accept` по одному прогону. Тест — задача 4.
- `--autocast_only` без `--torch_compile` ничего не меняет; с ним ключи `state_dict` прежние. Тест — задача 1.
- В коротком обучении у прогона нет оценки на какой-то эпохе или loss — NaN: вердикт `not measured` с указанием, чего нет. Тест — задача 6.

---

### Task 1: флаг `--autocast_only`

**Files:**
- Modify: `pose3d/config.py` (`Features`), `pose3d/models/__init__.py` (`_speed`)
- Test: `tests/test_model_speed_flags.py`

**Interfaces:**
- Produces: `Features.autocast_only: bool = False` с комментарием в стиле `config.py`: «с `--torch_compile` у dit_flow, i2s_real, wignerd — оставить автокаст бэкбона и не компилировать; без `--torch_compile` ничего не делает; CliffordFlow его не читает».
- `_speed(cfg)` возвращает `compile = f.torch_compile and not f.autocast_only`; два поля автокаста — как сейчас.

- [ ] **Step 1: тесты** (по образцу соседних в файле):
  - `parse_args([]).features.autocast_only is False`;
  - `_speed` при `--torch_compile --autocast_only` → `dict(compile=False, backbone_bf16=True, backbone_fp16_fallback=False)`; с добавленным `--backbone_fp16_fallback` — последнее поле `True`;
  - `_speed` при одном `--autocast_only` равен `_speed` без флагов;
  - для `i2s_real`, `wignerd`, `dit_flow`: модель, собранная с `--torch_compile --autocast_only`, не имеет модулей с `_compiled_call_impl`, а её `state_dict().keys()` равны ключам модели без флагов.
- [ ] **Step 2:** тесты падают (`AttributeError: autocast_only`).
- [ ] **Step 3:** реализация.
- [ ] **Step 4:** `pytest tests/test_model_speed_flags.py -q` проходит.
- [ ] **Step 5:** коммит `Add --autocast_only: the backbone autocast without torch.compile`.

### Task 2: `--bench_eval`, пик памяти и строка `EPOCH_METRICS`

**Files:**
- Modify: `pose3d/config.py` (`RunConfig`), `pose3d/engine/trainer.py` (`train`), `pose3d/engine/timing.py`
- Test: `tests/test_step_timing.py`, `tests/test_highsym_wiring.py`

**Interfaces:**
- `RunConfig.bench_eval: Literal["all", "monitor", "none"] = "all"`. `monitor`: оценки по эпохам идут как обычно, финальная оценка и всё после неё (`final_evaluation`, `final_sym_evaluation`, `log_viz(final=True)`, SYMSOL) пропускаются, `train` возвращает `eval_model`. `none`: кроме того, ни на одной эпохе нет `validate_epoch` и `calculate_evaluation_metrics`.
- `timing.peak_mem_mb(device) -> float`: `torch.cuda.max_memory_allocated(device) / 2**20` на CUDA, `0.0` иначе. Тренер передаёт его в `TIMER.report("STEP_TIMING", epoch=..., mem_mb=...)`.
- `timing.metrics_line(epoch: int, train_loss: float, val_loss, mre) -> str`: `EPOCH_METRICS epoch=.. train_loss=.. val_loss=.. mre=..`; `None` печатается как `nan`. `TAGS` получает `"EPOCH_METRICS"`. Ранг 0 печатает строку после каждой эпохи, только когда таймер включён (`--step_timing > 0`).

- [ ] **Step 1: тесты.**
  - По образцу `test_trainer_speed.py::test_skipped_epochs_run_no_validation` (подмена `train_epoch`, `validate_epoch`, `calculate_evaluation_metrics`, `final_evaluation` счётчиками), 2 эпохи: `all` → 2, 2, 1 вызов; `monitor` → 2, 2, 0; `none` → 0, 0, 0.
  - `parse_line(metrics_line(2, 0.5, None, 12.25))` → `("EPOCH_METRICS", {"epoch": 2.0, "train_loss": 0.5, "val_loss": nan, "mre": 12.25})`.
  - Без `--step_timing` строка `EPOCH_METRICS` в выводе не появляется (`capsys`); с `--step_timing 1` — по одной на эпоху, а в `STEP_TIMING` есть `mem_mb`.
  - `peak_mem_mb(torch.device("cpu")) == 0.0`.
- [ ] **Step 2:** тесты падают.
- [ ] **Step 3:** реализация.
- [ ] **Step 4:** `pytest tests/test_step_timing.py tests/test_highsym_wiring.py tests/test_trainer_speed.py tests/test_epoch_checkpoint.py -q` проходит.
- [ ] **Step 5:** коммит `Add --bench_eval, peak GPU memory in STEP_TIMING and the EPOCH_METRICS line`.

### Task 3: `scripts/highsym_recipes.py`

**Files:**
- Create: `scripts/highsym_recipes.py`, `tests/test_highsym_recipes.py`
- Modify: `scripts/highsym_bench.py` (только импорт `HIGHSYM_DATA` из нового модуля вместо своей константы)

**Interfaces:**
- Consumes: `sym_recipes.MODEL`, `MODELS`, `TRAIN`, `SPEED` (без изменения).
- Produces:
  - `ACCELS = ("t4x2", "l4x4")`, `GPUS = {"t4x2": 2, "l4x4": 4}`, `LAYOUTS = ("ddp", "solo")`, `HIGHSYM_DATA` (значение — как сейчас в `highsym_bench.py`).
  - `CHOICE: dict[accel][model] -> {"layout": str, "speed": list[str]}`. Начальное значение для всех: `{"layout": "ddp", "speed": list(SPEED[model])}`. Комментарий: меняется только по замерам, со ссылкой на раздел отчёта.
  - `flags(model, accel, seed=0, n_epochs=100, layout=None, speed=None) -> list[str]`: `MODEL[model]` + `TRAIN` с заменённым значением после `--n_epochs` + `speed` + `HIGHSYM_DATA` + `["--seed", str(seed)]` + `["--num_gpus", "1"]` при раскладке `solo`. `layout` и `speed`, равные `None`, берутся из `CHOICE`. Неизвестная модель, железо или раскладка — `ValueError`.
  - `run_name(model, accel, seed=0) -> str`: `f"hsym_{model}_{accel}_s{seed}"`.
  - Запуск как скрипта: `python scripts/highsym_recipes.py <model> <accel> [--seed N] [--n_epochs N] [--layout L] [--speed ...]` печатает флаги одной строкой JSON.

- [ ] **Step 1: тесты.**
  - Для каждой модели и железа: `flags(m, a, n_epochs=40)` без хвоста `["--seed", "0"]` равен `highsym_bench.recipe(m)`.
  - `flags(m, a)` отличается от него только значением `--n_epochs` (`"100"`); после двух вызовов `sym_recipes.TRAIN` всё ещё содержит `"40"`.
  - `layout="solo"`: в конце `--num_gpus 1`; `parse_args` от этих флагов даёт `per_gpu_batch_size == 64` и тот же `effective_lr`, что у `ddp`.
  - `flags("x", "t4x2")`, `flags("dit", "p100")`, `flags("dit", "t4x2", layout="x")` → `ValueError`.
  - `tests/test_sym_recipes.py` проходит без правок.
- [ ] **Step 2:** тесты падают (`ModuleNotFoundError`).
- [ ] **Step 3:** реализация.
- [ ] **Step 4:** `pytest tests/test_highsym_recipes.py tests/test_sym_recipes.py tests/test_highsym_bench.py -q` проходит.
- [ ] **Step 5:** коммит `Add scripts/highsym_recipes.py: the recipes on high-symmetry-PASCAL3D+ by model and hardware`.

### Task 4: замер группы процессов и серии этапа 2 в `highsym_bench.py`

**Files:**
- Modify: `scripts/highsym_bench.py`
- Test: `tests/test_highsym_bench.py`

**Interfaces:**
- Consumes: `timing.parse_line` с `EPOCH_METRICS` и `mem_mb` (задача 2), `highsym_recipes.HIGHSYM_DATA` (задача 3).
- Produces:
  - `run_group(jobs: list[dict], timeout: float, fail_fast: bool = True) -> list[tuple]`. Задание — `dict(cmd, env, log, what)`. Все процессы стартуют сразу (каждый со своим `POSE3D_T0`), общий срок — `timeout` секунд. Срок вышел — убиваются деревья всех, ошибка `timeout after <timeout> s`. При `fail_fast` и ненулевом коде одного — деревья остальных убиваются, их ошибка `stopped: <what> failed`. Без `fail_fast` остальные доходят до конца. Результат — по заданию `(rc, error, wall_s, text)` в порядке входа, с тем же смыслом полей, что у `run`. Оставшиеся ниже процесса замера процессы убиваются и печатаются строкой `BENCH_LEFTOVER`, как сейчас.
  - `run(cmd, env, log, timeout, what)` — `run_group` из одного задания; поведение, печать и существующие тесты `run` не меняются.
  - Серии `s2-layout-<model>` и `s2-options-<model>` в `SERIES`.
  - `configs(..., layout="ddp", options=())` — два новых параметра. Каждая конфигурация любой серии получает ключи `layout` (`"ddp"` / `"solo"`) и `gpus` (список списков номеров GPU, по списку на процесс; у `ddp` один список со всеми).
    - `s2-layout-<model>`: метки `base`, `base_r`, `solo`, `solo_r`, `solo_alone`. `base` — рецепт этапа 1. `solo` — `n_gpus` процессов, у каждого рецепт + `--num_gpus 1`, свой GPU. `solo_alone` — один такой процесс на GPU 0. При одном GPU — `ValueError`.
    - `s2-options-<model>`: `ref`, `ref_r` (рецепт в раскладке `layout`), и на каждую опцию `o` из `options` — `o`, `o_r`.
    - `repeat_of`: у `X_r` — `"X"`. `compare_to`: `solo`, `solo_r`, `solo_alone` → `"base"`; опция — по таблице `OPTIONS`.
    - Для `gatr_cos` в обеих сериях ко флагам добавляется `--bench_eval none`.
  - `OPTIONS: dict[str, dict(flags, compare_to, applies)]`, `applies(model, native_bf16, layout, n_gpus) -> bool`:

    | имя | флаги | `compare_to` | применима |
    |---|---|---|---|
    | `fp16` | `--backbone_fp16_fallback` | `ref` | нет родного bf16 |
    | `eager` | `--autocast_only` | `ref` | `dit`, `i2s`, `wignerd` |
    | `fp16_eager` | оба | `fp16` | как `fp16` и `eager` сразу; `fp16` должна быть в том же списке |
    | `preload_gpu` | `--highsym_preload gpu` | `ref` | всегда |
    | `nccl_p2p` | `--nccl_p2p` | `ref` | `layout == "ddp"` и `n_gpus > 1` |

    Опция не из таблицы или неприменимая — `ValueError` с её именем.
  - Процесс k раскладки `solo`: окружение `environment(out, n_gpus, <каталог замера>_p<k>)` плюс `CUDA_VISIBLE_DEVICES=<k>`; имя прогона `bench_<label>_p<k>`; лог `bench_<model>_<label>_p<k>.log`. У `ddp` — как сейчас.
  - Строка `bench.json` получает `layout`, `procs`, `per_proc` (список `summary` по процессам), `img_s` и `mem_mb`. `bench` — среднее по процессам по каждому ключу (`None`, если числа нет ни у одного). `img_s` = сумма по процессам `BATCH * 1000 / step_ms`; `None`, если хотя бы у одного нет `step_ms`. `mem_mb` — максимум по процессам. `rc` — первый ненулевой, иначе 0. Поля разбора лога — от процесса 0. `summary` получает ключ `mem_mb` (из `STEP_TIMING` второй эпохи).
  - `acceptance(rows) -> list[dict]`: для каждой метки X, не являющейся повтором, с `compare_to` C ≠ X и с повтором у обеих. `t = 1 / img_s`; `gain = 1 − mean(t_X, t_Xr) / mean(t_C, t_Cr)`; `noise` — большее из `|t_X − t_Xr| / mean(t_X, t_Xr)` и того же для C. Вердикт `accept` при `gain >= 0.05 and gain > noise`, иначе `reject`; `not measured`, если любого из четырёх `img_s` нет. Элемент: `dict(model, option, against, gain, noise, verdict, img_s)`. После серии печатается `ACCEPT model=.. option=.. against=.. gain=.. noise=.. verdict=..` и пишется `<out>/accept.json`.
  - `main`: `--layout` (из `LAYOUTS`, по умолчанию `ddp`) и `--options` (`nargs="+"`). `--dry_run` печатает по строке на процесс; у `solo` строка начинается с `CUDA_VISIBLE_DEVICES=<k> `.

- [ ] **Step 1: тесты.**
  - `configs("s2-layout-dit", n_gpus=2, ...)`: пять меток в указанном порядке; у `solo` `gpus == [[0], [1]]`, у `solo_alone` `[[0]]`, у `base` `[[0, 1]]`; во флагах `solo` есть `--num_gpus 1` и нет изменения `--batch_size`; `repeat_of` и `compare_to` — как выше. `n_gpus=1` → `ValueError`.
  - `configs("s2-options-i2s", ..., native_bf16=False, layout="solo", options=("fp16", "eager", "fp16_eager"))`: восемь меток; `compare_to` у `fp16_eager` — `"fp16"`. `options=("fp16_eager",)` → `ValueError`; `options=("fp16",)` при `native_bf16=True` → `ValueError`; `options=("nccl_p2p",)` при `layout="solo"` → `ValueError`.
  - `gatr_cos`: во флагах `--bench_eval none`; у `dit` его нет.
  - Серии `d1` и `d2-dit`: метки, флаги, `compare_to`, `repeat_of` прежние (существующие тесты проходят без правок).
  - `run_group` на коротких командах `python -c`: две успешные → оба `rc == 0`; одна с `sys.exit(3)`, другая спит 60 с, `fail_fast=True` → вторая остановлена, её ошибка начинается с `stopped:`, всё заняло меньше 20 с; то же с `fail_fast=False` и сном 2 с → вторая `rc == 0`; общий срок 2 с при двух спящих → у обеих `timeout after`.
  - Окружение и журналы процессов `solo` (подмена `run_group` записывающей заглушкой): `CUDA_VISIBLE_DEVICES` равны `"0"` и `"1"`, каталоги предзагрузки разные, имена прогонов `bench_solo_p0` и `bench_solo_p1`.
  - `img_s`: два процесса с `step_ms` 800 и 640 → `64000/800 + 64000/640 = 180.0`; у одного `None` → `None`.
  - `main(["--series", "s2-layout-dit", "--dry_run", ...])` при двух GPU (подмена `torch.cuda.device_count`): у `solo` две строки, начинающиеся с `CUDA_VISIBLE_DEVICES=0 ` и `CUDA_VISIBLE_DEVICES=1 `; у `base` одна, без этого префикса.
  - `acceptance`: (ref 100 и 101, опция 120 и 119 изображений в секунду) → `accept`, `gain` ≈ 0.159; (ref 100 и 100, опция 104 и 104) → `reject`; (ref 100 и 80, опция 110 и 110) → `reject` (шум больше выигрыша); нет одного числа → `not measured`; `solo_alone` в результат не попадает.
- [ ] **Step 2:** тесты падают.
- [ ] **Step 3:** реализация.
- [ ] **Step 4:** `pytest tests/test_highsym_bench.py -q` проходит.
- [ ] **Step 5:** коммит `Bench: groups of processes, the layout and option series of stage 2, the acceptance rule`.

### Task 5: `scripts/highsym_equal.py`

**Files:**
- Create: `scripts/highsym_equal.py`, `tests/test_highsym_equal.py`

**Interfaces:**
- Consumes: `highsym_recipes.flags`, `highsym_bench.OPTIONS`, `pose3d.datasets.highsym.highsym_datasets`, `pose3d.models.build_model`, `engine.distributed.convert_sync_bn` и `wrap_ddp` (те же функции, что у настоящего прогона).
- Produces:
  - `conditioning(cfg, model, img) -> Tensor` — детерминированная часть модели, через которую идут все слои BatchNorm: `clifford_flow` → `model._features(img, None)[0]`; `dit_flow` → `model.condition(img)`; `i2s_real`, `wignerd` → `model(img)`.
  - `rel(a, b) -> float`: `max|a − b| / max(max|a|, 1e-12)`. `grad_rel(ga, gb) -> float`: норма L2 разности по всем параметрам / норма L2 `ga`; разные наборы имён — `ValueError`.
  - Проверка `solo`. Одна сторона — один процесс: веса W0, первые N обучающих изображений в порядке датасета, `model.train()`, `torch.manual_seed(seed)`, `y = conditioning(...)`, `loss = (y * w).sum() / N` с фиксированным тензором `w`, `backward`. Вторая — R рангов под `torch.distributed.run`: те же веса, `convert_sync_bn`, `wrap_ddp` (вокруг модуля-обёртки, чей `forward` вызывает `conditioning`; флаг `--ddp_find_unused`, потому что части модели вне пути условия градиента не получают), ранг r берёт изображения и `w` с индексами `[r::R]`, тот же сид, `loss_r = (y_r * w_r).sum() / (N / R)`. Сравниваются: выход (собранный обратно из рангов), градиент ранга 0 после `backward`, буферы BatchNorm. Третий прогон — контроль: ранги без `convert_sync_bn`; он обязан разойтись.
  - Модель для проверки `solo` — в fp32 без компиляции: `flags(model, "t4x2", n_epochs=1, speed=[])` + `--no-backbone_bf16 --no-gatr_compile`.
  - Строка: `EQUAL check=solo model=dit ranks=2 images=64 feature_rel=.. grad_rel=.. buffer_rel=.. control_feature_rel=.. ok=True`. `ok` — три первых не больше 1e-3 и `control_feature_rel > 1e-3`.
  - Проверка `predict`: две модели — рецепт и рецепт + флаги опции из `OPTIONS`, веса второй загружены из первой; первые 256 изображений проверки батчами по 64; перед каждым `predict` один и тот же сид; у потоков одна выборка. Строка: `EQUAL check=predict model=i2s option=eager images=256 median_deg=.. max_deg=.. max_abs=.. ok=True`. `ok`: если на этом устройстве ни одна из двух моделей не идёт под автокастом — `max_abs <= 1e-3` (матрицы поворота), иначе `median_deg <= 0.1`.
  - CLI: `--check solo|predict --models ... --root R --out DIR [--ranks N] [--images N] [--option O] [--mode train|eval] [--no_sync] [--extra ...]`; печатает строки, пишет `<out>/equal.json` (список словарей), код возврата 0. `--mode eval` и `--no_sync` — для тестов и контроля; `--extra` — флаги, добавляемые к рецепту обеих сторон (в тестах `--no-pretrained_backbone`). Роль ранга — тот же скрипт с `--role rank --dir D`.

- [ ] **Step 1: тесты** (CPU; мини-датасет — фикстура `root` из `tests/test_high_sym_dataset.py`; `--no-pretrained_backbone`):
  - `rel`, `grad_rel` на готовых тензорах, включая `ValueError` при разных именах.
  - Сборка выхода из рангов: для `y` размера 8 и R = 2 чередование `[r::2]` возвращает исходный порядок.
  - Сквозной прогон `dit` на CPU, 2 ранга (gloo), 8 изображений, `--no_sync`: в `--mode eval` `feature_rel <= 1e-5` и `grad_rel <= 1e-4` (проверяет разбиение и усреднение градиента DDP); в `--mode train` `feature_rel > 1e-3` (контроль видит статистики по рангу).
  - `conditioning` для `i2s_real` при одном сиде даёт один и тот же выход два раза подряд в `train()`.
- [ ] **Step 2:** тесты падают.
- [ ] **Step 3:** реализация.
- [ ] **Step 4:** `pytest tests/test_highsym_equal.py -q` проходит.
- [ ] **Step 5:** коммит `Add scripts/highsym_equal.py: one process against DDP with SyncBN, and predictions with and without an option`.

### Task 6: `scripts/highsym_pack.py` и `scripts/highsym_trial.py`

**Files:**
- Create: `scripts/highsym_pack.py`, `scripts/highsym_trial.py`, `tests/test_highsym_pack.py`

**Interfaces:**
- Consumes: `highsym_bench.run_group`, `environment`, `parse_log`, `default_workers`, `preload_base`, `TRAINER`.
- Produces:
  - Файл заданий: JSON-список `{"name": str, "flags": [str], "gpus": [int]}`.
  - `python scripts/highsym_pack.py --jobs F --root R --out DIR [--timeout S]`. Команда задания: `TRAINER + ["--path_to_datasets=/tmp", "--platform=kaggle", "--run_name=<name>", "--highsym_dir=<root>", *flags]`, плюс `--num_workers default_workers(cpus, всего GPU)`, если его нет во флагах. Окружение: `environment(...)` со своим каталогом предзагрузки на задание и `CUDA_VISIBLE_DEVICES` из `gpus`. Запуск — `run_group(..., fail_fast=False)`. До старта проверяется: имена различны, наборы GPU не пересекаются, номера меньше числа GPU; иначе `ValueError`, ничего не запущено.
  - `<out>/pack.json`: по заданию `dict(name, gpus, flags, rc, wall_s, error, metrics, epochs, epoch_times, startup)`; `metrics` — строки `EPOCH_METRICS`. Журналы `pack_<name>.log`. Код возврата 0, если все `rc == 0`, иначе 1.
  - `highsym_trial.verdict(base0, base1, option) -> dict` (аргументы — списки строк `metrics`): по метрикам `train_loss`, `val_loss`, `mre` и по каждой эпохе `d_opt = |option − base0|`, `d_seed = |base1 − base0|`, `ok = d_opt <= d_seed`. `dict(verdict, rows)`; `verdict` — `pass`, если все `ok`; `fail`, если хоть один нет; `not measured`, если наборы эпох разные либо есть отсутствующее или нечисловое значение (в `rows` — какое).
  - `python scripts/highsym_trial.py --pack P [P ...] --base0 NAME --base1 NAME --option NAME`: строки `TRIAL metric=.. epoch=.. base0=.. base1=.. option=.. d_opt=.. d_seed=.. ok=..` и `TRIAL_VERDICT option=NAME verdict=..`.

- [ ] **Step 1: тесты.**
  - Проверка файла заданий: пересекающиеся GPU, одинаковые имена, номер GPU вне диапазона → `ValueError`, `run_group` не вызван (заглушка).
  - Команда и окружение задания (заглушка `run_group`): `--run_name`, `--highsym_dir`, `--num_workers` добавлен один раз, `CUDA_VISIBLE_DEVICES == "1"` для `gpus=[1]`, `fail_fast is False`.
  - `pack.json` из двух готовых журналов (один с двумя строками `EPOCH_METRICS`, один упавший): `metrics` длины 2 и `[]`, код возврата 1.
  - `verdict`: (base0 loss 1.00, 0.80; base1 1.04, 0.83; option 1.01, 0.81; `val_loss` и `mre` так же внутри разброса) → `pass`; option 1.10 на первой эпохе → `fail`, и строка с `ok=False` названа; у option нет второй эпохи → `not measured`; `mre` равно `nan` → `not measured`.
- [ ] **Step 2:** тесты падают.
- [ ] **Step 3:** реализация.
- [ ] **Step 4:** `pytest tests/test_highsym_pack.py -q` проходит.
- [ ] **Step 5:** коммит `Add scripts/highsym_pack.py and highsym_trial.py: several trainings in one session and the short-training verdict`.

### Task 7: виды ядер `equal` и `pack`, новые серии в `make_speed_kernel.py`

**Files:**
- Modify: `scripts/make_speed_kernel.py`
- Test: `tests/test_highsym_bench.py` (рядом с существующими тестами генератора)

**Interfaces:**
- `--kind bench`: принимает `--layout` и `--options` и передаёт их в `highsym_bench.py`; серии — из `highsym_bench.SERIES`. Неприменимая опция или серия без нужных аргументов — ошибка при генерации (вызов `highsym_bench.configs` с числом GPU и `NATIVE_BF16` выбранного железа).
- `--kind equal --checks C [C ...]`, где C — `solo:<model>` или `predict:<model>:<option>`. Ядро запускает `highsym_equal.py` на каждую проверку (`--ranks` — число GPU железа), сохраняет `equal.json`, в конце `assert` на то, что у всех строк `ok=True`. Слаг `hsym-equal-<accel>[-<tag>]`.
- `--kind pack --jobs FILE --tag TAG [--timeout S]`: содержимое файла вшивается в ядро; ядро запускает `highsym_pack.py`, сохраняет `pack.json` и журналы `pack_*.log`, удаляет код и колёса, в конце `assert rc == 0`. `--tag` обязателен. Слаг `hsym-pack-<accel>-<tag>`. Файл заданий проверяется при генерации той же функцией, что в `highsym_pack.py`.
- Ограничение длины слага (`SLUG_MAX`) действует на новые виды.

- [ ] **Step 1: тесты** (с `--code stub`, как существующие): метаданные и слаги трёх видов; в ячейке `bench` есть `--layout solo --options fp16`; `--kind bench --series s2-options-dit --accel l4x4 --options fp16` → ошибка; `--kind pack` без `--tag` → ошибка; файл заданий с пересекающимися GPU → ошибка; в ячейке `equal` по одному вызову на проверку.
- [ ] **Step 2:** тесты падают.
- [ ] **Step 3:** реализация.
- [ ] **Step 4:** `pytest tests/test_highsym_bench.py tests/test_highsym_pack.py -q` проходит.
- [ ] **Step 5:** коммит `Speed kernels: the equal and pack kinds, the stage-2 series`.

### Task 8: полный набор тестов

- [ ] **Step 1:** `PYTHONPATH=.:$HOME/.cache/pascal-sym-pydeps $PY -m pytest tests -q` — ни одного падения; число тестов — в журнал исполнения.
- [ ] **Step 2:** `git diff 462b08c -- scripts/sym_recipes.py` пуст.

### Task 9: T4×2 — проба и раскладка

Аккаунты `account3`, `account4`, `account5`, по два ядра на аккаунт. Все ядра — `make_speed_kernel.py --kind bench --accel t4x2 --images 128`.

- [ ] **Step 1: проба.** `--series s2-layout-dit --steps 20 --images 32 --only base solo --tag smoke`. В журналах проверить: у `solo` два журнала `_p0` и `_p1`, оба `rc == 0`; в каждом одна строка `--ddp: 1 GPU(s) visible, training in a single process`; в `STEP_TIMING` есть `mem_mb`; нет `BENCH_LEFTOVER`; `accept.json` разбирается (вердикт `not measured` — повторов нет).
- [ ] **Step 2: раскладка.** Четыре ядра `s2-layout-<model>`: `--steps 100` для `dit`, `i2s`, `wignerd`; для `gatr_cos` `--steps 60 --only base base_r solo solo_r`.
- [ ] **Step 3: решение.** Раскладка модели на T4×2 — `solo`, если `accept.json` даёт `accept`, иначе `ddp`. Если процесс `solo` упал по памяти GPU — `ddp`, с записью пика памяти `base`. В журнал: `img_s`, `mem_mb`, шаг одного процесса в группе против `solo_alone`, доля ожидания данных.

### Task 10: T4×2 — равенство и опции

- [ ] **Step 1: равенство раскладки.** Если `solo` принята хотя бы для одной модели: ядро `--kind equal --checks solo:gatr_cos solo:dit solo:i2s solo:wignerd`. Все четыре строки должны дать `ok=True`; модель с `ok=False` остаётся на `ddp`, и это разбирается до продолжения.
- [ ] **Step 2: опции.** Четыре ядра `s2-options-<model> --layout <раскладка модели>`: `dit` — `--options fp16`; `i2s` и `wignerd` — `--options fp16 eager fp16_eager`; `gatr_cos` — `--options fp16 --steps 60`. Если в задаче 9 ожидание данных у модели ≥ 5 % шага — добавить `preload_gpu`.
- [ ] **Step 3: равенство `eager`.** Для моделей, где `eager` или `fp16_eager` дали `accept`: ядро `--kind equal --checks predict:<model>:eager`.
- [ ] **Step 4:** в журнал — таблица вердиктов и набор флагов скорости каждой модели на T4×2 (кандидат до короткого обучения). Набор — рецепт плюс каждая опция с `accept`; `fp16` и `eager` входят в него вместе, только если `fp16_eager` тоже дала `accept` против `fp16`, иначе из двух берётся та, у которой `img_s` больше.

### Task 11: T4×2 — короткое обучение для `fp16`

Только для моделей, где `fp16` (или `fp16_eager`) дала `accept` в задаче 10. Порядок: `dit`, `i2s`, `wignerd`, затем `gatr_cos` — последним и только при оставшемся бюджете (раздел «Бюджет квоты»).

- [ ] **Step 1: задания.** На модель три прогона, флаги — `highsym_recipes.py <model> t4x2 --n_epochs 2 --layout <раскладка> --speed ...` + `--eval_every 1 --bench_eval monitor --step_timing 50`:
  - `trial_<model>_ref_s0`, `trial_<model>_ref_s1` — лучший набор без `fp16`, сиды 0 и 1;
  - `trial_<model>_fp16_s0` — тот же набор с `fp16`, сид 0.
  В раскладке `solo` прогон занимает один GPU: в ядре два задания, `gpus` `[0]` и `[1]`; три модели — девять прогонов, пять ядер. В раскладке `ddp` — одно задание на ядро, `gpus` `[0, 1]`.
- [ ] **Step 2: запуск.** `make_speed_kernel.py --kind pack --jobs <файл> --tag <...> --timeout 6600`; забрать `pack.json`.
- [ ] **Step 3: вердикт.** `highsym_trial.py --pack ... --base0 trial_<model>_ref_s0 --base1 trial_<model>_ref_s1 --option trial_<model>_fp16_s0`. `pass` — `fp16` принята для модели на T4×2; `fail` или `not measured` — отвергнута, числа в отчёт.
- [ ] **Step 4: сверка времени.** Время полной эпохи из `EPOCH_TIMING` этих прогонов против `1 435 × step_ms` из задачи 10; расхождение — в журнал (вход для прогноза этапа 3).

### Task 12: отчёт и рецепты по T4×2

- [ ] **Step 1:** в `reports/highsym_speed.md` — раздел «Stage 2, 2 x T4»: таблица опций (изображений в секунду с опцией и без, выигрыш, шум, вердикт скорости, проверка результата, решение), таблица отвергнутого без замера с долями, время эпохи «до / после» по моделям. В журнал — ядра и квота.
- [ ] **Step 2:** `CHOICE["t4x2"]` в `scripts/highsym_recipes.py` — по принятому, с комментарием-ссылкой на раздел отчёта; тест задачи 3 «равно рецепту этапа 1» заменяется тестом на новые значения.
- [ ] **Step 3:** `pytest tests/test_highsym_recipes.py -q`; коммит `Report and recipes: stage 2 on 2 x T4`.
- [ ] **Step 4:** короткое сообщение пользователю о результате T4-части (не остановка: L4-часть продолжается, как только есть квота).

### Task 13: L4×4 — раскладка, опции, равенство (с 2026-11-28 00:00 UTC)

Аккаунты `account1`, `account2`. `--accel l4x4`, остальное — как в задачах 9 и 10.

- [ ] **Step 1: раскладка.** Четыре ядра `s2-layout-<model>` (`gatr_cos` — `--steps 60 --only base base_r solo solo_r`). Первым идёт `dit`; остальные три — после того, как у его `solo` есть четыре журнала `_p0`–`_p3` с `rc == 0`. Решение по каждой модели — как в задаче 9, шаг 3.
- [ ] **Step 2: равенство раскладки.** `--kind equal --checks solo:<model> ...` для моделей с принятой `solo` (4 ранга).
- [ ] **Step 3: опции.** `i2s`, `wignerd`: `s2-options-<model> --layout <раскладка> --options eager`. Модель, оставшаяся на `ddp`: `--options nccl_p2p` (вместе с `eager`, где она применима). `preload_gpu` — по тому же условию 5 %.
- [ ] **Step 4: равенство `eager`** — для моделей, где она дала `accept`: `predict:<model>:eager`.
- [ ] **Step 5:** доля оптимизатора в шаге (`optim_ms / step_ms`) в выбранной раскладке по каждой модели — в журнал; это условие задачи 14.

### Task 14 (условная): опции оптимизатора на L4×4

Выполняется, только если в задаче 13 хотя бы у одной модели `optim_ms / step_ms >= 0.05`, и только для таких моделей. Иначе в отчёт идёт строка «отвергнуто по доле» с числом.

**Files:**
- Modify: `pose3d/config.py` (`TrainConfig`), `pose3d/train.py` (`build_optimizer`), `pose3d/engine/trainer.py` (`train_epoch`), `scripts/highsym_bench.py` (`OPTIONS`), `scripts/highsym_equal.py`
- Test: `tests/test_trainer_speed.py`, `tests/test_highsym_bench.py`, `tests/test_highsym_equal.py`

**Interfaces:**
- `TrainConfig.adamw_fused: bool = False` → `torch.optim.AdamW(..., fused=True)` на CUDA; на CPU флаг ничего не делает.
- `TrainConfig.grad_scaler: Literal["on", "auto"] = "on"`. `auto`: `GradScaler` включён, только когда в прогоне есть fp16 — `POSE3D_AMP=fp16` или автокаст бэкбона на этом устройстве равен `float16` (`backbone_autocast_dtype`); иначе шаг идёт веткой без него.
- `OPTIONS`: `fused` (`--adamw_fused`) и `no_scaler` (`--grad_scaler auto`), обе `compare_to="ref"`; `no_scaler` применима только при родном bf16.
- `highsym_equal.py --check steps --option O`: два прогона настоящего тренера по 20 шагов (`--bench_steps 20 --n_epochs 1 --bench_eval none --epoch_checkpoint`) с одним сидом, с опцией и без, и третий — повтор базы. Строка `EQUAL check=steps model=.. option=.. max_abs=.. repeat_max_abs=.. ok=..`; `ok`: `max_abs <= 1e-3` по весам из `<run>.latest.pth`.

- [ ] **Step 1:** тесты: флаги по умолчанию дают прежние вызовы (существующий тест `test_trainer_speed.py` на `fused` и `GradScaler` проходит без правок); `--adamw_fused` на CUDA-конфиге передаёт `fused=True`; `--grad_scaler auto` без fp16 — `GradScaler` не создаётся, с `POSE3D_AMP=fp16` — создаётся; `OPTIONS` и применимость; сравнение весов двух контрольных точек на готовых файлах.
- [ ] **Step 2–4:** падают → реализация → `pytest` по трём файлам проходит.
- [ ] **Step 5:** коммит `Add --adamw_fused and --grad_scaler auto`.
- [ ] **Step 6: замер.** `s2-options-<model> --layout <раскладка> --options fused no_scaler` на L4×4; для принятых — `--kind equal --checks steps:<model>:<option>` (вид проверки добавляется в генератор тем же коммитом).

### Task 15: отчёт, рецепты, остановка 2

- [ ] **Step 1:** в `reports/highsym_speed.md` — раздел «Stage 2, 4 x L4» в составе задачи 12, шаг 1; сводная таблица «до / после» по моделям и железу (шаг, изображений в секунду на сессию, эпоха, квота на 100 эпох при измеренном списании); раздел предложений (автокаст всей сети GATr-cos, `channels_last` в fp32, опции оценки, выключение SyncBN) и список решений, принятых без пользователя, с ценой ошибки.
- [ ] **Step 2:** `CHOICE["l4x4"]` — по принятому; тесты рецептов обновлены.
- [ ] **Step 3:** полный набор тестов, как в задаче 8.
- [ ] **Step 4:** коммит `Report and recipes: stage 2 on 4 x L4`; журнал квоты закрыт: израсходовано за этап, остаток по аккаунтам.
- [ ] **Step 5: остановка 2.** Показать пользователю таблицу принятых и отвергнутых опций, новые рецепты и расход квоты. Этап 3 без его ответа не начинать.
