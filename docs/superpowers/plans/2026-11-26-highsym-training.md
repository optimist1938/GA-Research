# Обучение на high-symmetry-PASCAL3D+ Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** обучить GATr-cos, DiT, Image2Sphere и Wigner-D по 100 эпох на всей обучающей части high-symmetry-PASCAL3D+ на 2×T4 цепочками сессий Kaggle и получить отчёт с раздельной оценкой на val-`orig` и val-`uniform`.

**Architecture:** тренер получает финальную оценку с полями по каждому изображению (`engine/highsym_eval.py`); генератор ядер учится подключать вывод предыдущего ядра и подставлять контрольную точку; локальный скрипт кампании с состоянием на диске ведёт две цепочки сессий, применяет правила остановки и запускает следующую сессию; отчёт строится скриптом из массивов оценки и журналов.

**Tech Stack:** Python 3.12, PyTorch, pytest, существующие `scripts/highsym_pack.py`, `scripts/make_speed_kernel.py`, `scripts/highsym_recipes.py`, Kaggle через `gpu_pool/kg.py`.

**Spec:** `docs/superpowers/specs/2026-11-26-highsym-training-design.md`

## Global Constraints

- Все пути ниже относительно `pose3d/` в worktree ветки `pascal-sym`.
- Python: `PY=~/.cache/pypoetry/virtualenvs/3d-pose-estimation-exps-BNRy7XCQ-py3.12/bin/python`, из `pose3d/`, `PYTHONPATH=.:$HOME/.cache/pascal-sym-pydeps`. Полный набор тестов — 24 минуты (733 теста); для задачи достаточно её файлов, полный набор — перед запуском (задача 6) и в конце.
- Рецепты не меняются: `highsym_recipes.flags(model, "t4x2", seed, n_epochs=100)`. Прогон называется `highsym_recipes.run_name(model, "t4x2", seed)` = `hsym_<model>_t4x2_s<seed>`.
- Числа спека: 100 эпох; промежуточная оценка каждые 5 эпох; первая сессия — 10 эпох (GATr-cos, Image2Sphere, Wigner-D) и 16 (DiT); длина сессии H = min(10.5, остаток квоты − 0.5), при остатке меньше 1.5 ч — ждать; расхождение времени эпохи с прогнозом — не больше 20 %; масштаб GradScaler у GATr-cos не ниже 1 024; потолок квоты кампании 75 ч.
- Прогноз времени эпохи на часах, секунды: GATr-cos 1 660, DiT 1 060, Image2Sphere 380, Wigner-D 405 (удвоенная доля сессии из `reports/highsym_speed.md`, 7.5).
- Цепочки: A — `account3` (`saudabubin`): GATr-cos (GPU 0) + DiT (GPU 1), после конца DiT его GPU получает Wigner-D с сидом 1; B — `account5` (`avgurpetrovich`): Image2Sphere (GPU 0) + Wigner-D (GPU 1).
- Новое поведение тренера — только для `--dataset pascal_highsym` или за флагом, по умолчанию выключенным; остальные наборы данных и рецепты дают прежнее.
- Kaggle: только `python3 /home/bebra/GA-Research/.claude/worktrees/pose-pe/gpu_pool/kg.py <account> ...`; токены не читать; ядра приватные, офлайн, на закреплённом образе; не больше 2 GPU-сессий на аккаунт. Повторный `kernels push` того же slug запускает ядро заново: перед любым повтором проверять статус.
- Коммиты только локальные, в `pascal-sym`; `git push` не выполняется.
- Состояние и результаты кампании: `runs/highsym_train/` (в git не попадает): `campaign.json`, `campaign.log`, по каталогу на сессию.

## Отступления от спека (осознанные)

- Номер CAD-модели (`cad`) в массив оценки берётся из `index.npy` по (variant, src, view), а не из элементов датасета: элементы и их равенство с загрузкой на GPU не меняются.
- Независимая проверка кода свежим агентом делается после задачи 5, **до первого запуска** (ошибка, найденная после траты квоты, дороже), а отчёт задачи 8 проверяю сам.

## Review Focus

- Продолжение без контрольной точки: если файл предыдущей сессии не найден или их несколько, ядро обязано упасть до запуска обучения, а не начать прогон с первой эпохи.
- Двойной запуск: статус `UNKNOWN`, ошибка `push`, перезапуск скрипта кампании после перезагрузки машины — ни одно из этого не должно привести ко второму ядру той же сессии.
- Обучение, законченное в прошлой сессии, не должно попасть в следующую; обучение, убитое Kaggle по лимиту времени без строки `SEGMENT_DONE`, — это остановка кампании, а не «всё в порядке».
- Финальная оценка под DDP: изображения, продублированные шардами, не должны попасть в массив дважды, и ни одно не должно пропасть.
- Исчерпанная квота посреди цепочки — ожидание обновления, а не остановка и не запуск короткой бесполезной сессии.

---

### Task 1: финальная оценка с полями и повтор оценки без обучения

**Files:**
- Create: `pose3d/engine/highsym_eval.py`
- Modify: `pose3d/engine/trainer.py` (ветка после цикла эпох), `pose3d/train.py`, `pose3d/config.py` (`RunConfig.hs_eval_only: bool = False`)
- Test: `tests/test_highsym_eval.py`

**Interfaces:**
- Consumes: `engine/metrics.py::evaluate_fields(model, loader, cfg, n_samples, fields)`, `engine/sym_eval.py::out_dir`, `datasets/highsym.py::find_root`, `tools/high_sym/reader.py` (элементы с `cls`, `variant`, `src`, `view`).
- Produces:
  - `highsym_eval.FIELDS = ("cls", "variant", "src", "view")`, `AMBIGUOUS = (3, 7)` (bottle, diningtable), `VARIANT_NAMES = ("orig", "uniform")`.
  - `highsym_eval.cad_of(root, variant, src, view) -> np.ndarray[int]` — номера моделей строк val из `index.npy`; строка без пары — `KeyError` с её ключом.
  - `highsym_eval.unique_rows(arrays: dict, expected: int) -> dict` — по одной строке на (variant, src, view), отсортировано; число строк не равно `expected` — `RuntimeError`.
  - `highsym_eval.hs_report(arrays) -> dict` с ключами `"<variant>/<classes>/<metric>"`: variant ∈ orig, uniform, all; classes ∈ 12, 10; metric ∈ median, class_mean, acc5, acc15, acc30, n.
  - `highsym_eval.final_highsym_evaluation(model, val_loader, cfg, run) -> dict` — пишет `<out_dir>/<run_name>.hs_eval.npz` (err, cls, variant, src, view, cad) и строки `HS_FINAL variant=.. classes=.. median=.. class_mean=.. acc5=.. acc15=.. acc30=.. n=..`; вызывается каждым рангом, пишет ранг 0.
  - Тренер: для `--dataset pascal_highsym` после последней эпохи при `bench_eval == "all"` ранг 0 пишет `<run_name>.final.pth` (`{"model", "config"}`), печатает `HS_CHECKPOINT <path>`, затем вызывает `final_highsym_evaluation`; обычная `final_evaluation` для этого набора не вызывается.
  - `--hs_eval_only` (с `--dataset pascal_highsym` и `--path_to_checkpoint`): загрузить веса, выполнить `final_highsym_evaluation`, выйти; без этих двух условий — `ValueError`.

- [ ] **Step 1: тесты.** Датасет — крошечный, из `tests/test_high_sym_build.py` (`make_samples`, `cad`, `flags`, `hb.build`); модель — заглушка с `predict`, возвращающая метку, повёрнутую на известный угол.

```python
def test_cad_of_reads_the_model_numbers_of_val_rows(root): ...          # совпадает с index.npy; чужой ключ -> KeyError
def test_unique_rows_drops_ddp_duplicates_and_sorts(): ...               # дубли шардов; нехватка строки -> RuntimeError
def test_hs_report_splits_by_variant_and_class_set(): ...                # ручной пример: медианы, class_mean по 12 и по 10, acc5
def test_final_evaluation_writes_arrays_and_lines(root, tmp_path, capsys): ...   # npz: 10 строк, поля, err == известный угол; 6 строк HS_FINAL
def test_trainer_saves_final_weights_then_evaluates(root, tmp_path, monkeypatch): ...  # порядок: HS_CHECKPOINT раньше HS_FINAL; final.pth загружается
def test_segment_end_writes_no_final_files(root, tmp_path, monkeypatch): ...     # --stop_after_epoch 1 из 2: нет final.pth, нет npz
def test_other_datasets_keep_their_final_evaluation(monkeypatch): ...            # dataset pascal: вызывается прежняя final_evaluation
def test_hs_eval_only_repeats_the_evaluation(root, tmp_path): ...                # тот же npz, что после обучения; без checkpoint -> ValueError
```

- [ ] **Step 2:** `$PY -m pytest tests/test_highsym_eval.py -q` → Expected: FAIL (модуля нет).
- [ ] **Step 3: реализация.** `class_mean` — среднее медиан по классам, у которых есть строки. Число ожидаемых строк — длина набора данных загрузчика.
- [ ] **Step 4:** `$PY -m pytest tests/test_highsym_eval.py tests/test_epoch_checkpoint.py tests/test_highsym_wiring.py tests/test_sym_eval.py -q` → Expected: PASS.
- [ ] **Step 5: Commit** — `"High-symmetry training: final evaluation by variant, --hs_eval_only"`.

### Task 2: ядро, продолжающее предыдущее

**Files:**
- Modify: `scripts/make_speed_kernel.py` (вид `pack`)
- Test: `tests/test_highsym_pack.py` (дополнить)

**Interfaces:**
- Produces:
  - `make_speed_kernel.py --kind pack ... --resume_kernel OWNER/SLUG` → `kernel_sources: ["OWNER/SLUG"]`; без флага — пустой список, как раньше.
  - Во флагах заданий допустим токен `@prev/<имя файла>`; `make_speed_kernel.PREV = "@prev/"`. Функция `make_speed_kernel.resolve_prev(flags: list[str], search: str) -> list[str]` (её же текст исполняется в ячейке ядра) заменяет каждый токен единственным файлом с таким именем под `search`; нет файла или их несколько — `FileNotFoundError` с именем и найденным.
  - Токен во флагах без `--resume_kernel` и `--resume_kernel` без токенов — ошибка генератора.
  - Вывод ядра сохраняет `*.latest.pth`, `*.final.pth`, `*.hs_eval.npz`, `pack.json`, `pack_*.log`.

- [ ] **Step 1: тесты.**

```python
def test_resolve_prev_finds_the_one_checkpoint(tmp_path): ...            # файл во вложенном каталоге -> абсолютный путь
def test_resolve_prev_refuses_none_and_several(tmp_path): ...            # FileNotFoundError называет файл
def test_pack_kernel_mounts_the_previous_kernel(tmp_path): ...           # kernel_sources, токен остаётся в JOBS, ячейка зовёт resolve_prev до запуска pack
def test_resume_flags_and_resume_kernel_go_together(tmp_path): ...       # каждая из двух половин по отдельности -> SystemExit
def test_pack_cell_resolves_before_training(tmp_path, monkeypatch): ...  # исполнить ячейку с подменёнными путями: без файла падает, pack не запущен
```

- [ ] **Step 2:** FAIL → **Step 3:** реализация → **Step 4:** `$PY -m pytest tests/test_highsym_pack.py tests/test_highsym_bench.py -q` → PASS.
- [ ] **Step 5: Commit** — `"Speed kernels: a pack can continue the previous kernel's checkpoints"`.

### Task 3: логика кампании (без сети)

**Files:**
- Create: `scripts/highsym_campaign.py`
- Test: `tests/test_highsym_campaign.py`

**Interfaces:**
- Consumes: `highsym_recipes.flags`, `highsym_recipes.run_name`, `highsym_pack.check_jobs`, `highsym_bench.parse_log`.
- Produces (чистые функции):
  - `CHAINS = {"a": {"account": "account3", "owner": "saudabubin", "runs": [("gatr_cos", 0), ("dit", 0)], "spare": ("wignerd", 1)}, "b": {"account": "account5", "owner": "avgurpetrovich", "runs": [("i2s", 0), ("wignerd", 0)], "spare": None}}`
  - `N_EPOCHS = 100`, `FIRST_STOP = {"gatr_cos": 10, "dit": 16, "i2s": 10, "wignerd": 10}`, `EPOCH_S = {"gatr_cos": 1660, "dit": 1060, "i2s": 380, "wignerd": 405}`, `MAX_HOURS = 10.5`, `QUOTA_MARGIN = 0.5`, `MIN_QUOTA = 1.5`, `QUOTA_CAP = 75.0`, `EPOCH_TOLERANCE = 0.20`, `MIN_GRAD_SCALE = 1024`, `PACK_SLACK_S = 3600`.
  - `segment_hours(quota_left: float) -> float | None` — `None` значит ждать.
  - `new_state() -> dict`; `load_state(path)`, `save_state(path, state)` (атомарно: временный файл и `os.replace`).
  - `job_flags(model, seed, hours, stop_after: int | None, resume: bool) -> list[str]` — рецепт + `--step_timing 10 --epoch_checkpoint --segment_hours <hours>` + `--stop_after_epoch N` + `--resume_from @prev/<run>.latest.pth`.
  - `session_jobs(chain: dict, progress: dict, hours: float) -> list[dict]` — задания `{name, flags, gpus}` следующей сессии: незаконченные прогоны цепочки на своих GPU; `FIRST_STOP` ставится только в первой сессии цепочки (когда у всех её прогонов `epochs_done == 0`) и не касается `spare`; когда один прогон закончен, а другой нет, свободный GPU получает `spare` (если он есть и ещё не закончен); `progress` — `{run_name: {"epochs_done": int, "finished": bool}}`.
  - `slug(chain_name, session_no) -> str` = `hsym-pack-t4x2-train-<chain>-s<NN>`; `pack_timeout(hours) -> int` = `hours * 3600 + PACK_SLACK_S`.
  - `read_job(row: dict, log: str) -> dict` — из строки `pack.json` и журнала задания: `rc`, `epochs_done`, `finished` (есть строка `HS_FINAL variant=all`), `segment_done`, `resumed_at` (номер из `RESUMED ... at epoch N`), `losses` (по эпохам), `epoch_s` (медиана `train_s` эпох после первой), `min_grad_scale`, `nonfinite` (нечисловой loss).
  - `judge(session: dict, jobs: list[dict], before: dict, first_session: bool) -> list[str]` — причины остановки по разделу 7 спека (пустой список — продолжать): ненулевой `rc`; нечисловой loss; нет ни `finished`, ни `segment_done`; `resumed_at` не равен `epochs_done` прошлой сессии + 1; скачок loss после продолжения; в первой сессии `epoch_s` вне ±20 % от `EPOCH_S`; `min_grad_scale` ниже порога у GATr-cos.
  - `quota_spent(state) -> float`; `chain_done(chain, progress) -> bool`.

- [ ] **Step 1: тесты.**

```python
def test_segment_hours(): ...                      # 24.0 -> 10.5; 8.5 -> 8.0; 1.4 -> None
def test_first_session_stops_early_and_has_no_resume(): ...        # A: gatr 10, dit 16; нет --resume_from; GPU 0 и 1
def test_later_sessions_resume_from_the_previous_kernel(): ...     # токен @prev/hsym_gatr_cos_t4x2_s0.latest.pth; нет --stop_after_epoch
def test_finished_run_leaves_and_the_spare_takes_its_gpu(): ...    # dit finished -> wignerd сид 1 на GPU 1, без resume в первой своей сессии, с resume в следующей
def test_chain_b_has_no_spare(): ...               # один незаконченный прогон -> одно задание
def test_jobs_pass_the_pack_check(): ...           # check_jobs(session_jobs(...), 2) не падает
def test_read_job_parses_a_real_log_excerpt(): ... # фрагмент журнала с EPOCH_METRICS, EPOCH_TIMING, GRAD_SCALE, RESUMED, SEGMENT_DONE
def test_judge_accepts_a_clean_session(): ...
def test_judge_names_each_stop_rule(): ...         # по одному случаю на правило, включая убитое по лимиту обучение без SEGMENT_DONE
def test_state_round_trip_is_atomic(tmp_path, monkeypatch): ...    # сбой записи не портит прежний файл
```

- [ ] **Step 2:** FAIL → **Step 3:** реализация → **Step 4:** `$PY -m pytest tests/test_highsym_campaign.py -q` → PASS.
- [ ] **Step 5: Commit** — `"High-symmetry training: campaign logic (sessions, stop rules, state)"`.

### Task 4: скрипт кампании (сеть за одним классом)

**Files:**
- Modify: `scripts/highsym_campaign.py`
- Test: `tests/test_highsym_campaign.py` (дополнить)

**Interfaces:**
- Produces:
  - `class Kaggle` с методами `quota(account) -> float | None`, `status(account, ref) -> str` (`COMPLETE`, `RUNNING`, `QUEUED`, `ERROR`, `CANCEL_ACKNOWLEDGED`, `UNKNOWN`), `push(account, directory) -> tuple[bool, str]`, `fetch(account, ref, directory, pattern) -> None` — тонкие обёртки над `kg.py`; `None` / `UNKNOWN` при сбое связи.
  - `make_kernel(owner: str, slug: str, jobs: list[dict], timeout: int, resume_kernel: str | None, out: Path) -> Path` — вызов `make_speed_kernel.main` с видом `pack` (в тестах подменяется).
  - `step(state, kaggle, make_kernel, now, out_dir) -> list[str]` — один проход по обеим цепочкам, возвращает строки журнала. Для цепочки: идущая сессия → спросить статус; `COMPLETE` или `ERROR` → забрать `pack.json`, `pack_*.log`, `*.hs_eval.npz`, разобрать, применить `judge`, записать результат и расход квоты; нет идущей сессии, цепочка не закончена и не остановлена → квота → `segment_hours` → `session_jobs` → `make_kernel` → `push`.
  - Правило против двойного запуска: сессия записывается в состояние со статусом `PUSHING` **до** вызова `push`; при проходе со статусом `PUSHING` сначала спрашивается статус ядра, и `push` повторяется, только если Kaggle отвечает, что такого ядра нет.
  - `halt` цепочки: поле `halted` с причинами; остановленная цепочка не трогается, пока поле не снято вручную. Превышение `QUOTA_CAP` останавливает обе.
  - CLI: `python3 scripts/highsym_campaign.py --state runs/highsym_train/campaign.json [--once] [--dry_run] [--interval 300] [--only a|b]`; `--dry_run` печатает задания следующих сессий и ничего не отправляет.

- [ ] **Step 1: тесты** с поддельным `Kaggle` (сценарий ответов по вызовам) и поддельным `make_kernel`:

```python
def test_first_step_pushes_one_session_per_chain(tmp_path): ...
def test_running_session_is_only_polled(tmp_path): ...
def test_complete_session_is_judged_and_the_next_one_resumes(tmp_path): ...   # make_kernel получает resume_kernel = slug прошлой сессии
def test_stop_rule_halts_the_chain_and_not_the_other(tmp_path): ...
def test_error_status_halts_with_the_log_tail(tmp_path): ...
def test_low_quota_waits_without_pushing(tmp_path): ...
def test_pushing_state_is_not_pushed_twice(tmp_path): ...       # сбой после записи PUSHING: следующий проход видит RUNNING и не отправляет
def test_push_error_that_started_the_kernel_is_adopted(tmp_path): ...   # push вернул ошибку, статус RUNNING
def test_unknown_status_changes_nothing(tmp_path): ...
def test_finished_chain_is_left_alone_and_quota_cap_halts_both(tmp_path): ...
def test_dry_run_sends_nothing(tmp_path, capsys): ...
```

- [ ] **Step 2:** FAIL → **Step 3:** реализация → **Step 4:** `$PY -m pytest tests/test_highsym_campaign.py tests/test_highsym_pack.py -q` → PASS.
- [ ] **Step 5: Commit** — `"High-symmetry training: campaign runner"`.

### Task 5: отчёт

**Files:**
- Create: `scripts/highsym_report.py`
- Test: `tests/test_highsym_report.py`

**Interfaces:**
- Consumes: `<run>.hs_eval.npz` (задача 1), `campaign.json` и `pack.json` сессий (кривые, время, квота).
- Produces:
  - `load_evals(directory) -> dict[str, dict]` (ключ — имя прогона; два файла одного прогона — ошибка); `check_evals(evals)` — у всех прогонов одни и те же (variant, src, view) и те же `cls`.
  - `main_value(arrays, variant: str, classes: int) -> float` — среднее поклассовых медиан.
  - `paired_bootstrap(a, b, variant, classes, n=2000, seed=0) -> (diff, lo, hi)` для `main_value(b) − main_value(a)`, пересэмплирование внутри класса, одни индексы для обеих моделей.
  - `verdict(evals, variant="uniform", classes=10) -> dict` — `status` ∈ `best`, `not_best`, `undecided`, `incomplete` (нет одного из четырёх прогонов сида 0) и разности с интервалами.
  - `curves(sessions) -> dict[str, list[dict]]` — строки `EPOCH_METRICS` каждого прогона через все его сессии, по эпохам, без повторов.
  - `render(...) -> str`, CLI `python scripts/highsym_report.py --runs runs/highsym_train --out reports/highsym_training.md` (+ картинка кривых рядом).

- [ ] **Step 1: тесты** на синтетических массивах:

```python
def test_main_value_is_the_mean_of_class_medians_and_drops_ambiguous_classes(): ...
def test_paired_bootstrap_sees_a_real_difference_and_not_a_null_one(): ...
def test_verdict_best_not_best_undecided_incomplete(): ...
def test_second_seed_is_shown_but_not_judged(): ...
def test_check_evals_refuses_other_images(): ...
def test_curves_join_sessions_without_repeating_epochs(): ...
def test_report_has_both_variants_the_caveats_and_the_verdict(tmp_path): ...
```

- [ ] **Step 2:** FAIL → **Step 3:** реализация → **Step 4:** `$PY -m pytest tests/test_highsym_report.py -q` → PASS.
- [ ] **Step 5: Commit** — `"High-symmetry training: report script"`.

### Task 6: проверка перед запуском

- [ ] **Step 1: полный набор тестов:** `$PY -m pytest -q -p no:cacheprovider` → Expected: 0 failed.
- [ ] **Step 2: независимая проверка** свежим агентом на самой сильной модели: диапазон коммитов задач 1–5, спек, план, Review Focus дословно. Замечания Critical и Important — одним проходом, каждое с тестом, который сначала падает.
- [ ] **Step 3: сухой прогон:** `python3 scripts/highsym_campaign.py --state runs/highsym_train/campaign.json --dry_run` → Expected: по два задания на цепочку, флаги рецептов, `--stop_after_epoch` 10 / 16 / 10 / 10, GPU 0 и 1, slug `hsym-pack-t4x2-train-a-s01` и `...-b-s01`.
- [ ] **Step 4:** квота всего пула (все каталоги `~/.kaggle-accounts`), запись в журнал.

### Task 7: кампания

- [ ] **Step 1: запуск:** `nohup python3 scripts/highsym_campaign.py --state runs/highsym_train/campaign.json > runs/highsym_train/campaign.log 2>&1 &`. Expected: две сессии отправлены, статусы `RUNNING` или `QUEUED`.
- [ ] **Step 2: первая сессия цепочки B** (около 1.2 ч). Expected: `judge` пуст; время эпохи в пределах 20 % от прогноза; вторая сессия отправлена сама и её журнал (после завершения) начинается с `RESUMED ... at epoch 11`. Сюда же — измеренная цена продолжения (от старта ядра до первого шага).
- [ ] **Step 3: первая сессия цепочки A** (около 5 ч). Expected: то же; масштаб GradScaler у GATr-cos не ниже 1 024.
- [ ] **Step 4: сопровождение.** При остановке цепочки — показать пользователю причину и числа, ничего не перезапускать самому. При перезагрузке машины — тот же запуск с тем же файлом состояния.
- [ ] **Step 5: конец.** Expected: у пяти прогонов (четыре сида 0 и Wigner-D с сидом 1) есть `<run>.hs_eval.npz` на 6 545 строк.

### Task 8: отчёт и закрытие

**Files:**
- Create: `reports/highsym_training.md`, `reports/highsym_training_curves.png`, `reports/highsym_training_journal.md`

- [ ] **Step 1:** `python scripts/highsym_report.py --runs runs/highsym_train --out reports/highsym_training.md`; числа таблиц сверить со строками `HS_FINAL` журналов.
- [ ] **Step 2: журнал:** сессии (ядро, аккаунт, эпохи, время, квота до и после), цена продолжения, прогноз против факта, все остановки и их причины.
- [ ] **Step 3:** полный набор тестов → 0 failed. **Commit** — `"Report: training on high-symmetry-PASCAL3D+"`.
