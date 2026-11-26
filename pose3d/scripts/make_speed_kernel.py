"""Write a private, offline Kaggle GPU kernel of the high-symmetry speed work (kernel-metadata.json + notebook).

    python scripts/make_speed_kernel.py --kind bench --series d1 --owner <kaggle user> --accel t4x2 --out DIR [--steps 60] [--synthetic]
    python <kg.py> <account> kernels push -p DIR

kinds
  canary  what the account gets, in /kaggle/working/canary.json: GPUs, nproc, RAM, the free space of /dev/shm and of
          the temporary directory, torch, the ResNet-50 weights, the dataset directory, its rows by split and variant
          (expected 18,371 / 73,484 / 1,309 / 5,236), the SHA-256 of its two files against SHA256.txt, and the
          PRELOAD_EQUAL line of `highsym_bench.py --check_preload` on this GPU. The report is saved after every block;
          a failing block (a missing dataset included) is recorded as <block>_error. Missing ResNet-50 weights stop
          the kernel at the dependency cell, with its message.
  bench   scripts/highsym_bench.py --series <series> --root <the mounted dataset> --out /kaggle/working (bench.json and
          one log per configuration), with POSE3D_COMMIT the short commit of the code archive; --steps, --images,
          --timing_every, --timeout, --only and --synthetic are passed on. Each name of --only must match a label or
          a model of the series on this accelerator (checked here, not on Kaggle). --tag <text> is appended to the
          slug, and --only needs one: two parts of one series pushed from one account must not share the kernel id.
          --layout {ddp,solo} and --options NAME [NAME ...] (highsym_bench.OPTIONS) go with the series s2-options-<model>;
          a series that cannot be built on the accelerator (an option that does not apply, options without that series)
          is refused here. --extra FLAG [FLAG ...], the last option, is passed on last, as the bench's own --extra:
          trainer flags appended to every configuration (--backbone_fp16_fallback, say); it needs a --tag too.
  equal   --checks C [C ...]: scripts/highsym_equal.py, C = solo:<model> or predict:<model>:<option>. One invocation for
          all the solo checks and one for each option of the predict checks, each into its own sub-directory of
          /kaggle/working; their equal.json lists are merged into /kaggle/working/equal.json, which is saved before the
          kernel asserts that every row is ok. An invocation still running after --timeout seconds (default 1800) is
          killed with its process group and its whole process tree (the DDP ranks, each in a session of its own,
          included), and the next one goes on.
  pack    --jobs FILE --tag TAG --timeout S: scripts/highsym_pack.py with the jobs of FILE (embedded in the kernel;
          checked here by highsym_pack.check_jobs for the GPUs of the accelerator: every job needs --step_timing above
          0); pack.json and pack_<name>.log are the output, the kernel asserts that every training ended with exit
          code 0. --tag is needed (slug hsym-pack-<accel>-<tag>), and so is --timeout, the seconds the whole pack may
          run (the pack's own default, 1500 s, would end trainings of several epochs).
          --resume_kernel OWNER/SLUG mounts the output of an earlier pack kernel of the same account, and a job flag
          `@prev/<file>` (as in `--resume_from @prev/<run>.latest.pth`) becomes the path of the one file of that name
          under /kaggle/input; no such file, or several, stops the kernel before any training starts. The two go
          together. The output keeps what the trainings write (<run>.latest.pth, <run>.final.pth, <run>.hs_eval.npz).

The cells are make_sym_kernel.py's (CUDA and the expected GPUs, the RES monitor, the committed code as a git archive of
HEAD, the offline wheels and the ImageNet weights) plus one of this kind; the code and the wheels are removed from the
output at the end. The dataset high-symmetry-pascal3d and the ResNet-50 weights are the owner's.
"""
import argparse
import inspect
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from highsym_bench import EVERY, IMAGES, OPTIONS, SERIES, STEPS, TIMEOUT, configs  # noqa: E402
from highsym_pack import check_jobs  # noqa: E402
from highsym_recipes import LAYOUTS  # noqa: E402
from make_sym_kernel import ACCEL as SYM_ACCEL  # noqa: E402
from make_sym_kernel import CODE, DEPS, HEADER, IMAGE, OWN_DEPS, code_archive, notebook  # noqa: E402
from sym_recipes import MODELS  # noqa: E402

# machine_shape, competition that grants it, the GPUs a session must show (make_sym_kernel.ACCEL).
ACCEL = {**SYM_ACCEL, "rtx": ("NvidiaRtxPro6000", ["arc-prize-2026-arc-agi-3"], 1, "RTX")}
# Whether the accelerator's GPUs compute bf16 natively (sm_80 on; the T4 is sm_75): the bench runs no_autocast then.
NATIVE_BF16 = {"t4x2": False, "l4x4": True, "rtx": True}
DATASETS = ["syfry5suvzovvakmuj/ga-research-offline-deps"]
DATASET = "high-symmetry-pascal3d"          # <owner>/<this>: the owner's private copy
EQUAL_LIMIT = 1800                          # seconds an invocation of highsym_equal.py may run (kind equal)
SLUG_MAX = 50                               # Kaggle's limit on a kernel's slug

# make_sym_kernel's header with this script's first two lines: its body checks CUDA (and, for a kind other than
# `canary`, the expected GPUs) and starts the RES monitor.
HEADER_BODY = HEADER.split("\n", 2)[2]
BANNER = '''# {title}: high-symmetry PASCAL3D+ speed work, kind = {kind}. Code: branch pascal-sym @ {commit}.
# Generated by pose3d/scripts/make_speed_kernel.py; private, offline (no internet, no secrets).
'''

CANARY = '''import hashlib, tempfile
import numpy as np
os.chdir(P)
from pose3d.config import parse_args
from pose3d.datasets.highsym import find_root
from pose3d.tools.high_sym.reader import SPLITS, VARIANTS
EXPECTED_ROWS = {'train/orig': 18371, 'train/uniform': 73484, 'val/orig': 1309, 'val/uniform': 5236}
def _save():
    with open('/kaggle/working/canary.json', 'w') as f:
        json.dump(report, f, indent=1)
def _block(name, fn):   # a failing block is recorded as <name>_error; the report is saved after every block
    try:
        fn()
    except Exception as e:
        report[f'{name}_error'] = f'{type(e).__name__}: {e}'
    _save()
def _space(path):
    try:
        u = shutil.disk_usage(path)
        return dict(path=path, total_gb=round(u.total / 2**30, 2), free_gb=round(u.free / 2**30, 2))
    except OSError as e:
        return dict(path=path, error=str(e))
def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()
report = dict(gpus=GPUS, capability=list(torch.cuda.get_device_capability(0)), torch=torch.__version__,
              python=sys.version.split()[0], nproc=os.cpu_count(), weights=[os.path.basename(w) for w in WEIGHTS])
_save()
def ram():
    mem = dict(l.split(':', 1) for l in open('/proc/meminfo'))
    report.update(ram_total_gb=round(int(mem['MemTotal'].split()[0]) / 2**20, 1),
                  ram_available_gb=round(int(mem['MemAvailable'].split()[0]) / 2**20, 1))
def space():
    report.update(shm=_space('/dev/shm'), tmp=_space(tempfile.gettempdir()))
ROOT = None
def dataset():   # the one directory with index.npy and images.bin among the mounted datasets
    global ROOT
    ROOT = find_root(parse_args(['--path_to_datasets=/tmp']))
    report.update(dataset=ROOT, dataset_files=sorted(os.listdir(ROOT)))
def rows():
    idx = np.load(os.path.join(ROOT, 'index.npy'))
    counts = {f'{s}/{v}': int(((idx['split'] == i) & (idx['variant'] == j)).sum())
              for i, s in enumerate(SPLITS) for j, v in enumerate(VARIANTS)}
    report.update(rows=counts, rows_ok=counts == EXPECTED_ROWS)
def sha():
    listed = dict(reversed(l.split()) for l in open(os.path.join(ROOT, 'SHA256.txt')) if l.strip())
    report['sha_ok'] = {n: _sha256(os.path.join(ROOT, n)) == listed.get(n) for n in ('index.npy', 'images.bin')}
def preload_equal():   # the two data paths on this GPU: the plain loader against --highsym_preload gpu
    r = subprocess.run([sys.executable, '-u', 'scripts/highsym_bench.py', '--check_preload', '--root', ROOT],
                       capture_output=True, text=True, timeout=1800, env={**os.environ, 'PYTHONUNBUFFERED': '1'})
    print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
    found = [l for l in r.stdout.splitlines() if l.startswith('PRELOAD_EQUAL ')]
    if not found:
        raise RuntimeError(f'no PRELOAD_EQUAL line, exit code {r.returncode}: {r.stderr[-1000:]}')
    report['preload_equal'] = found[-1]
for name, fn in (('ram', ram), ('space', space), ('dataset', dataset)):
    _block(name, fn)
if ROOT:
    for name, fn in (('rows', rows), ('sha', sha), ('preload_equal', preload_equal)):
        _block(name, fn)
print('CANARY', json.dumps(report), flush=True)
os.chdir('/kaggle/working')
shutil.rmtree('/kaggle/working/GA-Research', ignore_errors=True)   # the output keeps canary.json only
shutil.rmtree('/kaggle/working/wheels', ignore_errors=True)
'''

# Preceded by COMMIT = <the code archive's short commit> (main), which the bench stores in bench.json.
BENCH = '''os.chdir(P)
from pose3d.config import parse_args
from pose3d.datasets.highsym import find_root
SERIES = ARGS[ARGS.index('--series') + 1]
ROOT = [] if SERIES == 'synthetic' else ['--root', find_root(parse_args(['--path_to_datasets=/tmp']))]
cmd = [sys.executable, '-u', 'scripts/highsym_bench.py', *ROOT, '--out', '/kaggle/working', *ARGS]
print(' '.join(cmd), flush=True)
t0 = time.time()
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                        env={**os.environ, 'PYTHONUNBUFFERED': '1', 'POSE3D_COMMIT': COMMIT})
for line in proc.stdout:
    print(line, end='', flush=True)
rc = proc.wait()
print(f'WALL {time.time() - t0:.0f}s', 'OUTPUTS', sorted(os.listdir('/kaggle/working')), flush=True)
os.chdir('/kaggle/working')
shutil.rmtree('/kaggle/working/GA-Research', ignore_errors=True)   # the output keeps bench.json and the logs only
shutil.rmtree('/kaggle/working/wheels', ignore_errors=True)
assert rc == 0, f'highsym_bench.py exited with code {rc}'
'''

# Preceded by COMMIT = <the code archive's short commit>, LIMIT = <seconds an invocation may run> and INVOCATIONS = [{dir, args}, ...] (the options of
# scripts/highsym_equal.py an invocation runs with, without --root and --out).
EQUAL = '''import contextlib, signal
os.chdir(P)
sys.path.insert(0, os.path.join(P, 'scripts'))
from highsym_bench import STOP_WAIT, _kill, _stop, _tree
from pose3d.config import parse_args
from pose3d.datasets.highsym import find_root
ROOT = find_root(parse_args(['--path_to_datasets=/tmp']))
rows, codes = [], {}
for inv in INVOCATIONS:
    out = os.path.join('/kaggle/working', inv['dir'])
    cmd = [sys.executable, '-u', 'scripts/highsym_equal.py', *inv['args'], '--root', ROOT, '--out', out]
    print(' '.join(cmd), flush=True)
    proc = subprocess.Popen(cmd, env={**os.environ, 'PYTHONUNBUFFERED': '1', 'POSE3D_COMMIT': COMMIT},
                            start_new_session=True)   # its own process group
    try:
        codes[inv['dir']] = proc.wait(timeout=LIMIT)
    except subprocess.TimeoutExpired:
        # torchrun starts each rank in a session of its own, out of the group: the tree is collected before the kill
        tree = _tree(proc.pid)
        print(f"TIMEOUT {inv['dir']} after {LIMIT:g}s: its process group and tree ({len(tree)} processes) are killed",
              flush=True)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        _kill(tree)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=STOP_WAIT)
        stuck = _stop(tree)
        if stuck:
            print(f"TIMEOUT {inv['dir']}: still running {STOP_WAIT:g}s after SIGKILL: pids {stuck}", flush=True)
        codes[inv['dir']] = -1
    report = os.path.join(out, 'equal.json')
    if os.path.exists(report):
        with open(report) as f:
            rows += json.load(f)
with open('/kaggle/working/equal.json', 'w') as f:
    json.dump(rows, f, indent=1)
print('EQUAL_ROWS', len(rows), 'EXIT_CODES', codes, 'OUTPUTS', sorted(os.listdir('/kaggle/working')), flush=True)
os.chdir('/kaggle/working')
shutil.rmtree('/kaggle/working/GA-Research', ignore_errors=True)   # the output keeps the reports and the logs only
shutil.rmtree('/kaggle/working/wheels', ignore_errors=True)
assert all(rc == 0 for rc in codes.values()), f'highsym_equal.py exit codes {codes}'
assert rows and all(r['ok'] for r in rows), 'rows not ok: ' + ', '.join(str(r) for r in rows if not r['ok'])
'''

# Preceded by COMMIT = ..., JOBS = <the jobs list>, PREV and the source of resolve_prev; ARGS (the header's) holds
# --timeout.
PACK = '''JOBS = [dict(j, flags=resolve_prev(j['flags'], '/kaggle/input')) for j in JOBS]   # before anything starts
os.chdir(P)
from pose3d.config import parse_args
from pose3d.datasets.highsym import find_root
ROOT = find_root(parse_args(['--path_to_datasets=/tmp']))
with open('/tmp/jobs.json', 'w') as f:
    json.dump(JOBS, f)
cmd = [sys.executable, '-u', 'scripts/highsym_pack.py', '--jobs', '/tmp/jobs.json', '--root', ROOT,
       '--out', '/kaggle/working', *ARGS]
print(' '.join(cmd), flush=True)
t0 = time.time()
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                        env={**os.environ, 'PYTHONUNBUFFERED': '1', 'POSE3D_COMMIT': COMMIT})
for line in proc.stdout:
    print(line, end='', flush=True)
rc = proc.wait()
print(f'WALL {time.time() - t0:.0f}s', 'OUTPUTS', sorted(os.listdir('/kaggle/working')), flush=True)
os.chdir('/kaggle/working')
shutil.rmtree('/kaggle/working/GA-Research', ignore_errors=True)   # the output keeps pack.json and the logs only
shutil.rmtree('/kaggle/working/wheels', ignore_errors=True)
assert rc == 0, f'highsym_pack.py exited with code {rc}'
'''


def bench_args(a) -> list[str]:
    """The options of scripts/highsym_bench.py a bench kernel runs with (without --root and --out)."""
    return ["--series", a.series, "--steps", str(a.steps), "--images", str(a.images), "--timing_every",
            str(a.timing_every), "--timeout", f"{a.timeout or TIMEOUT:g}", *(["--only", *a.only] if a.only else []),
            *(["--layout", a.layout] if a.layout else []), *(["--options", *a.options] if a.options else []),
            *(["--synthetic"] if a.synthetic else []), *(["--extra", *a.extra] if a.extra else [])]   # --extra last


def equal_invocations(checks: list[str], n_gpus: int) -> list[dict]:
    """The runs of scripts/highsym_equal.py ({dir, args}) of `checks` (solo:<model>, predict:<model>:<option>): one
    for all the solo checks, one for each option of the predict checks. ValueError for a malformed check."""
    solo, predict = [], {}
    for c in checks:
        kind, *rest = c.split(":")
        if kind == "solo" and len(rest) == 1 and rest[0] in MODELS:
            solo.append(rest[0])
        elif kind == "predict" and len(rest) == 2 and rest[0] in MODELS and rest[1] in OPTIONS:
            predict.setdefault(rest[1], []).append(rest[0])
        else:
            raise ValueError(f"check {c!r}: solo:<model> or predict:<model>:<option>; models: {', '.join(MODELS)}; "
                             f"options: {', '.join(OPTIONS)}")
    return [*([dict(dir="solo", args=["--check", "solo", "--models", *dict.fromkeys(solo), "--ranks", str(n_gpus)])]
              if solo else []),
            *(dict(dir=f"predict-{o}", args=["--check", "predict", "--models", *dict.fromkeys(m), "--option", o])
              for o, m in predict.items())]


PREV = "@prev/"                                     # a job flag @prev/<file>: that file of the mounted earlier kernel


def resolve_prev(flags, search):
    """`flags` with every @prev/<file> replaced by the one file of that name under `search`. This source runs in the
    kernel too (it uses os and PREV only)."""
    out = []
    for flag in flags:
        if not flag.startswith(PREV):
            out.append(flag)
            continue
        name = flag[len(PREV):]
        found = sorted(os.path.join(d, name) for d, _, files in os.walk(search) if name in files)
        if len(found) != 1:
            raise FileNotFoundError(f"{flag}: expected one file {name} under {search}, found {len(found)} files: {found}")
        out.append(found[0])
    return out


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=["canary", "bench", "equal", "pack"])
    ap.add_argument("--series", choices=SERIES, help="bench: the series of scripts/highsym_bench.py")
    ap.add_argument("--owner", required=True, help="Kaggle user name that will own the kernel")
    ap.add_argument("--accel", required=True, choices=sorted(ACCEL))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--code", choices=["git", "stub"], default="git", help="stub: an empty archive (tests)")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--images", type=int, default=IMAGES)
    ap.add_argument("--timing_every", type=int, default=EVERY)
    ap.add_argument("--timeout", type=float, help=f"seconds that may run: bench a configuration (default {TIMEOUT:g}), pack the whole pack "
                                                      f"(required), equal one invocation (default {EQUAL_LIMIT})")
    ap.add_argument("--layout", choices=LAYOUTS, help="bench: the layout of ref (series s2-options-<model>)")
    ap.add_argument("--options", nargs="+", metavar="OPTION", help="bench: highsym_bench.OPTIONS (s2-options-<model>)")
    ap.add_argument("--only", nargs="+", metavar="NAME")
    ap.add_argument("--checks", nargs="+", metavar="CHECK", help="equal: solo:<model> or predict:<model>:<option>")
    ap.add_argument("--jobs", type=Path, help="pack: the jobs file (a list of {name, flags, gpus})")
    ap.add_argument("--resume_kernel", metavar="OWNER/SLUG",
                    help="pack: mount this kernel's output; job flags @prev/<file> become its files")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tag", help="letters, digits, dashes appended to the slug: one kernel id per part of a series "
                                  "(needed with --only, with --extra and for the kind pack)")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], metavar="FLAG",
                    help="bench: trainer flags the bench appends to every configuration (its own --extra); the last "
                         "option")
    a = ap.parse_args(argv)
    if a.kind == "bench" and not a.series:
        ap.error("--kind bench needs --series")
    if a.kind != "bench" and (a.layout or a.options or a.only or a.extra):
        ap.error("--layout, --options, --only and --extra are for --kind bench")
    if a.kind == "equal" and not a.checks:
        ap.error("--kind equal needs --checks")
    if a.kind != "equal" and a.checks:
        ap.error("--checks is for --kind equal")
    if a.kind == "pack" and not (a.jobs and a.tag):
        ap.error("--kind pack needs --jobs and --tag (the tag is in the slug: one kernel id per pack)")
    if a.kind == "pack" and not a.timeout:
        ap.error(f"--kind pack needs --timeout: the seconds the whole pack may run (highsym_pack's default "
                 f"{TIMEOUT:g} s would kill trainings of several epochs)")
    if a.kind != "pack" and (a.jobs or a.resume_kernel):
        ap.error("--jobs and --resume_kernel are for --kind pack")
    if a.resume_kernel and not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9-]+", a.resume_kernel):
        ap.error(f"--resume_kernel {a.resume_kernel!r}: expected OWNER/SLUG")
    if a.kind == "bench" and a.only and not a.tag:
        ap.error("--only needs a --tag: two parts of one series pushed from one account would share the kernel id")
    if a.kind == "bench" and a.extra and not a.tag:
        ap.error("--extra needs a --tag: two kernels of one series with different flags would share the kernel id")
    if a.tag is not None and not re.fullmatch(r"[A-Za-z0-9-]+", a.tag):
        ap.error(f"--tag {a.tag!r}: letters, digits and dashes only")

    shape, competitions, n_gpus, gpu = ACCEL[a.accel]
    if a.kind == "bench":
        # The series as the bench will build it on this accelerator (the labels do not depend on the workers).
        try:
            todo = configs(a.series, n_gpus, a.steps, a.images, 1, a.timing_every, native_bf16=NATIVE_BF16[a.accel],
                           layout=a.layout or "ddp", options=a.options or ())
        except ValueError as e:
            ap.error(f"series {a.series} on {a.accel}: {e}")
    if a.kind == "bench" and a.only:
        labels, models = dict.fromkeys(c["label"] for c in todo), dict.fromkeys(c["model"] for c in todo)
        unknown = [name for name in a.only if name not in labels and name not in models]
        if unknown:
            ap.error(f"--only {' '.join(unknown)} matches no configuration of series {a.series} on {a.accel}; "
                     f"labels: {', '.join(labels) or 'none'}; models: {', '.join(models) or 'none'}")
    slug = f"hsym-bench-{a.series.replace('_', '-')}-{a.accel}" if a.kind == "bench" else f"hsym-{a.kind}-{a.accel}"
    if a.tag:
        slug += f"-{a.tag.lower()}"
    if len(slug) > SLUG_MAX:
        ap.error(f"the slug {slug} is longer than Kaggle's {SLUG_MAX} characters: shorten --tag")
    args, extra = [], ""
    if a.kind == "bench":
        args = bench_args(a)
    elif a.kind == "equal":
        try:
            extra = f"LIMIT = {a.timeout or EQUAL_LIMIT:g}\nINVOCATIONS = {equal_invocations(a.checks, n_gpus)!r}\n"
        except ValueError as e:
            ap.error(str(e))
    elif a.kind == "pack":
        try:
            jobs = json.loads(a.jobs.read_text())
            check_jobs(jobs, n_gpus)
        except (OSError, ValueError) as e:       # json.JSONDecodeError is a ValueError
            ap.error(f"--jobs {a.jobs}: {e}")
        wants = any(f.startswith(PREV) for j in jobs for f in j["flags"])
        if wants and not a.resume_kernel:
            ap.error(f"a job flag starts with {PREV}: give --resume_kernel, the kernel whose output holds the file")
        if a.resume_kernel and not wants:
            ap.error(f"--resume_kernel without a job flag {PREV}<file>: nothing would read the mounted output")
        args = ["--timeout", f"{a.timeout:g}"]
        extra = f"JOBS = {jobs!r}\nPREV = {PREV!r}\n{inspect.getsource(resolve_prev)}\n"
    code, commit = ("", "stub") if a.code == "stub" else code_archive()
    wheels = json.loads((Path(__file__).parent / "kernel_assets" / "gatr_wheels.json").read_text())
    cells = [(BANNER + HEADER_BODY).format(title=slug, kind=a.kind, commit=commit, run=slug, n_gpus=n_gpus, gpu=gpu,
                                           args=args),
             CODE.format(code=code), DEPS.format(wheels=wheels),
             CANARY if a.kind == "canary" else f"COMMIT = {commit!r}\n{extra}{ {'bench': BENCH, 'equal': EQUAL, 'pack': PACK}[a.kind] }"]

    a.out.mkdir(parents=True, exist_ok=True)
    meta = {"id": f"{a.owner}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False, "keywords": ["gpu"],
            "dataset_sources": [*DATASETS, f"{a.owner}/{OWN_DEPS}", f"{a.owner}/{DATASET}"],
            "kernel_sources": [a.resume_kernel] if a.resume_kernel else [],
            "competition_sources": competitions, "model_sources": [], "docker_image": IMAGE, "machine_shape": shape}
    (a.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    (a.out / meta["code_file"]).write_text(json.dumps(notebook(cells)))
    print(f"wrote {a.out}/{meta['code_file']} ({(a.out / meta['code_file']).stat().st_size / 1e3:.0f} kB), "
          f"id {meta['id']}, code @ {commit}")
    return a.out


if __name__ == "__main__":
    main()
