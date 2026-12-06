"""Write a private, offline Kaggle kernel for the 3D part of the universal-model validation matrix
(reports/universal_matrix_3d.md): SYMSOL I with 10 % training data, and the high-irreps tilted pyramids.

    python scripts/make_matrix_kernel.py --slug umx3d-symsol-gatr --owner <kaggle user> --accel t4x2 --out DIR \
        --job NAME=<recipe>:<benchmark>:<seed>[:<extra flags, space-separated>]
    python gpu_pool/launcher.py --notebook DIR/<slug>.ipynb ...   (or gpu_pool/race_launch.py)

recipes (both read the same sphere-cloud tokens, same ResNet-50, data, schedule and seed; nothing else differs):
  gatr_both   GATr-cos with --pin_pose_encoding frame_both (the current fair GATr of reports/gatr_ood_fix.md).
              On SYMSOL: the USAGE.md champion recipe verbatim (cosine-directed attention, 8 heads, inverse temperature
              started at the default 30, cap 100; HEALPix nside 4, 7 x 7 grid) plus frame_both.
              On the tilted pyramids: the gatr_cos recipe of scripts/hirr_recipes.py (start 120, cap 1000, nside 8,
              14 x 14 grid) plus frame_both.
  dit_s120    DiT-geobias with a fixed attention bias 120 cos(angle(R d_h, x_j)) (R: current rotation, d_h: learned
              direction per head, x_j: token direction): the dit_s120 recipe of scripts/hirr_recipes.py
              (--dit_dim 21, 8 heads, 4 blocks, MLP ratio 4), on the same tokens as GATr for that benchmark.
benchmarks:
  symsol1     SYMSOL I, 4,500 train views per shape (10 %), all 5,000 test views; 40 epochs, validation every 10.
  tilt30, tilt60   reports/high_irreps_benchmark.md regimes (renders <owner>/high-irreps-ngon); 10 epochs, validation
              every 2, then scripts/hirr_eval.py on the saved checkpoint (300 test views per shape, 32 samples).

--accel t4x2 adds --ddp --num_gpus 2 --sync_bn to every job (one training over both T4s; global batch stays 64) and
--backbone_fp16_fallback to GATr jobs only (scripts/make_ngon_kernel.py ACCEL_FLAGS: checked for GATr-cos; it shifted
DiT's result, so DiT keeps its fp32 ResNet). --accel rtx adds nothing (the trainer's defaults are the fast options).

The notebook is self-contained: the committed code (git archive of HEAD) and the GATr wheels ride inside it; the other
wheels and the ImageNet weights come from the offline-deps datasets. No internet, no secrets.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_sym_kernel import CODE, DEPS, code_archive, notebook  # noqa: E402
from hirr_recipes import flags as hirr_flags  # noqa: E402

SHARED_DEPS = "syfry5suvzovvakmuj/ga-research-offline-deps"
OWN_DEPS = "ga-research-offline-deps-natcos"
DATA_SLUG = {"symsol1": "symsol1-10pct-fulltest", "tilt30": "high-irreps-ngon", "tilt60": "high-irreps-ngon"}
# machine shape, GPUs a session must show, competition (RTX is granted only through it, internet off).
ACCEL = {"t4x2": ("NvidiaTeslaT4", 2, "T4", []),
         "rtx": ("NvidiaRtxPro6000", 1, "RTX", ["generalist-gaming-agent"])}
T4X2 = {"*": ["--ddp", "--num_gpus", "2", "--sync_bn"], "gatr_both": ["--backbone_fp16_fallback"]}

# SYMSOL I champion recipe of pose3d/USAGE.md ("Champion recipe"), minus its 4-GPU DDP flags (set per accelerator).
SYMSOL_BASE = ["--model", "clifford_flow", "--encoder", "resnet50", "--dataset", "symsol", "--symsol_set", "1",
               "--symsol_train_views", "4500", "--symsol_test_views", "5000", "--cond_tokens", "spherecloud",
               "--pose_tokens", "frame_pin", "--condition_head", "none", "--dircloud_scalars", "64",
               "--optimizer", "adamw", "--lr", "1e-4", "--lr_scaling", "sqrt", "--lr_schedule", "cosine",
               "--warmup_epochs", "0", "--n_epochs", "40", "--batch_size", "64", "--no-ema", "--fixed_val_noise",
               "--no-use_warp", "--no-use_synth", "--no-symsol_likelihood", "--eval_every", "10"]
SYMSOL_MODEL = {
    "gatr_both": ["--vector_field", "gatr", "--gatr_mv_channels", "8", "--gatr_s_channels", "32",
                  "--no-gatr_zero_readout", "--gatr_attention", "cosdir", "--gatr_heads", "8",
                  "--pin_pose_encoding", "frame_both"],
    "dit_s120": ["--vector_field", "dit_geobias", "--dit_dim", "21", "--dit_heads", "8", "--dit_blocks", "4",
                 "--dit_mlp_ratio", "4", "--dit_geobias_scale", "120"],
}
HIRR_RECIPE = {"gatr_both": ("gatr_cos", ["--pin_pose_encoding", "frame_both"]), "dit_s120": ("dit_s120", [])}


def job_flags(recipe: str, bench: str, seed: int, accel: str) -> tuple[list[str], bool]:
    """(flags of `python -m pose3d`, whether scripts/hirr_eval.py runs after training)."""
    if recipe not in SYMSOL_MODEL:
        raise ValueError(f"recipe is one of {sorted(SYMSOL_MODEL)}, got {recipe!r}")
    if bench == "symsol1":
        args, hirr = [*SYMSOL_MODEL[recipe], *SYMSOL_BASE, "--seed", str(seed)], False
    elif bench in ("tilt30", "tilt60"):
        base, extra = HIRR_RECIPE[recipe]
        args, _ = hirr_flags(base, bench, seed)
        args = [a for a in args if a != "--no-ddp"] + extra
        args, hirr = args, True
    else:
        raise ValueError(f"benchmark is one of symsol1, tilt30, tilt60, got {bench!r}")
    if accel == "t4x2":
        args = [*args, *T4X2["*"], *T4X2.get(recipe, [])]
    elif bench != "symsol1":
        args = [*args, "--no-ddp"]
    return args, hirr


HEADER = '''# {title}: universal-model validation matrix, 3D part ({accel}). Code @ {commit}.
# Generated by pose3d/scripts/make_matrix_kernel.py; private, offline (no internet, no secrets).
import base64, glob, io, json, os, shutil, subprocess, sys, tarfile, threading, time
JOBS = {jobs!r}
EXPECT = ({n_gpus}, {gpu!r})
import torch
assert torch.cuda.is_available(), 'no CUDA GPU in this session (the accelerator was not granted): not running'
GPUS = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print('GPUs:', GPUS, 'capability', torch.cuda.get_device_capability(0), 'torch', torch.__version__, flush=True)
assert len(GPUS) >= EXPECT[0] and all(EXPECT[1] in g for g in GPUS), f'expected {{EXPECT}}, got {{GPUS}}: not running'
print(subprocess.run(['free', '-g'], capture_output=True, text=True).stdout, 'nproc', os.cpu_count(), flush=True)

def _monitor():   # one RES line every five minutes: host RAM and GPU memory / utilisation
    while True:
        try:
            m = dict(l.split(':', 1) for l in open('/proc/meminfo'))
            g = lambda k: int(m[k].split()[0]) / 2**20
            smi = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
                                  '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split('\\n')
            print(f"RES {{time.strftime('%H:%M:%S')}} ram_avail {{g('MemAvailable'):.1f}}/{{g('MemTotal'):.1f}} GB | gpu "
                  + ' ; '.join(s.replace(' ', '') for s in smi if s.strip()), flush=True)
        except Exception as e:
            print('RES error', e, flush=True)
        time.sleep(300)
threading.Thread(target=_monitor, daemon=True).start()
'''

DATA = '''def _root(marker, up):
    hits = sorted(glob.glob(f'/kaggle/input/**/{marker}', recursive=True))
    if not hits:
        return None
    p = hits[0]
    for _ in range(up):
        p = os.path.dirname(p)
    return p
ROOTS = {'symsol1': _root('symsol/train/rotations.npz', 3), 'tilt30': _root('hirr_tilt30/test/pyr7.npz', 3),
         'tilt60': _root('hirr_tilt60/test/pyr7.npz', 3)}
print('data roots:', ROOTS, flush=True)
for _, _, bench, _, _ in JOBS:
    assert ROOTS[bench], f"the data set of {bench} is not mounted: {os.listdir('/kaggle/input')}"
'''

RUN = '''os.chdir('/kaggle/working/GA-Research/pose3d')
env = {**os.environ, 'WANDB_MODE': 'offline', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
       'PYTHONUNBUFFERED': '1', 'POSE3D_OUT_DIR': '/kaggle/working', 'PYTHONPATH': '.',
       # SYMSOL: one file-backed uint8 pixel cache shared by both DDP ranks (datasets/symsol.py). Without it each rank
       # decodes its own ~7 GB copy and a T4 x 2 session runs out of host RAM while loading.
       'SYMSOL_SHARED_CACHE': '/tmp/symsol_shared_cache'}
nw = max(2, min(8, (os.cpu_count() - 2) // max(1, len(GPUS))))
T_START, LIMIT_MIN = time.time(), 710          # Kaggle ends a session at 12 h
failed = []

def _stream(cmd, log, minutes):
    with open(log, 'a') as fh:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        def _watchdog():
            time.sleep(minutes * 60)
            if proc.poll() is None:
                print(f'WATCHDOG: killing after {minutes:.0f} minutes', flush=True)
                proc.kill()
        threading.Thread(target=_watchdog, daemon=True).start()
        for line in proc.stdout:
            print(line, end='', flush=True); fh.write(line); fh.flush()
        return proc.wait()

for name, args, bench, hirr, minutes in JOBS:
    left = LIMIT_MIN - (time.time() - T_START) / 60
    if left < 10:
        print(f'JOB_SKIPPED {name}: {left:.0f} min left in the session', flush=True); failed.append(name); continue
    t0 = time.time()
    print(f'JOB_START {name} budget {minutes} min', flush=True)
    base = [f'--path_to_datasets={ROOTS[bench]}', '--platform=kaggle', f'--run_name={name}', '--num_workers', str(nw), *args]
    cmd = [sys.executable, '-u', '-m', 'pose3d', *base]
    print(' '.join(cmd), flush=True)
    rc = _stream(cmd, f'/kaggle/working/{name}.log', min(minutes, left - 5))
    for f in (f'{name}.pth', f'/kaggle/working/GA-Research/pose3d/{name}.pth'):
        if os.path.exists(f) and not os.path.exists(f'/kaggle/working/{name}.pth'):
            shutil.move(f, f'/kaggle/working/{name}.pth')
    if rc == 0 and hirr and os.path.exists(f'/kaggle/working/{name}.pth'):
        ev_args = [a for a in base if a not in ('--ddp', '--sync_bn', '--backbone_fp16_fallback')]
        if '--num_gpus' in ev_args:
            i = ev_args.index('--num_gpus'); del ev_args[i:i + 2]
        ev = [sys.executable, '-u', 'scripts/hirr_eval.py', '--checkpoint', f'/kaggle/working/{name}.pth',
              '--out', f'/kaggle/working/{name}.hirr.json', '--', *ev_args, '--no-ddp']
        rc = _stream(ev, f'/kaggle/working/{name}.log', max(5, LIMIT_MIN - (time.time() - T_START) / 60 - 3))
    print(f'JOB_END {name} rc {rc} wall {time.time() - t0:.0f}s', flush=True)
    if rc != 0:
        failed.append(name)
os.chdir('/kaggle/working')
shutil.rmtree('/kaggle/working/GA-Research', ignore_errors=True)   # the output keeps logs, json and weights only
shutil.rmtree('/kaggle/working/wheels', ignore_errors=True)
print('OUTPUTS', sorted(os.listdir('/kaggle/working')), flush=True)
assert not failed, f'failed jobs: {failed}'
'''


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--owner", required=True, help="Kaggle user name that will own the kernel")
    ap.add_argument("--accel", required=True, choices=sorted(ACCEL))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--job", action="append", required=True, help="NAME=recipe:benchmark:seed[:extra flags]")
    ap.add_argument("--minutes", type=int, default=700, help="watchdog budget per job (minutes)")
    a = ap.parse_args(argv)

    shape, n_gpus, gpu, competitions = ACCEL[a.accel]
    jobs, benches = [], set()
    for text in a.job:
        name, spec = text.split("=", 1)
        parts = spec.split(":", 3)
        recipe, bench, seed = parts[0], parts[1], int(parts[2])
        args, hirr = job_flags(recipe, bench, seed, a.accel)
        args += parts[3].split() if len(parts) > 3 else []
        jobs.append((name, args, bench, hirr, a.minutes))
        benches.add(bench)
    code, commit = code_archive()
    wheels = json.loads((Path(__file__).parent / "kernel_assets" / "gatr_wheels.json").read_text())
    cells = [HEADER.format(title=a.slug, accel=a.accel, commit=commit, jobs=jobs, n_gpus=n_gpus, gpu=gpu),
             CODE.format(code=code), DEPS.format(wheels=wheels), DATA, RUN]
    a.out.mkdir(parents=True, exist_ok=True)
    datasets = [SHARED_DEPS, f"{a.owner}/{OWN_DEPS}", *sorted({f"{a.owner}/{DATA_SLUG[b]}" for b in benches})]
    meta = {"id": f"{a.owner}/{a.slug}", "title": a.slug, "code_file": f"{a.slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False, "keywords": ["gpu"], "dataset_sources": datasets, "kernel_sources": [],
            "competition_sources": competitions, "model_sources": [], "machine_shape": shape}
    (a.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    (a.out / meta["code_file"]).write_text(json.dumps(notebook(cells)))
    print(f"wrote {a.out}/{meta['code_file']} ({(a.out / meta['code_file']).stat().st_size / 1e3:.0f} kB), "
          f"id {meta['id']}, code @ {commit}, datasets {datasets}")
    for name, args, bench, hirr, _ in jobs:
        print(f"JOB {name} [{bench}{', then hirr_eval' if hirr else ''}]: python -m pose3d {' '.join(args)}")
    return a.out


if __name__ == "__main__":
    main()
