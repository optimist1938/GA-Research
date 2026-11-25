"""high-symmetry-PASCAL3D+ held on the training device: every image decoded once into uint8.

`prepare` decodes (a thread pool; cv2.imdecode releases the GIL) and writes uint8 arrays plus the label fields;
`loaders` moves them to the device and returns objects that stand in for the DataLoaders: same batches, same
consumption of the global RNG (see GpuBatches)."""
import math
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DistributedSampler, RandomSampler, SequentialSampler, Subset

from pose3d.datasets.highsym import find_root, highsym_datasets

FIELDS = ("rot", "cls", "src", "view", "variant")
SIDE = 224
CHUNK = 4096                                      # images per host-to-device copy
_SPLITS = ("train", "val")


def _leaves(dataset):
    """(HighSymPascal, local indices) of each part of a ConcatDataset, in order."""
    for part in dataset.datasets:
        if isinstance(part, Subset):
            yield part.dataset, list(part.indices)
        else:
            yield part, list(range(len(part)))


def _decode_split(dataset: ConcatDataset):
    jobs = [(base, i) for base, idx in _leaves(dataset) for i in idx]
    images = np.empty((len(jobs), SIDE, SIDE), dtype=np.uint8)

    def work(k):
        base, i = jobs[k]
        images[k] = base.grey(i)

    with ThreadPoolExecutor(max_workers=min(32, os.cpu_count() or 1)) as pool:
        list(pool.map(work, range(len(jobs))))
    rows = [base.rows[i] for base, i in jobs]
    variant = [base.variant_id for base, _ in jobs]
    fields = dict(rot=np.stack([r["rot"] for r in rows]).astype(np.float32),
                  cls=np.array([[int(r["cls"])] for r in rows], dtype=np.int64),
                  src=np.array([int(r["src"]) for r in rows], dtype=np.int64),
                  view=np.array([int(r["view"]) for r in rows], dtype=np.int64),
                  variant=np.array(variant, dtype=np.int64))
    return images, fields


def _atomic(path, write):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def _files(out, name):
    return os.path.join(out, f"{name}.u8.npy"), os.path.join(out, f"{name}.npz")


MARGIN = 1 << 30                                  # free space kept beyond the arrays in /dev/shm
_SHM = "/dev/shm"


def _meta(cfg, count):
    """What a stored split must match: the dataset root and the number of rows."""
    return dict(meta_root=np.array(find_root(cfg)), meta_count=np.array(count))


def _stored_ok(cfg, out, name, count):
    npy, npz = _files(out, name)
    if not (os.path.exists(npy) and os.path.exists(npz)):
        return False
    with np.load(npz) as z:
        want = _meta(cfg, count)
        return all(k in z and z[k] == v for k, v in want.items()) and np.load(npy, mmap_mode="r").shape[0] == count


def preload_dir(cfg, nbytes) -> str:
    """The configured directory; else /dev/shm if the arrays and a margin fit there; else a temporary one."""
    chosen = cfg.data.highsym_preload_dir or os.environ.get("POSE3D_PRELOAD_DIR")
    if chosen:
        return chosen
    if os.path.isdir(_SHM) and shutil.disk_usage(_SHM).free >= nbytes + MARGIN:
        return os.path.join(_SHM, f"pose3d_highsym_{os.getpid()}")
    return tempfile.mkdtemp(prefix="pose3d_highsym_")


def prepare(cfg) -> str:
    """Decode the training and validation sets (after bench_eval_images) once; returns the directory.
    A split already stored there for the same dataset root and size is not decoded again; a stale one is rebuilt."""
    datasets = highsym_datasets(cfg)
    nbytes = sum(len(d) for d in datasets) * SIDE * SIDE
    out = preload_dir(cfg, nbytes)
    os.makedirs(out, exist_ok=True)
    written = 0
    for name, dataset in zip(_SPLITS, datasets):
        npy, npz = _files(out, name)
        if _stored_ok(cfg, out, name, len(dataset)):
            continue
        images, fields = _decode_split(dataset)
        _atomic(npy, lambda f: np.save(f, images))
        _atomic(npz, lambda f: np.savez(f, **fields, **_meta(cfg, len(dataset))))  # last: marks the pair
        written += images.nbytes
    print(f"highsym preload: {out}, {written} bytes written", flush=True)
    return out


def _lut(device):
    """grey level -> float, with the reader's own expression (CUDA's x / 255 would multiply by 1/255)."""
    return torch.from_numpy(np.arange(256, dtype=np.float32) / 255).to(device)


class GpuBatches:
    """Iterable of batch dicts built on the device, standing in for a DataLoader.

    An iterator of a torch DataLoader draws one int64 from the global generator (its base seed) before the
    sampler is touched; __iter__ does the same, so the global RNG ends in the same state and a RandomSampler
    yields the same order as it does under the DataLoader. With persistent workers the loader draws only when
    its iterator is first created, later epochs reset it without drawing: `persistent` copies that."""

    def __init__(self, images, fields, sampler, batch_size, dataset, persistent=False):
        self.images, self.fields = images, fields
        self.persistent, self._iterated = persistent, False
        self.lut = _lut(images.device)
        self.sampler, self.batch_size, self.dataset = sampler, batch_size, dataset

    def __len__(self):
        return math.ceil(len(self.sampler) / self.batch_size)

    def __iter__(self):
        if not (self.persistent and self._iterated):
            torch.empty((), dtype=torch.int64).random_()
        self._iterated = True
        order = torch.tensor(list(self.sampler), dtype=torch.long, device=self.images.device)
        for start in range(0, len(order), self.batch_size):
            idx = order[start:start + self.batch_size]
            grey = self.lut[self.images[idx].long()]
            batch = dict(img=grey.unsqueeze(1).expand(-1, 3, -1, -1).contiguous())
            batch.update({k: self.fields[k][idx] for k in FIELDS})
            yield batch


def _to_device(arrays, device):
    out = torch.empty(arrays.shape, dtype=torch.uint8, device=device)
    for i in range(0, len(arrays), CHUNK):
        out[i:i + CHUNK] = torch.from_numpy(np.array(arrays[i:i + CHUNK])).to(device)
    return out


def _load(cfg, out, name, device, count, shard=None):
    npy, npz = _files(out, name)
    if not _stored_ok(cfg, out, name, count):
        raise ValueError(f"{out} does not hold the {name} split of this configuration (dataset root "
                         f"{find_root(cfg)}, {count} images); remove it or point --highsym_preload_dir elsewhere")
    images = np.load(npy, mmap_mode="r")
    with np.load(npz) as z:
        fields = {k: z[k] for k in FIELDS}
    if shard is not None:
        rank, world = shard
        images, fields = images[rank::world], {k: v[rank::world] for k, v in fields.items()}
    return _to_device(images, device), {k: torch.from_numpy(v).to(device) for k, v in fields.items()}


def loaders(cfg):
    """(train, val) GpuBatches for cfg, reading the directory `prepare` wrote. A single process prepares it itself
    (`prepare` keeps what is already stored there); a DDP rank reads cfg.data.highsym_preload_dir, which the parent
    prepared before torchrun (engine/distributed.maybe_relaunch)."""
    device = torch.device("cpu") if cfg.device is None else torch.device(cfg.device)
    from pose3d.datasets.pascal import _num_workers
    out = prepare(cfg) if cfg.world_size == 1 else cfg.data.highsym_preload_dir or prepare(cfg)
    train_dataset, val_dataset = highsym_datasets(cfg)
    persistent, n_val = _num_workers(cfg) > 0, len(val_dataset)
    batch_size = cfg.per_gpu_batch_size
    world = cfg.world_size
    if world > 1:
        sampler = DistributedSampler(train_dataset, num_replicas=world, rank=cfg.rank,
                                     shuffle=True, seed=cfg.run.seed or 0, drop_last=True)
        shard = (cfg.rank, world)
        val_dataset = Subset(val_dataset, range(cfg.rank, len(val_dataset), world))
    else:
        sampler, shard = RandomSampler(train_dataset), None
    train = GpuBatches(*_load(cfg, out, "train", device, len(train_dataset)), sampler, batch_size, train_dataset,
                      persistent)
    val = GpuBatches(*_load(cfg, out, "val", device, n_val, shard), SequentialSampler(val_dataset), batch_size,
                     val_dataset, persistent)
    return train, val
