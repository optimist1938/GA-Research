"""high-symmetry-PASCAL3D+ held on the training device: every image decoded once into uint8.

`prepare` decodes (a thread pool; cv2.imdecode releases the GIL) and writes uint8 arrays plus the label fields;
`loaders` moves them to the device and returns objects that stand in for the DataLoaders: same batches, same
consumption of the global RNG (see GpuBatches)."""
import math
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DistributedSampler, RandomSampler, SequentialSampler, Subset

from pose3d.datasets.highsym import highsym_datasets
from pose3d.datasets.pascal_highsym import HighSymPascal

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


def _decode(base, i):
    if base._blob is None:
        base._blob = np.memmap(base.path, dtype=np.uint8, mode="r")
    row = base.rows[i]
    start = int(row["off"])
    grey = cv2.imdecode(np.asarray(base._blob[start:start + int(row["len"])]), cv2.IMREAD_GRAYSCALE)
    if grey is None:
        raise RuntimeError(f"{base.path}: image {i} ({row['name'].decode()}) does not decode")
    return grey


def _decode_split(dataset: ConcatDataset):
    jobs = [(base, i) for base, idx in _leaves(dataset) for i in idx]
    images = np.empty((len(jobs), SIDE, SIDE), dtype=np.uint8)

    def work(k):
        images[k] = _decode(*jobs[k])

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


def preload_dir(cfg) -> str:
    return (cfg.data.highsym_preload_dir or os.environ.get("POSE3D_PRELOAD_DIR")
            or f"/dev/shm/pose3d_highsym_{os.getpid()}")


def prepare(cfg) -> str:
    """Decode the training and validation sets (after bench_eval_images) once; returns the directory.
    Nothing is decoded when the directory already holds the files."""
    out = preload_dir(cfg)
    os.makedirs(out, exist_ok=True)
    datasets = None
    for name, split in zip(_SPLITS, range(2)):
        npy, npz = _files(out, name)
        if os.path.exists(npy) and os.path.exists(npz):
            continue
        datasets = datasets or highsym_datasets(cfg)
        images, fields = _decode_split(datasets[split])
        _atomic(npy, lambda f: np.save(f, images))
        _atomic(npz, lambda f: np.savez(f, **fields))      # the .npz is written last: it marks the pair complete
    return out


class GpuBatches:
    """Iterable of batch dicts built on the device, standing in for a DataLoader.

    An iterator of a torch DataLoader draws one int64 from the global generator (its base seed) before the
    sampler is touched; __iter__ does the same, so the global RNG ends in the same state and a RandomSampler
    yields the same order as it does under the DataLoader."""

    def __init__(self, images, fields, sampler, batch_size, dataset):
        self.images, self.fields = images, fields
        self.sampler, self.batch_size, self.dataset = sampler, batch_size, dataset

    def __len__(self):
        return math.ceil(len(self.sampler) / self.batch_size)

    def __iter__(self):
        torch.empty((), dtype=torch.int64).random_()
        order = torch.tensor(list(self.sampler), dtype=torch.long, device=self.images.device)
        for start in range(0, len(order), self.batch_size):
            idx = order[start:start + self.batch_size]
            grey = self.images[idx].float() / 255
            batch = dict(img=grey.unsqueeze(1).expand(-1, 3, -1, -1).contiguous())
            batch.update({k: self.fields[k][idx] for k in FIELDS})
            yield batch


def _to_device(arrays, device):
    out = torch.empty(arrays.shape, dtype=torch.uint8, device=device)
    for i in range(0, len(arrays), CHUNK):
        out[i:i + CHUNK] = torch.from_numpy(np.array(arrays[i:i + CHUNK])).to(device)
    return out


def _load(out, name, device, shard=None):
    npy, npz = _files(out, name)
    images = np.load(npy, mmap_mode="r")
    with np.load(npz) as z:
        fields = {k: z[k] for k in FIELDS}
    if shard is not None:
        rank, world = shard
        images, fields = images[rank::world], {k: v[rank::world] for k, v in fields.items()}
    return _to_device(images, device), {k: torch.from_numpy(v).to(device) for k, v in fields.items()}


def loaders(cfg):
    """(train, val) GpuBatches for cfg, reading the directory `prepare` wrote (cfg.data.highsym_preload_dir)."""
    device = torch.device("cpu") if cfg.device is None else torch.device(cfg.device)
    out = cfg.data.highsym_preload_dir or prepare(cfg)
    train_dataset, val_dataset = highsym_datasets(cfg)
    batch_size = cfg.per_gpu_batch_size
    world = cfg.world_size
    if world > 1:
        sampler = DistributedSampler(train_dataset, num_replicas=world, rank=cfg.rank,
                                     shuffle=True, seed=cfg.run.seed or 0, drop_last=True)
        shard = (cfg.rank, world)
        val_dataset = Subset(val_dataset, range(cfg.rank, len(val_dataset), world))
    else:
        sampler, shard = RandomSampler(train_dataset), None
    train = GpuBatches(*_load(out, "train", device), sampler, batch_size, train_dataset)
    val = GpuBatches(*_load(out, "val", device, shard), SequentialSampler(val_dataset), batch_size, val_dataset)
    return train, val
