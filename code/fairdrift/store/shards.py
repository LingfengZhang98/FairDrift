"""Atomic inference shard persistence."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np


def atomic_save_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    np.savez_compressed(tmp, **arrays)
    # numpy appends .npz if the temporary name lacks it.
    actual = Path(str(tmp) + ".npz") if not tmp.exists() and Path(str(tmp) + ".npz").exists() else tmp
    os.replace(actual, path)
    return path


def load_shards(directory):
    paths = sorted(Path(directory).glob("*.npz"))
    arrays = []
    for path in paths:
        with np.load(path, allow_pickle=False) as stored:
            arrays.append(dict(stored))
    if not arrays:
        return {}
    keys = arrays[0].keys()
    if any(set(a) != set(keys) for a in arrays[1:]):
        raise ValueError("inference shard schemas differ; do not mix legacy and raw-logprob shards")
    return {key: np.concatenate([a[key] for a in arrays]) for key in keys}


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
