"""Deterministic data and MC seed-0 helpers."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np


def load_numeric_csv(path: str | Path, delimiter=","):
    """Load a numeric CSV without requiring pandas; returns header and float64 data."""
    path = Path(path)
    with path.open(newline="") as f:
        reader = csv.reader(f, delimiter=delimiter)
        header = next(reader)
        rows = [[float(x) for x in row] for row in reader if row]
    return header, np.asarray(rows, dtype=np.float64)


def mc_seed0_split(n_rows: int, sample_size: int = 500, test_size: float = 0.3):
    """Reproduce sklearn's global-RNG ShuffleSplit sequence used by MC.

    ``train_test_split(..., test_size=.3, shuffle=True)`` uses a permutation,
    puts the first ``ceil(test_size*n)`` entries in the test split, and returns
    train before test.  The subsequent ``np.random.choice`` is deliberately
    performed on the same global RNG state.
    """
    if n_rows <= 0 or not 0 < test_size < 1:
        raise ValueError("invalid n_rows/test_size")
    np.random.seed(0)
    permutation = np.random.permutation(n_rows)
    n_test = int(np.ceil(test_size * n_rows))
    n_train = n_rows - n_test
    train_idx = permutation[n_test:n_test + n_train]
    test_idx = permutation[:n_test]
    if sample_size > len(test_idx):
        raise ValueError("sample_size exceeds test split")
    sampled = test_idx[np.random.choice(len(test_idx), size=sample_size, replace=False)]
    return train_idx.astype(np.int64), test_idx.astype(np.int64), sampled.astype(np.int64)


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
