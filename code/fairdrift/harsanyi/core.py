"""Fast Möbius/Harsanyi transforms using the MC coalition ordering."""

from __future__ import annotations

import numpy as np


def _infer_n(n_coalitions: int) -> int:
    if n_coalitions < 1 or n_coalitions & (n_coalitions - 1):
        raise ValueError("the coalition axis must have length 2**n")
    return n_coalitions.bit_length() - 1


def coalition_masks(n: int) -> np.ndarray:
    """Return a [2**n, n] bool mask matrix in MC/HIFI bit order."""
    if n < 0:
        raise ValueError("n must be non-negative")
    return np.asarray(
        [[bool((c >> (n - 1 - j)) & 1) for j in range(n)] for c in range(2**n)],
        dtype=bool,
    )


def coalition_members(c: int, n: int) -> tuple[int, ...]:
    """Return player indices in coalition ``c`` (player 0 is the high bit)."""
    if c < 0 or c >= 2**n:
        raise ValueError("coalition id outside the n-player range")
    return tuple(j for j in range(n) if (c >> (n - 1 - j)) & 1)


def harsanyi(u: np.ndarray) -> np.ndarray:
    """Compute Harsanyi dividends along the last axis.

    ``u[..., c]`` is the value of coalition ``c``.  The operation is float64
    throughout, as required by §10.2, and preserves all leading dimensions.
    """
    arr = np.asarray(u, dtype=np.float64)
    if arr.ndim == 0:
        raise ValueError("u must have a coalition axis")
    m = arr.shape[-1]
    n = _infer_n(m)
    out = arr.copy()
    # The reshape groups each bit's paired coalitions without changing the
    # MC integer ordering.  This is the standard in-place subset difference.
    for b in range(n):
        view = out.reshape(*out.shape[:-1], 2 ** (n - b - 1), 2, 2**b)
        view[..., 1, :] -= view[..., 0, :]
    return out


def inverse_harsanyi(interactions: np.ndarray) -> np.ndarray:
    """Invert :func:`harsanyi` (Möbius subset sums)."""
    arr = np.asarray(interactions, dtype=np.float64)
    if arr.ndim == 0:
        raise ValueError("interactions must have a coalition axis")
    m = arr.shape[-1]
    n = _infer_n(m)
    out = arr.copy()
    for b in range(n):
        view = out.reshape(*out.shape[:-1], 2 ** (n - b - 1), 2, 2**b)
        view[..., 1, :] += view[..., 0, :]
    return out


def brute_force_harsanyi(u: np.ndarray) -> np.ndarray:
    """Reference implementation useful for tests and small n."""
    arr = np.asarray(u, dtype=np.float64)
    m = arr.shape[-1]
    n = _infer_n(m)
    out = np.zeros_like(arr, dtype=np.float64)
    for c in range(m):
        sub = c
        while True:
            parity = (c.bit_count() - sub.bit_count()) & 1
            out[..., c] += (-1.0 if parity else 1.0) * arr[..., sub]
            if sub == 0:
                break
            sub = (sub - 1) & c
    return out
