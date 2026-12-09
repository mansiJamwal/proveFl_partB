"""Plaintext reference for validation only (never used by the protocol)."""
import numpy as np


def reference_trimmed_mean(u_int, f):
    """Same tie-break as the MPC: order by (value, client index)."""
    n, d = u_int.shape
    keep = np.zeros((n, d), dtype=np.int64)
    for l in range(d):
        order = sorted(range(n), key=lambda i: (int(u_int[i, l]), i))
        for i in order[f:n - f]:
            keep[i, l] = 1
    sums = (keep * u_int).sum(axis=0)
    return keep, sums
