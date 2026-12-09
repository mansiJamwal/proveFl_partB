"""Fixed-point encoding and the coordinate partition I_1..I_K."""
import numpy as np


def quantize(updates, scale_bits):
    return np.rint(updates * (1 << scale_bits)).astype(np.int64)


def partition(d, num_servers):
    """I_1 ... I_K: contiguous, disjoint, union = {0..d-1} (slide 12)."""
    return [list(map(int, c)) for c in np.array_split(np.arange(d), num_servers)]
