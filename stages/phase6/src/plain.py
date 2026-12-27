import numpy as np
from mkl import predict_gram


def flat(u, v, y, g, c=5, gamma=0.35):
    # Same distance convention as FlatAlign, using blocks to cap peak memory.
    a = np.ascontiguousarray(np.vstack((u, v)), dtype=np.float32) / np.sqrt(np.float32(u.shape[1]))
    K = np.empty((len(a), len(u)), dtype="f" if len(u) > 12000 else "d")
    norms = (a * a).sum(1)
    for j in range(0, len(a), 256):
        s = slice(j, j + 256)
        d = norms[s, None] + norms[None, : len(u)] - 2 * a[s] @ a[: len(u)].T
        K[s] = np.exp(-gamma * np.maximum(d, 0))
    return predict_gram(K[: len(u)], K[len(u) :], y, g, c)
