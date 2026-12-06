"""CPU brute force in NumPy: the "before GPUs" reference."""
from __future__ import annotations

import numpy as np


class NumpyBruteForce:
    name = "numpy-flat-cpu"
    device = "cpu"
    includes_transfer = False

    def __init__(self, query_block: int = 64):
        self.query_block = query_block  # 64 queries x 1M vectors x 4 B = 256 MB scratch

    def build(self, xb) -> None:
        self.xb = np.ascontiguousarray(xb, dtype=np.float32)
        self.xb_norm = np.einsum("ij,ij->i", self.xb, self.xb)

    def search(self, xq, k: int):
        xq = np.ascontiguousarray(xq, dtype=np.float32)
        nq = xq.shape[0]
        D = np.empty((nq, k), dtype=np.float32)
        I = np.empty((nq, k), dtype=np.int64)
        for s in range(0, nq, self.query_block):
            q = xq[s:s + self.query_block]
            d = self.xb_norm[None, :] - 2.0 * (q @ self.xb.T)
            part = np.argpartition(d, k - 1, axis=1)[:, :k]
            pd = np.take_along_axis(d, part, axis=1)
            order = np.argsort(pd, axis=1)
            I[s:s + len(q)] = np.take_along_axis(part, order, axis=1)
            D[s:s + len(q)] = np.take_along_axis(pd, order, axis=1) + np.einsum("ij,ij->i", q, q)[:, None]
        return D, I
