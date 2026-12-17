import numpy as np


class RIPairDevice:
    """Exact FP64 reference-pair RI rectangles with bounded CUDA storage.

    The input has axes (auxiliary, occupied, orbital). Keep it resident when
    it fits; otherwise stream auxiliary panels for the two requested holes.
    Only requested rectangles return to CPU; no four-index ERIs are stored.
    This is an execution rearrangement of the RI Gram product, not an
    additional integral approximation. The budget covers explicit arrays,
    excluding CUDA context and library workspace.
    """

    def __init__(self, factors, *, max_memory_mb):
        import cupy as cp

        if factors.ndim != 3 or factors.dtype != np.float64:
            raise ValueError("GPU RI pairs require real FP64 three-index factors.")
        if not np.isfinite(max_memory_mb) or max_memory_mb <= 0:
            raise ValueError("Integral device memory must be finite and positive.")
        self.xp, self.source = cp, factors
        naux, _, nmo = factors.shape
        # Two output rectangles, device indices, and two gathered factor panels.
        fixed = 16 * nmo * nmo + 16 * nmo
        panel_row = max(1, 16 * nmo)
        budget = int(max_memory_mb * 2**20)
        if budget < fixed + panel_row:
            raise MemoryError("GPU RI pair budget cannot hold one auxiliary panel.")
        resident_bytes = factors.nbytes + fixed + panel_row * naux
        self.resident = resident_bytes <= budget
        self.panel_size = max(
            1, naux if self.resident else min(naux, (budget - fixed) // panel_row)
        )
        self.workspace_bytes = (
            resident_bytes if self.resident else fixed + panel_row * self.panel_size
        )
        self.factors = cp.asarray(factors) if self.resident else None

    def block(self, left, right, i, j):
        return self.xp.asnumpy(self.block_device(left, right, i, j))

    def block_device(self, left, right, i, j):
        """Return the requested rectangle on device for downstream contractions."""
        cp = self.xp
        left, right = np.asarray(left, dtype=np.int64), np.asarray(
            right, dtype=np.int64
        )
        naux, nholes, nmo = self.source.shape
        if (
            left.ndim != 1
            or right.ndim != 1
            or len(left) > nmo
            or len(right) > nmo
            or not 0 <= i < nholes
            or not 0 <= j < nholes
            or np.any((left < 0) | (left >= nmo))
            or np.any((right < 0) | (right >= nmo))
        ):
            raise ValueError("Invalid GPU RI pair rectangle indices.")
        if self.resident:
            a = self.factors[:, i, cp.asarray(left)]
            b = self.factors[:, j, cp.asarray(right)]
            return a.T @ b
        result = cp.zeros((len(left), len(right)), dtype=cp.float64)
        for start in range(0, naux, self.panel_size):
            part = slice(start, start + self.panel_size)
            a = cp.asarray(np.ascontiguousarray(self.source[part, i][:, left]))
            b = cp.asarray(np.ascontiguousarray(self.source[part, j][:, right]))
            result += a.T @ b
            # Release old panels before the next upload, preserving the bound.
            del a, b
        return result
