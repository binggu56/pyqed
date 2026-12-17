"""CUDA action of the exact external-doubles Schur complement.

Uses the same packed couplings and shifted denominators as
``external_double_feedback``. No THC, screening, or reduced precision is
introduced. Atomic additions make summation order nondeterministic. The
couplings stay on the device; the current CPU Krylov solver transfers its
input/output vectors for each application.
"""

from pathlib import Path

import numpy as np


class SchurGPU:
    """Resident couplings; device-only mode borrows caller-owned action buffers."""

    def __init__(
        self, size, hole_pairs, arrays, *, max_memory_mb=None, device_only=False
    ):
        import cupy as cp

        self.cp = cp
        h, v, cross, offsets, ranks, energies, edges, blocks, eta2, tol = arrays
        if np.any((ranks < 0) | (ranks > 2)):
            raise ValueError(
                "External-doubles CUDA action supports ranks zero through two."
            )
        data = (hole_pairs, h, v, cross, offsets, ranks, energies, edges, blocks)
        self.size = int(size)
        self.workspace_bytes = (
            (0 if device_only else 16 * size) + 4 + sum(a.nbytes for a in data)
        )
        if max_memory_mb is not None and self.workspace_bytes > max_memory_mb * 1024**2:
            raise MemoryError("Schur GPU workspace exceeds the device memory budget.")
        self.data = tuple(cp.asarray(np.ascontiguousarray(a)) for a in data)
        self.x = None if device_only else cp.empty(size, dtype=cp.float64)
        self.y = None if device_only else cp.empty_like(self.x)
        self.error = cp.zeros(1, dtype=cp.int32)
        self.scalars = (
            np.int64(len(hole_pairs)),
            np.int64(len(h)),
            np.int64(len(v)),
            np.int64(energies.shape[1]),
            np.float64(eta2),
            np.float64(tol),
        )
        self.count = len(hole_pairs) * len(v) ** 2
        self.kernel = cp.RawKernel(
            Path(__file__).with_suffix(".cu").read_text(), "schur_feedback"
        )

    def __call__(self, vector, result):
        if self.x is None:
            raise RuntimeError(
                "Device-only Schur requires apply_device with caller-owned buffers."
            )
        if vector.shape != self.x.shape or result.shape != self.y.shape:
            raise ValueError("Schur action vector size changed.")
        self.x.set(vector)
        self.y.set(result)
        self.apply_device(self.x, self.y)
        self.y.get(out=result)
        return result

    def apply_device(self, vector, result):
        """Accumulate into existing FP64 device vectors without host transfers."""
        self.error.fill(0)
        if self.count:
            self.kernel(
                ((self.count + 127) // 128,),
                (128,),
                (
                    vector,
                    result,
                    *self.data,
                    *self.scalars,
                    self.error,
                    np.int32(0),
                    vector,
                    vector,
                    result,
                    np.int32(0),
                    np.float64(0.0),
                ),
            )
        if int(self.error.get()[0]):
            raise ZeroDivisionError(
                "Singular coupled external-doubles block; use an imaginary shift."
            )
        return result
