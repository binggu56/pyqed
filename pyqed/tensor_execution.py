"""Scoped CUDA execution for tensor-network calculations.

Most tensor primitives take host arrays. The compiled SU(2) and spatial NC
sweep drivers can own device tensors for the full sweep run. Numerical
operations explicitly imported from this module can execute on CUDA, returning
NumPy arrays. Resident drivers dispatch directly to CUDA within the selected context.
"""

from collections import Counter
from contextlib import nullcontext
from contextvars import ContextVar
from functools import wraps
import operator

import numpy as np
import opt_einsum as oe


_current = ContextVar("pyqed_tensor_execution", default=None)


def current_execution():
    """Return the active :class:`TensorExecution`, or ``None`` for CPU."""
    return _current.get()


def cuda_active():
    """Whether the calling context explicitly selected a CUDA device."""
    execution = current_execution()
    return execution is not None and execution.device != "cpu"


class TensorExecution:
    """Opt-in numerical execution context for an entire tensor workflow.

    ``device`` is ``'cpu'``, ``'cuda'`` or ``'cuda:N'``. CUDA requires CuPy
    and a working NVIDIA driver; an explicit request never silently selects
    CPU. ``min_elements`` leaves small operations on CPU to avoid transfers.
    Outputs and saved states stay NumPy-compatible at each operation boundary.
    ``stats`` reports actual dispatched operations and transferred bytes, not
    a claim that every stage ran on the GPU. Resident sweep counts are
    reported separately in ``operations``.

    Contexts are local to the calling thread/async context and nest safely.
    CPU worker threads do not inherit a CUDA context. Use one orchestration
    thread per GPU and the existing CPU thread budget for compiled kernels.
    """

    def __init__(self, device="cpu", *, min_elements=16384):
        self.device = str(device).lower()
        if self.device != "cpu" and self.device != "cuda" and not self.device.startswith("cuda:"):
            raise ValueError("device must be 'cpu', 'cuda', or 'cuda:N'")
        self.device_id = 0
        if self.device.startswith("cuda:"):
            try:
                self.device_id = int(self.device.split(":", 1)[1])
            except ValueError as exc:
                raise ValueError("CUDA device index must be a nonnegative integer") from exc
            if self.device_id < 0:
                raise ValueError("CUDA device index must be nonnegative")
        self.min_elements = operator.index(min_elements)
        if self.min_elements < 0:
            raise ValueError("min_elements must be nonnegative")
        self.stats = Counter()
        self.operations = Counter()
        self._token = None
        self._cupy = None

    def __enter__(self):
        if self._token is not None:
            raise RuntimeError("TensorExecution is already active; use a separate nested context")
        if self.device != "cpu":
            try:
                import cupy
            except ImportError as exc:
                raise ImportError("CUDA tensor execution requires CuPy (install pyqed[gpu]).") from exc
            # Check the requested device before changing the active context.
            with cupy.cuda.Device(self.device_id):
                cupy.cuda.runtime.free(0)
            self._cupy = cupy
        self._token = _current.set(self)
        return self

    def __exit__(self, *exc):
        _current.reset(self._token)
        self._token = None

    def snapshot(self):
        """Return JSON-compatible cumulative execution diagnostics."""
        return {"device": self.device, "min_elements": self.min_elements,
                **dict(self.stats), "operations": dict(self.operations)}

    def _eligible(self, name, arrays):
        if self.device == "cpu":
            self.stats["cpu_calls"] += 1
            return False
        if sum(a.size for a in arrays) < self.min_elements:
            self.stats["small_cpu_calls"] += 1
            return False
        if any(a.dtype not in (np.float32, np.float64, np.complex64, np.complex128) for a in arrays):
            self.stats["dtype_cpu_calls"] += 1
            return False
        return True

    def _execute(self, name, arrays, function):
        cp = self._cupy
        with cp.cuda.Device(self.device_id):
            import cupyx
            with cupyx.errstate(linalg="raise"):
                device_arrays = [cp.asarray(a) for a in arrays]
                value = function(cp, device_arrays)
                def download(item):
                    if isinstance(item, tuple):
                        return tuple(download(x) for x in item)
                    if isinstance(item, list):
                        return [download(x) for x in item]
                    result = cp.asnumpy(item)
                    self.stats["download_bytes"] += result.nbytes
                    return result
                result = download(value)
        self.stats["upload_bytes"] += sum(a.nbytes for a in arrays)
        self.stats["gpu_calls"] += 1
        self.operations[name] += 1
        return result


def tensor_execution(device="cpu", *, min_elements=16384):
    """Create a :class:`TensorExecution` context (no device work until entered)."""
    return TensorExecution(device, min_elements=min_elements)


def solver_device(run):
    """Run on the solver's configured device, inheriting the current context by default."""
    @wraps(run)
    def wrapped(solver, *args, **kwargs):
        if "device" in kwargs:
            raise TypeError("Set device when constructing the solver or assign solver.device before run().")
        device = getattr(solver, "device", None)
        active = current_execution()
        context = nullcontext(active)
        if device is not None and (active is None or active.device != str(device).lower()):
            context = tensor_execution(device)
        with context as execution:
            try:
                result = run(solver, *args, **kwargs)
            finally:
                solver.execution_stats = execution.snapshot() if execution is not None else {}
        if result is not solver:
            result.execution_stats = solver.execution_stats
        return result
    return wrapped


def _dispatch(name, values, cpu, gpu):
    execution = _current.get()
    if execution is None:
        return cpu()
    arrays = [np.asarray(a) for a in values]
    if not execution._eligible(name, arrays):
        return cpu()
    # CUDA errors propagate: silently retrying on CPU would hide invalid
    # factorizations, allocation errors and an unexpectedly unused GPU.
    return execution._execute(name, arrays, gpu)


def _binary(name):
    @wraps(getattr(np, name))
    def call(a, b, *args, **kwargs):
        out = kwargs.pop("out", None)
        # NumPy also permits the output buffer as the third positional argument.
        if name in {"dot", "matmul"} and args:
            if out is not None:
                raise TypeError("out specified twice")
            out, args = args[0], args[1:]
        cpu_kwargs = kwargs if out is None else {**kwargs, "out": out}
        result = _dispatch(name, (a, b),
                           lambda: getattr(np, name)(a, b, *args, **cpu_kwargs),
                           lambda cp, x: getattr(cp, name)(*x, *args, **kwargs))
        if out is not None:
            if result is not out:
                np.copyto(out, result)
            return out
        return result
    return call


dot = _binary("dot")
matmul = _binary("matmul")
tensordot = _binary("tensordot")


def einsum(subscripts, *operands, **kwargs):
    """NumPy einsum on CPU; opt_einsum's CuPy contraction path on CUDA."""
    # Preserve NumPy-only calling conventions and casting/output semantics.
    # The MPS numeric paths use the string form with optimize and optional out.
    if not isinstance(subscripts, str) or set(kwargs) - {"optimize", "out"}:
        return np.einsum(subscripts, *operands, **kwargs)
    out = kwargs.pop("out", None)
    optimize = kwargs.get("optimize", False)
    if optimize is True:
        optimize = "greedy"
    if isinstance(optimize, (list, tuple)) and optimize and optimize[0] == "einsum_path":
        optimize = optimize[1:]
    result = _dispatch("einsum", operands,
        lambda: np.einsum(subscripts, *operands, out=out, **kwargs),
        lambda cp, x: oe.contract(subscripts, *x, optimize=optimize, backend="cupy"))
    if out is not None:
        if result is not out:
            np.copyto(out, result)
        return out
    return result


def contract(subscripts, *operands, **kwargs):
    """opt_einsum contraction with scoped device execution."""
    if not isinstance(subscripts, str) or kwargs.get("backend", "auto") not in {"auto", "numpy"}:
        return oe.contract(subscripts, *operands, **kwargs)
    out = kwargs.pop("out", None)
    gpu_kwargs = {**kwargs, "backend": "cupy"}
    result = _dispatch("contract", operands,
        lambda: oe.contract(subscripts, *operands, out=out, **kwargs),
        lambda cp, x: oe.contract(subscripts, *x, **gpu_kwargs))
    if out is not None:
        if result is not out:
            np.copyto(out, result)
        return out
    return result


def contract_expression(subscripts, *shapes, **kwargs):
    """Cache a shape-only plan without binding it to the current device."""
    expression = oe.contract_expression(subscripts, *shapes, **kwargs)
    if kwargs.get("constants"):
        return expression
    @wraps(expression)
    def call(*arrays, **options):
        if options.get("backend", "auto") not in {"auto", "numpy"} or options.get("evaluate_constants"):
            return expression(*arrays, **options)
        out = options.pop("out", None)
        result = _dispatch("contract_expression", arrays,
            lambda: expression(*arrays, **options),
            lambda cp, x: expression(*x, **{**options, "backend": "cupy"}))
        if out is not None:
            np.copyto(out, result)
            return out
        return result
    return call


def _factorization(name):
    @wraps(getattr(np.linalg, name))
    def call(a, *args, **kwargs):
        # CuPy SVD does not have NumPy's hermitian shortcut. The ordinary SVD
        # computes the same decomposition without that optimization.
        gpu_kwargs = dict(kwargs)
        if name == "svd":
            gpu_kwargs.pop("hermitian", None)
        return _dispatch(name, (a,),
            lambda: getattr(np.linalg, name)(a, *args, **kwargs),
            lambda cp, x: getattr(cp.linalg, name)(x[0], *args, **gpu_kwargs))
    return call


svd = _factorization("svd")
qr = _factorization("qr")
eigh = _factorization("eigh")
eigvalsh = _factorization("eigvalsh")
cholesky = _factorization("cholesky")


def solve(a, b):
    return _dispatch("solve", (a, b), lambda: np.linalg.solve(a, b),
                     lambda cp, x: cp.linalg.solve(*x))


def expm(a):
    """Matrix exponential used in local time evolution and gate construction."""
    from scipy.linalg import expm as cpu_expm
    def gpu(cp, x):
        from cupyx.scipy.linalg import expm as gpu_expm
        return gpu_expm(x[0])
    return _dispatch("expm", (a,), lambda: cpu_expm(a), gpu)


def scipy_svd(a, full_matrices=True, compute_uv=True, overwrite_a=False,
              check_finite=True, lapack_driver="gesdd"):
    """SciPy SVD interface, preserving the CPU implementation by default."""
    from scipy.linalg import svd as cpu_svd
    if lapack_driver not in {"gesdd", "gesvd"}:
        raise ValueError("lapack_driver must be 'gesdd' or 'gesvd'")
    if check_finite:
        np.asarray_chkfinite(a)
    return _dispatch("svd", (a,),
        lambda: cpu_svd(a, full_matrices=full_matrices, compute_uv=compute_uv,
                       overwrite_a=overwrite_a, check_finite=check_finite,
                       lapack_driver=lapack_driver),
        lambda cp, x: cp.linalg.svd(x[0], full_matrices=full_matrices, compute_uv=compute_uv))


def solve_mpo_local(left, operator, right, guess, nstates, *, tol, maxiter):
    """Solve a dense-site MPO local problem with CUDA-resident Krylov vectors.

    Returns ``None`` when CUDA is inactive or below the transfer threshold.
    Applies the factored effective operator without a full Hamiltonian matrix.
    The CuPy thick-restart Lanczos solver replaces the CPU local eigensolver;
    this is an execution variant of the same variational local problem.
    It uses the thick-restart method of Wu and Simon (2000), SIAM J. Matrix
    Anal. Appl. 22, 602--616, https://sdm.lbl.gov/~kewu/ps/trlan.html, via
    ``cupyx.scipy.sparse.linalg.eigsh``. Finite bond truncation and sweep
    convergence are unchanged; a local residual does not certify global
    convergence.
    """
    execution = current_execution()
    if execution is None:
        return None
    arrays = [np.asarray(a) for a in (left, operator, right, guess)]
    if not execution._eligible("mpo_local_eigsh", arrays):
        return None
    size = arrays[-1].size
    k = int(nstates)
    if not 0 < k < size - 2:
        return None
    cp = execution._cupy
    dtype = np.result_type(*arrays)
    with cp.cuda.Device(execution.device_id):
        from cupyx.scipy.sparse.linalg import LinearOperator, eigsh
        e, w, f = (cp.asarray(a) for a in arrays[:3])
        # CuPy reuses v0 as its first work vector; a real guess for a complex
        # Hermitian operator would otherwise discard the imaginary action.
        v = cp.asarray(arrays[3], dtype=dtype)
        shape = (e.shape[2], w.shape[3], f.shape[2])
        calls = 0
        def action(vector):
            nonlocal calls
            calls += 1
            x = cp.tensordot(e, vector.reshape(shape), axes=(2, 0))
            x = cp.tensordot(x, w, axes=([0, 2], [0, 3]))
            return cp.tensordot(x, f, axes=([2, 1], [0, 2])).reshape(-1)
        local = LinearOperator((size, size), matvec=action, dtype=dtype)
        energies, vectors = eigsh(local, k=k, v0=v.reshape(-1), which="SA",
                                 tol=tol, maxiter=maxiter)
        order = cp.argsort(energies)
        energies, vectors = energies[order], vectors[:, order]
        residual = max(float(cp.linalg.norm(action(vectors[:, i]) - energies[i]*vectors[:, i]))
                       for i in range(k))
        tolerance = max(float(tol), 100*np.finfo(energies.dtype).eps*
                        max(1., float(cp.max(cp.abs(energies)))))
        if not np.isfinite(residual) or residual > tolerance:
            raise RuntimeError(f"CUDA local eigensolve did not converge: residual {residual:.3e}, "
                               f"tolerance {tolerance:.3e}")
        energies, vectors = cp.asnumpy(energies), cp.asnumpy(vectors)
    execution.operations["mpo_local_eigsh"] += 1
    execution.stats["gpu_calls"] += 1
    execution.stats["gpu_local_matvecs"] += calls
    execution.stats["upload_bytes"] += sum(a.nbytes for a in arrays)
    execution.stats["download_bytes"] += energies.nbytes + vectors.nbytes
    return energies, vectors, {"kind": "cuda_lanczos", "dimension": size,
        "roots": k, "residual_norm": residual, "matvec_calls": calls,
        "tol": float(tol), "max_iter": int(maxiter)}
