"""Keep numerical kernels usable without the optional accelerators extra."""
try:
    from numba import njit
except ModuleNotFoundError as exc:
    if exc.name != 'numba':
        raise

    def njit(*, cache=False, nogil=False):
        """Run the same function in Python when Numba is absent."""
        return lambda function: function
