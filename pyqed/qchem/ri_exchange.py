"""Occupied-orbital RI contractions with bounded, run-local layout reuse."""
import numpy as np
from .basis import PackedRIFactors, _pair_factors_to_full, contract_j_ri


class OccupiedRI:
    """Evaluate RI J/K for D = 2 C C† without density eigenvalue truncation.

    Uses the occupied-orbital RI exchange identity discussed in F. Weigend,
    PCCP 4, 4285–4291 (2002), DOI:10.1039/B204199P. This is a blocked NumPy
    implementation of that identity, not a reproduction of its integral
    screening/implementation. RI/CD approximation is inherited from factors.

    Factors are fixed for this object's lifetime. Create a new object after
    changing geometry or factors. Cache stores at most ``cache_bytes`` bytes;
    uncached blocks are rebuilt without evicting useful resident layouts.
    No four-index tensor is constructed.
    """
    def __init__(self, factors, nao, cache_bytes=64*1024**2, block_bytes=8*1024**2):
        if cache_bytes < 0 or block_bytes <= 0:
            raise ValueError('Cache budget must be nonnegative and block budget positive.')
        self.factors = factors if isinstance(factors, PackedRIFactors) else np.asarray(factors)
        self.nao = nao
        self.pairs = factors.pair_factors if isinstance(factors, PackedRIFactors) else None
        if self.pairs is None and self.factors.ndim == 2:
            self.pairs = self.factors
        source = self.pairs if self.pairs is not None else self.factors
        expected = (nao*(nao+1)//2,) if self.pairs is not None else (nao,nao)
        if source.shape[1:] != expected or np.iscomplexobj(source):
            raise ValueError('Occupied RI requires real factors with the matching AO dimension.')
        self.block_size = max(1, int(block_bytes)//max(1, nao*nao*8))
        self.layout_bytes = len(source)*nao*nao*source.dtype.itemsize
        self.cache_limit = int(cache_bytes)
        self.cache_bytes = 0
        self.layout_builds = 0
        self.cache_hits = 0
        self._layouts = {}

    def _layout(self, start, stop):
        if start in self._layouts:
            self.cache_hits += 1
            return self._layouts[start]
        block = (_pair_factors_to_full(self.pairs[start:stop], self.nao)
                 if self.pairs is not None else self.factors[start:stop])
        layout = np.ascontiguousarray(block).reshape(-1,self.nao)
        self.layout_builds += 1
        if self.cache_bytes + layout.nbytes <= self.cache_limit:
            self._layouts[start] = layout
            self.cache_bytes += layout.nbytes
        return layout

    def get_jk(self, coefficients, dm=None):
        """Reuse the AO density if available. Its antisymmetric part drops out of J."""
        c = np.asarray(coefficients)
        if dm is None:
            dm = 2*c@c.conj().T
        return contract_j_ri(self.factors, dm.real, self.nao), self.get_k(c)

    def get_k(self, coefficients):
        """Contract exchange alone with one real factor read per block."""
        c = np.asarray(coefficients)
        k = np.zeros((self.nao,self.nao), dtype=np.result_type(c, float))
        complex_dm = np.iscomplexobj(c)
        rhs = np.concatenate((c.real, c.imag), axis=1) if complex_dm else np.ascontiguousarray(c)
        for start in range(0,len(self.factors),self.block_size):
            stop = min(start+self.block_size,len(self.factors))
            layout = self._layout(start,stop)
            # Reorder the smaller occupied products instead of the AO factors.
            products = (layout @ rhs).reshape(stop-start, self.nao, 2 if complex_dm else 1, c.shape[1])
            panels = np.ascontiguousarray(products.transpose(2,1,0,3)).reshape(
                products.shape[2], self.nao, (stop-start)*c.shape[1])
            real = panels[0]
            if complex_dm:
                imag = panels[1]
                k += 2*(real@real.T + imag@imag.T)
                cross = imag@real.T
                k += 2j*(cross-cross.T)
            else:
                k += 2*(real@real.T)
        return k
