"""Reduced spin transfer factors for transition contractions."""
from functools import lru_cache

from pyqed.mps.su2 import SU2Irrep
from .coupling import clebsch_gordan


@lru_cache(None)
def _factor(j, k, jb, kb, mp, mq, qi, qo):
    """Project a magnetic component on the outgoing scalar or spinor CG."""

    def cg(a, b, c, m, n):
        return clebsch_gordan(SU2Irrep(a), SU2Irrep(b), SU2Irrep(c), m, n, m + n)

    value = 0.0
    for m in range(-j, j + 1, 2):
        value += (
            cg(j, abs(qi), jb, m, qi)
            * cg(j, abs(mp), k, m, mp)
            * cg(jb, abs(mq), kb, m + qi, mq)
            * cg(k, abs(qo), kb, m + mp, qo)
        )
    return value * (abs(qo) + 1) / (kb + 1)
