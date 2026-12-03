"""CPU response equations for restricted singlet TDA/TDDFT NACs.

This is an adaptation of the PWA and quadratic-response (QRA) equations in
X. Zhang and J. M. Herbert, J. Chem. Phys. 142, 064109 (2015),
doi:10.1063/1.4907376. Native pure-LDA PWA contracts Eq. (33) with analytic
orbital adjoints and direct state-pair contractions from the same
PyQED calculation as the forces, including orbital connections. No mirrored
SCF/TDDFT is used. A PySCF-owned TD object retains the pairwise gradient
polarization implementation. The lower-level QRA equations retain private dense-tensor
helpers for method development.  GPU4PySCF is only an optional validator.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _array(a):
    get = getattr(a, "get", None)
    return np.asarray(get() if callable(get) else a, dtype=float)


def _mo_overlap(left, right):
    """Native cross-geometry MO overlap; external objects use an explicit bridge."""
    if hasattr(left.mol, '_bas_cart') and hasattr(right.mol, '_bas_cart'):
        from .hf.rhf import _cross_ao_overlap_matrix
        return _array(left.mo_coeff).T @ _cross_ao_overlap_matrix(left.mol, right.mol) @ _array(right.mo_coeff)
    from pyscf import gto

    def orbitals(mf):
        mol, coeff = mf.mol, _array(mf.mo_coeff)
        if hasattr(mol, 'topyscf'):
            pmol = mol.topyscf()
            coeff = coeff[np.argsort(mol.pyscf_ao_permutation(pmol))]
            mol = pmol
        return mol, coeff

    lm, lc = orbitals(left)
    rm, rc = orbitals(right)
    return lc.T @ gto.intor_cross('int1e_ovlp', lm, rm) @ rc


def _response_overlap(left, right, mo_overlap=None):
    """Signed root-matching scores using both X and Y in the RPA metric.

    This orbital-transported bilinear form is for root/phase assignment only;
    it is not a many-electron overlap or a finite-difference NAC formula.
    The restricted closed-shell ground determinant has a fixed positive phase.
    """
    lm, rm = left._scf, right._scf
    no = int(np.count_nonzero(_array(lm.mo_occ) > 0))
    nr = int(np.count_nonzero(_array(rm.mo_occ) > 0))
    if no != nr:
        raise ValueError('State tracking requires unchanged occupations.')
    s = _mo_overlap(lm, rm) if mo_overlap is None else _array(mo_overlap)
    lx = [_xy(x, y, no, s.shape[0] - no) for x, y in left.xy]
    rx = [_xy(x, y, nr, s.shape[1] - nr) for x, y in right.xy]
    out = np.zeros((len(lx) + 1, len(rx) + 1))
    out[0, 0] = 1.0
    if lx and rx:
        occupied, virtual = s[:no, :nr], s[no:, nr:]
        for component, sign in ((0, 1), (1, -1)):
            # Transport each right root once, then score all left/right pairs.
            right_amplitudes = np.stack([pair[component] for pair in rx])
            transported = virtual @ right_amplitudes @ occupied.T
            left_amplitudes = np.stack([pair[component] for pair in lx])
            out[1:, 1:] += sign * (left_amplitudes.reshape(len(lx), -1)
                                   @ transported.reshape(len(rx), -1).T)
    return out


def _assign_roots(overlap, min_overlap=0.25, *, fixed_ground=True):
    """Match roots and phases, optionally keeping the ground state fixed."""
    from scipy.optimize import linear_sum_assignment

    overlap = _array(overlap)
    if overlap.ndim != 2 or overlap.shape[0] != overlap.shape[1]:
        raise ValueError('State tracking requires a square overlap matrix.')
    if not np.all(np.isfinite(overlap)):
        raise ValueError('State-tracking overlaps must be finite.')
    start = int(fixed_ground)
    rows, columns = linear_sum_assignment(-abs(overlap[start:, start:]))
    order = np.r_[np.arange(start), columns[np.argsort(rows)] + start]
    matched = overlap[np.arange(len(order)), order]
    if np.any(abs(matched) < min_overlap):
        raise RuntimeError('Lost electronic root during state tracking; reduce dt or retain more states.')
    return order, np.where(matched < 0, -1.0, 1.0)


def _xy(x, y, nocc, nvir):
    """Convert ``(occupied,virtual)`` amplitudes to normalised ``(a,i)``."""
    x = _array(x).reshape(nocc, nvir).T
    y = np.zeros_like(x) if y is None or np.ndim(y) == 0 else _array(y).reshape(nocc, nvir).T
    norm = np.vdot(x, x).real - np.vdot(y, y).real
    if norm <= 0:
        raise ValueError("TDDFT amplitudes have non-positive RPA norm.")
    return x / np.sqrt(norm), y / np.sqrt(norm)


@dataclass(frozen=True)
class _TDDFTDerivativeData:
    """Internal analytic derivatives in the canonical KS MO basis.

    ``orbital_connection[R,p,q]`` is ``<p|d/dR|q>``. ``da`` and ``db``
    have shape ``(ncoord,nov,nov)``.  QRA additionally needs the first and
    second density derivatives of the Fock matrix, with shapes ``(nmo,)*4``
    and ``(nmo,)*6``.  This is an equation-level interchange structure; users
    configure NACs with ``td.nac(...)`` and never need to construct it.
    """
    orbital_connection: np.ndarray
    da: np.ndarray
    db: np.ndarray
    fock_kernel: np.ndarray | None = None
    fock_kernel2: np.ndarray | None = None


def quadratic_response_rhs(xi, yi, xj, yj, fock_kernel, fock_kernel2):
    """Evaluate Zhang--Herbert Eqs. (A6)--(A7) in ``(virtual,occupied)`` order."""
    xi, yi, xj, yj = map(_array, (xi, yi, xj, yj))
    if not (xi.shape == yi.shape == xj.shape == yj.shape):
        raise ValueError("All X/Y amplitudes must have the same shape.")
    nv, no = xi.shape
    nm = no + nv
    k, k2 = _array(fock_kernel), _array(fock_kernel2)
    if k.shape != (nm,) * 4 or k2.shape != (nm,) * 6:
        raise ValueError("Fock kernels have dimensions inconsistent with X/Y.")
    r, s = np.zeros_like(xi), np.zeros_like(xi)
    V, O = range(no, nm), range(no)
    for av, a in enumerate(V):
        for i in O:
            for bv, b in enumerate(V):
                for cv, c in enumerate(V):
                    for l in O:
                        r[av, i] += k[a,b,c,l]*(yi[cv,l]*xj[bv,i]+xj[cv,l]*yi[bv,i])
                        r[av, i] += k[a,b,l,c]*(xi[cv,l]*xj[bv,i]+yj[cv,l]*yi[bv,i])
                        s[av, i] += k[b,a,l,c]*(yj[cv,l]*xi[bv,i]+xi[cv,l]*yj[bv,i])
                        s[av, i] += k[b,a,c,l]*(xj[cv,l]*xi[bv,i]+yi[cv,l]*yj[bv,i])
            for j in O:
                for cv, c in enumerate(V):
                    for l in O:
                        r[av,i] -= k[j,i,c,l]*(yi[cv,l]*xj[av,j]+xj[cv,l]*yi[av,j])
                        r[av,i] -= k[j,i,l,c]*(xi[cv,l]*xj[av,j]+yj[cv,l]*yi[av,j])
                        s[av,i] -= k[i,j,l,c]*(yj[cv,l]*xi[av,j]+xi[cv,l]*yj[av,j])
                        s[av,i] -= k[i,j,c,l]*(xj[cv,l]*xi[av,j]+yi[cv,l]*yj[av,j])
            for bv, b in enumerate(V):
                for cv, c in enumerate(V):
                    for j in O:
                        q = xj[bv,j]*xi[cv,j] + yi[bv,j]*yj[cv,j]
                        r[av,i] += k[a,i,b,c]*q
                        s[av,i] += k[i,a,b,c]*q
                for j in O:
                    for l in O:
                        q = xi[bv,j]*xj[bv,l] + yj[bv,j]*yi[bv,l]
                        r[av,i] -= k[a,i,j,l]*q
                        s[av,i] -= k[i,a,j,l]*q
                for j in O:
                    for cv, c in enumerate(V):
                        for l in O:
                            q = (xi[bv,j]+yi[bv,j])*(xj[cv,l]+yj[cv,l])
                            r[av,i] += k2[a,i,b,j,c,l]*q
                            s[av,i] += k2[i,a,b,j,c,l]*q
    return r, s


def solve_quadratic_response(a, b, omega_i, omega_j, rhs):
    """Solve Eq. (A9), raising a useful error at a quadratic-response pole."""
    a, b = _array(a), _array(b)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("A and B must be equal-sized square matrices.")
    r, s = (_array(v).ravel() for v in rhs)
    if r.size != len(a) or s.size != len(a):
        raise ValueError("R/S dimensions do not match A/B.")
    h = np.block([[a,b], [b,a]])
    metric = np.diag(np.r_[np.ones(len(a)), -np.ones(len(a))])
    try:
        z = np.linalg.solve(h-(omega_j-omega_i)*metric, -np.r_[r,s])
    except np.linalg.LinAlgError as exc:
        raise np.linalg.LinAlgError(
            "Quadratic-response pole encountered; use approximation='pwa'."
        ) from exc
    return z[:len(a)], z[len(a):]


def ground_excited_derivative_coupling(x, y, orbital_connection):
    """Restricted-singlet ground--excited derivative coupling."""
    x, y, c = _array(x), _array(y), _array(orbital_connection)
    nv, no = x.shape
    if y.shape != x.shape or c.shape[1:] != (no+nv, no+nv):
        raise ValueError("Inconsistent amplitudes and orbital connection.")
    return np.sqrt(2.0)*np.einsum("ai,Ria->R", x-y, c[:,:no,no:])


def response_derivative_coupling(xi, yi, xj, yj, omega_i, omega_j,
                                 da, db, orbital_connection,
                                 *, quadratic_amplitudes=None):
    """Evaluate QRA Eq. (29), or PWA Eq. (33) when QRA amplitudes are absent."""
    xi, yi, xj, yj = map(_array, (xi, yi, xj, yj))
    if not (xi.shape == yi.shape == xj.shape == yj.shape):
        raise ValueError("All X/Y amplitudes must have the same shape.")
    nv, no = xi.shape
    nov = nv*no
    da, db, c = _array(da), _array(db), _array(orbital_connection)
    if da.shape != db.shape or da.shape[1:] != (nov,nov):
        raise ValueError("da and db must have shape (ncoord,nov,nov).")
    if c.shape != (len(da),no+nv,no+nv):
        raise ValueError("orbital_connection has inconsistent dimensions.")
    gap = float(omega_j)-float(omega_i)
    if abs(gap) < 1e-10:
        raise ValueError("Derivative coupling is singular for a zero state gap.")
    out = np.zeros(len(da))
    for R, kappa in enumerate(c):
        out[R] -= np.einsum("ai,aj,ij",xj,xi,kappa[:no,:no])
        out[R] -= np.einsum("ai,aj,ij",yi,yj,kappa[:no,:no])
        out[R] += np.einsum("bi,ai,ab",xj,xi,kappa[no:,no:])
        out[R] += np.einsum("bi,ai,ab",yi,yj,kappa[no:,no:])
        out[R] += (xi.ravel()@da[R]@xj.ravel()+yi.ravel()@da[R]@yj.ravel()
                   +xi.ravel()@db[R]@yj.ravel()+yi.ravel()@db[R]@xj.ravel())/gap
        if quadratic_amplitudes is not None:
            xij, yij = (_array(v).reshape(nv,no) for v in quadratic_amplitudes)
            out[R] += np.einsum("ai,ia",xij-yij,kappa[:no,no:])
    return out


class _TDDFTNAC:
    """CPU PWA/QRA evaluator attached to a converged native TDA/TDDFT object."""
    def __init__(self, td, derivatives, approximation="pwa"):
        if getattr(td,"e",None) is None or getattr(td,"xy",None) is None:
            raise ValueError("Run TDA/TDDFT before constructing its NAC evaluator.")
        if not isinstance(derivatives, _TDDFTDerivativeData):
            raise TypeError("Invalid internal TDDFT derivative data.")
        approximation = str(approximation).lower()
        if approximation not in {"pwa","quadratic"}:
            raise ValueError("approximation must be 'pwa' or 'quadratic'.")
        self.base, self.derivatives = td, derivatives
        self.approximation = approximation
        if hasattr(td, "nocc") and hasattr(td, "nvir"):
            self.nocc, self.nvir = int(td.nocc), int(td.nvir)
        else:
            occ = _array(td._scf.mo_occ)
            self.nocc = int(np.count_nonzero(occ > 0))
            self.nvir = int(len(occ)-self.nocc)

    def _state_xy(self, state):
        if not 1 <= state <= len(self.base.xy):
            raise ValueError(f"Excited state {state} is unavailable.")
        return _xy(*self.base.xy[state-1], self.nocc, self.nvir)

    def kernel(self, states):
        """Return ``<I|d/dR|J>`` for zero-based total-state indices."""
        i, j = map(int, states)
        if i == j:
            return np.zeros(len(_array(self.derivatives.da)))
        if i > j:
            return -self.kernel((j,i))
        if i == 0:
            return ground_excited_derivative_coupling(
                *self._state_xy(j), self.derivatives.orbital_connection)
        xi, yi = self._state_xy(i)
        xj, yj = self._state_xy(j)
        q = None
        if self.approximation == "quadratic":
            if self.derivatives.fock_kernel is None or self.derivatives.fock_kernel2 is None:
                raise ValueError("QRA requires fock_kernel and fock_kernel2.")
            rhs = quadratic_response_rhs(xi,yi,xj,yj,
                    self.derivatives.fock_kernel,self.derivatives.fock_kernel2)
            nov = self.nocc*self.nvir
            if getattr(self.base,"a",None) is None or getattr(self.base,"b",None) is None:
                a, b = self.base.get_ab()
            else:
                a, b = self.base.a, self.base.b
            q = solve_quadratic_response(_array(a).reshape(nov,nov),
                    _array(b).reshape(nov,nov),self.base.e[i-1],self.base.e[j-1],rhs)
        return response_derivative_coupling(xi,yi,xj,yj,
                self.base.e[i-1],self.base.e[j-1],self.derivatives.da,
                self.derivatives.db,self.derivatives.orbital_connection,
                quadratic_amplitudes=q)

    def matrix(self, nstates=None):
        """Build the real antisymmetric state-by-state NAC matrix."""
        available = len(self.base.e)+1
        nstates = available if nstates is None else int(nstates)
        if not 1 <= nstates <= available:
            raise ValueError(f"nstates must be between 1 and {available}.")
        out = np.zeros((nstates,nstates,len(_array(self.derivatives.da))))
        for i in range(nstates-1):
            for j in range(i+1,nstates):
                out[i,j] = self.kernel((i,j))
                out[j,i] = -out[i,j]
        return out


def _build_derivative_data(td, mf, approximation):
    """Ask the owning electronic-structure object for analytic NAC tensors."""
    builders = (
        getattr(td, "_build_nac_derivative_data", None),
        getattr(mf, "_build_tddft_nac_derivative_data", None),
    )
    for builder in builders:
        if callable(builder):
            data = builder(td=td, approximation=approximation)
            if not isinstance(data, _TDDFTDerivativeData):
                raise TypeError(
                    "The internal TDDFT derivative backend returned an invalid "
                    "derivative-data object."
                )
            return data
    raise NotImplementedError(
        "This electronic-structure backend does not yet provide the analytic "
        "TDDFT NAC derivative tensors required by td.nac(%r). Use "
        "td.nac('overlap_fd') for the explicitly numerical alternative."
        % approximation
    )


def _ground_excited_pyscf(td, state):
    """Ground--excited coupling from analytic CPHF orbital response."""
    from pyscf.hessian import rhf as rhf_hess

    mf = td._scf
    mol = mf.mol
    coeff = np.asarray(mf.mo_coeff)
    occ = np.asarray(mf.mo_occ)
    nocc = np.count_nonzero(occ > 0)
    hobj = mf.Hessian()
    h1ao = hobj.make_h1(coeff, occ)
    mo1, _ = rhf_hess.solve_mo1(
        mf, np.asarray(mf.mo_energy), coeff, occ, h1ao,
        max_cycle=getattr(mf, "max_cycle_cpscf", 50),
    )
    overlap = np.asarray(mf.get_ovlp())
    ip_overlap = -np.asarray(mol.intor("int1e_ipovlp", comp=3))
    slices = mol.aoslice_by_atom()
    connection = np.zeros((mol.natm, 3, nocc, coeff.shape[1] - nocc))
    cocc, cvir = coeff[:, :nocc], coeff[:, nocc:]
    for atom, response in enumerate(mo1):
        p0, p1 = slices[atom, 2:]
        for xyz in range(3):
            ket_basis = np.zeros_like(overlap)
            ket_basis[:, p0:p1] = ip_overlap[xyz, p0:p1].T
            a_di = cvir.T @ overlap @ response[xyz]
            a_di += cvir.T @ ket_basis @ cocc
            connection[atom, xyz] = -a_di.T
    x, y = td.xy[state - 1]
    x = _array(x).reshape(nocc, -1)
    y = np.zeros_like(x) if np.ndim(y) == 0 else _array(y).reshape(x.shape)
    norm = np.vdot(x, x).real - np.vdot(y, y).real
    amp = (x - y) / np.sqrt(norm)
    return np.sqrt(2.0) * np.einsum("ia,Axia->Ax", amp, connection)


def _pyscf_pwa_nac(td, nstates=None):
    """Pairwise CPU analytic PWA NAC without dense derivative tensors.

    Excited--excited matrix elements are obtained by polarizing PySCF's
    analytic TDDFT gradient Lagrangian.  Ground--excited elements use the
    analytic CPHF orbital response.  No nuclear finite differences are used.
    """
    available = len(td.e) + 1
    nstates = available if nstates is None else int(nstates)
    if not 1 <= nstates <= available:
        raise ValueError(f"nstates must be between 1 and {available}.")
    natm = int(td.mol.natm)
    out = np.zeros((nstates, nstates, natm, 3))
    for j in range(1, nstates):
        out[0, j] = _ground_excited_pyscf(td, j)
        out[j, 0] = -out[0, j]

    grad = td.nuc_grad_method()
    from pyscf.grad import tdrks, tdrhf
    grad_elec = tdrks.grad_elec if hasattr(td._scf, 'xc') else tdrhf.grad_elec
    for i in range(1, nstates - 1):
        xi, yi = td.xy[i - 1]
        xi = _array(xi)
        yi = np.zeros_like(xi) if np.ndim(yi) == 0 else _array(yi)
        for j in range(i + 1, nstates):
            xj, yj = td.xy[j - 1]
            xj = _array(xj)
            yj = np.zeros_like(xj) if np.ndim(yj) == 0 else _array(yj)
            gap = float(td.e[j - 1]) - float(td.e[i - 1])
            if abs(gap) < 1e-10:
                raise ValueError('Derivative coupling is singular for a zero state gap.')
            plus = grad_elec(grad, (xi + xj, yi + yj), verbose=0)
            minus = grad_elec(grad, (xi - xj, yi - yj), verbose=0)
            numerator = (np.asarray(plus) - np.asarray(minus)) * 0.25
            out[i, j] = numerator / gap
            out[j, i] = -out[i, j]
    # Electronic-translation-factor correction.  A rigid translation cannot
    # change an internal electronic state, so each pair must sum to zero.
    out -= out.sum(axis=2, keepdims=True) / natm
    return out.reshape(nstates, nstates, 3 * natm)


def analytic_tddft_nac(td, *, mf=None, nstates=None, approximation="pwa"):
    """Evaluate analytic TDDFT/TDA NACs in inverse Bohr.

    Native PWA adapts Zhang--Herbert Eq. (33), JCP 142, 064109 (2015),
    doi:10.1063/1.4907376, with forward CPKS and uniform-translation removal.
    It omits quadratic transition-density response; it is not QRA or a full
    ETF implementation. Native support is real closed-shell pure LDA with
    exact or CD/RI ERIs and isolated roots, without solvent/embedding. CD/RI
    factor response is local to fixed pivots/rank; see ``eri_response``.
    Integral
    derivatives use PyQED's Gaussian engine with no libcint derivative
    calls, external SCF, or external TDDFT.
    """
    if mf is None:
        mf = getattr(td, "_scf", None)
    if approximation == "pwa":
        count = len(td.e) + 1 if nstates is None else int(nstates)
        if not 1 <= count <= len(td.e) + 1:
            raise ValueError('nstates exceeds the available states.')
        if hasattr(getattr(mf, 'mol', None), 'topyscf'):
            from .tddft_grad import _lda_response
            return _lda_response(td, with_nac=True)[1][:count, :count]
        if hasattr(getattr(mf, 'mol', None), 'intor'):
            return _pyscf_pwa_nac(td, nstates=count)
        raise NotImplementedError('PWA requires a native PyQED or PySCF response object.')
    derivatives = _build_derivative_data(td, mf, approximation)
    return _TDDFTNAC(td, derivatives, approximation).matrix(nstates)


def gpu4pyscf_tda_nac(td, *, nstates=None, electronic_translation=True):
    """Optional GPU4PySCF PWA validator; never used by the native path."""
    if getattr(td,"e",None) is None or getattr(td,"xy",None) is None:
        raise ValueError("td must contain converged excitation data.")
    available = len(td.e)+1
    nstates = available if nstates is None else int(nstates)
    if not 1 <= nstates <= available:
        raise ValueError(f"nstates must be between 1 and {available}.")
    factory = getattr(td,"nac_method",None) or getattr(td,"NAC",None)
    if not callable(factory):
        raise TypeError("td is not a GPU4PySCF object with an NAC factory.")
    solver = factory()
    out = np.zeros((nstates,nstates,3*int(td.mol.natm)))
    item = 3 if electronic_translation else 1
    for i in range(nstates-1):
        for j in range(i+1,nstates):
            result = solver.kernel(states=(i,j))
            if not isinstance(result,(tuple,list)) or len(result) != 4:
                raise TypeError("GPU4PySCF NAC kernel returned an unexpected result.")
            out[i,j] = _array(result[item]).ravel()
            out[j,i] = -out[i,j]
    return out


__all__ = ["analytic_tddft_nac", "gpu4pyscf_tda_nac"]
