"""Local analytic response in molecular and matrix-provider EC spaces."""
import numpy as np

from .mcscf.casci_derivatives import _energy_derivatives
from .mcscf.reduced_ci import _embed_transition_rdms


class ECResponse:
    """Adapter for the projected RHF orbital and local polar curvature routines.

    The coefficient basis is fixed under displacement. Only the selected
    state pairs need explicit second integral derivatives. First derivatives
    and the external resolvent act in the entire orthonormal EC basis.
    """

    def __init__(self, model, mf, point, states):
        self.model = model
        self.mf, self.mol = mf, mf.mol
        self.mo_coeff = point.mo_coeff
        self.align = model.align
        ref = model.reference
        self.ncore, self.ncas = ref.ncore, ref.ncas
        self.nelecas = self.mol.nelec - 2 * self.ncore
        self.active_projection_reference = ref.mo_coeff, ref.mol.overlap(ref.mol)
        self.orbital_order = getattr(ref, "orbital_order", None)
        self.ci = point.coefficients.T
        self.e_tot = point.energies
        self.hamiltonian = point.hamiltonian
        self.states = states
        self.external = np.delete(np.arange(len(self.e_tot)), states)
        self.gaps = self.e_tot[states, None] - self.e_tot[self.external]
        if np.any(abs(self.gaps) < 1e-7):
            raise ValueError("Select the complete degenerate EC group for aligned response")
        if np.iscomplexobj(self.ci) or np.iscomplexobj(model.basis):
            raise NotImplementedError("Analytical molecular EC response requires real coefficients")
        if (not mf.converged or self.mo_coeff.shape != (self.mol.nao, self.mol.nao)
                or getattr(self.mol, "ecp", None) or getattr(self.mol, "_ecp", None)):
            raise NotImplementedError("EC response requires full-rank, converged all-electron RHF")
        self.actions = []

    def _transition_density(self, left, right, rank):
        # The upper triangle reverses the two indices of each spin-free excitation.
        i, j = self.model.triangle
        packed = self.model.tdm1 if rank == 1 else self.model.tdm2
        values = packed.reshape(len(i), -1)
        lower = ((left[i] * right[j]) @ values).reshape(packed.shape[1:])
        upper = ((left[j] * right[i] * (i != j)) @ values).reshape(packed.shape[1:])
        return lower + (upper.T if rank == 1 else upper.transpose(1, 0, 3, 2))

    def density_pair(self, bra, ket, nmo):
        a, b = self.ci[bra], self.ci[ket]
        d1 = self._transition_density(a, b, 1)
        d2 = self._transition_density(a, b, 2)
        return _embed_transition_rdms(.5*(d1+d1.T), .5*(d2+d2.transpose(1, 0, 3, 2)),
                                       self.ncore, nmo, diagonal=bra == ket)

    def project_first(self, h, eri, core):
        roots = self.ci[self.states]
        action = roots @ self.model._hamiltonian(h, eri, core)
        self.actions.append(action)
        return action @ roots.T

    def first_response(self):
        # No energy denominators between retained states, even at a crossing.
        outside = self.ci[self.external]
        actions = np.asarray(self.actions)
        rhs = actions @ outside.T
        coeff = rhs / self.gaps
        response = coeff @ outside
        residual = response @ self.hamiltonian.T - self.e_tot[self.states, None]*response + actions
        residuals = np.linalg.norm(residual @ outside.T, axis=-1).T
        if not np.all(np.isfinite(residuals)) or np.max(residuals) > 1e-9:
            raise RuntimeError("Projected EC eigenvector response failed its residual check")
        return actions, response, residuals

    def alignment_target(self, directions):
        """Physical AO-to-reference-active overlap with the reference fixed."""
        if self.align != "physical":
            return None
        from .mcscf.reference_response import cross_ao_jets
        ref = self.model.reference
        active = ref.mo_coeff[:, self.ncore:self.ncore+self.ncas]
        return tuple(s.swapaxes(-1, -2) @ active
                     for s in cross_ao_jets(ref.mol, self.mol, directions))

    def derivatives(self, modes):
        f, g, _, _ = _energy_derivatives(
            self, self.states, modes, 'rhf-projected', 'native', 1e-9, 1000,
            512*1024**2, matrix=True, projected=True)
        return np.moveaxis(f, -1, 0), np.moveaxis(g, (-2, -1), (0, 1))


def matrix_response(ec, point, modes, states):
    """Differentiate the isolated Ritz block in the local physical polar frame.

    The snapshot metric and whitening are fixed. External first responses
    are needed only in the retained EC span. The symmetric normalization
    contribution cancels out of the skew part of the second overlap.
    """
    from .mcscf.casci_matrix_curvature import polar_curvature

    n, m = len(modes), len(ec._records)
    if not n:
        raise ValueError("At least one derivative direction is required")
    selected = point.coefficients[:, states]
    external = np.delete(np.arange(ec.rank), states)
    other = point.coefficients[:, external]
    energies = point.energies[states]
    gaps = energies[None, :] - point.energies[external, None]
    if np.any(abs(gaps) < 1e-7):
        raise ValueError("Select the complete degenerate EC group for aligned response")
    # Rotate from the original nonorthogonal training labels only once.
    p, q = ec.basis @ selected, ec.basis @ other
    adj = p.conj().T

    def read(values, hermitian):
        first, second = map(np.asarray, values)
        for tensor, shape in ((first, (n, m, m)), (second, (n, n, m, m))):
            if tensor.shape != shape or not np.isfinite(tensor).all():
                raise ValueError(f"Expected finite derivative array of shape {shape}")
            if hermitian and not np.allclose(tensor, tensor.conj().swapaxes(-2, -1),
                                             rtol=1e-9, atol=1e-10):
                raise ValueError("Hamiltonian derivatives must be Hermitian")
        if not np.allclose(second, second.swapaxes(0, 1), rtol=1e-9, atol=1e-10):
            raise ValueError("Mixed derivatives must be symmetric in the mode indices")
        return first, second

    args = ec._records, point.frame, modes
    joint = getattr(ec.method, "projected_derivatives", None)
    if callable(joint):
        dh, ds = joint(*args)
    else:
        dh = ec.method.hamiltonian_derivatives(*args)
    h1, h2 = read(dh, True)
    action = h1 @ p
    response = q @ ((q.conj().T @ action) / gaps)
    raw = adj @ action
    curvature = adj @ h2 @ p
    cross = action.conj().swapaxes(-2, -1)[:, None] @ response[None]
    cross = .5*(cross + cross.swapaxes(0, 1))
    curvature = curvature + cross + cross.conj().swapaxes(-2, -1)
    if getattr(ec.method, "fixed_basis", False):
        return raw, curvature

    if not callable(joint):
        ds = ec.method.overlap_derivatives(*args)
    s1, s2 = read(ds, False)
    if not np.allclose(s1, -s1.conj().swapaxes(-2, -1), atol=1e-8, rtol=1e-8):
        raise ValueError("The moving EC frame must preserve the training metric")
    left = adj @ s1
    overlap = left @ p
    # Subtracting a constant makes the commutators stable at large energy offsets.
    energy = np.diag(energies - energies[0])
    rotation = .5*(overlap - overlap.conj().swapaxes(-2, -1))
    f = raw + rotation @ energy - energy @ rotation
    g = np.empty(curvature.shape, dtype=np.result_type(f, curvature, s2))
    for x in range(n):
        for y in range(x+1):
            mixed = adj @ s2[x, y] @ p + left[x] @ response[y] + left[y] @ response[x]
            g[x, y] = g[y, x] = polar_curvature(
                energy, raw[x], raw[y], curvature[x, y], overlap[x], overlap[y], mixed)
    return f, g
