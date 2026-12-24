"""Spin-adapted SAO continuation with separately transported CAS orbitals.

Adapt Rath and Booth (2025), doi:10.1038/s41467-025-57134-9 and Malmqvist
(1986), doi:10.1002/qua.560300404 to real, full spin-sector CAS snapshots.
The RI Hamiltonian requires well-conditioned core and active pair maps.
"""
import numpy as np


def inverse_root(metric):
    s, u = np.linalg.eigh(metric)
    if s[0] <= 1.e-12 * s[-1]:
        raise ValueError("Linearly dependent AO basis in SAO transport")
    return (u / np.sqrt(s)) @ u.T


def rhf_rotation(reference, occupied):
    """Direct rotation of two RHF occupied subspaces in real SAO coordinates.

    The orthogonal polar factor of P P0 + (1-P)(1-P0) moves both occupied
    and virtual spaces without choosing individual orbital labels. Applies
    the Procrustes construction (Schonemann, doi:10.1007/BF02289451).
    """
    reference, occupied = np.asarray(reference), np.asarray(occupied)
    if reference.ndim != 2 or reference.shape != occupied.shape:
        raise ValueError("Use equally sized occupied RHF coefficient matrices")
    for c in (reference, occupied):
        if np.iscomplexobj(c) or not np.allclose(c.T @ c, np.eye(c.shape[1]), atol=1.e-8, rtol=0):
            raise ValueError("Real orthonormal occupied SAO coefficients required")
    p0, p = reference @ reference.T, occupied @ occupied.T
    m = np.eye(len(p)) - p - p0 + 2 * (p @ p0)
    u, s, vh = np.linalg.svd(m)
    if s[-1] < 1.e-7:
        raise ValueError("Singular occupied-space transport. Choose a closer reference")
    return u @ vh


def rhf_occupied(mol, reference=None):
    """Closed-shell occupied columns in the Löwdin frame, with a transported guess."""
    if mol.nelec % 2 or mol.spin:
        raise ValueError("RHF transport requires a closed-shell molecule")
    s = mol.overlap
    x = inverse_root(s)
    options = {}
    if reference is not None:
        if reference.shape != (mol.nao, mol.nelec//2):
            raise ValueError("RHF target and reference must have the same orbital dimensions")
        guess = x @ reference
        options["dm0"] = 2*guess @ guess.T
    mf = mol.RHF()
    mf.chkfile = None
    mf.run(tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=100, verbose=0, **options)
    if not mf.converged:
        raise RuntimeError("RHF transport did not converge")
    return x @ s @ mf.mo_coeff[:, mf.mo_occ > 0], mf


def _dual(left, right, nc):
    """Eliminate core/active cross terms, then make right columns dual."""
    m = left.T @ right
    a = left.copy()
    b = right.copy()
    if nc:
        cc = m[:nc, :nc]
        if np.linalg.svd(cc, compute_uv=False)[-1] < .1:
            raise ValueError("Poorly overlapping closed cores in SAO continuation")
        b[:, :nc] = np.linalg.solve(cc.T, right[:, :nc].T).T
        b[:, nc:] -= b[:, :nc] @ m[:nc, nc:]
        a[:, nc:] -= left[:, :nc] @ np.linalg.solve(cc.T, m[nc:, :nc].T)
    active = a[:, nc:].T @ b[:, nc:]
    if np.linalg.svd(active, compute_uv=False)[-1] < 1.e-6:
        raise ValueError("Singular active overlap in SAO continuation")
    b[:, nc:] = np.linalg.solve(active.T, b[:, nc:].T).T
    return a, b, m


def _active(h, factors, nc):
    """Mixed bra/ket integrals. Exchange must preserve left/right order."""
    cc = factors[:, :nc, :nc]
    trace = np.trace(cc, axis1=1, axis2=2)
    core = (2*np.trace(h[:nc, :nc]) + 2*trace @ trace
            - np.einsum('Pij,Pji->', cc, cc))
    aa = factors[:, nc:, nc:]
    one = h[nc:, nc:] + 2*np.einsum('P,Ppq->pq', trace, aa)
    one -= np.einsum('Ppi,Piq->pq', factors[:, nc:, :nc], factors[:, :nc, nc:], optimize=True)
    two = np.einsum('Ppq,Prs->pqrs', aa, aa, optimize=True)
    return core, one, two


def project_ri(pairs, metric, h, factors, enuc, *, rotation=None):
    """Contract precomputed matrix elements with target AO data only."""
    from pyqed.qchem.basis import mo_pair_factors

    x = inverse_root(metric)
    if rotation is not None:
        x = x @ rotation
    gram = pairs["gram"]
    out = np.empty_like(gram)
    nc = int(pairs["nc"])
    # All left duals in a frame differ only by active shifts within its
    # core+active span. Share the large AO half-transform across that row.
    dense = isinstance(factors, np.ndarray) and factors.ndim == 3
    row = None
    for i, j, left, right, d1, d2 in zip(pairs["rows"], pairs["cols"], pairs["left"],
                                         pairs["right"], pairs["d1"], pairs["d2"]):
        a, b = x @ left, x @ right
        if dense:
            if i[0] != row:
                row = i[0]
                dual = np.linalg.solve(left.T @ left, left.T)
                half = a.T @ factors
            f = (dual @ left).T @ (half @ b)
        else:
            f = mo_pair_factors(factors, a, b)
        core, one, two = _active(a.T @ h @ b, f, nc)
        block = (core + enuc)*gram[np.ix_(i, j)] + np.einsum("ijpq,pq->ij", d1, one)
        block += .5*np.einsum("ijpqrs,pqrs->ij", d2, two)
        out[np.ix_(i, j)] = block
        out[np.ix_(j, i)] = block.T
    return (out + out.T)*.5


def sampled_derivatives(evaluate, modes, step):
    """Central cuts of both raw operators, sharing each AO evaluation."""
    from pyqed.ldr.overlap import _matrix_derivatives

    def matrices(delta):
        return np.stack(evaluate(np.tensordot(delta, modes, axes=1)))

    _, first, second = _matrix_derivatives(matrices, len(modes), step)
    s = first[:, 1].real
    # Differentiate a constant same-geometry metric.
    return ((first[:, 0].real, second[:, :, 0].real),
            (.5*(s-s.swapaxes(-1, -2)), second[:, :, 1].real))


def training_pairs(frames, labels):
    """Build the Gram matrix and active transition densities for SAO pairs."""
    from .mcscf.csf import density_operators, transition_rdms
    from .mcscf.csf_overlap import project_roots

    ref = frames[0]
    nc, n = ref.ncore, ref.ncas
    ends = np.cumsum([len(f.ci) for f in frames])
    blocks = np.split(np.arange(ends[-1]), ends[:-1])
    gram = np.empty((ends[-1], ends[-1]))
    ops = density_operators(ref.csf_paths, n)
    table = dict(rows=[], cols=[], left=[], right=[], d1=[], d2=[])
    for i, j in zip(*np.tril_indices(len(frames))):
        a, b, m = _dual(labels[i], labels[j], nc)
        # The ket transform incorporates both the Schur complement and
        # det(Mcc)^2. The bra's active shift by filled orbitals is inert.
        ket = project_roots(frames[j], m)
        if ket is None:
            raise ValueError("Unable to project SAO training pair")
        bra = np.array(frames[i].ci)
        rows, cols = blocks[i], blocks[j]
        block = bra @ ket.T
        gram[np.ix_(rows, cols)] = block
        gram[np.ix_(cols, rows)] = block.T
        d1, d2 = zip(*(transition_rdms(ops, n, v, w, 2) for v in bra for w in ket))
        table["rows"].append(rows)
        table["cols"].append(cols)
        table["left"].append(a)
        table["right"].append(b)
        table["d1"].append(np.reshape(d1, (*block.shape, n, n)))
        table["d2"].append(np.reshape(d2, (*block.shape, n, n, n, n)))
    return dict(table, gram=(gram+gram.T)*.5, nc=nc)


class SAOCAS:
    """Precompute pairwise biorthogonal matrix elements without an AO 2-RDM."""

    derivative_source = "sampled_sao_ec_response"

    def __init__(self, samples, build=None, step=.01, *, rhf_reference=None):
        from .hf.rhf import _lowdin_sqrt_overlap
        from .mcscf.casci import CASCIFrame

        if not np.isfinite(step) or step <= 0:
            raise ValueError("Positive finite SAO difference step required")
        self.step = step
        self.build = build
        self._points = {}
        self.reference_occ = None
        if rhf_reference is not None:
            samples = list(samples)
            if not samples or any(not isinstance(p, (tuple, list)) or len(p) != 2 for p in samples):
                raise ValueError("RHF transport needs (geometry, frame) samples")
            geometries, samples = zip(*samples)
            self.derivative_source = "sampled_rhf_ec_response"
            self.reference_q = np.array(rhf_reference, dtype=float)
            self.reference_occ, _ = rhf_occupied(build(self.reference_q))
        self.frames = [s if isinstance(s, CASCIFrame) else CASCIFrame.from_casci(s) for s in samples]
        if not self.frames:
            raise ValueError("Supply at least one CAS snapshot")
        ref = self.frames[0]
        nc, n = ref.ncore, ref.ncas
        self.labels = []
        for k, f in enumerate(self.frames):
            if (not f.csf_paths or f.csf_paths != ref.csf_paths or f.ncore != nc
                    or f.nelecas_spin != ref.nelecas_spin or f.ncas != n
                    or f.multiplicity != ref.multiplicity or not len(f.ci)):
                raise ValueError("Use matching full-CAS spin-adapted frames")
            if np.iscomplexobj(f.mo_coeff) or np.iscomplexobj(f.ci):
                raise ValueError("SAO CAS currently requires real snapshots")
            metric = f.mol.overlap(f.mol)
            u = _lowdin_sqrt_overlap(metric) @ f.mo_coeff[:, :nc+n]
            if u.shape != (len(ref.mo_coeff), nc+n) or not np.allclose(
                    u.T @ u, np.eye(nc+n), rtol=0, atol=1.e-7):
                raise ValueError("Inconsistent AO dimensions or nonorthonormal orbitals")
            if self.reference_occ is not None:
                q = np.asarray(geometries[k], dtype=float)
                mol = build(q)
                if not np.allclose(mol.overlap, metric, atol=1.e-8, rtol=0):
                    raise ValueError("Training geometry and CAS frame have different AO metrics")
                u = self._rotation(q, mol).T @ u
            self.labels.append(u)
        self.pairs = training_pairs(self.frames, self.labels)

    def _rotation(self, q, mol):
        if np.array_equal(q, self.reference_q):
            return np.eye(mol.nao)
        occ, _ = rhf_occupied(mol, self.reference_occ)
        return rhf_rotation(self.reference_occ, occ)

    def metric(self, records):
        if tuple(records) != tuple(range(len(self.pairs["gram"]))):
            raise ValueError("Refit SAO continuation from complete frames")
        return self.pairs["gram"]

    def _evaluate(self, q):
        from .mcscf.casci import _AOBasisFrame

        mol = self.build(q)
        if mol.eri_factors is None or mol.nao != len(self.labels[0]):
            raise ValueError("SAO targets require a matching AO basis with RI factors")
        r = None if self.reference_occ is None else self._rotation(q, mol)
        h = project_ri(self.pairs, mol.overlap, mol.hcore, mol.eri_factors, mol.energy_nuc(), rotation=r)
        x = inverse_root(mol.overlap)
        return h, _AOBasisFrame.from_molecule(mol), x if r is None else x @ r

    def _point(self, q):
        q = np.asarray(q, dtype=float)
        key = q.shape, q.tobytes()
        if key not in self._points:
            if len(self._points) == 2:
                self._points.pop(next(iter(self._points)))
            self._points[key] = self._evaluate(q)
        return self._points[key]

    def hamiltonian(self, records, q):
        return self._point(q)[0]

    def link(self, cross):
        """Physical cross overlap in orthogonalized AO labels."""
        return sao_link(self.frames, self.labels, cross)

    def overlap(self, records, left, right):
        _, a, x = self._point(left)
        _, b, y = self._point(right)
        return self.link(x.T @ a.overlap(b) @ y)

    def projected_derivatives(self, records, q, modes):
        h, a, x = self._point(q)

        def evaluate(delta):
            if not np.any(delta):
                return h, self.pairs["gram"]
            v, b, y = self._evaluate(np.asarray(q) + delta)
            return v, self.link(x.T @ a.overlap(b) @ y)

        return sampled_derivatives(evaluate, modes, self.step)


def sao_link(frames, labels, cross):
    from .mcscf.csf_overlap import project_roots

    ends = np.cumsum([len(f.ci) for f in frames])
    blocks = np.split(np.arange(ends[-1]), ends[:-1])
    out = np.empty((ends[-1], ends[-1]))
    for i, a in enumerate(labels):
        left = a.T @ cross
        bra = np.array(frames[i].ci)
        for j, b in enumerate(labels):
            ket = project_roots(frames[j], left @ b)
            if ket is None:
                raise ValueError("Unable to project SAO link")
            out[np.ix_(blocks[i], blocks[j])] = bra @ ket.T
    return out
