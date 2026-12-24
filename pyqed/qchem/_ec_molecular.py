"""Spin-adapted molecular adapter for pyqed.qchem.EC."""
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from pyqed.parallel import num_workers
from .hf.rhf import RHF, ROHF, _lowdin_sqrt_overlap
from .mcscf.casci import (CASCI, CASCIFrame, _AOBasisFrame, _DIRECT_SOLVER_SETTING_NAMES,
                          assemble_spatial_eri_from_factors,
                          _active_link,
                          _contract_transition_rdms, _second_order_overlap)
from .mcscf.csf import (_FullSpinHamiltonian, _dimension, _paths, density_operators,
                        transition_rdms)
from .mcscf.csf_overlap import project_roots
from .mcscf.direct_ci import transform_active_space_pair_factors, transform_active_space_spatial_integrals
from .mol import Molecule


def _polar(matrix, *, complete=False):
    u, s, vh = np.linalg.svd(matrix, full_matrices=complete)
    if len(s) < matrix.shape[1] or (s.size and s[-1] < 1e-7):
        raise ValueError("Orbital tracking lost rank. Choose a closer reference")
    return u[:, :len(s)] @ vh, u[:, len(s):]


def _valence(mol, bisector=False):
    a, b, c = mol.atom_coords()
    u, v = a-b, c-b
    r, s = np.linalg.norm(u), np.linalg.norm(v)
    if min(r, s) < 1.e-10:
        raise ValueError("Bend requires two nonzero bond lengths")
    theta = np.arctan2(np.linalg.norm(np.cross(u, v)), u @ v)
    if bisector:
        x, y = np.cos(theta/2), np.sin(theta/2)
        if not np.allclose([u/r, v/s], [[x, -y, 0], [x, y, 0]], atol=1e-9, rtol=0):
            raise ValueError("Exchange requires the x-bisector frame with the first atom at negative y")
    return r, s, theta


class _ValenceSAO:
    """Interpolate aligned columns on a bond-length, bond-length, angle product grid."""

    def __init__(self, samples, exchange):
        from scipy.interpolate import CubicSpline

        self.exchange = exchange is not None
        if self.exchange:
            ao, orbital = exchange
            for (r, s, t), w in list(samples.items()):
                reflected = ao @ w @ orbital.T
                key = (s, r, t)
                if r == s:
                    if not np.allclose(w, reflected, atol=1e-6, rtol=0):
                        raise ValueError("Inconsistent exchange-related SAO samples")
                    samples[key] = (w + reflected)/2
                elif key in samples:
                    raise ValueError("Supply one representative per distinct exchanged length pair")
                else:
                    samples[key] = reflected
        axes = [np.unique(x) for x in zip(*samples)]
        if len(axes) != 3 or min(map(len, axes)) < 2 or np.prod(list(map(len, axes))) != len(samples):
            raise ValueError("Provide a complete valence grid with at least two knots per axis")
        self.weights = [CubicSpline(x, np.eye(len(x)), extrapolate=False) for x in axes]
        self.frames = np.array([[[samples[r, s, t] for t in axes[2]] for s in axes[1]]
                                for r in axes[0]])

    def __call__(self, mol):
        w = self.frames
        for x, spline in zip(_valence(mol, self.exchange), self.weights):
            lo, hi = spline.x[[0, -1]]
            if not lo-1e-10 <= x <= hi+1e-10:
                raise ValueError("Target outside the SAO valence training grid")
            w = np.tensordot(spline(np.clip(x, lo, hi)), w, axes=1)
        return w


def _exchange_maps(mol, labels, nc):
    """Return AO and reference MO representations of the terminal exchange."""
    from .symmetry import ao_representation_matrix

    a, _, c = mol.atom_symbols()
    if a != c:
        raise ValueError("Exchange requires identical terminal atoms")
    ao = ao_representation_matrix(mol, np.diag([1., -1., 1.]), origin=mol.atom_coords()[1])
    orbital = labels.T @ ao @ labels
    orbital[:nc, nc:] = 0.
    orbital[nc:, :nc] = 0.
    if not np.allclose(ao @ labels, labels @ orbital, atol=1e-7, rtol=0):
        raise ValueError("Reference core and active spaces must each be closed under exchange")
    return ao, _polar(orbital)[0]


class _Orbitals:
    """Transport real spatial orbitals and compress spin-adapted snapshots."""

    sao = None

    def __init__(self, mol, align):
        self.mol = mol
        self.align = align
        self.reference = None
        self.snapshots = None

    def _check_molecule(self, mol):
        if (mol.atom_symbols() != self.mol.atom_symbols() or mol.nelec != self.mol.nelec
                or mol.basis != self.mol.basis):
            raise ValueError("EC requires common atoms, electron count and AO basis")

    def _molecule(self, geometry):
        if isinstance(geometry, Molecule):
            self._check_molecule(geometry)
            xyz = geometry.atom_coords()
        else:
            xyz = np.asarray(geometry, dtype=float)
        if xyz.shape != (self.mol.natom, 3) or not np.isfinite(xyz).all():
            raise ValueError("Expected finite Cartesian coordinates in bohr")
        return Molecule(atom=list(zip(self.mol.atom_symbols(), xyz.tolist())),
                        basis=self.mol.basis, charge=self.mol.charge,
                        spin=self.mol.spin, unit="bohr")

    def _rhf(self, geometry):
        mol = self._molecule(geometry).build(eri="s8")
        if mol.spin:
            # EC probes can arrive in any order. Restart independently at
            # fixed tolerances so a retry never depends on the previous point.
            for damping in (.25, .5, .1, 0.):
                mf = mol.ROHF().run(tol=1e-10, conv_tol_dm=1e-7,
                                    max_cycle=200, damping=damping)
                if mf.converged:
                    break
        else:
            mf = mol.RHF().run(tol=1e-10, conv_tol_grad=1e-8)
        if not mf.converged:
            raise RuntimeError(f"EC target {type(mf).__name__} failed to converge "
                               f"at {mol.atom_coords().tolist()} bohr")
        mo = mf.mo_coeff
        if mol.spin:
            mo = mo[:, np.argsort(-mf.mo_occ, kind="stable")]
        if self.reference is None:
            return mf, mo
        # Keep every singly occupied orbital active and the core doubly occupied.
        nclosed = (mol.nelec - mol.spin) // 2
        split = nclosed - self.reference.ncore
        root = _lowdin_sqrt_overlap(mol.overlap)
        # Fiedler ordering may interleave occupied and virtual active sites.
        order = getattr(self.reference, "orbital_order", None)
        target = self.target if order is None else self.target[:, np.argsort(order)]

        def project(space, labels):
            a, complement = _polar(space.T @ root @ labels, complete=True)
            return space @ a, space @ complement

        closed, opened, virtual = np.split(mo, [nclosed, nclosed + mol.spin], axis=1)
        occ, core = project(closed, target[:, :split])
        vir, external = project(virtual, target[:, split + mol.spin:])
        active = np.column_stack((occ, opened, vir))
        if order is not None:
            active = active[:, order]
        return mf, np.column_stack((core, active, external))

    def set_sao(self, bend_samples, valence_samples, exchange):
        from scipy.interpolate import CubicSpline

        ref = self.reference
        nc, stop = ref.ncore, ref.ncore + ref.ncas
        root = _lowdin_sqrt_overlap(ref.mol.overlap(ref.mol))
        labels = root @ ref.mo_coeff[:, :stop]
        if valence_samples is None and bend_samples is None:
            self.sao = labels
            return
        if self.mol.natom != 3:
            raise ValueError("SAO interpolation requires a triatomic molecule")
        angles, frames, grid, maps = [], [], {}, None
        for sample in (bend_samples if valence_samples is None else valence_samples):
            if isinstance(sample, tuple):
                mol, mo = sample
            else:
                if not sample.converged or (sample.ncore, sample.ncas) != (nc, ref.ncas):
                    raise ValueError("Expected converged samples in the same active space")
                mol, mo = sample.mol, sample.mo_coeff
            self._check_molecule(mol)
            w = _lowdin_sqrt_overlap(mol.overlap) @ mo[:, :stop]
            if (w.shape != labels.shape or np.iscomplexobj(w)
                    or not np.allclose(w.T @ w, np.eye(stop), atol=1e-7, rtol=0)):
                raise ValueError("Expected real orthonormal core and active orbitals")
            for block in (slice(0, nc), slice(nc, stop)):
                if block.stop > block.start:
                    w[:, block] = w[:, block] @ _polar(w[:, block].T @ labels[:, block])[0]
            q = _valence(mol, exchange)
            if valence_samples is None:
                angles.append(q[2])
                frames.append(w)
            else:
                key = tuple(np.round(q, 12))
                if key in grid:
                    raise ValueError("Duplicate valence sample")
                grid[key] = w
                if exchange and maps is None and key[0] == key[1]:
                    maps = _exchange_maps(mol, labels, nc)
        if valence_samples is not None:
            if exchange and maps is None:
                raise ValueError("Exchange requires an equal-length sample")
            self.sao = _ValenceSAO(grid, maps)
            return
        order = np.argsort(angles)
        x = np.asarray(angles)[order]
        if len(x) < 2 or np.any(np.diff(x) < 1.e-10):
            raise ValueError("Provide at least two distinct bend angles, one sample per angle")
        self.sao = CubicSpline(x, np.asarray(frames)[order], extrapolate=False)

    def _sao_orbitals(self, geometry):
        from ._ec_sao import inverse_root

        mol = self._molecule(geometry)
        labels = self.sao
        if isinstance(labels, _ValenceSAO):
            labels = _polar(labels(mol))[0]
        elif callable(labels):
            theta = _valence(mol)[2]
            lo, hi = labels.x[[0, -1]]
            if not lo-1.e-12 <= theta <= hi+1.e-12:
                raise ValueError("Target angle outside the SAO training interval")
            labels = _polar(labels(np.clip(theta, lo, hi)))[0]
        mol.build(eri="s8", workers=num_workers())
        # Only an AO integral container. No initial density or SCF iterations.
        mf = ROHF(mol) if mol.spin else RHF(mol)
        mf.e_nuc = mol.energy_nuc()
        return mf, inverse_root(mol.overlap) @ labels

    def _integrals(self, geometry):
        ref = self.reference
        n, nc = ref.ncas, ref.ncore
        if isinstance(geometry, CASCI):
            mf, mo = geometry.mf, geometry.mo_coeff
            if (geometry.ncore, geometry.ncas) != (nc, n):
                raise ValueError("Target active space differs from the training space")
        elif isinstance(geometry, tuple) and len(geometry) == 2 and hasattr(geometry[0], "mol"):
            mf, mo = geometry
        elif self.sao is not None:
            mf, mo = self._sao_orbitals(geometry)
        else:
            mf, mo = self._rhf(geometry)
        mol = mf.mol
        self._check_molecule(mol)
        mo = np.array(mo, copy=True)
        if mo.ndim != 2 or mo.shape[1] < nc+n or np.iscomplexobj(mo):
            raise ValueError("Expected real core and active MO columns")
        if not np.issubdtype(mo.dtype, np.floating):
            mo = mo.astype(float)
        metric = mol.overlap
        if not np.allclose(mo.T @ metric @ mo, np.eye(mo.shape[1]), atol=1e-7, rtol=0):
            raise ValueError("Target orbitals must be orthonormal")
        if self.align:
            active = mo[:, nc:nc+n]
            rotation = self._active_rotation(mol, active, metric)
            mo[:, nc:nc+n] = active @ rotation
        factors = getattr(mf, "eri_factors", None)
        if factors is None:
            factors = getattr(mol, "eri_factors", None)
        if factors is not None and isinstance(self, MPSModel):
            h, g, core = transform_active_space_pair_factors(mf, mo, n, nc, eri_factors=factors)
        else:
            h, g, core = transform_active_space_spatial_integrals(mf, mo, n, nc, False)
        frame = replace(ref, mol=_AOBasisFrame.from_molecule(mol), mo_coeff=mo)
        return h, g, core, frame

    def _active_rotation(self, mol, active, metric):
        if self.align == "physical":
            ref = self.reference
            from .basis import cross_overlap
            labels = cross_overlap(mol, ref.mol) @ ref.mo_coeff[:, ref.ncore:ref.ncore+ref.ncas]
        else:
            labels = _lowdin_sqrt_overlap(metric) @ self.target
        return _polar(active.T @ labels)[0]

    def _rotation(self, f):
        nc, n = f.ncore, f.ncas
        if np.iscomplexobj(f.mo_coeff):
            raise ValueError("Real spatial orbitals required")
        active = f.mo_coeff[:, nc:nc+n]
        if active.shape != (len(self.reference.mo_coeff), n):
            raise ValueError("Inconsistent orbital dimensions")
        metric = f.mol.overlap(f.mol)
        if not np.allclose(active.T @ metric @ active, np.eye(n), atol=1e-7, rtol=0):
            raise ValueError("Training orbitals must be orthonormal")
        if self.snapshots is None:
            self.target = _lowdin_sqrt_overlap(metric) @ active
            self.snapshots = []
        elif self.align:
            return self._active_rotation(f.mol, active, metric)
        return None

    def _hamiltonian(self, h, g, core):
        values = _contract_transition_rdms(self.tdm1, self.tdm2, h, g)
        rank = self.basis.shape[1]
        result = np.empty((rank, rank), dtype=values.dtype)
        result[self.triangle] = values
        result[self.triangle[::-1]] = values.conj()
        result[np.diag_indices(rank)] += core
        return result

    def evaluate(self, geometry):
        h, g, core, frame = self._integrals(geometry)
        return self._hamiltonian(h, g, core), frame

    def residual(self, geometry):
        h, g, _, _ = self._integrals(geometry)
        return self._residual(h, g)

    def overlap(self, left, right, method):
        if method == "exact":
            return self._exact_overlap(left, right)
        if method != "second_order":
            raise ValueError("Choose 'exact' or 'second_order'")
        packed = (self.tdm1, self.tdm2, self.triangle, self.basis.shape[1])
        return _second_order_overlap(left, right, packed=packed)


def _snapshot_basis(snapshots, tol):
    """Compress explicit snapshot columns without forming a Gram matrix."""
    b, s, _ = np.linalg.svd(snapshots, full_matrices=False)
    keep = s > s[0] * max(tol, np.finfo(s.dtype).eps * max(snapshots.shape))
    if not np.any(keep):
        raise ValueError("Training vectors have zero rank")
    return b[:, keep], s


class CSFModel(_Orbitals):
    def extend_from(self, model):
        self.reference, self.target = model.reference, model.target
        self.snapshots = [model.snapshots]

    @property
    def metric(self):
        return self.snapshots.conj().T @ self.snapshots

    def _frame(self, sample, method, states):
        if isinstance(sample, dict):
            sample = sample["frame"]
        if not isinstance(sample, (CASCI, CASCIFrame)):
            if isinstance(method, CASCI):
                if hasattr(method, "dmrg"):
                    raise TypeError("Supply converged QCDMRG drivers as training samples")
                if method.multiplicity is None:
                    raise ValueError("CASCI training requires a target spin multiplicity")
                nroots = max(states)+1 if states else (method.nstates or 1)
                method = method.as_scanner(nstates=nroots, method="csf", root_homing=False)
                sample = self._molecule(sample)
            if not callable(method):
                raise TypeError("Expected spin-adapted CASCI samples or a training scanner")
            sample = method(sample)
        if hasattr(sample, "dmrg"):
            raise TypeError("Cannot mix CASCI and DMRG records")
        if isinstance(sample, CASCI):
            self._check_molecule(sample.mol)
            if not sample.converged:
                raise ValueError("Unconverged CASCI training sample")
            sample = sample.frame()
        if not isinstance(sample, CASCIFrame) or sample.ci_basis != "csf":
            raise TypeError("EC requires a spin-adapted CASCIFrame or a matrix provider")
        if not len(sample.ci) or (states and max(states) >= len(sample.ci)):
            raise ValueError("Training sample lacks a requested root")
        if states is not None:
            sample = replace(sample, ci=tuple(sample.ci[i] for i in states))
        return sample

    def append(self, sample, states, method):
        f = self._frame(sample, method, states)
        n, nc = f.ncas, f.ncore
        ne = sum(f.nelecas_spin)
        if ne + 2*nc != self.mol.nelec or not f.multiplicity:
            raise ValueError("Inconsistent CAS electron count or spin")
        if self.reference is None:
            if f.csf_paths != _paths(n, ne, f.multiplicity-1):
                raise ValueError("Canonical full spin-sector CSF order required")
            self.reference = replace(f, ci=(), mo_coeff=f.mo_coeff.copy())
        ref = self.reference
        if (n, nc, f.nelecas_spin, f.multiplicity, f.csf_paths) != (
                ref.ncas, ref.ncore, ref.nelecas_spin, ref.multiplicity, ref.csf_paths):
            raise ValueError("Incompatible active space, CSF order or spin sector")
        rotation = self._rotation(f)
        vectors = np.asarray(f.ci)
        if vectors.shape != (len(f.ci), len(ref.csf_paths)) or not np.isfinite(vectors).all():
            raise ValueError("Invalid CSF coefficient array")
        if rotation is not None:
            # Rotate within the active space without attenuation by physical overlaps.
            spatial = np.eye(nc+n)
            spatial[nc:, nc:] = rotation.T
            vectors = project_roots(f, spatial)
            if vectors is None:
                raise MemoryError("Insufficient workspace for active orbital alignment")
        self.snapshots.append(vectors.T.copy())

    def compress(self, tol):
        self.snapshots = np.column_stack(self.snapshots)
        self.basis, s = _snapshot_basis(self.snapshots, tol)
        n = self.reference.ncas
        ops = density_operators(self.reference.csf_paths, n)
        self.triangle = np.tril_indices(self.basis.shape[1])
        size = len(self.triangle[0])
        dtype = np.result_type(self.basis, float)
        self.tdm1 = np.empty((size, n, n), dtype=dtype)
        self.tdm2 = np.empty((size, n, n, n, n), dtype=dtype)
        for k, (i, j) in enumerate(zip(*self.triangle)):
            self.tdm1[k], self.tdm2[k] = transition_rdms(
                ops, n, self.basis[:, i], self.basis[:, j], 2)
        return self.basis, s

    def _residual(self, h, g, nroots=None):
        ref = self.reference
        e, c = np.linalg.eigh(self._hamiltonian(h, g, 0.))
        e, c = e[:nroots], c[:, :nroots]
        states = self.basis @ c
        op = _FullSpinHamiltonian(h, g, sum(ref.nelecas_spin),
                                  ref.multiplicity-1, num_workers())
        return np.linalg.norm(op.apply(states) - states * e, axis=0)

    def _exact_overlap(self, left, right):
        roots = tuple(self.basis.T)
        return replace(left, ci=roots).overlap(replace(right, ci=roots))


def validate_ec_template(mc):
    """Restrict automatic training to the Hamiltonian used for EC targets."""
    if type(mc) is not CASCI:
        from .dmrg import QCDMRG
        if type(mc) is not QCDMRG:
            raise TypeError("ec=True requires a molecular CASCI or QCDMRG driver")
        if mc.site != "spatial" or "su2" not in (mc.symmetry or ()):
            raise ValueError("DMRG EC requires spatial SU(2) symmetry")
        if mc.D is None or mc.D < 1:
            raise ValueError("Set a positive D for DMRG EC training")
        if mc.orbsym is not None or mc.nelecas != mc.mol.nelec - 2 * mc.ncore:
            raise ValueError("DMRG EC needs a full spin sector and paired inactive orbitals")
    elif mc.multiplicity is None:
        raise ValueError("ec=True requires a target CASCI multiplicity")
    if mc.mol.spin:
        if type(mc.mf) is not ROHF or not mc.mf.converged:
            raise ValueError("Open-shell EC requires a converged ROHF reference")
        if mc.spin != mc.mol.spin or mc.ncore > mc.mf.nclosed:
            raise ValueError("EC requires the reference spin projection and paired core")
    elif (type(mc.mf) is not RHF or mc.mol.spin or mc.mol.nelec % 2
          or not mc.mf.converged):
        raise ValueError("ec=True requires a converged closed-shell RHF reference")
    if getattr(mc, "wfnsym", None) is not None:
        raise ValueError("ec=True requires the full target spin sector")


def _solve_dmrg(mc, mf, mo, nroots, ec_tol=np.inf, *, anchor=False):
    from .dmrg import QCDMRG

    count = max(nroots, mc.nstates or 1)
    weights = getattr(mc, "weights", None)
    if weights is not None and len(weights) != count:
        if not np.allclose(weights, weights[0]):
            raise ValueError("Supply DMRG weights for all requested candidate roots")
        weights = None
    # Subsequent projected frames already use the anchor's site order.
    sample = QCDMRG(mf, mc.ncas, mc.nelecas, D=mc.D, spin=mc.spin,
                    tol=mc.tol, verbose=mc.verbose, ordering=mc.ordering if anchor else "input")
    # Sweep energies can converge during the default loose Davidson stages.
    # Apply the residual criterion from the first local solve.
    tol = min(1.e-8, 0.1 * ec_tol, 0.1 * mc.tol if mc.tol and mc.tol > 0 else np.inf)
    sweep_options = {"nsweeps": mc.max_sweeps} if mc.max_sweeps else {}
    sample.run(symmetry="su2", nstates=count, weights=weights, mo_coeff=mo,
               n_threads=num_workers(), **sweep_options,
               local_solver_kwargs=dict(tol=tol, tol_residual=tol, itermax=100))
    return sample


def fit_ec_probes(mc, probes, nroots, tol):
    """Enrich a CSF or reduced MPS basis at the largest sampled Ritz residual."""
    from .ec import EC

    dmrg = type(mc) is not CASCI

    def solve(mf, mo, *, anchor=False):
        if dmrg:
            return _solve_dmrg(mc, mf, mo, nroots, tol, anchor=anchor)
        sample = CASCI(mf, mc.ncas, mc.nelecas, ms2=mc.ms2,
                       multiplicity=mc.multiplicity, verbose=mc.verbose)
        for name in _DIRECT_SOLVER_SETTING_NAMES:
            setattr(sample, name, getattr(mc, name))
        return sample.run(nstates=nroots, method="csf", mo_coeff=mo)

    if dmrg:
        dimension = _dimension(mc.ncas, mc.nelecas, mc.spin)
        if nroots > dimension:
            raise ValueError("More DMRG roots requested than states in the spin sector")
        reuse = mc.converged and len(mc.states) >= nroots
    else:
        reuse = mc.converged and mc.ci_basis == "csf" and len(mc.ci) >= nroots
    seed_mo = getattr(mc, "_input_mo_coeff", getattr(mc, "mo_coeff", None))
    if mc.mol.spin and seed_mo is None:
        seed_mo = mc.mf.mo_coeff[:, np.argsort(-mc.mf.mo_occ, kind="stable")]
    seed = mc if reuse else solve(mc.mf, seed_mo, anchor=True)
    roots = range(nroots)
    ec = EC(mc.mol).fit([seed], states=roots)
    if not dmrg:
        dimension = ec.basis.shape[0]
    # Alignment stays tied to the seed across refits. Cache only active
    # integrals, never a grid of RHF objects or full-space Hamiltonians.
    integrals = {}
    selected = []
    while True:
        if ec.rank < nroots:
            raise ValueError("EC compression dropped a requested reference root")
        if ec.rank == dimension:
            # All Ritz vectors belong to the complete target spin sector.
            residuals = dict.fromkeys(probes, 0.)
            break
        residuals = {}
        for index, geometry in probes.items():
            if index not in integrals:
                integrals[index] = ec._cas._integrals(geometry)[:2]
            value = float(np.max(ec._cas._residual(*integrals[index], nroots)))
            if not np.isfinite(value):
                raise RuntimeError(f"Nonfinite EC residual at grid index {index}")
            residuals[index] = value
        worst = max(residuals, key=residuals.get)
        if residuals[worst] <= tol:
            break
        if worst in selected:
            raise RuntimeError(f"EC residual at {worst} remains {residuals[worst]:.3g} "
                               f"hartree after training (tolerance {tol:.3g})")
        # Use the same projected orbitals as the target, even when canonical
        # RHF orbitals swap order between geometries.
        ec.add(solve(*ec._cas._rhf(probes[worst])), states=roots)
        selected.append(worst)
    return ec, dict(nroots=nroots, rank=ec.rank, reference_reused=reuse, adaptive=True,
                    full_spin_space=ec.rank == dimension,
                    n_training=1 + len(selected), training_indices=tuple(selected),
                    probe_residuals=residuals, max_residual=max(residuals.values()),
                    tol=tol)


@dataclass(frozen=True)
class _MPSFrame:
    mol: _AOBasisFrame
    mo_coeff: np.ndarray
    ncore: int
    ncas: int
    spin: int
    orbital_order: tuple | None = None
    batch: object = None
    energies: np.ndarray | None = None
    model_id: str | None = None
    coefficients: np.ndarray | None = None

    @property
    def frame(self):
        """Orbital frame for the projected overlap path."""
        return self

    @cached_property
    def states(self):
        """Expose independent single-root MPSs only when requested."""
        from pyqed.mps.nonabelian.spatial_symmetry import mix_reduced_roots

        return tuple(mix_reduced_roots(self.batch, c) for c in np.eye(len(self.batch.root_ids)))

    def overlap(self, other):
        """Contract both open root boundaries with one orbital transform per side."""
        core, active = _active_link(self, other)
        return core * self.batch.overlap(other.batch, s=active, tol=None)


class MPSModel(_Orbitals):
    """SU(2) snapshots with reusable spin-free transition densities and physical links.

    Uses PyQED's Malmqvist/Knecht orbital transformation adaptation,
    doi:10.1021/acs.jctc.6b00889. Finite spatial chains in one spin sector
    only. No bond truncation and no expansion into determinants or CSFs.
    """

    cache_tdm = True
    image_tol = None
    images = None
    image_anchor = None

    def extend_from(self, model):
        self.reference, self.target = model.reference, model.target
        self.snapshots = list(model.snapshots)
        self.image_anchor = model.image_anchor

    def append(self, sample, states, method):
        from .dmrg.overlap import _select_reduced_su2_states
        from pyqed.mps.nonabelian.overlap import transform_orbitals
        if not isinstance(sample, (CASCI, CASCIFrame)) and hasattr(method, "dmrg"):
            validate_ec_template(method)
            nroots = max(states) + 1 if states else (method.nstates or 1)
            sample = _solve_dmrg(method, *self._rhf(sample), nroots, anchor=self.reference is None)
        if not hasattr(sample, "dmrg") or not sample.converged:
            raise ValueError("Expected a converged QCDMRG driver")
        self._check_molecule(sample.mol)
        f = _MPSFrame(_AOBasisFrame.from_molecule(sample.mol), sample.mo_coeff.copy(),
                      sample.ncore, sample.ncas, sample.spin, sample.orbital_order)
        if self.reference is None:
            self.reference = f
        ref = self.reference
        if (f.ncore, f.ncas, f.spin) != (ref.ncore, ref.ncas, ref.spin):
            raise ValueError("Incompatible DMRG active spaces or spin sectors")
        rotation = self._rotation(f)
        if self.image_tol is not None and self.image_anchor is None:
            from .dmrg.transition import _one_body_fields
            h, g, _, _ = self._integrals((sample.mf, f.mo_coeff))
            self.image_anchor = _one_body_fields(h, g)[1:]
        for state in _select_reduced_su2_states(sample, states):
            if state.bc != "finite" or state.L != f.ncas:
                raise ValueError("EC needs a finite reduced MPS in active orbital order")
            if rotation is None:
                state = state.copy()
            else:
                state = transform_orbitals(state, rotation.T, cutoff=0., max_bond=None)
            self.snapshots.append(state)

    def compress(self, tol):
        from .ec import _whiten
        from .dmrg.transition import OperatorImages, generator_images, transition_rdms

        n = self.reference.ncas
        fields = None if self.cache_tdm or self.image_tol is not None else np.empty((0, n, n))
        vectors, images = generator_images(self.snapshots, fields)
        self.metric = vectors.conj() @ vectors.T
        self.basis, singular = _whiten(self.metric, tol)
        if self.cache_tdm:
            self.triangle = np.tril_indices(self.basis.shape[1])
            self.tdm1, self.tdm2 = transition_rdms(vectors, images, self.basis, n)
        else:
            self.tdm1 = self.tdm2 = None
            if self.image_tol is not None:
                self.images = OperatorImages(vectors, images, self.basis, self.image_tol, self.image_anchor)
        return self.basis, singular

    def _hamiltonian(self, h, g, core):
        if self.cache_tdm:
            if g.ndim == 3:
                g = assemble_spatial_eri_from_factors(g)
            return super()._hamiltonian(h, g, core)
        if self.images is not None:
            return self.images.hamiltonian(h, g, core)
        from .dmrg.transition import one_body_hamiltonian
        return one_body_hamiltonian(self.snapshots, self.basis, h, g, core)

    def overlap(self, left, right, method):
        if self.cache_tdm or method != "second_order":
            return super().overlap(left, right, method)
        from .dmrg.transition import one_body_link
        core, active = _active_link(left, right)
        d = active - np.eye(len(active))
        if self.images is not None:
            return core * self.images.link(d)
        return core * one_body_link(self.snapshots, self.basis, d)

    def _mpo(self, h, g):
        from .dmrg.backends.reduced import (build_spatial_reduced_hamiltonian_mpo,
                                             build_su2_normal_complementary_mpo)
        frame = self.reference
        if g.ndim == 3:
            g = assemble_spatial_eri_from_factors(g)
        operator = build_spatial_reduced_hamiltonian_mpo(
            h, g[None, None], n_elec=self.mol.nelec-2*frame.ncore, spin=frame.spin,
            fully_reduced=True, ecore=0., cutoff=0.)
        if operator.moving_environment is None:
            raise RuntimeError("DMRG EC needs the compiled SU(2) integral contraction")
        return build_su2_normal_complementary_mpo(operator.moving_environment,
                                                  fully_reduced=True)

    def __getstate__(self):
        # Checkpoints and scan workers already receive the original snapshots.
        state = vars(self).copy()
        state.pop("root_basis", None)
        return state

    @cached_property
    def root_basis(self):
        """Share the exact direct sum of training tensors across all grid points."""
        from pyqed.mps.nonabelian.spatial_symmetry import sum_reduced_mps, mix_reduced_roots

        return mix_reduced_roots(sum_reduced_mps(self.snapshots), self.basis)

    def _exact_overlap(self, left, right):
        core, active = _active_link(left, right)
        return core * self.root_basis.overlap(self.root_basis, s=active, tol=None)

    def _residual(self, h, g, nroots=None):
        from .dmrg.ritz import ritz_residuals
        return ritz_residuals(self.snapshots, self._mpo(h, g), self.basis, nroots)
