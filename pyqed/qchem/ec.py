"""Variational eigenvector continuation in a transported electronic space."""
from copy import copy
from dataclasses import dataclass, replace
import operator
import pickle
from uuid import uuid4

import numpy as np


def _matrix(value, size, name, *, hermitian=False):
    a = np.asarray(value)
    if a.shape != (size, size) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite {size} by {size} matrix")
    if hermitian:
        if not np.allclose(a, a.conj().T, atol=1e-10, rtol=1e-10):
            raise ValueError(f"{name} must be Hermitian")
        return (a + a.conj().T) / 2
    return a


def _whiten(metric, tol):
    values, vectors = np.linalg.eigh(metric)
    floor = np.finfo(values.dtype).eps * len(values) * values[-1]
    if values[-1] <= 0 or values[0] < -10 * floor:
        raise ValueError("training metric must be positive semidefinite with nonzero rank")
    keep = values > max(floor, tol**2 * values[-1])
    return (vectors[:, keep][:, ::-1] / np.sqrt(values[keep][::-1]),
            np.sqrt(np.maximum(values[::-1], 0)))


@dataclass(frozen=True)
class _Point:
    """Electronic matrix and orbital frame at a single geometry."""
    hamiltonian: np.ndarray
    energies: np.ndarray | None
    coefficients: np.ndarray
    frame: object
    model_id: str

    @property
    def mo_coeff(self):
        return self.frame.mo_coeff


class EC:
    """Molecular eigenvector continuation using a common transported basis.

    Pass a configured CASCI or QCDMRG driver as EC(driver) to train on
    geometries. EC(mol) accepts solved samples. For a separate scanner
    or matrix provider, use EC(mol, method=provider).

    Adapts Frame et al., PRL 121, 032501 (2018), doi:10.1103/PhysRevLett.121.032501,
    and Atalar et al., arXiv:2403.12275. Supports PyQED spin-adapted CASCI
    frames, finite reduced SU(2) QCDMRG snapshots in tracked real orbitals,
    or a method supplying training-space matrix elements. The latter must
    implement metric(samples) and
    hamiltonian(samples, geometry). Physical links require an additional
    overlap(samples, left, right) unless the physical basis is constant.

    QCDMRG training uses fixed-orbital, state-averaged sweeps, complementary
    operators (doi:10.1063/1.1449459) and adapted biorthogonal MPS links
    (doi:10.1021/acs.jctc.6b00889). The untruncated residual and orbital
    transforms can grow beyond the training bond dimension. By default both molecular
    paths cache spin-free one- and two-body transition densities in the
    orthonormal EC basis at fit time. MPS training uses an exact reduced
    QR sweep over spin-free excitation images, adapting the unitary-group
    generators of Dobrautz et al., doi:10.1063/1.5108908. Storage scales
    as rank squared times the fourth power of the active orbital count.
    For reduced MPSs, cache_tdm=False instead applies weighted one-body
    MPOs per target and link. This adaptation uses the same generator
    algebra and consumes real RI factors or signed factors of dense
    spatial integrals. Set image_tol to cache the one-body images instead.
    It bounds the relative Frobenius error outside the EC span, including
    single-precision storage when the measured rounding error fits that budget.
    The discarded contribution to H is held at its first training value.
    Observable errors have no corresponding bound. Analytic Hamiltonian derivatives
    require the default cached density tables.

    For CASCI and QCDMRG, the first sample fixes the orbital convention. By default
    active orbitals are polar aligned in atom-following Löwdin coordinates
    (align="lowdin"). With align="physical", maximize overlap with
    the first sample via the cross-geometry AO metric, adapting Schönemann's
    Procrustes rotation (doi:10.1007/BF02289451). This rotates the same
    projected active space and does not biorthogonalize the states.
    Use align=False only for already tracked orbitals. With coordinates as
    targets both molecular adapters use reference-projected RHF or ROHF,
    keeping all singly occupied orbitals active. For automatic ROHF DMRG
    training, spin is twice the target spin and must match mol.spin. Alternatively
    pass (mf, orbitals) directly. With link_method="auto", nearest-neighbor
    links use a second-order expansion for both CSFs and reduced MPSs.
    Custom providers use their regular overlap. Set link_method="exact"
    to disable the expansion.
    The reduced space approximates the selected
    CAS, with no guarantee for unsampled geometries. No orbital optimization,
    state tracking, force calculation or nuclear dynamics is performed here.
    See docs/eigenvector_continuation.md for conventions and restrictions.
    """

    def __init__(self, mol, method=None, *, align="lowdin", link_method="auto",
                 cache_tdm=None, image_tol=None):
        from .mcscf.casci import CASCI

        if isinstance(mol, CASCI):  # QCDMRG also derives from CASCI.
            if method is not None:
                raise TypeError("Pass the electronic driver once, without method=")
            mol, method = mol.mol, mol
        if image_tol is not None and not 0 <= image_tol < 1:
            raise ValueError("image_tol must lie in [0, 1)")
        if cache_tdm is None:
            cache_tdm = image_tol is None
        if not isinstance(cache_tdm, bool):
            raise TypeError("cache_tdm must be a boolean")
        if cache_tdm and image_tol is not None:
            raise ValueError("Choose either cache_tdm=True or image_tol")
        if align not in (True, False, "lowdin", "physical"):
            raise ValueError("align must be True, False, 'lowdin' or 'physical'")
        if align == "physical" and callable(getattr(method, "metric", None)):
            raise ValueError("Physical orbital alignment requires CASCI or QCDMRG samples")
        if link_method not in ("auto", "exact", "second_order"):
            raise ValueError("link_method must be 'auto', 'exact' or 'second_order'")
        self.mol = mol
        self.method = method
        self.align = "lowdin" if align is True else align
        self.cache_tdm = cache_tdm
        self.image_tol = image_tol
        self._link_method = link_method
        self.state_indices = None
        self._model_id = None

    @classmethod
    def from_sao(cls, samples, build, *, rhf_reference=None, step=.01, tol=1.e-7):
        """Transport real CAS snapshots in symmetrically orthogonalized AOs.

        Adapts Rath and Booth, Nat. Commun. (2025), doi:10.1038/s41467-025-57134-9,
        with spin-adapted pair transformations following Malmqvist (1986),
        doi:10.1002/qua.560300404. Each sample keeps its own core and active
        orbitals. Supply full spin-sector CASCI frames with matching AO order,
        and a callable build(q) returning a molecule with RI integrals only.
        By default no target SCF is needed. For RHF transport, pass the
        reference geometry as rhf_reference and (geometry, frame) pairs as
        samples. This variant aligns the closed-shell RHF occupied and
        virtual projectors by polar rotation (Schonemann, 1966,
        doi:10.1007/BF02289451) in the SAO frame. Every new target requires
        a converged RHF. The training orbitals retain their residual relaxation.
        Operator and physical overlap derivatives use central
        differences with the given coordinate step before analytic Ritz response.
        Requires nonsingular core and active pair maps. Refit to add samples.
        """
        from ._ec_sao import SAOCAS

        if not callable(build):
            raise TypeError("Provide a callable that builds target RI integrals")
        provider = SAOCAS(samples, build, step, rhf_reference=rhf_reference)
        return cls(None, provider).fit(range(len(provider.pairs["gram"])), tol=tol)

    def with_sao(self, *, bend_samples=None, valence_samples=None, exchange=False):
        """Return a fitted molecular EC copy with SCF-free coordinate targets.

        Adapts Rath and Booth (2025), doi:10.1038/s41467-025-57134-9.
        All CSF or SU(2) MPS snapshots share one inactive and active frame.
        Freeze its first-sample coefficients in symmetrically orthogonalized
        AOs. Optionally pass triatomic bend_samples (converged drivers or
        (molecule, MO) pairs, one per angle) to spline the separately polar-
        aligned core and active columns and reorthogonalize them jointly.
        Alternatively pass valence_samples on a product grid of both lengths
        and the angle for tensor-product splines of the same aligned columns.
        This local interpolation is an adaptation with no convergence bound.
        For equivalent ends, exchange=True completes the grid by reflecting
        AO shells and reference orbital labels. Supply the x-bisector frame
        and one representative per pair, including the diagonal. The trained
        EC span must itself respect exchange. Links retain moving AO overlaps.
        No analytic derivatives. See docs/eigenvector_continuation.md.
        """
        self._check()
        if bend_samples is not None and valence_samples is not None:
            raise ValueError("Choose bend_samples or valence_samples")
        if exchange and valence_samples is None:
            raise ValueError("Exchange requires valence_samples")
        if self._cas is None or self.align != "lowdin":
            raise ValueError("Shared SAO transport requires a Löwdin-aligned molecular EC")
        model = copy(self)
        model._cas = copy(self._cas)
        model._cas.set_sao(bend_samples, valence_samples, exchange)
        model._model_id = uuid4().hex
        return model

    def fit(self, samples, states=None, tol=1e-7):
        """Train from wavefunctions, scanner inputs or one opaque record per vector.

        Explicit states also set the default Ritz indices for LDR and mps().
        Adding snapshots leaves that selection unchanged.

        tol is relative to the largest singular value of the snapshot matrix.
        For matrix providers it is subject to the precision of the Gram matrix.

        """
        return self._fit(samples, states, tol, append=False)

    def add(self, sample, states=None):
        """Append a sample, refit from retained training data and invalidate old points."""
        self._check()
        return self._fit([sample], states, self.tol, append=True)

    def _fit(self, samples, states, tol, append):
        if not 0 <= tol < 1:
            raise ValueError("tol must lie in [0, 1)")
        samples = tuple(samples)
        if not samples:
            raise ValueError("empty EC training set")
        if states is not None:
            states = tuple(map(operator.index, states))
            if not states or min(states) < 0 or len(set(states)) != len(states):
                raise ValueError("states must be distinct nonnegative root indices")

        provider = callable(getattr(self.method, "metric", None))
        mps = hasattr(samples[0], "dmrg") or hasattr(self.method, "dmrg")
        if not self.cache_tdm and (provider or not mps):
            raise ValueError("Disabling the TDM cache requires reduced SU(2) MPS samples")
        if provider:
            if states is not None:
                raise ValueError("Supply one record per state for a matrix provider")
            records = self._records + samples if append else samples
            metric = _matrix(self.method.metric(records), len(records), "metric", hermitian=True)
            basis, singular = _whiten(metric, tol)
            cas = None
        else:
            from ._ec_molecular import CSFModel, MPSModel
            adapter = MPSModel if mps else CSFModel
            cas = adapter(self.mol, self.align)
            if mps:
                cas.cache_tdm = self.cache_tdm
                cas.image_tol = self.image_tol
            if append:
                if type(self._cas) is not adapter:
                    raise TypeError("Cannot mix EC sample representations")
                cas.extend_from(self._cas)
                cas.sao = self._cas.sao
            for sample in samples:
                cas.append(sample, states, self.method)
            basis, singular = cas.compress(tol)
            records = None

        if self._link_method == "second_order" and cas is None:
            raise ValueError("Second-order links require molecular transition densities or MPSs")
        if not append:
            self.state_indices = states
        self._cas, self._records = cas, records
        self._metric = metric if cas is None else None
        self.basis, self.singular_values = basis, singular
        self.rank, self.tol = basis.shape[1], tol
        self._model_id = uuid4().hex
        return self

    def _check(self, *points):
        if self._model_id is None:
            raise RuntimeError("Call fit before using EC")
        if any(p.model_id != self._model_id for p in points):
            raise ValueError("EC points belong to another model or an earlier fit")

    @property
    def metric(self):
        """Training Gram matrix in coefficient space, before whitening."""
        self._check()
        if self._cas is not None:
            return self._cas.metric
        return self._metric.copy()

    @property
    def image_rank(self):
        """Retained dimension outside the EC span, or None without an image cache."""
        self._check()
        return getattr(getattr(self._cas, "images", None), "rank", None)

    @property
    def tdm1(self):
        """Packed spin-free one-body transition densities, or None without caching."""
        self._check()
        return self._cas.tdm1

    @property
    def tdm2(self):
        """Packed unscaled two-body transition densities, or None without caching."""
        self._check()
        return self._cas.tdm2

    def _project(self, a, name, *, hermitian=False):
        a = _matrix(a, self.basis.shape[0], name, hermitian=hermitian)
        return self.basis.conj().T @ a @ self.basis

    def _evaluate(self, geometry):
        self._check()
        if self._cas is not None:
            return self._cas.evaluate(geometry)
        h = self.method.hamiltonian(self._records, geometry)
        return self._project(h, "Hamiltonian", hermitian=True), geometry

    def hamiltonian(self, geometry):
        """Total electronic matrix in the orthonormal EC frame, without diagonalizing."""
        return self._evaluate(geometry)[0]

    def point(self, geometry, *, diagonalize=True):
        """Evaluate once for both matrix and link data.

        The default returns eigenvectors in columns, in ascending energy order.
        With diagonalize=False the columns are the EC unit vectors and
        energies is None. In both cases hamiltonian is in the moving EC frame.
        """
        h, frame = self._evaluate(geometry)
        e, c = np.linalg.eigh(h) if diagonalize else (None, np.eye(self.rank))
        return _Point(h, e, c, frame, self._model_id)

    @property
    def is_mps(self):
        """Whether the fitted snapshots are reduced SU(2) matrix product states."""
        from ._ec_molecular import MPSModel
        self._check()
        return isinstance(self._cas, MPSModel)

    def mps(self, geometry, states=None):
        """Return explicit reduced SU(2) Ritz states, energies and target orbitals.

        Accept a geometry or a diagonalized point from this fit. The frame's
        states default to the fit selection, or all Ritz roots if omitted
        during fitting. Direct sums retain the
        snapshot bonds without compression. Frame.overlap(other) uses the
        same orbital transformation as exact EC overlaps (Knecht et al.,
        doi:10.1021/acs.jctc.6b00889, adapted to PyQED reduced tensors).
        """
        if not self.is_mps:
            raise TypeError("Explicit MPS states require a reduced SU(2) DMRG fit")
        point = geometry if isinstance(geometry, _Point) else self.point(geometry)
        return self.overlap_frame(point, states)

    def overlap_frame(self, point, states=None):
        """Prepare selected Ritz roots once for all edges incident on this point.

        DMRG stores explicit reduced states in one MPS with an open root
        boundary. Each exact edge transforms this batch once per endpoint
        without bond truncation (adapted from Knecht et al., JCTC 12,
        5881, 2016, doi:10.1021/acs.jctc.6b00889). Access frame.states for
        individual copies. Other models retain only the selected columns
        for the overlap rotation. Root order is preserved.
        """
        self._check(point)
        if point.energies is None:
            raise ValueError("Root selection requires a diagonalized point")
        if states is None:
            states = self.state_indices
        nroots = len(point.energies)
        ids = list(range(nroots) if states is None else map(operator.index, states))
        if not ids or min(ids) < 0 or max(ids) >= nroots or len(set(ids)) != len(ids):
            raise ValueError("states must be distinct root indices within the EC rank")
        coefficients = point.coefficients[:, ids]
        energies = point.energies[ids]
        if not self.is_mps:
            return replace(point, coefficients=coefficients, energies=energies)

        from pyqed.mps.nonabelian.spatial_symmetry import mix_reduced_roots
        batch = mix_reduced_roots(self._cas.root_basis, coefficients)
        return replace(point.frame, batch=batch, energies=energies,
                       coefficients=coefficients, model_id=self._model_id)

    @property
    def grid_link_method(self):
        """Effective neighbor method after preparing selected overlap frames."""
        return "exact" if self.is_mps else self.link_method

    def transition_dipole(self, point, bra_id, ket_id=0):
        """Return <bra|-r|ket> in atomic units for distinct molecular Ritz roots.

        Indices refer to the supplied point or selected overlap frame. Use
        its actual AO basis and Ritz coefficients to preserve the phase.
        Closed-core and nuclear terms vanish between orthogonal roots.
        """
        self._check(point)
        if self._cas is None or point.energies is None:
            raise ValueError("Transition dipoles require a diagonalized molecular EC point")
        i, j = operator.index(bra_id), operator.index(ket_id)
        if i == j or min(i, j) < 0 or max(i, j) >= len(point.energies):
            raise ValueError("Choose two distinct roots of the supplied point")
        frame = point.frame
        # Reuse the target basis without rebuilding integrals or running SCF.
        mol = copy(self.mol)
        mol._bas, mol._bas_cart, mol._ao_cart2sph = (
            frame.mol._bas, frame.mol._bas_cart, frame.mol._ao_cart2sph)
        active = frame.mo_coeff[:, frame.ncore:frame.ncore + frame.ncas]
        fields = -active.conj().T @ mol.position_integral() @ active
        bra, ket = point.coefficients[:, i], point.coefficients[:, j]
        if self.tdm1 is None:
            from .dmrg.transition import generator_images

            vectors, images = generator_images(self._cas.snapshots, fields)
            left = (self.basis @ bra) @ vectors
            right = np.einsum("i,ikx->kx", self.basis @ ket, images)
            return left.conj() @ right
        row, col = self._cas.triangle
        lower = np.einsum("kpq,xpq->kx", self.tdm1, fields, optimize=True)
        off = row != col
        return ((bra[row].conj() * ket[col]) @ lower
                + (bra[col[off]].conj() * ket[row[off]]) @ lower[off].conj())

    def _subspace_overlap(self, left, right, *, method):
        """Overlap of the moving EC frames before either point's Ritz rotation."""
        if self._cas is not None:
            return self._cas.overlap(left.frame, right.frame, method)
        if method != "exact":
            raise ValueError("Matrix providers supply their own overlap routine")
        if getattr(self.method, "fixed_basis", False):
            return np.eye(self.rank)
        if not callable(getattr(self.method, "overlap", None)):
            raise NotImplementedError("Physical links require overlap or explicit fixed_basis=True")
        return self._project(self.method.overlap(self._records, left.frame, right.frame), "overlap")

    def overlap(self, left, right, *, method="exact"):
        """Physical overlap in the representation chosen for each point.

        A point made with diagonalize=False uses the moving EC basis.
        A diagonalized point uses the local Ritz states. Both include orbital
        motion. For CSFs, exact uses PyQED's orbital transformation. The optional
        'second_order' truncates active minors at second order about identity,
        following Plasser et al., doi:10.1021/acs.jctc.5b01148. Use only for
        short links after checking against exact overlaps.

        Use method="link" only for adjacent points. Two explicit MPS frames
        use exact contractions by default, including on adjacent edges.
        Mixed pairs and second-order requests use the saved Ritz columns.
        """
        self._check(left, right)
        explicit = hasattr(left, "batch") and hasattr(right, "batch")
        if method == "link":
            method = self.grid_link_method if explicit else self.link_method
        if explicit and method == "exact":
            return left.overlap(right)
        link = self._subspace_overlap(left, right, method=method)
        return left.coefficients.conj().T @ link @ right.coefficients

    @property
    def supports_hamiltonian_derivatives(self):
        """Whether projected-RHF or training-matrix derivatives are available."""
        self._check()
        if self._cas is None:
            if callable(getattr(self.method, "projected_derivatives", None)):
                return True
            return (callable(getattr(self.method, "hamiltonian_derivatives", None))
                    and (getattr(self.method, "fixed_basis", False)
                         or callable(getattr(self.method, "overlap_derivatives", None))))
        return (self._cas.sao is None and not self.mol.spin and self._cas.tdm2 is not None
                and not np.iscomplexobj(self._cas.tdm2))

    def hamiltonian_derivatives(self, geometry, modes, state_ids, *, gauge="pt"):
        """Return the anchor point, F and G with mode indices first, in atomic units.

        The only supported gauge, "pt", uses local parallel transport by
        polar alignment of the selected states to the anchor. F and G are
        the first and second derivatives of that Hamiltonian block.

        Adapts Frame et al. (doi:10.1103/PhysRevLett.121.032501), RHF and
        projected eigenvector response (doi:10.1002/9781119019572), orbital
        projection (doi:10.1021/acs.jctc.7b00128) and polar alignment
        (doi:10.1007/BF02289451). Differentiate the fixed trained EC space
        with moving orbitals, including the cross-AO overlap. Use Cartesian
        geometry in bohr or a molecule and constant displacement directions
        in bohr per coordinate unit. Requires an isolated group of Ritz roots.
        No training-vector response or states outside the EC basis are included.

        Matrix providers supply hamiltonian_derivatives(samples, geometry, modes)
        in the original training basis, including all cross-sample elements.
        For moving bases, overlap_derivatives with the same signature differentiates
        the ket of the physical anchor-to-target overlap. Each returns first and
        second tensors of shapes (d,m,m) and (d,d,m,m), for d modes and m samples.
        A joint projected_derivatives callback may return both pairs together.
        EC.from_sao uses this protocol with sampled operator derivatives.
        The training metric is constant. Local root-block F,G alone are insufficient.
        """
        from ._ec_response import ECResponse, matrix_response

        if gauge != "pt":
            raise ValueError("EC Hamiltonian derivatives require gauge='pt'")
        if not self.supports_hamiltonian_derivatives:
            raise NotImplementedError("Supply real molecular densities or Hamiltonian and moving-frame overlap derivatives")
        states = list(map(operator.index, state_ids))
        if not states or len(set(states)) != len(states) or min(states) < 0 or max(states) >= self.rank:
            raise ValueError("Select distinct roots of the fitted EC model")
        if self._cas is None:
            point = self.point(geometry)
            f, g = matrix_response(self, point, modes, states)
            return point, f, g
        mf, mo = self._cas._rhf(geometry)
        point = self.point((mf, mo))
        f, g = ECResponse(self._cas, mf, point, states).derivatives(modes)
        return point, f, g

    @property
    def supports_aligned_derivatives(self):
        return self.supports_hamiltonian_derivatives

    def aligned_derivatives(self, geometry, modes, state_ids):
        """Evaluate the locally parallel-transported block for aligned LDR cuts."""
        return self.hamiltonian_derivatives(geometry, modes, state_ids, gauge="pt")

    def aligned_hamiltonian(self, reference, geometry, state_ids):
        """Return the displaced matrix in a fixed local frame, roots and singular values.

        Adapt Schönemann's orthogonal Procrustes alignment (1966),
        doi:10.1007/BF02289451, using exact physical EC overlaps. Select the
        displaced roots with largest total projection onto the reference
        subspace. Requires a smooth isolated group throughout the cut.
        """
        from pyqed.ldr.overlap import _aligned_block

        self._check(reference)
        ids = tuple(map(operator.index, state_ids))
        if (reference.energies is None or not ids or len(set(ids)) != len(ids)
                or min(ids) < 0 or max(ids) >= self.rank):
            raise ValueError("Select distinct roots of a diagonalized EC reference")
        other = self.point(geometry)
        overlap = self.overlap(reference, other)[list(ids)]
        weights = np.sum(abs(overlap)**2, axis=0)
        roots = np.sort(np.argsort(-weights, kind="stable")[:len(ids)])
        matrix, spectrum = _aligned_block(other.energies[roots], overlap[:, roots])
        return matrix, roots, spectrum

    @property
    def link_method(self):
        """Effective nearest-neighbor overlap method for the fitted model."""
        self._check()
        if self._link_method == "auto":
            return "second_order" if self._cas is not None else "exact"
        return self._link_method

    def link(self, left, right, *, method=None):
        """Overlap for a known nearest-neighbor edge, in the points' frames.

        Shorthand for overlap(left, right, method="link"). Projected
        molecular points default to second order. Explicit MPS pairs
        retain exact contractions. Use overlap() for general pairs.
        """
        return self.overlap(left, right, method="link" if method is None else method)

    def residual(self, geometry):
        """Return one absolute Ritz residual norm per state, in energy units.

        CSFs use a spin-sector action. SU(2) MPSs use a common untruncated
        QR for the states and their Hamiltonian images. Matrix providers
        must supply matrix elements of the full squared Hamiltonian.
        """
        self._check()
        if self._cas is not None:
            return self._cas.residual(geometry)
        if not callable(getattr(self.method, "hamiltonian_squared", None)):
            raise NotImplementedError("Residuals require matrix elements of H squared")
        p = self.point(geometry)
        h2 = self._project(self.method.hamiltonian_squared(self._records, geometry),
                           "H squared", hermitian=True)
        second = np.diag(p.coefficients.conj().T @ h2 @ p.coefficients).real
        variance = second - p.energies**2
        if np.any(variance < -1e-10 * np.maximum(1., abs(second))):
            raise ValueError("Inconsistent Hamiltonian and H squared matrices")
        return np.sqrt(np.maximum(variance, 0))

    def save(self, filename):
        """Save a fitted Python checkpoint. Matrix providers must be pickleable."""
        self._check()
        model = copy(self)
        if self._cas is not None:
            model.method = None
            # The fitted model needs atom identities and AO settings, not the
            # scanner or the reference geometry's cached two-electron integrals.
            model.mol = self._cas._molecule(self.mol)
            model._cas = copy(self._cas)
            model._cas.mol = model.mol
        with open(filename, "wb") as stream:
            pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, filename):
        """Restore a trusted local EC checkpoint. Never load untrusted pickle files."""
        with open(filename, "rb") as stream:
            model = pickle.load(stream)
        if not isinstance(model, cls):
            raise ValueError("Expected an EC checkpoint")
        return model
