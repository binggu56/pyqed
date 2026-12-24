import sys
from pathlib import Path

import numpy as np


class _ToyElectronicDriver:
    nstates = 2

    def as_scanner(self, nstates=None):
        if nstates is not None and int(nstates) != self.nstates:
            raise ValueError("wrong nstates")
        return self

    def __call__(self, xyz):
        q = float(np.asarray(xyz)[0, 0])
        return {
            "energies": np.array([q, q + 0.5]),
            "object": f"mc-{q:g}",
        }


def _prefer_source_package():
    root = Path(__file__).resolve().parents[1]
    outer_init = (root / "__init__.py").resolve()
    loaded = sys.modules.get("pyqed")
    loaded_file_raw = getattr(loaded, "__file__", "") or ""
    loaded_file = Path(loaded_file_raw).resolve() if loaded_file_raw else None
    if loaded_file == outer_init:
        del sys.modules["pyqed"]
    sys.path.insert(0, str(root))


def test_rovibronic_modules_import():
    _prefer_source_package()
    from pyqed.namd import Triatomic
    from pyqed.namd.triatomic import Triatomic as DirectTriatomic

    assert Triatomic is DirectTriatomic


def test_triatomic_normalizes_uam1_meci_aliases():
    _prefer_source_package()
    from pyqed.namd.triatomic import (
        _normalize_kinetic_action,
        _normalize_rovibronic_kinetic_method,
        _normalize_triatomic_electronic_method,
    )

    assert _normalize_triatomic_electronic_method("UAM1/MECI") == "uam1-meci"
    assert _normalize_triatomic_electronic_method("uhf_am1/meci") == "uam1-meci"
    assert _normalize_rovibronic_kinetic_method("numba") == "compiled"
    assert _normalize_rovibronic_kinetic_method("bsr") == "sparse"
    assert _normalize_rovibronic_kinetic_method("fused") == "python"
    assert _normalize_kinetic_action("linear_operator") == "matrix-free"


def test_triatomic_scan_worker_accepts_uam1_meci():
    _prefer_source_package()
    from pyqed.namd.triatomic import _triatomic_scan_point_worker

    xyz = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.2, 0.0, 0.0],
            [-0.6, 1.0392304845, 0.0],
        ]
    )
    task = (
        (0, 0, 0),
        xyz,
        ("N", "O", "O"),
        "sto-3g",
        0,
        1,
        "Angstrom",
        3,
        None,
        3,
        "uam1/meci",
        {"scf_tol": 1.0e-7, "max_cycle": 100, "damping": 0.35, "verbose": 0},
    )

    idx, energies, mc = _triatomic_scan_point_worker(task)

    assert idx == (0, 0, 0)
    assert energies.shape == (3,)
    assert mc.determinants.shape == (9, 2, 12)


def test_curvilinear_ldr_identity_overlap_propagates():
    _prefer_source_package()
    from pyqed.ldr.curvilinear_2d import LDR2_Curvilinear

    mol = LDR2_Curvilinear([1.008, 1.008, 1.008], theta=1.8, nstates=2)
    mol.set_dvr([[1.0, 2.0], [1.0, 2.0]], [3, 3])
    mol.apes = np.zeros((*mol.nx, mol.nstates))

    psi0 = np.zeros((*mol.nx, mol.nstates), dtype=complex)
    psi0[1, 1, 0] = 1.0 / np.sqrt(mol.dv)

    result = mol.run(psi0, dt=0.01, nt=1, nout=1)

    assert len(result["psilist"]) == 2
    np.testing.assert_allclose(mol.norm(result["psilist"][-1]), 1.0, atol=1e-12)


def test_triatomic_fixed_j_rovibronic_propagates():
    _prefer_source_package()
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(atom, nstates=1, charge=1, spin=0, unit="bohr", J=1)
    mol.set_dvr(domains=[[1.0, 1.4], [1.0, 1.4], [1.1, 1.5]], npts=[2, 2, 2])
    mol.apes = np.zeros((*mol.nx, mol.nstates))

    psi0 = np.zeros((*mol.nx, mol.nrot, mol.nstates), dtype=complex)
    psi0[0, 0, 0, 0, 0] = 1.0

    result = mol.run(psi0, dt=1e-4, nt=1, nout=1)

    assert mol.nrot == 9
    assert result["psilist"][-1].shape == (*mol.nx, mol.nrot, mol.nstates)
    np.testing.assert_allclose(mol.H, mol.H.conj().T, atol=1e-10)
    np.testing.assert_allclose(mol.norm(result["psilist"][-1]), 1.0, atol=1e-10)


def test_triatomic_default_dvr_uses_podvr_podvr_legendre():
    _prefer_source_package()
    from pyqed.dvr.dvr_1d import LegendreDVR, PODVR
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(atom, nstates=1, charge=1, spin=0, unit="bohr")
    mol.set_dvr(domains=[[1.0, 2.0], [1.0, 2.0], [0.8, 2.4]], npts=[4, 4, 4])

    assert isinstance(mol.dvrs[0], PODVR)
    assert isinstance(mol.dvrs[1], PODVR)
    assert isinstance(mol.dvrs[2], LegendreDVR)
    assert mol.dvr_type == ["podvr", "podvr", "legendre"]


def test_triatomic_fedvr_dvr_type_uses_fedvr():
    _prefer_source_package()
    from pyqed.dvr.dvr_1d import FEDVR, LegendreDVR
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(atom, nstates=1, charge=1, spin=0, unit="bohr")
    mol.set_dvr(
        domains=[[1.0, 2.0], [1.0, 2.0], [0.8, 2.4]],
        npts=[2, 2, 3],
        dvr_type=["fedvr", "fedvr", "legendre"],
        dvr_params=[
            {"n_lobatto": 4},
            {"n_lobatto": 4},
            {},
        ],
    )

    assert isinstance(mol.dvrs[0], FEDVR)
    assert isinstance(mol.dvrs[1], FEDVR)
    assert isinstance(mol.dvrs[2], LegendreDVR)
    assert mol.nx == [5, 5, 3]


def test_triatomic_quadrature_normalized_conversion():
    _prefer_source_package()
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(atom, nstates=1, charge=1, spin=0, unit="bohr")
    mol.set_dvr(domains=[[1.0, 2.0], [1.0, 2.0], [0.8, 2.4]], npts=[4, 4, 4])

    psi_values = np.ones((*mol.nx, mol.nstates), dtype=complex)
    coeffs = mol.to_quadrature_normalized(psi_values)

    np.testing.assert_allclose(mol.from_quadrature_normalized(coeffs), psi_values)
    np.testing.assert_allclose(mol.norm(coeffs) ** 2, np.sum(mol.grid_weights))


def test_triatomic_generic_a_bc_jacobi_coordinates():
    _prefer_source_package()
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["C", (1.0, 0.0, 0.0)],
        ["O", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(
        atom,
        nstates=1,
        charge=1,
        spin=0,
        unit="bohr",
        coordinates="jacobi",
        jacobi_atoms=(2, 0, 1),
    )

    r, R, gamma = 1.4, 2.1, 1.0
    xyz = mol.internal_to_xyz(r, R, gamma)

    masses = mol.mass
    m_b, m_c = [masses[i] for i in (0, 1)]
    expected = np.zeros((3, 3), dtype=float)
    expected[2] = np.array([R * np.cos(gamma), R * np.sin(gamma), 0.0])
    expected[0] = np.array([-m_c / (m_b + m_c) * r, 0.0, 0.0])
    expected[1] = np.array([m_b / (m_b + m_c) * r, 0.0, 0.0])

    np.testing.assert_allclose(xyz, expected)

    r1, r2, theta = 1.8, 1.3, 0.9
    jacobi = mol.valence_to_jacobi(r1, r2, theta)
    bc_axis = np.array([np.cos(theta), np.sin(theta), 0.0], dtype=float)
    bc_com = m_c / (m_b + m_c) * r2 * bc_axis
    rvec = np.array([r1, 0.0, 0.0], dtype=float) - bc_com
    expected_gamma = float(np.arccos(np.dot(bc_axis, rvec) / np.linalg.norm(rvec)))

    np.testing.assert_allclose(jacobi[0], r2)
    np.testing.assert_allclose(jacobi[1], np.linalg.norm(rvec))
    np.testing.assert_allclose(jacobi[2], expected_gamma)


def test_triatomic_linked_product_overlap_1d():
    _prefer_source_package()
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(atom, nstates=1, charge=1, spin=0, unit="bohr")
    mol.ndim = 1
    mol.nx = [3]

    links = {
        (0, (0,)): np.array([[0.9]]),
        (0, (1,)): np.array([[0.8]]),
    }

    A = mol._build_linked_overlap_from_links(links, nstates=1)

    np.testing.assert_allclose(A[1, 0, 1, 0], 1.0)
    np.testing.assert_allclose(A[0, 0, 2, 0], 0.72)
    np.testing.assert_allclose(A[2, 0, 0, 0], 0.72)


def test_triatomic_linked_product_overlap_multistate_path():
    _prefer_source_package()
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(atom, nstates=2, charge=1, spin=0, unit="bohr")
    mol.ndim = 2
    mol.nx = [2, 2]

    lx = np.array([[0.9, 0.1], [-0.1, 0.9]])
    ly = np.array([[0.8, 0.2], [-0.2, 0.8]])
    links = {
        (0, (0, 0)): lx,
        (0, (0, 1)): lx,
        (1, (0, 0)): ly,
        (1, (1, 0)): ly,
    }

    A = mol._build_linked_overlap_from_links(links, nstates=2)

    np.testing.assert_allclose(A[0, 1, :, 0, 1, :], np.eye(2))
    np.testing.assert_allclose(A[0, 0, :, 1, 1, :], lx @ ly)
    np.testing.assert_allclose(A[1, 1, :, 0, 0, :], (lx @ ly).conj().T)


def test_triatomic_overlap_link_pack_roundtrip():
    _prefer_source_package()
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(atom, nstates=2, charge=1, spin=0, unit="bohr")
    links = {
        (0, (0, 0)): np.array([[1.0, 0.1], [-0.1, 1.0]], dtype=complex),
        (1, (0, 0)): np.array([[0.9, 0.2], [-0.2, 0.9]], dtype=complex),
    }

    axes, indices, data = mol._pack_overlap_links(links)
    restored = mol._unpack_overlap_links(axes, indices, data)

    assert restored.keys() == links.keys()
    for key in links:
        np.testing.assert_allclose(restored[key], links[key])


def test_triatomic_link_only_kinetic_matches_dense_linked_overlap():
    _prefer_source_package()
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(atom, nstates=2, charge=1, spin=0, unit="bohr")
    mol.ndim = 1
    mol.nx = [3]

    links = {
        (0, (0,)): np.array([[0.9, 0.1], [-0.1, 0.9]], dtype=complex),
        (0, (1,)): np.array([[0.8, 0.2], [-0.2, 0.8]], dtype=complex),
    }
    T = np.array(
        [
            [1.0, 0.2, -0.05],
            [0.2, 1.1, 0.3],
            [-0.05, 0.3, 0.7],
        ],
        dtype=complex,
    )

    mol.overlap_matrix = mol._build_linked_overlap_from_links(links, nstates=2)
    dense = mol._build_flat_kinetic_matrix(T)

    mol.overlap_matrix = None
    mol.overlap_links = links
    link_only = mol._build_flat_kinetic_matrix(T)

    np.testing.assert_allclose(link_only, dense)


def test_triatomic_product_term_keo_matches_dense_buildK():
    _prefer_source_package()
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(
        atom,
        nstates=2,
        charge=1,
        spin=0,
        unit="bohr",
        dvr_type=["sine", "sine", "legendre"],
    )
    mol.set_dvr(
        domains=[[1.2, 1.8], [1.25, 1.75], [0.9, 1.3]],
        npts=[3, 4, 3],
        dvr_type=["sine", "sine", "legendre"],
    )

    dense = mol.buildK(sparse=False)
    dense_sym = 0.5 * (dense + dense.conj().T)
    product_dense = mol.buildK_from_product_terms(sparse=False)
    product_dense_sym = mol.buildK_from_product_terms(sparse=False, symmetrize=True)
    product_sparse = mol.buildK_from_product_terms(sparse=True).toarray()
    from pyqed.mps.mps import _mpo_to_dense_operator

    product_mpo_dense = _mpo_to_dense_operator(mol.buildK_product_mpo())
    product_mpo_sym_dense = _mpo_to_dense_operator(
        mol.buildK_product_mpo(symmetrize=True)
    )
    rng = np.random.default_rng(7)
    psi = rng.normal(size=(*mol.nx, 2)) + 1j * rng.normal(size=(*mol.nx, 2))
    dense_action = (dense @ psi.reshape(np.prod(mol.nx), 2)).reshape(*mol.nx, 2)
    dense_sym_action = (dense_sym @ psi.reshape(np.prod(mol.nx), 2)).reshape(*mol.nx, 2)
    product_action = mol.applyK_product_terms(psi)
    product_sym_action = mol.applyK_product_terms(psi, symmetrize=True)
    sparse_product_action = mol.applyK_product_terms(psi, sparse=True)
    identity_ldr_action = mol.applyK_product_terms_ldr(psi)
    ng = int(np.prod(mol.nx))
    grid_distance = np.abs(np.subtract.outer(np.arange(ng), np.arange(ng)))
    scalar_overlap = np.exp(-0.2 * grid_distance)
    mol.overlap_matrix = np.einsum(
        "ij,ab->iajb",
        scalar_overlap,
        np.eye(mol.nstates),
    ).reshape(*mol.nx, mol.nstates, *mol.nx, mol.nstates)
    dense_ldr = mol._build_flat_kinetic_matrix(dense_sym)
    product_ldr_action = mol.applyK_product_terms_ldr(psi)
    links = {}
    for axis, n in enumerate(mol.nx):
        for idx in np.ndindex(*mol.nx):
            if idx[axis] >= n - 1:
                continue
            raw = 0.03 * (
                rng.normal(size=(mol.nstates, mol.nstates))
                + 1j * rng.normal(size=(mol.nstates, mol.nstates))
            )
            links[(axis, idx)] = np.eye(mol.nstates, dtype=complex) + raw
    mol.overlap_matrix = None
    mol.overlap_links = links
    dense_linked_ldr = mol._build_flat_kinetic_matrix(dense_sym)
    product_linked_ldr_action = mol.applyK_product_terms_ldr(psi)
    product_linked_op = mol.build_product_term_ldr_kinetic_operator()

    assert len(mol.buildK_product_terms()) == 15
    np.testing.assert_allclose(product_dense, dense, atol=1.0e-12)
    np.testing.assert_allclose(product_dense_sym, dense_sym, atol=1.0e-12)
    np.testing.assert_allclose(product_sparse, dense, atol=1.0e-12)
    np.testing.assert_allclose(product_mpo_dense, product_dense, atol=1.0e-12)
    np.testing.assert_allclose(
        product_mpo_sym_dense,
        product_dense_sym,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(product_action, dense_action, atol=1.0e-12)
    np.testing.assert_allclose(product_sym_action, dense_sym_action, atol=1.0e-12)
    np.testing.assert_allclose(sparse_product_action, dense_action, atol=1.0e-12)
    np.testing.assert_allclose(identity_ldr_action, dense_sym_action, atol=1.0e-12)
    np.testing.assert_allclose(
        product_ldr_action.reshape(-1),
        dense_ldr @ psi.reshape(-1),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        product_linked_ldr_action.reshape(-1),
        dense_linked_ldr @ psi.reshape(-1),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        product_linked_op @ psi.reshape(-1),
        dense_linked_ldr @ psi.reshape(-1),
        atol=1.0e-12,
    )


def test_triatomic_qsqa_transformed_keo_mpo_matches_dense_sandwich():
    _prefer_source_package()
    from pyqed.dvr.dvr_1d import LegendreDVR, SineDVR
    from pyqed.mps.mps import _mpo_to_dense_operator
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["O", (0.0, 0.0, 0.0)],
        ["N", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(
        atom,
        nstates=1,
        charge=0,
        spin=0,
        unit="bohr",
        dvr_type=["sine", "legendre", "sine"],
    )
    dvrs = (
        SineDVR(3.45, 4.15, 3),
        LegendreDVR(1.75, 2.25, 3),
        SineDVR(-0.35, 0.35, 4),
    )

    def kron3(A, B, C):
        return np.kron(A, np.kron(B, C))

    p_s, p_th, p_a = (dvr.momentum() for dvr in dvrs)
    qs, theta, qa = (np.asarray(dvr.x, dtype=float) for dvr in dvrs)
    I_s = np.eye(len(qs), dtype=complex)
    I_th = np.eye(len(theta), dtype=complex)
    I_a = np.eye(len(qa), dtype=complex)
    P_s = kron3(p_s, I_th, I_a)
    P_th = kron3(I_s, p_th, I_a)
    P_a = kron3(I_s, I_th, p_a)

    q_s_grid, th_grid, q_a_grid = np.meshgrid(qs, theta, qa, indexing="ij")
    sqrt2 = np.sqrt(2.0)
    r1 = (q_s_grid + q_a_grid) / sqrt2
    r2 = (q_s_grid - q_a_grid) / sqrt2
    sin_th = np.sin(th_grid)
    cos_th = np.cos(th_grid)
    M_end1, M_center, M_end2 = mol.mass[0], mol.mass[1], mol.mass[2]
    inv_mu1 = 1.0 / M_end1 + 1.0 / M_center
    inv_mu2 = 1.0 / M_end2 + 1.0 / M_center

    Gss = 0.5 * (inv_mu1 + inv_mu2) + cos_th / M_center
    Gaa = 0.5 * (inv_mu1 + inv_mu2) - cos_th / M_center
    Gsa = np.full_like(Gss, 0.5 * (inv_mu1 - inv_mu2))
    Gst = -sin_th / (sqrt2 * M_center) * (1.0 / r1 + 1.0 / r2)
    Gat = -sin_th / (sqrt2 * M_center) * (1.0 / r2 - 1.0 / r1)
    Gtt = (
        inv_mu1 / r1**2
        + inv_mu2 / r2**2
        - 2.0 * cos_th / (M_center * r1 * r2)
    )
    metric = (
        -0.125 * Gtt * (1.0 + 1.0 / sin_th**2)
        - 0.5 * cos_th / (M_center * r1 * r2)
    ).reshape(-1)

    momenta = (P_s, P_th, P_a)
    metric_terms = (
        (Gss, Gst, Gsa),
        (Gst, Gtt, Gat),
        (Gsa, Gat, Gaa),
    )
    dense = np.diag(metric.astype(complex))
    for left in range(3):
        for right in range(3):
            values = metric_terms[left][right].reshape(-1)
            if left == right and left in (0, 2):
                axis = dvrs[left]
                k = np.arange(1, axis.npts+1)
                u = np.sqrt(2/(axis.npts+1))*np.sin(np.pi*np.outer(k,k)/(axis.npts+1))
                kinetic = (u * (.5*(k*np.pi/axis.L)**2)) @ u.T
                ops = [I_s, I_th, I_a]
                ops[left] = kinetic
                dense += values[:,None]*kron3(*ops)
                continue
            dense += (
                0.5
                * momenta[left].conj().T
                @ np.diag(values.astype(complex))
                @ momenta[right]
            )

    terms = mol.buildK_qsqa_terms(dvrs)
    dense_from_terms = None
    for _label, coef, A, B, C in terms:
        block = coef * kron3(A, B, C)
        dense_from_terms = (
            block
            if dense_from_terms is None
            else dense_from_terms + block
        )
    mpo_dense = _mpo_to_dense_operator(mol.buildK_qsqa_mpo(dvrs))

    np.testing.assert_allclose(dense_from_terms, dense, atol=1.0e-11)
    np.testing.assert_allclose(mpo_dense, dense, atol=1.0e-11)


def test_triatomic_native_qs_qa_theta_coordinates_match_transformed_valence():
    _prefer_source_package()
    from pyqed.dvr.dvr_1d import LegendreDVR, SineDVR
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["O", (2.7, 0.0, 0.0)],
        ["S", (0.0, 0.0, 0.0)],
        ["O", (-1.3, 2.3, 0.0)],
    ]
    qs_axis = SineDVR(3.45, 4.15, 3)
    qa_axis = SineDVR(-0.35, 0.35, 4)
    theta_axis = LegendreDVR(1.75, 2.25, 3)
    transformed = Triatom(
        atom,
        unit="bohr",
        coordinates="qs-qa-theta",
        dvr_type=["sine", "sine", "legendre"],
    )
    transformed.set_dvr(dvrs=(qs_axis, qa_axis, theta_axis))

    valence = Triatom(atom, unit="bohr")
    expected = valence.buildK_qsqa_terms(
        (qs_axis, theta_axis, qa_axis),
        symmetrize=True,
    )
    actual = transformed.buildK_qs_qa_theta_terms(symmetrize=True)

    for actual_term, expected_term in zip(actual, expected):
        assert actual_term[:2] == expected_term[:2]
        np.testing.assert_allclose(actual_term[2], expected_term[2])
        np.testing.assert_allclose(actual_term[3], expected_term[4])
        np.testing.assert_allclose(actual_term[4], expected_term[3])

    dense_from_terms = sum(
        coefficient * np.kron(A, np.kron(B, C))
        for _label, coefficient, A, B, C in actual
    )
    np.testing.assert_allclose(
        transformed.buildK(),
        dense_from_terms,
        atol=1.0e-12,
    )

    qs = 3.82
    qa = 0.14
    theta = 2.05
    xyz = transformed.internal_to_xyz(qs, qa, theta)
    r1 = (qs + qa) / np.sqrt(2.0)
    r2 = (qs - qa) / np.sqrt(2.0)
    np.testing.assert_allclose(xyz[0], [r1, 0.0, 0.0])
    np.testing.assert_allclose(
        xyz[2],
        [r2 * np.cos(theta), r2 * np.sin(theta), 0.0],
    )
    assert transformed.coordinate_labels == ("qs", "qa", "theta")


def test_triatomic_projected_initial_packet_uses_dense_or_linked_overlap():
    _prefer_source_package()
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(
        atom,
        nstates=2,
        charge=1,
        spin=0,
        unit="bohr",
        dvr_type=["sine", "sine", "legendre"],
    )
    mol.set_dvr(
        domains=[[1.0, 1.4], [1.0, 1.4], [0.9, 1.3]],
        npts=[2, 2, 2],
        dvr_type=["sine", "sine", "legendre"],
    )
    links = {}
    rng = np.random.default_rng(11)
    for axis, n in enumerate(mol.nx):
        for idx in np.ndindex(*mol.nx):
            if idx[axis] >= n - 1:
                continue
            raw = 0.02 * (
                rng.normal(size=(mol.nstates, mol.nstates))
                + 1j * rng.normal(size=(mol.nstates, mol.nstates))
            )
            links[(axis, idx)] = np.eye(mol.nstates, dtype=complex) + raw

    reference_index = (1, 1, 1)
    mol.overlap_links = links
    mol.overlap_matrix = None
    linked_projector = mol.reference_projector(1, reference_index=reference_index)
    linked_packet = mol.projected_initial_packet(
        1,
        width=30.0,
        reference_index=reference_index,
    )

    mol.overlap_matrix = mol._build_linked_overlap_from_links(links, mol.nstates)
    dense_projector = mol.reference_projector(1, reference_index=reference_index)
    dense_packet = mol.projected_initial_packet(
        1,
        width=30.0,
        reference_index=reference_index,
    )
    zero_momentum_packet = mol.projected_initial_packet(
        1,
        width=30.0,
        reference_index=reference_index,
        momenta=[0.0, 0.0, 0.0],
    )
    launched_packet = mol.projected_initial_packet(
        1,
        width=30.0,
        reference_index=reference_index,
        momenta=[2.0, -1.5, 0.25],
    )

    np.testing.assert_allclose(linked_projector, dense_projector, atol=1.0e-12)
    np.testing.assert_allclose(linked_packet, dense_packet, atol=1.0e-12)
    np.testing.assert_allclose(zero_momentum_packet, dense_packet, atol=1.0e-12)
    np.testing.assert_allclose(mol.norm(linked_packet), 1.0, atol=1.0e-12)
    np.testing.assert_allclose(mol.norm(launched_packet), 1.0, atol=1.0e-12)
    np.testing.assert_allclose(
        np.sum(np.abs(launched_packet) ** 2, axis=-1),
        np.sum(np.abs(dense_packet) ** 2, axis=-1),
        atol=1.0e-12,
    )


def test_triatomic_link_only_linear_operator_matches_dense_kinetic():
    _prefer_source_package()
    import scipy.sparse as sp
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(atom, nstates=2, charge=1, spin=0, unit="bohr")
    mol.ndim = 1
    mol.nx = [3]

    links = {
        (0, (0,)): np.array([[0.9, 0.1], [-0.1, 0.9]], dtype=complex),
        (0, (1,)): np.array([[0.8, 0.2], [-0.2, 0.8]], dtype=complex),
    }
    T = np.array(
        [
            [1.0, 0.2, -0.05],
            [0.2, 1.1, 0.3],
            [-0.05, 0.3, 0.7],
        ],
        dtype=complex,
    )
    vec = np.arange(6, dtype=float) + 1j * np.linspace(0.0, 0.5, 6)

    mol.overlap_links = links
    dense = mol._build_flat_kinetic_matrix(T)
    op = mol._build_kinetic_linear_operator(T)

    np.testing.assert_allclose(op @ vec, dense @ vec)

    op_sparse = mol._build_kinetic_linear_operator(sp.csr_matrix(T))
    np.testing.assert_allclose(op_sparse @ vec, dense @ vec)


def test_triatomic_matrix_free_expm_multiply_matches_dense_linked_overlap():
    _prefer_source_package()
    import scipy.sparse as sp
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    links = {
        (0, (0,)): np.array([[0.9, 0.1], [-0.1, 0.9]], dtype=complex),
        (0, (1,)): np.array([[0.8, 0.2], [-0.2, 0.8]], dtype=complex),
    }
    T = np.array(
        [
            [1.0, 0.2, -0.05],
            [0.2, 1.1, 0.3],
            [-0.05, 0.3, 0.7],
        ],
        dtype=complex,
    )
    psi0 = np.zeros((3, 2), dtype=complex)
    psi0[0, 1] = 1.0

    dense = Triatom(atom, nstates=2, charge=1, spin=0, unit="bohr")
    dense.ndim = 1
    dense.nx = [3]
    dense.apes = np.zeros((3, 2))
    dense.overlap_matrix = dense._build_linked_overlap_from_links(links, nstates=2)
    dense.buildK = lambda: T

    matrix_free = Triatom(atom, nstates=2, charge=1, spin=0, unit="bohr")
    matrix_free.ndim = 1
    matrix_free.nx = [3]
    matrix_free.apes = np.zeros((3, 2))
    matrix_free.overlap_links = links

    def sparse_or_dense_buildK(sparse=False):
        return sp.csr_matrix(T) if sparse else T

    matrix_free.buildK = sparse_or_dense_buildK

    dense_result = dense.run(
        psi0,
        dt=0.01,
        nt=1,
        nout=1,
        kinetic_propagator="expm_multiply",
    )
    matrix_free_result = matrix_free.run(
        psi0,
        dt=0.01,
        nt=1,
        nout=1,
        kinetic_propagator="expm_multiply",
        kinetic_action="matrix-free",
    )

    np.testing.assert_allclose(
        matrix_free_result["psilist"][-1],
        dense_result["psilist"][-1],
        atol=1e-12,
    )


def test_triatomic_overlap_builders_skip_self_overlap_calls():
    _prefer_source_package()
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(atom, nstates=1, charge=1, spin=0, unit="bohr")
    mol.ndim = 1
    mol.nx = [3]
    grid_objects = np.array(["g0", "g1", "g2"], dtype=object)
    calls = []

    def overlap_fn(bra, ket):
        assert bra != ket
        calls.append((bra, ket))
        return np.array([[0.5]])

    full = mol._build_full_overlap_matrix(grid_objects, nstates=1, overlap_fn=overlap_fn)
    assert len(calls) == 3
    np.testing.assert_allclose(full[0, 0, 0, 0], 1.0)

    calls.clear()
    linked = mol._build_linked_overlap_matrix(grid_objects, nstates=1, overlap_fn=overlap_fn)
    assert calls == [("g0", "g1"), ("g1", "g2")]
    np.testing.assert_allclose(linked[0, 0, 0, 0], 1.0)


def test_triatomic_electronic_structure_scan_runner_serial(monkeypatch):
    _prefer_source_package()
    import pyqed.namd.triatomic as triatomic_mod
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(atom, nstates=2, charge=1, spin=0, unit="bohr")
    mol.ndim = 1
    mol.nx = [2]
    tasks = [
        ((0,), None, None, None, None, None, None, None, None, None),
        ((1,), None, None, None, None, None, None, None, None, None),
    ]

    def fake_worker(task):
        idx = task[0]
        base = float(idx[0])
        return idx, np.array([base, base + 0.25]), f"mc-{idx[0]}"

    monkeypatch.setattr(triatomic_mod, "_triatomic_scan_point_worker", fake_worker)

    apes, grid_objects = mol._run_electronic_structure_scan(
        tasks,
        nstates=2,
        n_workers=1,
        worker_threads=None,
    )

    np.testing.assert_allclose(apes, [[0.0, 0.25], [1.0, 1.25]])
    assert grid_objects[0] == "mc-0"
    assert grid_objects[1] == "mc-1"


def test_triatomic_parallel_driver_scan_runner(monkeypatch):
    _prefer_source_package()
    import pyqed.namd.triatomic as triatomic_mod
    from pyqed.namd.triatomic import Triatom

    class FakeFuture:
        def __init__(self, value):
            self._value = value

        def result(self):
            return self._value

    class FakeExecutor:
        def __init__(self, max_workers, initializer, initargs):
            self.max_workers = max_workers
            initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(self, fn, task):
            return FakeFuture(fn(task))

    monkeypatch.setattr(triatomic_mod, "ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr(triatomic_mod, "as_completed", lambda futures: futures)

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(atom, nstates=2, charge=1, spin=0, unit="bohr")
    mol.ndim = 1
    mol.nx = [3]
    mol.x = [np.array([0.0, 1.0, 2.0])]
    mol.internal_to_xyz = lambda q: np.array([[q, 0.0, 0.0]])

    apes, grid_objects, scanner = mol._run_parallel_electronic_driver_scan(
        _ToyElectronicDriver(),
        [(0,), (1,), (2,)],
        nstates=2,
        n_workers=2,
        worker_threads=None,
    )

    np.testing.assert_allclose(apes, [[0.0, 0.5], [1.0, 1.5], [2.0, 2.5]])
    assert list(grid_objects) == ["mc-0", "mc-1", "mc-2"]
    assert scanner is not None


def test_triatomic_fixed_jz_reduces_rotational_dimension():
    _prefer_source_package()
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(atom, nstates=1, charge=1, spin=0, unit="bohr", J=1, Jz=0)
    mol.set_dvr(domains=[[1.0, 1.4], [1.0, 1.4], [1.1, 1.5]], npts=[2, 2, 2])
    mol.apes = np.zeros((*mol.nx, mol.nstates))

    psi0 = np.zeros((*mol.nx, mol.nrot, mol.nstates), dtype=complex)
    psi0[0, 0, 0, 1, 0] = 1.0

    result = mol.run(psi0, dt=1e-4, nt=1, nout=1)

    assert mol.nrot == 3
    assert result["psilist"][-1].shape == (*mol.nx, mol.nrot, mol.nstates)
    assert mol.H.shape == (np.prod(mol.nx) * mol.nrot, np.prod(mol.nx) * mol.nrot)
    np.testing.assert_allclose(mol.H, mol.H.conj().T, atol=1e-10)
    np.testing.assert_allclose(mol.norm(result["psilist"][-1]), 1.0, atol=1e-10)


def test_triatomic_factorized_rovibrational_keo_matches_dense():
    _prefer_source_package()
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(atom, nstates=1, charge=1, spin=0, unit="bohr", J=1, Jz=0)
    mol.set_dvr(domains=[[1.0, 1.4], [1.0, 1.4], [1.1, 1.5]], npts=[2, 2, 2])

    dense = mol.build_rovibrational_keo(verbose=False)
    factorized = mol.build_factorized_rovibrational_keo(verbose=False)

    rng = np.random.default_rng(7)
    vec = rng.normal(size=dense.shape[0]) + 1j * rng.normal(size=dense.shape[0])
    np.testing.assert_allclose(factorized @ vec, dense @ vec, rtol=1e-11, atol=1e-11)


def test_triatomic_factorized_rovibronic_ldr_action_matches_dense():
    _prefer_source_package()
    from pyqed.namd.triatomic import Triatom, _compiled_rovibronic_block_matvec

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(atom, nstates=2, charge=1, spin=0, unit="bohr", J=1, Jz=0)
    mol.set_dvr(domains=[[1.0, 1.4], [1.0, 1.4], [1.1, 1.5]], npts=[2, 2, 2])

    ng = int(np.prod(mol.nx))
    rng = np.random.default_rng(11)
    overlap = np.zeros((ng, mol.nstates, ng, mol.nstates), dtype=complex)
    for i in range(ng):
        overlap[i, :, i, :] = np.eye(mol.nstates)
        for j in range(i + 1, ng):
            block = 0.05 * (
                rng.normal(size=(mol.nstates, mol.nstates))
                + 1j * rng.normal(size=(mol.nstates, mol.nstates))
            )
            overlap[i, :, j, :] = block
            overlap[j, :, i, :] = block.conj().T
    mol.overlap_matrix = overlap.reshape(*mol.nx, mol.nstates, *mol.nx, mol.nstates)

    dense_t = mol.build_rovibrational_keo(verbose=False)
    dense_h = mol._build_flat_kinetic_matrix(dense_t)
    factorized_h = mol.build_fused_factorized_rovibronic_ldr_action(verbose=False)
    compiled_factorized_h = (
        mol.build_compiled_factorized_rovibronic_ldr_action(verbose=False)
        if _compiled_rovibronic_block_matvec is not None
        else None
    )
    sparse_factorized_h = mol.build_sparse_factorized_rovibronic_ldr_matrix(verbose=False)

    vec = rng.normal(size=dense_h.shape[0]) + 1j * rng.normal(size=dense_h.shape[0])
    np.testing.assert_allclose(factorized_h @ vec, dense_h @ vec, rtol=1e-11, atol=1e-11)
    if compiled_factorized_h is not None:
        np.testing.assert_allclose(
            compiled_factorized_h @ vec,
            dense_h @ vec,
            rtol=1e-11,
            atol=1e-11,
        )
    np.testing.assert_allclose(
        sparse_factorized_h @ vec,
        dense_h @ vec,
        rtol=1e-11,
        atol=1e-11,
    )


def test_triatomic_factorized_rovibronic_propagation_matches_dense():
    _prefer_source_package()
    from pyqed.namd.triatomic import Triatom, _compiled_rovibronic_block_matvec

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    dense = Triatom(atom, nstates=2, charge=1, spin=0, unit="bohr", J=1, Jz=0)
    factorized = Triatom(atom, nstates=2, charge=1, spin=0, unit="bohr", J=1, Jz=0)
    compiled_factorized = (
        Triatom(atom, nstates=2, charge=1, spin=0, unit="bohr", J=1, Jz=0)
        if _compiled_rovibronic_block_matvec is not None
        else None
    )
    compiled_alias = (
        Triatom(atom, nstates=2, charge=1, spin=0, unit="bohr", J=1, Jz=0)
        if _compiled_rovibronic_block_matvec is not None
        else None
    )
    sparse_factorized = Triatom(atom, nstates=2, charge=1, spin=0, unit="bohr", J=1, Jz=0)
    mols = [dense, factorized, sparse_factorized]
    if compiled_factorized is not None:
        mols.append(compiled_factorized)
    if compiled_alias is not None:
        mols.append(compiled_alias)
    for mol in mols:
        mol.set_dvr(domains=[[1.0, 1.4], [1.0, 1.4], [1.1, 1.5]], npts=[2, 2, 2])
        mol.apes = np.zeros((*mol.nx, mol.nstates))

    ng = int(np.prod(dense.nx))
    scalar_overlap = np.full((ng, ng), 0.15)
    np.fill_diagonal(scalar_overlap, 1.0)
    overlap = np.einsum("ij,ab->iajb", scalar_overlap, np.eye(dense.nstates))
    dense.overlap_matrix = overlap.reshape(*dense.nx, dense.nstates, *dense.nx, dense.nstates)
    factorized.overlap_matrix = overlap.reshape(
        *factorized.nx,
        factorized.nstates,
        *factorized.nx,
        factorized.nstates,
    )
    if compiled_factorized is not None:
        compiled_factorized.overlap_matrix = overlap.reshape(
            *compiled_factorized.nx,
            compiled_factorized.nstates,
            *compiled_factorized.nx,
            compiled_factorized.nstates,
        )
    if compiled_alias is not None:
        compiled_alias.overlap_matrix = overlap.reshape(
            *compiled_alias.nx,
            compiled_alias.nstates,
            *compiled_alias.nx,
            compiled_alias.nstates,
        )
    sparse_factorized.overlap_matrix = overlap.reshape(
        *sparse_factorized.nx,
        sparse_factorized.nstates,
        *sparse_factorized.nx,
        sparse_factorized.nstates,
    )

    psi0 = np.zeros((*dense.nx, dense.nrot, dense.nstates), dtype=complex)
    psi0[0, 0, 0, 1, 1] = 1.0

    dense_result = dense.run(
        psi0,
        dt=1e-4,
        nt=1,
        nout=1,
        kinetic_propagator="expm_multiply",
    )
    factorized_result = factorized.run(
        psi0,
        dt=1e-4,
        nt=1,
        nout=1,
        kinetic_propagator="expm_multiply",
        rovibronic_kinetic="python",
    )
    compiled_factorized_result = None
    if compiled_factorized is not None:
        compiled_factorized_result = compiled_factorized.run(
            psi0,
            dt=1e-4,
            nt=1,
            nout=1,
            kinetic_propagator="expm_multiply",
            rovibronic_kinetic="compiled",
        )
    compiled_alias_result = None
    if compiled_alias is not None:
        compiled_alias_result = compiled_alias.run(
            psi0,
            dt=1e-4,
            nt=1,
            nout=1,
            kinetic_propagator="expm_multiply",
            rovibronic_kinetic="compiled",
        )
    sparse_factorized_result = sparse_factorized.run(
        psi0,
        dt=1e-4,
        nt=1,
        nout=1,
        kinetic_propagator="expm_multiply",
        rovibronic_kinetic="sparse",
    )

    np.testing.assert_allclose(
        factorized_result["psilist"][-1],
        dense_result["psilist"][-1],
        rtol=1e-11,
        atol=1e-11,
    )
    if compiled_factorized_result is not None:
        np.testing.assert_allclose(
            compiled_factorized_result["psilist"][-1],
            dense_result["psilist"][-1],
            rtol=1e-11,
            atol=1e-11,
        )
    if compiled_alias_result is not None:
        np.testing.assert_allclose(
            compiled_alias_result["psilist"][-1],
            dense_result["psilist"][-1],
            rtol=1e-11,
            atol=1e-11,
        )
    np.testing.assert_allclose(
        sparse_factorized_result["psilist"][-1],
        dense_result["psilist"][-1],
        rtol=1e-11,
        atol=1e-11,
    )


def test_triatomic_ldr_overlap_kinetic_step_is_unitary():
    _prefer_source_package()
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (1.0, 0.0, 0.0)],
        ["H", (0.0, 0.0, 0.0)],
        ["H", (0.0, 1.0, 0.0)],
    ]
    mol = Triatom(atom, nstates=2, charge=1, spin=0, unit="bohr")
    mol.set_dvr(domains=[[1.0, 1.4], [1.0, 1.4], [1.1, 1.5]], npts=[2, 2, 2])
    mol.apes = np.zeros((*mol.nx, mol.nstates))

    ng = int(np.prod(mol.nx))
    scalar_overlap = np.full((ng, ng), 0.2)
    np.fill_diagonal(scalar_overlap, 1.0)
    A = np.einsum("mn,ab->manb", scalar_overlap, np.eye(mol.nstates))
    mol.overlap_matrix = A.reshape(*mol.nx, mol.nstates, *mol.nx, mol.nstates)

    psi0 = np.zeros((*mol.nx, mol.nstates), dtype=complex)
    psi0[0, 0, 0, 1] = 1.0

    result = mol.run(psi0, dt=1e-4, nt=1, nout=1)

    np.testing.assert_allclose(mol.H, mol.H.conj().T, atol=1e-10)
    np.testing.assert_allclose(mol.norm(result["psilist"][-1]), 1.0, atol=1e-10)


def _small_jacobi_ttldr_model():
    from pyqed.namd.triatomic import Triatom

    atom = [
        ["H", (3.0, 0.0, 0.0)],
        ["H", (-0.75, 0.0, 0.0)],
        ["H", (0.75, 0.0, 0.0)],
    ]
    mol = Triatom(
        atom,
        nstates=2,
        charge=1,
        spin=0,
        unit="bohr",
        coordinates="jacobi",
        dvr_type=["sine", "sine", "legendre"],
    )
    mol.set_dvr(
        domains=[[1.0, 2.0], [2.0, 3.0], [0.8, 1.6]],
        npts=[2, 2, 2],
        dvr_type=["sine", "sine", "legendre"],
    )
    ngrid = int(np.prod(mol.nx))
    mol.apes = np.arange(ngrid * mol.nstates, dtype=float).reshape(
        *mol.nx, mol.nstates
    ) * 0.01
    angles = np.linspace(0.0, 0.4, ngrid)
    frames = np.asarray(
        [
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
            for angle in angles
        ],
        dtype=complex,
    )
    overlap = np.empty((ngrid, mol.nstates, ngrid, mol.nstates), dtype=complex)
    for i in range(ngrid):
        for j in range(ngrid):
            overlap[i, :, j, :] = frames[i].conj().T @ frames[j]
    mol.overlap_matrix = overlap
    return mol


def test_triatom_ldr_builds_unified_solver_from_ab_initio_fields():
    _prefer_source_package()
    import pytest

    from pyqed.dvr import LegendreDVR, SineDVR
    from pyqed.ldr import LDR
    from pyqed.ldr.overlap import layout
    from pyqed.namd import Triatom

    mol = Triatom(
        [["H", (3.0, 0.0, 0.0)], ["H", (-0.7, 0.0, 0.0)], ["H", (0.7, 0.0, 0.0)]],
        basis="sto-3g",
        nstates=2,
        charge=1,
        unit="bohr",
    )
    dvrs = (
        SineDVR(1.0, 2.0, 2),
        SineDVR(2.0, 3.0, 2),
        LegendreDVR(0.8, 1.6, 2),
    )
    with pytest.raises(ValueError, match="jacobi_atoms"):
        mol.ldr(coordinates="jacobi", dvrs=dvrs)
    shape = (2, 2, 2)
    ngrid = int(np.prod(shape))
    energies = np.arange(ngrid * mol.nstates, dtype=float).reshape(
        *shape, mol.nstates
    ) * 0.01
    overlaps = (
        np.ones((ngrid, 1, ngrid, 1), dtype=complex)
        * np.eye(mol.nstates, dtype=complex)[None, :, None, :]
    )
    _indices, _flat, edges = layout(shape)
    links = {
        (axis, idx): overlaps[i, :, j, :]
        for axis, idx, i, j in edges
    }
    electronic = type(
        "FakeCASCI",
        (),
        {"nstates": mol.nstates, "ncas": 3, "nelecas": 2},
    )()

    def scan_pes(**kwargs):
        assert kwargs["driver"] is electronic
        mol.apes = energies
        mol.electronic_data = {"coordinates": mol.coordinates}
        if kwargs["overlap_method"] == "link-only":
            mol.overlap_links = links
            mol.overlap_matrix = None
            overlap_data = links
        else:
            assert kwargs["overlap_method"] == "full"
            mol.overlap_links = None
            mol.overlap_matrix = overlaps
            overlap_data = overlaps
        return energies, overlap_data, mol.electronic_data

    mol.scan_pes = scan_pes
    linked_solver = mol.ldr(
        coordinates="jacobi",
        jacobi_atoms=(0, (1, 2)),
        dvrs=dvrs,
        electronic=electronic,
    )
    assert linked_solver.scan() is linked_solver

    assert isinstance(linked_solver, LDR)
    assert linked_solver.dvr.names == ("r", "R", "gamma")
    assert mol._jacobi_atoms == (0, 1, 2)
    assert linked_solver.links is links
    np.testing.assert_allclose(linked_solver.energies, energies)

    full_solver = mol.ldr(
        coordinates="jacobi",
        jacobi_atoms=(0, (1, 2)),
        dvrs=dvrs,
        electronic=electronic,
        overlap="full",
    )
    full_solver.scan()
    np.testing.assert_allclose(full_solver.overlaps, overlaps)
    np.testing.assert_allclose(
        linked_solver.hamiltonian(),
        full_solver.hamiltonian(),
        atol=1.0e-12,
    )


def test_ttldr_mpo_and_mps_match_dense_ldr():
    _prefer_source_package()
    mol = _small_jacobi_ttldr_model()
    kinetic = mol.buildK(sparse=False)
    reference = mol._build_flat_kinetic_matrix(kinetic)
    reference += np.diag(mol.apes.reshape(-1))

    tt = mol.ttldr(
        overlap_method="dense",
        overlap_rank=64,
        operator_rank=None,
        potential_rank=64,
        gauge_sync=False,
    )
    np.testing.assert_allclose(tt.hamiltonian.to_dense(), reference, atol=1.0e-12)

    rng = np.random.default_rng(12)
    values = rng.normal(size=tt.dims) + 1j * rng.normal(size=tt.dims)
    values /= np.linalg.norm(values)
    state = tt.state(values, max_rank=64)
    np.testing.assert_allclose(tt.dense(state), values, atol=1.0e-12)


def test_ttldr_gauge_sync_is_covariant_to_dense_ldr():
    _prefer_source_package()
    from scipy.linalg import block_diag

    mol = _small_jacobi_ttldr_model()
    kinetic = mol.buildK(sparse=False)
    reference = mol._build_flat_kinetic_matrix(kinetic)
    reference += np.diag(mol.apes.reshape(-1))
    tt = mol.ttldr(
        overlap_method="dense",
        overlap_rank=64,
        operator_rank=None,
        potential_rank=64,
        gauge_sync=True,
    )

    gauge = block_diag(*tt.gauges.reshape(-1, mol.nstates, mol.nstates))
    synchronized = gauge.conj().T @ reference @ gauge
    np.testing.assert_allclose(tt.hamiltonian.to_dense(), synchronized, atol=1.0e-12)

    rng = np.random.default_rng(19)
    values = rng.normal(size=tt.dims) + 1j * rng.normal(size=tt.dims)
    values /= np.linalg.norm(values)
    state = tt.state(values, max_rank=64)
    np.testing.assert_allclose(tt.dense(state), values, atol=1.0e-12)
    expected = np.sum(np.abs(values) ** 2, axis=(0, 1, 2))
    actual = np.asarray([state.expectation(item) for item in tt.projectors()]).real
    np.testing.assert_allclose(actual, expected, atol=1.0e-12)


def test_ttldr_cross_and_tdvp_match_dense_reference():
    _prefer_source_package()
    from scipy.linalg import expm

    mol = _small_jacobi_ttldr_model()
    kinetic = mol.buildK(sparse=False)
    reference = mol._build_flat_kinetic_matrix(kinetic)
    reference += np.diag(mol.apes.reshape(-1))
    tt = mol.ttldr(
        overlap_method="cross",
        overlap_rank=4,
        overlap_sweeps=5,
        overlap_rtol=1.0e-11,
        overlap_validation=128,
        operator_rank=64,
        potential_rank=16,
        seed=3,
        gauge_sync=False,
    )
    hamiltonian = tt.hamiltonian.to_dense()
    np.testing.assert_allclose(hamiltonian, reference, atol=1.0e-11)
    np.testing.assert_allclose(hamiltonian, hamiltonian.conj().T, atol=1.0e-12)
    assert tt.overlap_info["validation_error"] < 1.0e-11

    rng = np.random.default_rng(21)
    values = rng.normal(size=tt.dims) + 1j * rng.normal(size=tt.dims)
    values /= np.linalg.norm(values)
    state = tt.state(values, max_rank=64)
    dt = 0.01
    tt.run(
        state,
        dt=dt,
        steps=1,
        max_bond=64,
        integrator="tdvp2",
        cutoff=0.0,
        progress=False,
    )
    exact = expm(-1j * dt * reference) @ values.reshape(-1)
    actual = tt.dense(tt.final_state).reshape(-1)
    np.testing.assert_allclose(abs(np.vdot(exact, actual)), 1.0, atol=1.0e-11)
    np.testing.assert_allclose(tt.populations.sum(axis=1), 1.0, atol=1.0e-11)
