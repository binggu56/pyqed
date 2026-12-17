"""Dense relaxed XMS energy derivatives for small singlet CAS references."""

import numpy as np
from .caspt2 import (
    _apply_spatial_one_body,
    _embed_active_determinants,
    _fully_contracted_operator_plan,
)


def _operators(bits, n):
    addresses = {int(bit): i for i, bit in enumerate(bits)}
    if len(addresses) != len(bits) or (n * len(bits)) ** 2 > 8000000:
        raise ValueError("Invalid or oversized dense XMS determinant space")
    e = np.zeros((n, n, len(bits), len(bits)))
    for p, q in np.ndindex(n, n):
        for bit, j in addresses.items():
            for target, value in _apply_spatial_one_body({bit: 1.0}, p, q, n).items():
                if target in addresses:
                    e[p, q, addresses[target], j] = value
    return e


def _singlets(binary):
    """Full spin-zero Shavitt paths, expanded in the reference string order."""
    from types import SimpleNamespace
    from .csf_reference import _determinant_reference

    n = binary.shape[2]
    na, nb = map(int, binary[0].sum(axis=1))
    if na != nb:
        raise NotImplementedError("Require singlet references")

    def paths(prefix, left, spin):
        remaining = n - len(prefix)
        if spin < 0 or spin > min(left, 2 * remaining - left):
            return
        if not remaining:
            yield prefix
            return
        for step, (number, delta) in enumerate(((0, 0), (1, 1), (1, -1), (2, 0))):
            yield from paths(prefix + bytes([step]), left - number, spin + delta)

    labels = tuple(paths(b"", na + nb, 0))
    view = _determinant_reference(
        SimpleNamespace(
            ci_basis="csf",
            ncas=n,
            nelecas_spin=(na, nb),
            multiplicity=1,
            csf_paths=labels,
            ci=np.eye(len(labels)),
        )
    )
    lookup = {
        row.tobytes(): i for i, row in enumerate(np.asarray(view.binary, dtype=np.int8))
    }
    keys = [row.tobytes() for row in binary.astype(np.int8)]
    if set(keys) != set(lookup) or len(keys) != len(lookup):
        raise ValueError("A full CAS is required")
    return view.ci[:, [lookup[key] for key in keys]].T


def _integrals(mc, q, k, pairs):
    import torch as t
    from pyqed.qchem.basis_derivatives import (
        directional_one_electron_derivatives,
        directional_eri_derivatives,
    )
    from pyqed.qchem.geometric import _one_electron_ao_to_mo, _eri_ao_to_mo
    from pyqed.qchem.mol import grad_nuc

    mf, c = mc.mf, mc.mo_coeff
    mol = mf.mol
    axes = np.eye(len(q))

    def linear(dx):
        return t.tensordot(q, t.as_tensor(np.asarray(dx), dtype=q.dtype), dims=1)

    def one(name):
        da = directional_one_electron_derivatives(mol, axes, name, order=1)
        return linear(_one_electron_ao_to_mo(da, c))

    dg = [
        _eri_ao_to_mo(
            directional_eri_derivatives(mol, d[None], order=1, backend="native")[0], c
        )
        for d in axes
    ]
    h = t.as_tensor(mf.get_hcore_mo(c)) + one("hcore")
    g = t.as_tensor(mf.get_eri_mo(c, notation="chem")) + linear(dg)
    nuc = mf.energy_nuc() + linear(np.asarray(grad_nuc(mol)).ravel())
    # Exact through the mixed q,k and second k derivatives needed for response.
    eye = t.eye(len(h), dtype=q.dtype)
    r = t.zeros_like(h)
    r[pairs] = k
    r = r - r.T
    u = (eye - 0.5 * one("overlap")) @ (eye + r + 0.5 * r @ r)
    return u.T @ h @ u, t.einsum("pqrs,pi,qj,rk,sl->ijkl", g, u, u, u, u), nuc


def _amplitude(pt, ops, nref, c, b, a):
    import torch as t

    singles = ops[:, :, :nref] @ c
    i, j = np.triu_indices(len(ops))
    doubles = t.einsum("pij,qj->pqi", ops, singles)[i, j]
    raw = t.cat((singles, doubles))[:, nref:].T
    # Freeze only a local coordinate chart, not the contracted subspace.
    rank = pt.contracted_basis_rank
    _, s, v = t.linalg.svd(raw.detach(), full_matrices=False)
    if not rank or s[rank - 1] < 1e-8 or (rank < len(s) and s[rank] > 1e-9):
        raise ValueError("Unstable contracted rank")
    u = raw @ (v[:rank].T / s[:rank])
    matrix = u.T @ a @ u
    rhs = u.T @ b
    if pt.imaginary_shift:
        matrix = matrix - 1j * pt.imaginary_shift * (u.T @ u)
    return u @ t.linalg.solve(matrix, rhs.to(matrix.dtype)).real


def _eigh(matrix):
    import torch as t

    e, v = t.linalg.eigh(matrix)
    if t.any(t.diff(e) < 1e-8):
        raise ValueError("Degenerate eigenspace in dense XMS gradient")
    return e, v


def gradient(xms):
    """Analytical relaxed derivatives via implicit SA orbital response.

    Adaptation of the XMS energy derivative of Vlaisavljevich and Shiozaki,
    JCTC (2016), https://arxiv.org/abs/1606.01273. Differentiates
    finite dense equations with PyTorch instead of forming their Lagrangian.
    Limited to full-integral singlet active spaces and fixed rank.
    """
    import torch as t

    if not xms.success or not xms.state_specific:
        raise RuntimeError("Run XMSCASPT2 before requesting derivatives")
    mc = xms.mc
    p = xms.state_specific[0]
    if (
        p.ic_basis_backend != "dense"
        or p.zeroth_order != "fock"
        or p.frozen_core
        or p._use_cholesky()
        or p.ic_convention != "projected"
        or getattr(mc, "with_solvent", None)
        or getattr(mc.mf, "with_solvent", None)
        or not getattr(mc, "converged", True)
    ):
        raise NotImplementedError(
            "Require converged dense projected gas-phase XMS without frozen orbitals"
        )
    nc, na, n = p._ncore, p._ncas, p._nmo
    ref = list(_embed_active_determinants(p._binary, nc, na, n))
    nr = len(ref)
    ext = list(p.external_determinants)
    if any(list(state.external_determinants) != ext for state in xms.state_specific):
        raise ValueError("Inconsistent external spaces")
    e = t.as_tensor(_operators(ref + ext, n))
    if not ext or n**4 * len(e[0, 0]) > 12000000:
        raise ValueError("Empty or oversized external response space")
    C = t.as_tensor(_singlets(np.asarray(p._binary)))
    count = len(xms.roots)
    if tuple(xms.roots) != tuple(range(count)) or len(mc.ci) != count:
        raise NotImplementedError("Require all averaged roots in energy order")
    w = t.as_tensor(xms._normalized_weights(count))
    if not np.allclose(
        getattr(mc, "weights", w.numpy()), w.numpy(), atol=1e-12, rtol=0
    ):
        raise ValueError("XMS and SA weights must agree")
    block = np.repeat([0, 1, 2], [nc, na, n - nc - na])
    pairs = np.where(block[:, None] > block[None, :])
    q = t.zeros(3 * mc.mf.mol.natom, dtype=t.double, requires_grad=True)
    k = t.zeros(len(pairs[0]), dtype=t.double, requires_grad=True)
    h, g, nuc = _integrals(mc, q, k, pairs)
    # Spin-free Hamiltonian columns acting on CAS determinants.
    H = t.einsum("pq,pqij->ij", h - 0.5 * t.einsum("pqqs->ps", g), e[:, :, :, :nr])
    H = H + 0.5 * t.einsum(
        "pqik,pqkj->ij", e, t.einsum("pqrs,rskj->pqkj", g, e[:, :, :, :nr])
    )
    energy, v = _eigh(C.T @ H[:nr] @ C)
    V = C @ v[:, :count]
    if not np.allclose(
        abs(np.asarray(mc.ci) @ V.detach().numpy()), np.eye(count), atol=1e-7, rtol=0
    ):
        raise ValueError("Reference roots do not match the singlet CAS")

    def deriv(y):
        return t.autograd.grad(y, (k, q), retain_graph=True)

    stationary = t.autograd.grad(w @ energy[:count], k, create_graph=True)[0]
    if not len(k) or stationary.detach().abs().max() > 1e-7:
        raise ValueError(
            "Stationary SA-CASSCF orbitals with nonredundant rotations required"
        )
    A, B = [t.stack(rows).detach() for rows in zip(*(deriv(x) for x in stationary))]
    if t.linalg.cond(A) > 1e10:
        raise ValueError("Singular SA orbital response")
    response = -t.linalg.solve(A, B)
    density = t.einsum("pqij,ij->pq", e[:, :, :nr, :nr], (V * w) @ V.T)
    f = (
        h
        + t.einsum("pqrs,rs->pq", g, density)
        - 0.5 * t.einsum("prqs,rs->pq", g, density)
    )
    F = t.einsum("pq,pqij->ij", f, e)
    eps, rot = _eigh(V.T @ F[:nr, :nr] @ V)
    R = V @ rot
    b = H[nr:] @ R
    transitions, _ = _fully_contracted_operator_plan(nc, na, n)
    ops = e[tuple(zip(*transitions))]
    columns = []
    for i, state in enumerate(xms.state_specific):
        a = eps[i] * t.eye(len(ext), dtype=t.double) - F[nr:, nr:]
        amp = _amplitude(state, ops, nr, R[:, i], b[:, i], a)
        col = b.T @ amp
        col = col + t.eye(count, dtype=t.double)[i] * (col[i] - amp @ a @ amp)
        columns.append(col)
    d = t.stack(columns)
    roots, _ = _eigh(R.T @ H[:nr] @ R + 0.5 * (d + d.T))
    roots = roots + nuc
    if not np.allclose(roots.detach().numpy(), xms.e_tot, atol=1e-9, rtol=0):
        raise ValueError(
            "Dense derivative equations disagree with the computed XMS energies"
        )
    result = t.stack([dq + dk @ response for dk, dq in map(deriv, roots)])
    if not t.isfinite(result).all():
        raise ValueError("Nonfinite XMS derivative")
    return result.numpy().reshape(count, -1, 3)
