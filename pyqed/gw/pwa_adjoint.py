"""Cartesian pullback of the real CD-GW/TDA surface gradients and PWA couplings."""
import numpy as np


def surface_response(bse, ids, modes, include_ground, degeneracy_tol, max_memory):
    """Reverse-mode evaluation of TDA.nac's PWA equations at isolated roots.

    Reuses the full spectral GW adjoint of pyqed.gw.adjoint (adapted from
    Tölle et al., doi:10.1021/acs.jpclett.5c02219) and the forward path's
    determinant connection. Real closed-shell RHF and fixed-pivot CD only.
    Changing differentiation order adds no pole or excitation truncation.
    """
    from .adjoint import _gradients
    from .response_storage import ResponseStore, reference_scope
    if getattr(bse.mol, '_cd_factor_data', None) is None:
        raise NotImplementedError('PWA surface adjoints require fixed-pivot CD integrals.')
    store = ResponseStore()
    try:
        with reference_scope({}, store):
            grads, nac = _gradients(bse, ids, modes, degeneracy_tol=degeneracy_tol,
                                    max_memory=max_memory, gw_response='spectral',
                                    _pwa_ground=include_ground)
    finally:
        store.directory.cleanup()
    if modes is None:
        return (grads.reshape(-1, bse.mol.natom, 3),
                nac.reshape(*nac.shape[:2], bse.mol.natom, 3))
    return grads, nac


def tda_hamiltonian(factors, qp, screening_energy, no):
    """Apply the static auxiliary dielectric directly to the occupied-pair RHSs."""
    import torch
    rank = len(factors)
    gap = (screening_energy[no:] - screening_energy[:no,None]).reshape(-1)
    ov = factors[:, :no, no:].reshape(rank, -1)
    dielectric = torch.eye(rank, dtype=factors.dtype) + 4*(ov/gap) @ ov.T
    occupied = factors[:, :no, :no]
    screened = torch.linalg.solve(dielectric, occupied.reshape(rank, -1)).reshape_as(occupied)
    exchange = torch.einsum('Pij,Pab->iajb', screened, factors[:, no:, no:])
    return torch.diag((qp[no:]-qp[:no,None]).ravel()) + 2*(ov.T @ ov) - exchange.reshape(len(gap), -1)


def contract_surfaces(bse, ids, modes, include_ground, fc, leaves, ground, ham,
                      orbital, weight_budget, degeneracy_tol):
    import torch
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from pyqed import num_workers
    from pyqed.qchem.basis_derivatives import (
        directional_one_electron_derivatives, one_index_one_electron_derivatives)
    from pyqed.qchem.basis import _as_ri_pair_factors
    from pyqed.qchem.eri_response import _cholesky_column_pullback
    from .response import _nuclear

    mol, c, no = bse.mol, bse.mo_coeff, bse.nocc
    vectors = torch.as_tensor(bse.x, dtype=ham.dtype)
    roots = torch.as_tensor(bse.e, dtype=ham.dtype)
    if (torch.max(abs(ham.detach() @ vectors - vectors*roots)) > 2e-6 or
            torch.max(abs(vectors.T @ vectors - torch.eye(len(roots), dtype=ham.dtype))) > 2e-6):
        raise ValueError('BSE states do not match the adjoint Hamiltonian.')
    spectrum = torch.linalg.eigvalsh(ham.detach()).numpy()
    nearest = np.argmin(abs(spectrum[:, None]-bse.e[ids]), axis=0)
    if (len(set(nearest)) != len(ids) or any(
            np.count_nonzero(abs(spectrum-spectrum[k]) <= degeneracy_tol) != 1 for k in nearest)):
        raise ValueError('TDA NACs require isolated excitation roots.')
    offset = int(include_ground)
    nstates = len(ids) + offset
    grads = np.empty((nstates, len(modes)))
    nac = np.zeros((nstates, nstates, len(modes)))
    ket = one_index_one_electron_derivatives(mol, index='ket', directions=modes, backend='native')
    ket = c.T @ ket @ c
    nuclear = _nuclear(mol, modes, order=1).d
    dh, ds = (directional_one_electron_derivatives(mol, modes, name, order=1, backend='native')
              for name in ('hcore', 'overlap'))
    objectives = []
    if include_ground:
        objectives.append((0, 0, ground))
    for k, i in enumerate(ids, start=offset):
        xi = vectors[:, i].reshape(no, -1)
        objectives.append((k, k, ground + vectors[:, i] @ ham @ vectors[:, i]))
        if include_ground:
            density = np.sqrt(2.) * xi
            objectives.append((0, k, (density * orbital[:no, no:]).sum()))
            nac[0, k] = np.einsum('ia,xia->x', density.numpy(), ket[:, :no, no:])
        for l, j in enumerate(ids[k-offset+1:], start=k+1):
            xj = vectors[:, j].reshape(no, -1)
            vv, oo = xi.T @ xj, -xj @ xi.T
            vv, oo = (vv-vv.T)*.5, (oo-oo.T)*.5
            transition = (vectors[:, i] @ ham @ vectors[:, j]) / (bse.e[j]-bse.e[i])
            objectives.append((k, l, transition + (oo*orbital[:no,:no]).sum() +
                               (vv*orbital[no:,no:]).sum()))
            nac[k, l] = (np.einsum('ij,xij->x', oo.numpy(), ket[:,:no,:no]) +
                         np.einsum('ab,xab->x', vv.numpy(), ket[:,no:,no:]))

    p, q = np.tril_indices(fc.factors.shape[-1])
    data = mol._cd_factor_data
    pair = _as_ri_pair_factors(data['factors'], data['nao'])
    batch = min(len(objectives), int(weight_budget // pair.nbytes))
    if batch < 1:
        raise MemoryError('Increase max_memory to hold one packed CD surface adjoint.')
    weights = np.empty((batch, *pair.shape), dtype=float)
    def pack_pullback(factor_bar, out):
        for start in range(0, len(factor_bar), 32):
            block = slice(start, start+32)
            value = factor_bar[block]
            if fc.final_transform is not None:
                value = fc.final_transform @ value @ fc.final_transform.T
            out[block] = value[:,p,q] + value[:,q,p]
        out[:,p == q] *= .5
        out[:] = _cholesky_column_pullback(fc.root, pair, fc.pivots, out)

    # Reserve one worker for the electronic adjoint. Each outstanding CD
    # pullback owns its factor adjoint and a distinct output slot.
    scratch = fc.factors.nbytes + 2*pair.nbytes + 4*fc.root.nbytes
    workers = min(min(num_workers(), mol.workers)-1, batch-1,
                  int((weight_budget-weights.nbytes) // max(scratch, 1)))
    parallel = workers > 0 and torch.get_num_threads() == 1
    with (ThreadPoolExecutor(max_workers=workers) if parallel else nullcontext()) as pool:
        pending = deque()
        for index, (i, j, objective) in enumerate(objectives):
            slot = index % batch
            bh, bs, bv = torch.autograd.grad(objective, leaves, retain_graph=index+1 < len(objectives))
            value = np.einsum('pq,xpq->x', bh.numpy(), dh) + np.einsum('pq,xpq->x', bs.numpy(), ds)
            if i == j:
                grads[i] = value + nuclear
            else:
                nac[i, j] += value
            if pool is not None and len(pending) == workers:
                pending.popleft().result()
            if pool is None:
                pack_pullback(bv.numpy(), weights[slot])
            else:
                pending.append(pool.submit(pack_pullback, bv.numpy(), weights[slot]))
            del bv
            if slot+1 == batch or index+1 == len(objectives):
                while pending:
                    pending.popleft().result()
                two = fc.integral_response._cd_columns(modes, sensitivities=weights[:slot+1])
                for values, (a, b, _) in zip(two.T, objectives[index-slot:index+1]):
                    if a == b:
                        grads[a] += values
                    else:
                        nac[a,b] += values
                        nac[b,a] = -nac[a,b]
    return grads, nac
