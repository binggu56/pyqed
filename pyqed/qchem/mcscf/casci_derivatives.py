"""Contracted RHF and CASCI response for molecular EC matrix derivatives.

Adapted from Helgaker, Jorgensen and Olsen (2000), doi:10.1002/9781119019572.
Directional AO integral derivatives are stored on disk in packed s4 format.
The orbital response assumes a real RHF reference.
"""
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.sparse.linalg import LinearOperator


def _response_solver(mc):
    if getattr(mc, "ci_basis", None) == "csf" or hasattr(mc, "ci_sigma"):
        return mc
    return getattr(mc, "_direct_solver", None)


def _sigma(mc):
    return mc.csf_sigma if mc.ci_basis == "csf" else mc.ci_sigma


def _first_derivative_actions(mc, solver, roots, h1, eri1):
    """Apply each active derivative Hamiltonian to the requested roots once."""
    from pyqed.qchem.nac.sacasscf import FixedOrbitalCASCIDriver
    driver = FixedOrbitalCASCIDriver(mc.mf, mc.mo_coeff, mc.ncore, mc.ncas)
    actions = np.empty((len(h1), len(roots), len(roots[0])))
    for axis, (h, eri) in enumerate(zip(h1, eri1, strict=True)):
        sigma = _sigma(driver._make_active_sigma_casci(solver, h, eri))
        for root, c in enumerate(roots):
            actions[axis, root] = sigma(c)
    return actions


def _casci_response(mc, solver, state, first_action, tolerance, maxiter, *,
                    project_roots=None, return_vectors=False):
    c = np.asarray(mc.ci[state])
    if np.iscomplexobj(c) or np.iscomplexobj(mc.mo_coeff):
        raise NotImplementedError("Only real orbitals and CI vectors are supported.")
    c = c / np.linalg.norm(c)
    energy = float(mc.e_tot[state] - mc.e_core)
    roots = c[None] if project_roots is None else np.asarray(project_roots)
    project = lambda v: v - roots.T @ (roots @ v)
    sigma = _sigma(solver)
    if np.linalg.norm(sigma(c) - energy * c) > 10 * tolerance:
        raise RuntimeError("Reference CI eigenvector is not converged.")
    rhs = first_action - (first_action @ roots.T) @ roots

    def action(v):
        q = project(v)
        return project(sigma(q) - energy * q) + roots.T @ (roots @ v)
    operator = LinearOperator((c.size, c.size), matvec=action, dtype=float)
    from .reduced_ci import ci_diagonal
    from .response_reuse import solve_iterative_response
    diagonal=np.maximum(abs(ci_diagonal(solver)-energy),1e-3)
    def scaling(v):
        return project(project(v)/diagonal)+roots.T@(roots@v)
    preconditioner=(LinearOperator(operator.shape,matvec=scaling,dtype=float)
        if getattr(mc,'relaxed_response_precondition',True) else None)
    response = []
    residuals = []
    for b in rhs:
        x, info = solve_iterative_response(operator,-b,tolerance,maxiter,preconditioner)
        residual = np.linalg.norm(action(x) + b)
        if info != 0 or residual > tolerance:
            raise RuntimeError(f"CI response failed: info={info}, residual={residual:g}")
        response.append(project(x))
        residuals.append(residual)
    if return_vectors:
        return np.asarray(response), np.asarray(residuals)
    correction = rhs @ np.asarray(response).T
    return correction, np.asarray(residuals)


def _energy_derivatives(mc, states, modes, frame, backend, tolerance, maxiter,
                     cache_bytes, progress=None, order=2, matrix=False, direct_contraction=True,
                     projected=False):
    """Share RHF and integral response between full CAS and projected EC matrices."""
    if projected and not (matrix and order == 2 and direct_contraction and frame == 'rhf-projected'):
        raise ValueError("Projected response requires a contracted RHF-projected matrix Hessian")
    from pyqed.qchem.basis_derivatives import (
        directional_one_electron_derivatives as one,
        directional_eri_derivatives as eri, prepare_eri_curvature)
    from pyqed.qchem.basis import pack_eri_s4, unpack_eri_s4
    from pyqed.qchem.geometric import (
        _as_cartesian_mode_matrix, _get_hcore_mo, _get_eri_mo,
        _one_electron_ao_to_mo, _eri_ao_to_mo,
        _one_electron_orbital_response as hr, _eri_orbital_response as vr,
        _active_integral_derivatives_from_full_mo, _nuclear_repulsion_hessian)
    from pyqed.qchem.hf.hessian import _veff_from_eri
    from pyqed.qchem.mol import grad_nuc
    from .orbopt import generalized_fock, embed_rdm2
    from .projected_orbitals import projected_orbital_response

    if frame not in ('rhf-relaxed', 'rhf-projected'):
        raise ValueError('Shared CASCI curvature requires an RHF response frame')
    started = perf_counter()
    mol, mf, mo = mc.mol, mc.mf, mc.mo_coeff
    directions = np.eye(3*mol.natom) if modes is None else _as_cartesian_mode_matrix(modes, mol.natom)
    if not len(directions) or not np.all(np.isfinite(directions)):
        raise ValueError('At least one finite displacement direction is required')
    n, nmo = len(directions), mo.shape[1]
    from .integral_blocks import IntegralBlocks
    from pyqed.qchem.ao2mo import _transform_dense_general
    nocc = mc.ncore+mc.ncas
    source = next((getattr(owner, name) for owner in (mf, mol)
                   for name in ('eri_s8', 'eri') if getattr(owner, name, None) is not None
                   and np.ndim(getattr(owner, name)) in (1, 4)), None)
    blocks = direct_contraction and source is not None and not np.iscomplexobj(mo)
    h = _get_hcore_mo(mc, mo)
    v = IntegralBlocks(source, mo, nocc) if blocks else _get_eri_mo(mc, mo)
    s = mf.get_ovlp()
    s1 = one(mol, directions, 'overlap', order=1, backend=backend)
    h1 = one(mol, directions, 'hcore', order=1, backend=backend)
    h2 = one(mol, directions, 'hcore', order=2, backend=backend) if order == 2 else None
    s2 = one(mol, directions, 'overlap', order=2, backend=backend) if order == 2 else None
    dm0 = mf.make_rdm1()
    densities = []
    for state in ([] if matrix else states):
        d1 = mc.make_rdm1(state, with_core=True, with_vir=True, representation='mo')
        d2 = embed_rdm2(mc.make_rdm2(state, with_core=True), nmo)
        densities.append((d1, d2))
    density_pairs=[]
    if matrix and order == 2 and direct_contraction:
        from pyqed.qchem.nac.sacasscf import _symmetrized_transition_rdms_with_core
        for a,bra in enumerate(states):
            for b in range(a+1):
                ket=states[b]
                if projected:
                    d1,d2=mc.density_pair(bra,ket,nmo)
                elif a==b:
                    d1=mc.make_rdm1(bra,with_core=True,with_vir=True,representation='mo')
                    d2=embed_rdm2(mc.make_rdm2(bra,with_core=True),nmo)
                else:
                    d1,d2=_symmetrized_transition_rdms_with_core(mc,mc.ci[bra],mc.ci[ket],nmo=nmo)
                densities.append((d1,d2));density_pairs.append((a,b))
    f0 = (np.array([generalized_fock(h, v, *d, nocc=mc.ncore+mc.ncas) for d in densities])
          if order == 2 else None)
    ao_densities = ([(mo@d1@mo.T, _transform_dense_general(d2[:nocc,:nocc,:nocc,:nocc], (mo[:,:nocc].T,)*4)) for d1,d2 in densities]
                    if order == 2 else None)
    nr = len(states)
    nuclear = directions@np.asarray(grad_nuc(mol)).ravel()
    gradient = (np.eye(nr)[..., None]*nuclear if matrix else np.tile(nuclear, (nr,1)))
    if matrix and not projected:
        from pyqed.qchem.nac.sacasscf import FixedOrbitalCASCIDriver, ResponseBackend
        solver = _response_solver(mc)
        adapter = ResponseBackend(FixedOrbitalCASCIDriver(mf,mo,mc.ncore,mc.ncas),solver)
        roots = np.asarray(mc.ci)[states]
    hessian = (np.tile(directions@_nuclear_repulsion_hessian(mol).real@directions.T, (nr,1,1))
               if order == 2 else None)
    explicit_fock = np.empty((len(densities),n,nmo,nmo)) if order == 2 else None
    transport_fock = np.empty_like(explicit_fock) if order == 2 else None
    active_h, active_v = [], []
    with TemporaryDirectory(prefix='casci-response-') as directory:
        paths = [Path(directory)/f'{i}.npy' for i in range(n)]
        f1 = h1.copy()
        for i, direction in enumerate(directions):
            dv = eri(mol, direction[None], order=1, backend=backend)[0]
            f1[i] += _veff_from_eri(dv, dm0)
            np.save(paths[i], pack_eri_s4(dv))
        del dv
        rhf = mf.Hessian()
        from pyqed.qchem.orbital_response import OrbitalResponse
        orbital = OrbitalResponse.rhf(mf)
        first = rhf._first_order_mo_response_data(f1, s1, orbital_solver=orbital)
        first_residuals = orbital.residuals.copy()
        if progress: progress('rhf_response', dict(directions=n, max_residual=float(max(first_residuals))))
        rotation = mf.mo_coeff.T@s@mo
        if frame == 'rhf-projected':
            ref, ref_s = mc.active_projection_reference
            target = mc.alignment_target(directions) if projected else None
            k = projected_orbital_response(mf.mo_coeff, first['full_response'], None,
                s, s1, None, ref, ref_s, mo, mc.ncore, mc.ncas, mc.nelecas,
                align_active=projected and mc.align, alignment_target=target,
                orbital_order=getattr(mc, "orbital_order", None))[0]
        else:
            k = rotation.T@first['full_response']@rotation
        if matrix and order == 1:
            k = _procrustes_orbital_response(mc, directions, k, backend)
        for i in range(n):
            dh = _one_electron_ao_to_mo(h1[i], mo)
            dao = unpack_eri_s4(np.load(paths[i]), mol.nao)
            dv = (_transform_dense_general(dao, (mo, mo[:,:nocc], mo[:,:nocc], mo[:,:nocc]))
                  if blocks else _eri_ao_to_mo(dao, mo))
            del dao
            th = hr(h,k[i])
            tv = v.orbital_derivative(k[i]) if blocks else vr(v,k[i])
            if matrix and not projected:
                gradient[...,i] += _project_derivative(adapter, roots, dh+th, dv+tv)
            for a,(d1,d2) in enumerate(densities):
                if order == 2:
                    explicit_fock[a,i] = generalized_fock(dh,dv,d1,d2,nocc=mc.ncore+mc.ncas)
                    transport_fock[a,i] = generalized_fock(th,tv,d1,d2,nocc=mc.ncore+mc.ncas)
                if not matrix:
                    gradient[a,i] += np.einsum('pq,qp',dh+th,d1)+.5*np.einsum('pqrs,pqrs',dv+tv,d2[:,:nocc,:nocc,:nocc] if blocks else d2)
            if order == 2:
                ah,av = _active_integral_derivatives_from_full_mo((dh+th)[None],(dv+tv)[None],mc.ncore,mc.ncas)
                if projected:
                    from pyqed.qchem.geometric import _core_energy_derivative_from_full_mo
                    core = _core_energy_derivative_from_full_mo(dh+th, dv+tv, mc.ncore)
                    gradient[...,i] += mc.project_first(ah[0], av[0], core)
                else:
                    active_h.append(ah[0]);active_v.append(av[0])
        del dv,tv,th
        if order == 1:
            return gradient, None, np.empty((nr,0)), dict(total_seconds=perf_counter()-started,
                first_response_directions=n, ci_response_solves=0, eri_cache_bytes=0,
                rhf_first_response_residuals=first_residuals.tolist())
        residuals=[]
        solver = _response_solver(mc)
        if matrix:
            from .casci_matrix_curvature import CASCIMatrixCurvature
            workspace = CASCIMatrixCurvature(mc,states,directions,k,gradient,
                active_h,active_v,tolerance,maxiter,backend,projected=projected)
            gradient = workspace.gradient
            if progress: progress('matrix_gradient', dict(F=gradient.copy()))
            hessian = np.zeros((nr,nr,n,n))
            residuals = workspace.residuals
        for a,state in enumerate([] if matrix else states):
            actions = _first_derivative_actions(mc, solver, [mc.ci[state]], active_h, active_v)
            correction, residual = _casci_response(mc, solver, state, actions[:, 0], tolerance, maxiter)
            hessian[a] += correction+correction.T
            residuals.append(residual)
        del active_h,active_v
        solve = lambda rhs: orbital.solve(rhs.T, transpose=False).T
        pair_eri = prepare_eri_curvature(mol,backend=backend,max_bytes=cache_bytes)
        contracted = None
        contraction_seconds = 0.
        if direct_contraction and pair_eri is not None:
            stamp=perf_counter()
            if progress: progress('contracting_curvature', dict(observables=len(ao_densities)))
            contracted=pair_eri.contract(dm0,[.5*d2 for d1,d2 in ao_densities],directions)
            contraction_seconds=perf_counter()-stamp
            # Curvature kernels are no longer needed after small outputs exist.
            cache_used=pair_eri.workspace_bytes
            pair_eri=None
        else:
            cache_used=getattr(pair_eri,'workspace_bytes',0)
        setup = perf_counter()-started
        if progress: progress('prepared',dict(seconds=setup, directions=n, states=nr,
                                             eri_cache_bytes=getattr(pair_eri,'workspace_bytes',0)))
        timings=[]
        for x in range(n):
            vx = unpack_eri_s4(np.load(paths[x]),mol.nao)
            for y in range(x+1):
                stamp=perf_counter()
                vy = (vx if x==y else unpack_eri_s4(np.load(paths[y]),mol.nao))
                v2=None
                if contracted is not None:
                    f2=h2[x,y]+contracted[1][x,y]
                else:
                    if pair_eri is None:
                        pair=directions[[x]] if x==y else directions[[x,y]]
                        v2=eri(mol,pair,order=2,backend=backend)[0,0 if x==y else 1]
                    else:
                        v2=pair_eri(directions[x],directions[y])
                    f2=h2[x,y]+_veff_from_eri(v2,dm0)
                f2 += _veff_from_eri(vx, first['density_response'][y])
                f2 += _veff_from_eri(vy, first['density_response'][x])
                u2 = rhf._second_order_mo_response_data(first,f2,s2[x,y],pair=(x,y),orbital_solver=solve)['full_response'][0,0]
                if frame=='rhf-projected':
                    # Only this mixed coefficient jet is needed; diagonal jets
                    # do not enter its product-rule evaluation.
                    u=np.zeros((2,2,nmo,nmo));u[0,1]=u[1,0]=u2
                    ss=np.zeros((2,2,mol.nao,mol.nao));ss[0,1]=ss[1,0]=s2[x,y]
                    pair_target = None
                    if target is not None:
                        ij = [x, y]
                        pair_target = target[0], target[1][ij], target[2][np.ix_(ij, ij)]
                    k2=projected_orbital_response(mf.mo_coeff,first['full_response'][[x,y]],u,
                        s,s1[[x,y]],ss,ref,ref_s,mo,mc.ncore,mc.ncas,mc.nelecas,
                        align_active=projected and mc.align, alignment_target=pair_target,
                        orbital_order=getattr(mc, "orbital_order", None))[1][0,1]
                else:
                    k2=rotation.T@u2@rotation
                if matrix and not direct_contraction:
                    from pyqed.qchem.geometric import (
                        _one_electron_second_orbital_response as hr2,
                        _eri_second_orbital_response as vr2)
                    dh = _one_electron_ao_to_mo(h2[x,y],mo)
                    dh += hr(_one_electron_ao_to_mo(h1[x],mo),k[y])
                    dh += hr(_one_electron_ao_to_mo(h1[y],mo),k[x])+hr2(h,k[x],k[y],k2)
                    dv = _eri_ao_to_mo(v2,mo)
                    dv += vr(_eri_ao_to_mo(vx,mo),k[y])+vr(_eri_ao_to_mo(vy,mo),k[x])
                    dv += vr2(v,k[x],k[y],k2)
                    explicit = _project_derivative(adapter,roots,dh,dv)
                    explicit += np.eye(nr)*(directions[x]@_nuclear_repulsion_hessian(mol).real@directions[y])
                    hessian[:,:,x,y] = hessian[:,:,y,x] = workspace.pair(x,y,k2,explicit)
                    if progress: progress('matrix_pair', dict(x=x, y=y, G=hessian[:,:,x,y].copy()))
                    del dv
                explicit=np.zeros((nr,nr)) if matrix and direct_contraction else None
                for a,(d1,d2) in enumerate(ao_densities):
                    value=np.einsum('pq,qp',h2[x,y],d1)
                    value+=(contracted[0][a,x,y] if contracted is not None
                            else .5*np.einsum('pqrs,pqrs',v2,d2))
                    value+=2*np.einsum('pq,pq',explicit_fock[a,x],k[y])
                    value+=2*np.einsum('pq,pq',explicit_fock[a,y],k[x])
                    value+=2*np.einsum('pq,pq',transport_fock[a,x],k[y])
                    value+=2*np.einsum('pq,pq',f0[a],k2-k[x]@k[y])
                    if matrix:
                        bra,ket=density_pairs[a]
                        explicit[bra,ket]=explicit[ket,bra]=value
                    else:
                        hessian[a,x,y]+=value
                        if x!=y:hessian[a,y,x]+=value
                if matrix and direct_contraction:
                    explicit+=np.eye(nr)*(directions[x]@_nuclear_repulsion_hessian(mol).real@directions[y])
                    hessian[:,:,x,y]=hessian[:,:,y,x]=workspace.pair(x,y,k2,explicit)
                    if progress:progress('matrix_pair',dict(x=x,y=y,G=hessian[:,:,x,y].copy()))
                del v2
                timings.append(perf_counter()-stamp)
                if progress:progress('pair',dict(x=x,y=y,seconds=timings[-1]))
    return gradient,hessian,np.asarray(residuals),dict(setup_seconds=setup,
        pair_seconds=timings,total_seconds=perf_counter()-started,
        first_response_directions=n,ci_response_solves=0 if projected else n*nr,
        rhf_first_response_residuals=first_residuals.tolist(),
        eri_cache_bytes=cache_used,curvature_contraction_seconds=contraction_seconds,
        occupied_integral_blocks=blocks, batched_first_contraction=False,
        direct_contraction=direct_contraction,contracted_curvature=contracted is not None)


def _procrustes_orbital_response(mc, directions, response, backend):
    """Remove the active determinant-basis connection at the local anchor.

    Internal CI eigenvector rotations cancel in the aligned first derivative;
    the retained states need not span the entire CAS. No gap division is used.
    """
    from pyqed.qchem.basis_derivatives import one_index_one_electron_derivatives
    from pyqed.qchem.geometric import _parallel_transport_orbital_response
    cross = one_index_one_electron_derivatives(mc.mol, 'overlap', index='ket',
                                               directions=directions, backend=backend)
    mo = mc.mo_coeff
    cross = mo.T @ cross @ mo
    return _parallel_transport_orbital_response(response, cross,
        slice(mc.ncore, mc.ncore+mc.ncas))[0]


def _project_derivative(adapter, roots, h, eri):
    """Apply each derivative sigma once per ket, sharing all bra projections."""
    sigma = adapter.sigma_operator(h, eri)
    action = np.asarray([sigma(c) for c in roots])
    return roots @ action.T + np.eye(len(roots))*adapter.core_derivative(h, eri)
