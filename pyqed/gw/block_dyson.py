"""Local matrix-Dyson blocks and their analytic nuclear response.

Implicit differentiation of the mean-field Hamiltonian plus the block-local
exchange correction and correlation self-energy, retaining off-diagonal
self-energy within chosen orbital blocks. The Hermitian orbital-space
operator uses the polar orthogonalization of Euclidean-normalized primary
Dyson vectors. This is a local block approximation, not self-consistent GW
or a replacement of the frequency-dependent self-energy by a frozen block.
All mean-field inter-block couplings are retained; correlation couplings
between different reference blocks are omitted. The blocks remain fixed
in the local reference-projected frame during differentiation.
See Schoenemann, Psychometrika 31, 1 (1966), doi:10.1007/BF02289451 for
polar alignment, and Loewdin, JCP 19, 1396 (1951), doi:10.1063/1.1748067
for Hermitian effective-Hamiltonian partitioning; this implementation uses
implicit nonlinear roots rather than Loewdin's perturbative construction.
"""
import numpy as np
from .response import _Jet, _FirstJet, _contract, _sqrt, _second_entries, _second_shape
from .subspace_response import inverse, self_energy
from .pes import _select_eigenpair
from .response_storage import reference_value, reference_stage


def _spectral_terms(energy, poles, couplings, no, group):
    """Pole centers and couplings in the internal occupied/virtual eigenbasis."""
    terms = []
    w, v = (np.diag(poles), None) if np.count_nonzero(poles-np.diag(np.diag(poles))) == 0 else np.linalg.eigh(poles)
    for region, sign in ((slice(0,no),1), (slice(no,None),-1)):
        block=energy[region,region]
        c=couplings[region][:,group,:]
        if np.count_nonzero(block-np.diag(np.diag(block))) == 0:
            e=np.diag(block)
        else:
            e,u=np.linalg.eigh(block)
            c=np.einsum('ri,rpL->ipL',u,c,optimize=True)
        if v is not None:c=np.einsum('ipL,LK->ipK',c,v,optimize=True)
        terms.append(((e[:,None]-sign*w).ravel(),c.transpose(0,2,1).reshape(-1,len(group))))
    return terms


def _spectral_block(energy, poles, couplings, no, group, eta=0.):
    """Reuse the full internal spectrum; never build an arrowhead matrix."""
    terms=_spectral_terms(energy,poles,couplings,no,group)
    def evaluate(omega):
        sigma = np.zeros((len(group),len(group)))
        slope = np.zeros_like(sigma)
        for centers, c in terms:
            den = omega-centers+1j*eta if eta else omega-centers
            if np.min(abs(den)) < 1e-12:
                raise ValueError('Matrix Dyson root meets a screening pole.')
            sigma += (2*c.T@(c/den[:,None])).real
            slope -= (2*c.T@(c/den[:,None]**2)).real
        return sigma,slope
    evaluate.poles=np.unique(np.concatenate([t[0] for t in terms]))
    if eta==0:
        evaluate.spectral=(np.concatenate([p for p,c in terms]),
                           np.sqrt(2)*np.concatenate([c for p,c in terms]))
    return evaluate


def solve_block(energy, poles, couplings, no, group, seeds, *,
                static_shift=None, eta=0., allow_degenerate=False):
    """Solve primary block roots; require independent Dyson vectors.

    Optional static shift acts only on the external block, never the internal
    PBE screening energies. Finite eta uses the real broadened self-energy.
    For degenerate blocks initialize distinct branches from the full block at
    the mean seed and keep their ordered Hermitian eigenvalue branches during
    root iteration; equal roots with independent vectors define a valid operator.
    Real-pole interval constraints apply only at zero broadening. At finite
    eta the real self-energy is smooth across those pole centers; Newton steps
    retain the trust cap without artificial walls. Signed steps and a sign
    bracket safeguard finite-eta Newton iterations through residual turning
    points. Every converged root must have positive residue and a small full
    eigenpair residual; this does not enumerate all satellite branches.
    """
    if not np.isfinite(eta) or eta < 0:raise ValueError('eta must be nonnegative.')
    evaluate = _spectral_block(energy,poles,couplings,no,group,eta=eta)
    bare = energy[np.ix_(group,group)]
    if static_shift is not None:bare=bare+static_shift[np.ix_(group,group)]
    initial = np.eye(len(group))
    if allow_degenerate:
        from scipy.optimize import linear_sum_assignment
        values,initial=np.linalg.eigh(bare+evaluate(float(np.mean(seeds)))[0])
        rows,cols=linear_sum_assignment(abs(np.asarray(seeds)[:,None]-values[None,:]))
        branches=cols[np.argsort(rows)]
        initial=initial[:,branches]
    roots, vectors = [], []
    for k, seed in enumerate(seeds):
        lower=np.searchsorted(evaluate.poles,seed)
        lo=evaluate.poles[lower-1] if eta==0 and lower else -np.inf
        hi=evaluate.poles[lower] if eta==0 and lower<len(evaluate.poles) else np.inf
        omega = float(seed);vector = initial[:,k]
        for fraction in ([1.] if allow_degenerate else np.linspace(0,1,9)):
            bracket_lo, bracket_hi = -np.inf, np.inf
            for iteration in range(80):
                sigma, slope = evaluate(omega)
                # Switch on the off-diagonal block continuously.
                matrix = bare+sigma
                matrix = np.diag(np.diag(matrix))+fraction*(matrix-np.diag(np.diag(matrix)))
                slope = np.diag(np.diag(slope))+fraction*(slope-np.diag(np.diag(slope)))
                if allow_degenerate:
                    # Ordered Hermitian eigenvalues stay continuous through
                    # avoided crossings; overlap selection can jump branches
                    # as their eigenvectors rotate with frequency.
                    values, basis = np.linalg.eigh(matrix)
                    value, vector = values[branches[k]], basis[:,branches[k]]
                else:
                    value, vector = _select_eigenpair(matrix,vector)
                residual = value-omega
                if abs(residual)<2e-13:break
                denominator = 1-vector@slope@vector
                if eta:
                    # A broadened residual can turn before reaching its root.
                    # Walk through that region, then safeguard Newton by the
                    # sign bracket. Residue positivity is a root condition.
                    if residual > 0: bracket_lo = omega
                    else: bracket_hi = omega
                    step = (np.clip(residual/denominator, -.002, .002)
                            if denominator > 0 else np.copysign(.002, residual))
                    trial = omega + step
                    if not bracket_lo < trial < bracket_hi:
                        trial = .5*(bracket_lo+bracket_hi)
                    omega = trial
                else:
                    if denominator<=0:raise ValueError('Nonpositive Dyson residue.')
                    step=np.clip(residual/denominator,max(-.002,.45*(lo-omega)),min(.002,.45*(hi-omega)))
                    omega += step
            else:raise ValueError('Matrix Dyson branch did not converge.')
        roots.append(omega);vectors.append(vector)
    roots=np.array(roots);vectors=np.column_stack(vectors)
    if len(group)>1 and ((not allow_degenerate and np.min(abs(roots[:,None]-roots[None,:])+np.eye(len(group)))<1e-8)
                         or np.linalg.cond(vectors)>1e6):
        raise ValueError('Matrix Dyson roots coalesce; use a degenerate-subspace response.')
    for omega,vector in zip(roots,vectors.T):
        sigma,slope=evaluate(omega)
        if 1-vector@slope@vector<=0:
            raise ValueError('Nonpositive Dyson residue.')
        if np.linalg.norm((bare+sigma)@vector-omega*vector)>1e-10:
            raise ValueError('Matrix Dyson eigenpair residual exceeds tolerance.')
    return roots,vectors


def block_operator(roots, vectors):
    """Hermitian representation with the nonlinear roots as its eigenvalues."""
    u,_,vh=np.linalg.svd(vectors)
    rotation=u@vh
    return (rotation*roots)@rotation.T


def root_response(matrix, metric, vector, driving):
    """Implicit first response of one normalized nonlinear Dyson eigenpair."""
    size=len(vector)
    frequency=np.einsum('i,xij,j->x',vector,driving,vector)/(vector@metric@vector)
    total=driving-frequency[:,None,None]*metric
    bordered=np.block([[matrix,vector[:,None]],[vector[None,:],np.zeros((1,1))]])
    vectors=np.array([np.linalg.solve(bordered,np.r_[-a@vector,0.])[:size] for a in total])
    return frequency,vectors


def operator_response(roots, vectors, rd, vd, rh=None, vh=None):
    """Reuse the polar effective-operator response for forward and adjoint paths."""
    vjet=_FirstJet(vectors,vd) if vh is None else _Jet(vectors,vd,vh)
    rjet=_FirstJet(np.diag(roots),np.array([np.diag(r) for r in rd])) if rh is None else _Jet(
        np.diag(roots),np.array([np.diag(r) for r in rd]),
        np.array([[np.diag(r) for r in row] for row in rh]))
    gram=_contract('ki,kj->ij',vjet,vjet)
    polar=_contract('ij,jk->ik',vjet,inverse(_sqrt(gram)))
    return _contract('ik,kl,jl->ij',polar,rjet,polar)


def matrix_quasiparticles(bse, energy, poles, couplings, groups, shift=None):
    """First and second implicit root/vector derivatives, without differences."""
    n=energy.n;nm=len(energy.v);kind=type(energy)
    # Keep all mean-field couplings and apply self-energy corrections within blocks.
    result=(kind(energy.v.copy(),energy.d.copy()) if energy.h is None else
            kind(energy.v.copy(),energy.d.copy(),energy.h.copy()))
    bare = energy if shift is None else energy + shift
    residuals=[]
    for group in groups:
        with reference_stage('dyson_block'):
            roots, vectors=reference_value('roots', lambda: solve_block(
                energy.v,poles.v,couplings.v,bse.nocc,group,np.asarray(bse.e_qp)[group],
                static_shift=None if shift is None else shift.v))
        size=len(group);ix=np.ix_(group,group)
        vd=np.empty((n,size,size));rd=np.empty((n,size))
        vh=None if energy.h is None else np.empty((*_second_shape(n),size,size))
        rh=None if energy.h is None else np.empty((*_second_shape(n),size))
        for k,omega in enumerate(roots):
            u=vectors[:,k];sigma,sw,sww=self_energy(omega,energy,poles,couplings,bse.nocc,group)
            t=bare.v[ix]+sigma.v-omega*np.eye(size)
            residuals.append(float(np.linalg.norm(t@u)))
            metric=np.eye(size)-sw.v;den=u@metric@u
            border=np.block([[t,u[:,None]],[u[None,:],np.zeros((1,1))]])
            first=bare.d[:,group][:,:,group]+sigma.d
            rd[:,k],vd[:,:,k]=root_response(t,metric,u,first)
            total=first-rd[:,k,None,None]*metric
            if rh is not None:
                for a,b,x,y in _second_entries(n):
                    second=(bare.h[a,b][ix]+sigma.h[a,b]+sw.d[x]*rd[y,k]
                            +sw.d[y]*rd[x,k]+sww*rd[x,k]*rd[y,k])
                    rhs=total[x]@vd[y,:,k]+total[y]@vd[x,:,k]+second@u
                    rh[a,b,k]=(u@rhs)/den
                    vh[a,b,:,k]=np.linalg.solve(border,np.r_[-rhs+metric@u*rh[a,b,k],
                                                           -vd[x,:,k]@vd[y,:,k]])[:size]
        block=operator_response(roots,vectors,rd,vd,rh,vh)
        result.v[ix]=block.v
        for i,p in enumerate(group):
            for j,q in enumerate(group):
                result.d[:,p,q]=block.d[:,i,j]
                if result.h is not None:result.h[:,:,p,q]=block.h[:,:,i,j]
    return result,residuals


def prepare(bse, tolerance):
    """Prepare a matching block-QP BSE reference before solving excitations."""
    from .subspace_response import orbital_groups
    from .quasiparticle import spectrum
    if bse.gw is None or bse.gw.freq_int!='exact':
        raise ValueError('Block Dyson BSE currently requires exact spectral GW.')
    if bse.gw.method != 'g0w0' or bse.screening != 'TDH' or bse.gw.eta != 0:
        raise ValueError('Block Dyson BSE requires real, zero-broadening G0W0/TDH.')
    if bse.e_qp is None or not np.allclose(bse.e_qp,bse.gw.e_qp,atol=1e-12,rtol=0):
        raise ValueError('Prepare from the converged GW quasiparticle reference.')
    if bse.orbital_window is not None:
        raise ValueError('Block Dyson response requires the complete orbital space.')
    if bse.screening_energies=='qp':
        raise ValueError('Block Dyson BSE currently requires mean-field screening gaps.')
    if not np.isfinite(tolerance) or tolerance<=0:raise ValueError('Positive block tolerance required.')
    groups=orbital_groups(bse._scf.mo_energy,bse.nocc,tolerance)
    spec=spectrum(bse.gw);energy=np.diag(bse._scf.mo_energy);poles=np.diag(spec.poles)
    shift = None
    if hasattr(bse._scf, 'xc'):
        from .gw import _sigma_x_matrix
        if bse._scf.xc.lower() != 'pbe0':
            raise NotImplementedError('Molecular hybrid block response supports PBE0.')
        shift = (_sigma_x_matrix(bse.gw) - bse.gw.v_mf)[::2, ::2]
    matrix=energy.copy()
    for group in groups:
        roots,vectors=solve_block(energy,poles,spec.couplings,bse.nocc,group,bse.e_qp[group],static_shift=shift)
        matrix[np.ix_(group,group)]=block_operator(roots,vectors)
    bse.qp_blocks=groups;bse.qp_matrix=matrix
    bse.e=None;bse._xy=None;bse._x=None;bse._y=None
    bse.excitation_energies=None
    bse.clear_derivative_cache()
    return bse
