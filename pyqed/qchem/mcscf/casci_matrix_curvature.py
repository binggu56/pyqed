"""Local Procrustes CASCI curvature from external first-order CI response.

Adaptation of projected eigenvector perturbation (Helgaker, Jorgensen and
Olsen, Wiley 2000, doi:10.1002/9781119019572) and polar alignment (Schonemann,
Psychometrika 31, 1, 1966, doi:10.1007/BF02289451). At the local anchor,
external second-order CI vectors cancel; their normalization contribution
is retained. This is not a distant-reference or CASSCF response formula.
"""
import numpy as np
from .casci_derivatives import _first_derivative_actions, _response_solver, _sigma


def overlap_derivative(mc, bra, ket, bx, by=None, bxy=None):
    """Contract local physical CAS overlap jets without determinant-pair arrays.

    Uses det(Bcc)^2 times the exterior power of the active Schur complement.
    Only active 1/2 transition densities are formed; inactive-core terms are
    explicit. B(0)=I; B jets are reference-to-moving MO overlaps, not metrics.
    """
    d1 = mc._transition_density(bra, ket, 1)
    d2 = None if by is None else mc._transition_density(bra, ket, 2)
    return _overlap_from_densities(mc, np.dot(bra, ket), d1, bx, by, bxy, d2)


def _overlap_from_densities(mc, scalar, d1, bx, by=None, bxy=None, d2=None):
    c, a = slice(0,mc.ncore), slice(mc.ncore,mc.ncore+mc.ncas)
    tx = 2*np.trace(bx[c,c])
    one = lambda b: np.einsum('pq,...pq->...',b,d1)
    lx = one(bx[a,a])
    if by is None:
        return tx*scalar+lx
    ty = 2*np.trace(by[c,c])
    txy = 2*np.trace(bxy[c,c])+tx*ty-2*np.trace(bx[c,c]@by[c,c])
    active_xy = bxy[a,a]-bx[a,c]@by[c,a]-by[a,c]@bx[c,a]
    return (txy*scalar+tx*one(by[a,a])+ty*lx+one(active_xy)
            + np.einsum('pq,rs,...pqrs->...',bx[a,a],by[a,a],d2))


def prepare_overlap_jets(mc, roots, responses, directions):
    """Contract fixed CI transition densities once for all mixed mode pairs."""
    def densities(ket):
        return np.array([[mc._transition_density(a,b,1) for b in ket] for a in roots])
    norms = roots @ roots.T
    d1 = densities(roots)
    d2 = np.array([[mc._transition_density(a,b,2) for b in roots] for a in roots])
    first = [_overlap_from_densities(mc,norms,d1,b)+roots@ci.T
             for b,ci in zip(directions,responses)]
    cross = []
    for ci in responses:
        transition = densities(ci)
        norm = roots @ ci.T
        cross.append([_overlap_from_densities(mc,norm,transition,b) for b in directions])
    def jets(x,y,bxy,cxy):
        mixed = _overlap_from_densities(mc,norms,d1,directions[x],directions[y],bxy,d2)
        return first[x], first[y], mixed+cross[y][x]+cross[x][y]+roots@cxy.T
    return jets


def polar_curvature(energy, hx, hy, hxy, sx, sy, sxy):
    """Mixed derivative of polar(S) H polar(S)† at S=I."""
    ux,uy = .5*(sx-sx.conj().T),.5*(sy-sy.conj().T)
    px,py = .5*(sx+sx.conj().T),.5*(sy+sy.conj().T)
    z = sxy-ux@py-uy@px
    uxy = .5*(z-z.conj().T)+.5*(ux@uy+uy@ux)
    value = hxy+uxy@energy+energy@uxy.conj().T+ux@energy@uy.conj().T+uy@energy@ux.conj().T
    return value+ux@hy+hy@ux.conj().T+uy@hx+hx@uy.conj().T


class CASCIMatrixCurvature:
    """First-response workspace for serial, bounded-memory coordinate pairs.

    No determinant-count cutoff or second CI solve. The CI resolvents act on
    the full determinant space with the retained roots projected out. State
    selection must be an isolated cluster; all internal degeneracies must be
    retained. Nuclear frame and coordinate directions are fixed in the lab.
    """
    def __init__(self, mc, states, directions, k, raw_first, active_h, active_v,
                 tolerance, maxiter, backend, *, projected=False):
        from pyqed.qchem.basis_derivatives import one_index_one_electron_derivatives
        from .casci_derivatives import _casci_response
        self.mc, self.states, self.directions, self.k = mc,states,directions,k
        self.roots = np.asarray(mc.ci)[states]
        self.energy = np.diag(np.asarray(mc.e_tot)[states])
        self.raw_first = raw_first
        self.backend = backend
        self.projected = projected
        if projected:
            self.first_action, self.response, self.residuals = mc.first_response()
        else:
            self.solver = _response_solver(mc)
            self.first_action = _first_derivative_actions(mc, self.solver, self.roots, active_h, active_v)
            responses,residuals=[],[]
            for i, state in enumerate(states):
                x,r = _casci_response(mc, self.solver, state, self.first_action[:, i],
                                      tolerance, maxiter, project_roots=self.roots, return_vectors=True)
                responses.append(x);residuals.append(r)
            self.response = np.asarray(responses).transpose(1,0,2)
            self.residuals = np.asarray(residuals)
        mo = mc.mo_coeff
        cross = one_index_one_electron_derivatives(mc.mol,'overlap',index='ket',
            directions=directions,backend=backend)
        self.cross = mo.T@cross@mo
        self.b1 = self.cross+k
        self.s1 = np.asarray([self.overlap(b) for b in self.b1])
        self.gradient = np.empty_like(raw_first)
        for i,sx in enumerate(self.s1):
            u = .5*(sx-sx.T)
            self.gradient[...,i] = raw_first[...,i]+u@self.energy+self.energy@u.T

    def overlap(self,bx,by=None,bxy=None,ket=None):
        ket=self.roots if ket is None else ket
        return np.asarray([[overlap_derivative(self.mc,c,d,bx,by,bxy)
                            for d in ket] for c in self.roots])

    def pair(self,x,y,k2,explicit):
        from pyqed.qchem.basis_derivatives import one_index_one_electron_derivatives
        xa,xb = self.response[x],self.response[y]
        normalization = -.5*(xa@xb.T+xb@xa.T)
        cross = xa@self.first_action[y].T+xb@self.first_action[x].T
        if self.projected:
            h0xb = xb @ self.mc.hamiltonian.T
        else:
            h0xb = np.asarray([_sigma(self.solver)(c)+self.mc.e_core*c for c in xb])
        hxy = explicit+cross+cross.T+xa@h0xb.T+h0xb@xa.T
        hxy += normalization@self.energy+self.energy@normalization.T
        pair = self.directions[[x]] if x==y else self.directions[[x,y]]
        cross2 = one_index_one_electron_derivatives(self.mc.mol,'overlap',index='ket',
            order=2,directions=pair,backend=self.backend)[0,0 if x==y else 1]
        mo=self.mc.mo_coeff
        bxy = mo.T@cross2@mo+self.cross[x]@self.k[y]+self.cross[y]@self.k[x]+k2
        sxy = self.overlap(self.b1[x],self.b1[y],bxy)
        sxy += self.overlap(self.b1[x],ket=xb)+self.overlap(self.b1[y],ket=xa)+normalization.T
        result=polar_curvature(self.energy,self.raw_first[...,x],self.raw_first[...,y],
                               hxy,self.s1[x],self.s1[y],sxy)
        if not np.allclose(result,result.T,atol=1e-8,rtol=0):
            raise RuntimeError('CASCI Procrustes Hessian lost Hermiticity')
        return result
