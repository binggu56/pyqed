"""State-contracted LDA energy/PWA adjoints, without A/B derivative matrices.

Adapts Furche--Ahlrichs, JCP 117, 7433 (2002), doi:10.1063/1.1508368,
and Zhang--Herbert PWA Eq. (33), JCP 142, 064109 (2015),
doi:10.1063/1.4907376. Preserves the forward PyQED equations, including
moving-grid and orbital-connection terms. No quadratic transition response,
GGA/hybrids, embedding, complex orbitals or degenerate-state treatment.
"""
from time import perf_counter
import numpy as np
from .dft.xc import eval_xc, eval_fxc, eval_kxc, xc_type, hybrid_coeff, RHO_CUTOFF
from .dft.grid import becke_weight_response
from .basis_derivatives import _ao_atom_indices
from .eri_response import CoulombIntegrals
from .orbital_response import OrbitalResponse
from .tddft_nac import _xy


class TDDFTResponse:
    """Geometry-local adjoint owner; see module references and restrictions.

    CPKS uses dense LU for small spaces and iterative response for larger ones.
    Ground/excited PWA sources use the orbital connection directly and retain
    the full orbital adjoint relaxation.
    CD nuclear contractions share a compiled shell pass; RI primitives stream
    coordinate by coordinate. No nuclear finite differences are used.
    Uniform translation is projected out of NACs, not a full ETF treatment.
    """

    def __init__(self, td):
        self.td, self.mf, self.mol = td, td._scf, td.mol
        self.success = False
        self.timings = {}

    def run(self, *, with_nac=False):
        self.success = False
        started = perf_counter()
        td, mf, mol = self.td, self.mf, self.mol
        if not hasattr(mf, 'xc') or xc_type(mf.xc) != 'LDA' or hybrid_coeff(mf.xc):
            raise NotImplementedError('Analytic TDDFT adjoints require pure LDA RKS.')
        if (getattr(td, 'with_solvent', None) is not None or getattr(mf, 'with_solvent', None) is not None
                or getattr(mf, '_embedding_coords', None) is not None):
            raise NotImplementedError('TDDFT adjoints do not support solvent or embedding.')
        if not mf.converged:
            raise RuntimeError('Converge RKS before evaluating TDDFT response.')
        if np.iscomplexobj(mf.mo_coeff) or not np.all(mf.mo_occ[mf.mo_occ > 0] == 2):
            raise NotImplementedError('TDDFT adjoints require real closed-shell orbitals.')
        if len(td.e) > 1 and np.min(abs(np.diff(np.sort(td.e)))) < 1e-8:
            raise ValueError('Degenerate excited-state gradients require a subspace treatment.')
        ground = mf._gradient_driver(shared=True)
        include_ground = ground.cached is None
        ground._ensure_ao_grad()
        grid, coeff, eps, dm = mf.grid, mf.mo_coeff, mf.mo_energy, mf.dm
        phi, weights = np.asarray(grid.ao), np.asarray(grid.weights)
        rho = np.einsum('gu,uv,gv->g', phi, dm, phi, optimize=True)
        exc, potential = eval_xc(rho, mf.xc)
        fxc = eval_fxc(rho, mf.xc)
        response_fxc = np.where(rho > RHO_CUTOFF, fxc, 0.)
        kxc = np.where(rho > RHO_CUTOFF, eval_kxc(rho, mf.xc), 0.)
        eri = CoulombIntegrals(mol)
        orbital = self.orbital = OrbitalResponse(mf, eri, response_fxc)
        self.timings['orbital_operator'] = perf_counter()-started
        co, cv = orbital.co, orbital.cv
        occ, vir = orbital.occ, orbital.vir
        no, nv = len(occ), len(vir)
        xy = [tuple(a.T for a in _xy(x, y, no, nv)) for x, y in td.xy]
        observables = []
        for i, (x, y) in enumerate(xy):
            observables.append((i+1, i+1, x, y, x, y, 1.))
        if with_nac:
            for j, (x, y) in enumerate(xy):
                observables.append((0, j+1, x, y, x, y, 0.))
            for i in range(len(xy)):
                for j in range(i+1, len(xy)):
                    observables.append((i+1, j+1, *xy[i], *xy[j], 1/(td.e[j]-td.e[i])))
        # Each entry is an observable's primitive sensitivity, not a derivative matrix.
        sensitivities, rhs = [], []
        for i, j, x, y, v, w, scale in observables:
            h, connection = np.zeros((len(eps), len(eps))), np.zeros((len(eps), len(eps)))
            if i == 0:
                connection[np.ix_(occ, vir)] = np.sqrt(2.)*(x-y)
                # Ground/excited PWA has only the orbital connection before
                # relaxation. Its CPKS solution still enters all derivatives.
                rhs.append(-connection[np.ix_(occ, vir)].T)
                sensitivities.append([h, -connection, coeff@connection@coeff.T,
                                      np.zeros_like(phi), np.zeros_like(weights),
                                      None, None, scale])
                continue
            h[np.ix_(vir, vir)] = scale*(x.T@v+y.T@w)
            h[np.ix_(occ, occ)] = -scale*(v@x.T+w@y.T)
            if i != j:
                connection[np.ix_(occ, occ)] = -(v@x.T+y@w.T)
                connection[np.ix_(vir, vir)] = x.T@v+w.T@y
            h = (h+h.T)*.5
            a = coeff @ h @ coeff.T
            ubar = eps[:, None]*(h+h.T)+connection
            left, right = x+y, v+w
            dl, dr = co @ left @ cv.T, co @ right @ cv.T
            bl, br = 2*scale*eri.j(dr), 2*scale*eri.j(dl)
            cobar = bl @ cv @ left.T + br @ cv @ right.T
            cvbar = bl.T @ co @ left + br.T @ co @ right
            dmbar = eri.j(a)
            phibar, weightbar = np.zeros_like(phi), np.zeros_like(weights)
            for section, p, weight in orbital.blocks():
                po, pv = p@co, p@cv
                po_left, pv_left = po@left, pv@left.T
                po_right, pv_right = (po_left, pv_left) if i == j else (po@right, pv@right.T)
                l = np.einsum('ga,ga->g', po_left, pv)
                r = l if i == j else np.einsum('ga,ga->g', po_right, pv)
                lb, rb = 2*scale*weight*fxc[section]*r, 2*scale*weight*fxc[section]*l
                pob = lb[:, None]*pv_left+rb[:, None]*pv_right
                pvb = lb[:, None]*po_left+rb[:, None]*po_right
                cobar += p.T@pob
                cvbar += p.T@pvb
                rhob = 2*scale*weight*kxc[section]*l*r
                arho = np.einsum('gu,gu->g', p@a, p)
                dmbar += p.T@((rhob + weight*response_fxc[section]*arho)[:, None]*p)
                phibar[section] = pob@co.T+pvb@cv.T+2*rhob[:, None]*(p@dm)
                weightbar[section] = 2*scale*fxc[section]*l*r
            cobar += 2*(dmbar+dmbar.T)@co
            ubar[:, occ] += coeff.T@cobar
            ubar[:, vir] += coeff.T@cvbar
            rhs.append(ubar[np.ix_(vir, occ)]-ubar[np.ix_(occ, vir)].T)
            smbar = -.5*ubar
            smbar[np.ix_(vir, occ)] = 0.
            smbar[np.ix_(occ, vir)] = -ubar[np.ix_(occ, vir)]
            sensitivities.append([a, smbar, coeff@connection@coeff.T, phibar, weightbar, dl, dr, scale])
        z = orbital.solve(np.asarray(rhs))
        pairs = [[(.5, dm, dm)]] if include_ground else []
        for alpha, (a, smbar, ketbar, phibar, weightbar, dl, dr, scale) in enumerate(sensitivities):
            za = cv@z[alpha]@co.T
            a -= za
            smbar[np.ix_(vir, occ)] += z[alpha]*eps[occ]
            smbar[np.ix_(occ, occ)] += 2*co.T@orbital.density_response(za)@co
            for section, p, weight in orbital.blocks():
                arho = np.einsum('gu,uv,gv->g', p, a, p, optimize=True)
                phibar[section] += (weight*potential[section])[:, None]*(p@(a+a.T))
                phibar[section] += (2*weight*response_fxc[section]*arho)[:, None]*(p@dm)
                weightbar[section] += potential[section]*arho
            pairs.append([(1., a, dm)])
            if scale:
                pairs[-1].append((2*scale, dl, dr))
        self.timings['electronic_adjoints'] = perf_counter()-started-self.timings['orbital_operator']
        factor_started = perf_counter()
        integral_gradients = eri.contract_derivatives(pairs)
        self.timings['integral_derivatives'] = perf_counter()-factor_started
        explicit_started = perf_counter()
        overlap = ground.get_ovlp()
        hcore = ground.hcore_generator()
        self.timings['one_electron_derivatives'] = perf_counter()-explicit_started
        owners = _ao_atom_indices(mol)
        moving = getattr(grid, 'moves_with_atoms', False)
        grid_started = perf_counter()
        dw = (becke_weight_response(grid.coords, mol.atom_coords(), grid.owners, grid.local_weights)
              if moving else None)
        self.timings['grid_weights'] = perf_counter()-grid_started
        contraction_started = perf_counter()
        values = integral_gradients.copy()
        hbars = np.array(([dm] if include_ground else []) + [s[0] for s in sensitivities])
        sbars = np.array(([-ground.make_rdm1e()] if include_ground else [])
                         + [coeff@s[1]@coeff.T for s in sensitivities])
        kbars = np.array(([np.zeros_like(dm)] if include_ground else []) + [s[2] for s in sensitivities])
        for atom in range(mol.natom):
            dh = hcore(atom)
            for axis in range(3):
                ds = overlap[atom, axis]+overlap[atom, axis].T
                values[:, atom, axis] += np.einsum('opq,pq->o', hbars, dh[axis])
                values[:, atom, axis] += np.einsum('opq,pq->o', sbars, ds)
                values[:, atom, axis] += np.einsum('opq,pq->o', kbars, overlap[atom, axis].T)
        # Reduce AO-center and moving-grid contributions once per point block,
        # rather than constructing a full dphi for every nuclear coordinate.
        for section, p, weight in orbital.blocks():
            ground_phi = [2*(weight*potential[section])[:, None]*(p@dm)] if include_ground else []
            phibars = np.array(ground_phi + [s[3][section] for s in sensitivities])
            ao_force = np.einsum('ogp,xgp->opx', phibars, grid.ao_grad[:, section], optimize=True)
            for atom in range(mol.natom):
                values[:, atom] -= ao_force[:, owners == atom].sum(axis=1)
            if moving:
                point_force = np.einsum('ogp,xgp->ogx', phibars, grid.ao_grad[:, section], optimize=True)
                point_owners = grid.owners[section]
                for obs in range(len(values)):
                    for axis in range(3):
                        values[obs, :, axis] += np.bincount(point_owners,
                            weights=point_force[obs, :, axis], minlength=mol.natom)
                ground_weights = [rho[section]*exc[section]] if include_ground else []
                weightbars = np.array(ground_weights + [s[4][section] for s in sensitivities])
                values += np.einsum('og,agx->oax', weightbars, dw[:, section], optimize=True)
        self.timings['primitive_contractions'] = perf_counter()-contraction_started
        self.gradients = np.empty((len(xy)+1, mol.natom, 3))
        if include_ground:
            self.gradients[0] = values[0] + ground.nuclear()
            values = values[1:]
        else:
            self.gradients[0] = ground.cached
        self.gradients[1:] = values[:len(xy)] + self.gradients[0]
        self.couplings = None
        if with_nac:
            raw = np.zeros((len(xy)+1, len(xy)+1, mol.natom, 3))
            for alpha, (i, j, *_) in enumerate(observables[len(xy):], len(xy)):
                raw[i, j], raw[j, i] = values[alpha], -values[alpha]
            self.raw_couplings = raw
            self.couplings = (raw-raw.mean(axis=2, keepdims=True)).reshape(len(xy)+1, len(xy)+1, -1)
        if include_ground:
            ground.store(self.gradients[0])
        self.timings['explicit_derivatives'] = perf_counter()-explicit_started
        self.timings['total'] = perf_counter()-started
        self.success = True
        return self
