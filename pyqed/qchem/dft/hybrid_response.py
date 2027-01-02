"""Relaxed derivatives of global and range-separated hybrid singlet TDA/RPA."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np

from pyqed.linalg import matmul
from .. import excited_orbital_response as orbital
from ..basis import _ri_storage
from ..basis_derivatives import _ao_atom_indices, _independent_center_directions
from ..eri_response import _ri_center_tasks
from ..excited_derivatives import _check_isolated_roots
from ..tddft_nac import _xy, _pwa_direction
from . import curvature
from .grid import (
    _HESS_ORDERS, _basis_and_transform, _prepare_basis_derivatives, _symmetric_ao_hessian,
    _geometry_density_response, _gga_basis_motion, _grid_partials, _owner_panels,
    _projected_potential,
    becke_weight_response, density_variables, potential,
)
from .xc import mixed_gga_kernel


def gradient(td, state, atoms):
    roots = [state - 1] if state else []
    gradients, _ = hybrid_response(td, atoms, roots)
    return gradients[-1]


def _pairs(left, right):
    """Contract all but the leading root indices."""
    return left.reshape(len(left), -1) @ right.reshape(len(right), -1).T


def _response_images(orbitals, density):
    """Find equivalent nuclear directions under verified Cartesian sign flips."""
    from .grid import _grid_sign_images

    mf = orbitals.mf
    mol, grid = mf.mol, mf.grid
    if orbitals.sr_response is None or not isinstance(mol.builtin_auxbasis, str):
        return None
    fits = orbitals.coulomb, orbitals.sr_response
    if any(fit._ri_info['metric_solver'] != 'cholesky' for fit in fits):
        return None
    for fit in fits:
        if fit._ri is None:
            fit._prepare_ri()
    operations = []
    checked = set()
    active = np.ones((mol.natom, 3), dtype=bool)
    for perm, xyz, ao, _ in _grid_sign_images(mol, grid, mf.dm):
        # A nondegenerate real state has a scalar character. Use the AO
        # transition matrix so rotations of degenerate MOs cancel.
        transformed = ao @ density @ ao.T
        phase = np.sign(np.einsum('ipq,ipq->i', transformed, density))
        if not np.allclose(transformed, phase[:, None, None]*density, atol=1e-10, rtol=0):
            continue
        if tuple(perm) not in checked:
            if not all(fit._ri_mask_invariant(perm) for fit in fits):
                continue
            checked.add(tuple(perm))
        operations.append((perm, xyz, np.r_[1., phase]))
        if np.all(phase == 1):
            active[perm == np.arange(mol.natom)] &= xyz == 1
    reps = []
    rows = np.full(mol.natom, -1)
    signs = np.ones((mol.natom, 3))
    phases = np.ones((len(density)+1, mol.natom))
    for atom in range(mol.natom):
        if rows[atom] >= 0:
            continue
        rows[atom] = len(reps)
        reps.append(atom)
        for perm, xyz, phase in operations:
            target = perm[atom]
            if rows[target] < 0:
                rows[target], signs[target], phases[:, target] = rows[atom], xyz, phase
    if active[reps].sum() >= 3*(mol.natom-1):
        return None
    return reps, rows, signs, phases, active


_TRANSITION_BYTES = 768 << 20


def _fitted_fields(orbitals, density, x, y, vx, vy, directions):
    """Apply both fits to transitions and, for few roots, to Fock adjoints.

    The Fock term for a pair of states is its OO/VV difference density
    contracted with F'. Move the self-adjoint J/K response onto that
    density once per pair, avoiding a full induced field per coordinate.
    """
    full, short = orbitals.coulomb, orbitals.sr_response
    grid = orbitals.mf.grid
    n, no, _ = x.shape
    count = n*(n + 1)//2
    panels = 2*n * max(fit._ri_occupied.nbytes for fit in (full, short))
    scratch = count * (4*density[0].nbytes + 8*grid.weights.nbytes)
    delta = oo = None
    if 2*count <= directions and panels + scratch <= _TRANSITION_BYTES:
        rows, cols = np.tril_indices(n)
        delta = np.zeros((count, *density.shape[1:]))
        oo = delta[:, :no, :no]
        for d, i, j in zip(delta, rows, cols):
            for v in (x, y):
                d[:no, :no] -= v[i] @ v[j].T
                d[no:, no:] += v[i].T @ v[j]
            d[:] = .5 * (d + d.T)
    fields = np.stack([2 * full.j(d) for d in density])
    if delta is not None:
        c = orbitals.mf.mo_coeff
        ao = c @ delta @ c.T
        jk = np.stack([full.j(d) for d in ao])
    for fit, scale in ((full, -orbitals.hyb), (short, orbitals.beta)):
        transition, difference = fit._transition_exchange(vx, vy, oo)
        fields += scale * transition
        if delta is not None:
            jk += (.5 * scale) * difference
    if delta is None:
        return fields, None

    return fields, (delta, jk)


def _fock_projection(orbitals, differences, n):
    """Contract induced fields with the unrelaxed state-pair densities."""
    delta, jk = differences
    grid = orbitals.mf.grid
    rows, cols = np.tril_indices(n)
    c = orbitals.mf.mo_coeff
    ao = c @ delta @ c.T
    variables = np.stack([density_variables(d, grid.ao, grid.ao_grad) for d in ao])
    xc = np.einsum('ixg,xyg->iyg', variables, orbitals.f)
    xc *= grid.weights

    def project(f1, ddm, induced):
        values = np.einsum('ipq,pq->i', delta, f1)
        values += np.einsum('ipq,pq->i', jk, ddm)
        values += np.einsum('ixg,xg->i', xc, induced)
        result = np.empty((n, n))
        result[rows, cols] = result[cols, rows] = values
        return result

    return project


def _pair_xc(orb, densities, dzbar, dwbar, *, transition=None, scale=1.):
    """Project the GGA response onto occupied columns and grid derivatives."""
    grid, co = orb.mf.grid, orb.co
    nao, no = co.shape
    n = len(densities)
    if transition is not None:
        rows, cols = np.tril_indices(len(transition))

    def contract(slices):
        result = np.zeros((n, nao, no))
        for sl in slices:
            ao, ag = grid.ao[sl], grid.ao_grad[:, sl]
            dz = np.stack([density_variables(dm, ao, ag) for dm in densities])
            dv = np.einsum('xyg,iyg->ixg', orb.f[:, :, sl], dz)
            if transition is not None:
                dv += 2 * mixed_gga_kernel(orb.z[:, sl], transition[:, :, sl],
                                          rows, cols, orb.xc[:, sl])
            dv *= grid.weights[sl]
            dzbar[:, :, sl] += scale * dv
            dwbar[:, sl] += scale * np.einsum('ixg,xg->ig', dz, orb.v[:, sl])
            panel = np.concatenate((ao[None], ag)).reshape(-1, nao)
            occupied = matmul(panel, co).reshape(4, len(ao), no)
            result += _projected_potential(dv, panel, occupied)
        return result

    per_point = 8 * (6*nao + (4+9*n)*no + 20*n)
    fields = np.zeros((n, nao, no))
    for part in _grid_partials(contract, len(grid.weights), 1024, orb.mf.mol.workers,
                               per_point, 2*fields.nbytes):
        fields += part
    return fields


def _pair_adjoints(pairs, differences):
    """Eliminate the VO response from all state pairs with one block solve.

    The first rows are unscaled excitation derivatives (lower triangle),
    followed by the ground-to-excited orbital connections. Only the former
    have explicit transition-density and third-kernel terms.
    """
    orb, x, y = pairs.orb, pairs.x, pairs.y
    c, eps, grid = orb.mf.mo_coeff, orb.mf.mo_energy, orb.mf.grid
    co, cv = orb.co, orb.cv
    n, no, nv = x.shape
    rows, cols = pairs.rows, pairs.cols
    m = len(rows)
    count = m if pairs.energies is None else m + n
    delta, jk = differences
    relaxed = np.zeros((count, len(c), len(c)))
    relaxed[:m] = c @ delta @ c.T
    dzbar = np.zeros((count+1, 4, len(grid.weights)))
    dwbar = np.zeros((count+1, len(grid.weights)))
    xc = _pair_xc(orb, relaxed[:m], dzbar[:m], dwbar[:m], transition=pairs.transition)

    # The coefficient of U in dC = C U. Keep both orientations of each
    # nonsymmetric transition, including the exchange acting on Y.
    amplitude = np.zeros_like(pairs.fields)
    amplitude[:, :no, no:] = x
    amplitude[:, no:, :no] = y.swapaxes(1, 2)
    h = c.T @ pairs.fields @ c
    ubar = 2 * eps[:, None] * delta
    for k, (t, i, j) in enumerate(zip(ubar, rows, cols)):
        for a, b in ((i, j), (j, i)):
            t += h[a] @ amplitude[b].T + h[a].T @ amplitude[b]
        t[:, :no] += 4 * c.T @ (jk[k] @ co + xc[k])
        dwbar[k] += 2 * np.einsum('xg,xg->g', pairs.transition[i], pairs.ft[j])
    rhs = np.empty((count, nv, no))
    rhs[:m] = ubar[:, no:, :no] - ubar[:, :no, no:].swapaxes(1, 2)
    gap = orb.grid_response.gap
    applied = np.empty_like(rhs)
    sbar = np.zeros_like(relaxed)
    sbar[:m] = -.5 * ubar
    sbar[:m, :no, no:] *= 2
    nsolve = count
    initial = None
    if pairs.energies is not None:
        # The two orientations of the transition field give the full AO
        # action on X+Y. Check (A+B)(X+Y) = omega (X-Y) before reusing it.
        rhs[m:] = -np.sqrt(2.) * (x-y).swapaxes(1, 2)
        scale = -np.sqrt(2.) / pairs.energies[:, None, None]
        seed = scale * (x+y).swapaxes(1, 2)
        field = h[:, :, :no] + h[:, :no, :].swapaxes(1, 2)
        applied[m:] = gap * seed + scale * field[:, no:]
        error = np.linalg.norm(applied[m:] - rhs[m:], axis=(1, 2))
        if np.all(error <= 1.e-11 * np.linalg.norm(rhs[m:], axis=(1, 2))):
            nsolve = m
            sbar[m:, no:, :no] = seed * eps[:no]
            sbar[m:, :no, :no] = .5 * scale * field[:, :no]
            relaxed[m:] = -scale * pairs.symmetric
            dzbar[m:-1] = -scale * pairs.ft * grid.weights
            dwbar[m:-1] = -scale[:, 0] * np.einsum('ixg,xg->ig', pairs.transition, orb.v)
        else:
            initial = np.zeros_like(rhs)
            initial[m:] = seed

    z = orb.solve_adjoints(rhs[:nsolve], initial)
    sbar[:nsolve, no:, :no] = z * eps[:no]
    # The overlap term also differentiates the metric-dependent occupied
    # density -2 O dS_oo O.T. Reuse that potential for the grid weights.
    changes = cv @ z
    p = changes @ co.T
    dm = 2 * (p + p.swapaxes(1, 2))
    relaxed[:nsolve] -= .25 * dm
    xc = _pair_xc(orb, dm, dzbar[:nsolve], dwbar[:nsolve], scale=-.25)
    applied[:nsolve] = gap * z
    for k, change in enumerate(changes):
        j, exchange = orb._occupied_jk(dm[k], change)
        field = (j - .5 * exchange) @ co + xc[k]
        sbar[k, :no, :no] += .5 * co.T @ field
        applied[k] += cv.T @ field
    orb.max_cpks_residual = float(curvature._check_cpks_residuals(applied, rhs).max())
    dzbar[-1] = orb.wv
    dwbar[-1] = orb.z[0] * orb.xc[0]
    return relaxed, sbar, dzbar, dwbar


def _transition_columns(orbitals, vx, vy):
    if vx is not None and 3 * vx.shape[-1] < vx.shape[1]:
        # D_i = O X_i.T + Y_i O.T. Keep both orientations without truncation.
        return np.ascontiguousarray(np.concatenate(
            (np.broadcast_to(orbitals.co, vx.shape), vx, vy), axis=2))


def _transition_capacity(densities):
    n, nao, _ = densities.shape
    return _TRANSITION_BYTES // (8 * (n*(n+1)//2) * (nao*(nao+1)//2))


def _transition_weights(orbitals, densities, vx=None, vy=None, *, directions=None, workers=1):
    """Keep both RI pair adjoints live when they fit together."""
    if orbitals.sr_response is None:
        return None
    n = len(densities)
    if directions is None:
        directions = 3 * len(orbitals.atoms)
    if not n or n >= directions:
        return None
    full, short = orbitals.coulomb, orbitals.sr_response
    naux = sum(fit._ri_info['auxiliary_nao'] for fit in (full, short))
    if naux > _transition_capacity(densities):
        return None
    columns = _transition_columns(orbitals, vx, vy)
    if columns is not None and workers > 1 and naux >= 256:
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(full._ri_transition_weights, densities, 2., -orbitals.hyb, columns)
            second = short._ri_transition_weights(densities, 0., orbitals.beta, columns)
            return first.result(), second
    return (full._ri_transition_weights(densities, 2., -orbitals.hyb, columns),
            short._ri_transition_weights(densities, 0., orbitals.beta, columns))


def _transition_projection(orbitals, density, vx, vy, coordinates):
    """Project integral derivatives onto the lower triangle of state pairs."""
    weights = _transition_weights(orbitals, density, vx, vy, directions=len(coordinates),
                                  workers=orbitals.mf.mol.workers)
    if weights is not None:
        def project(coord, full, short):
            return full._project_ri_derivative(weights[0]) + short._project_ri_derivative(weights[1])
        return project
    n = len(density)
    block = _transition_capacity(density)
    if not block or n >= len(coordinates) or not orbitals._occupied_exchange:
        return None
    full, short = orbitals.coulomb, orbitals.sr_response
    if not all(fit._has_ri_centers(coordinates) for fit in (full, short)):
        return None
    # Project one range at a time without repeating shell recurrences. Keep
    # the last range for the CPKS pass when its weights fit on their own.
    columns = _transition_columns(orbitals, vx, vy)
    values = np.zeros((3*orbitals.mf.mol.natom, n*(n+1)//2))
    full._accumulate_ri_transitions(values, coordinates, density, 2., -orbitals.hyb,
                                    columns, block, _TRANSITION_BYTES)
    if len(short._ri_coefficients[0]) <= block:
        remaining = short._ri_transition_weights(density, 0., orbitals.beta, columns)
        return lambda coord, first, second: values[coord] + second._project_ri_derivative(remaining)
    short._accumulate_ri_transitions(values, coordinates, density, 0., orbitals.beta,
                                     columns, block, _TRANSITION_BYTES)
    return lambda coord, first, second: values[coord]


_GRID_MOTION_BYTES = 64 << 20


def _apply_grid_density(panel, left, right):
    """Apply a dense or exactly factored density to stacked AO planes."""
    ao = panel.reshape(-1, panel.shape[-1])
    if left is not None:
        ao = matmul(ao, left)
    return matmul(ao, right).reshape(panel.shape)


def _transition_motion(orbitals, densities, fields, directions, *, adjoints=None, columns=None):
    """Project AO and grid motion for all directions, one grid block at a time."""
    mol, g = orbitals.mf.mol, orbitals.mf.grid
    n = len(densities)
    shape = (n, n, 3 * mol.natom)
    # The same Hessian blocks give the fixed-density change needed in
    # every CPKS right-hand side. Retain only density and AO products.
    ncoord, nao, ng = 3*mol.natom, mol.nao, len(g.weights)
    cross_bytes = 8 * (ncoord+3) * nao**2
    shared = (adjoints is not None or directions >= 6 or
              (orbitals._hessians is None and 8*9*ng*nao > _GRID_MOTION_BYTES))
    geometry = evaluate = None
    if shared:
        # A large moving grid should not force a separate AO Hessian pass
        # per direction. Spill the much smaller density changes to scratch.
        if adjoints is None:
            allocate = np.empty if cross_bytes + 8*ncoord*4*ng <= _GRID_MOTION_BYTES else _ri_storage
            geometry = allocate((ncoord, 4, ng))
        if orbitals._hessians is None:
            basis, transform = _basis_and_transform(mol)
            evaluate = _prepare_basis_derivatives(basis, [v for _, v in _HESS_ORDERS],
                                                   transform=transform, threads=1)
    if evaluate is None:
        stored = orbitals._grid_hessians()
    cross_shape = (mol.natom + 1, 3, nao, nao) if shared else (0,)
    panels = _owner_panels(g.owners if shared and g.moves_with_atoms else None)
    if adjoints is not None:
        dzbar, dwbar = adjoints
        centers = mol.atom_coords()
    # Use D = (O B.T + B O.T)/2 for transitions. The SCF factors are
    # available only when they reproduce the actual density exactly.
    if columns is not None and 4*orbitals.co.shape[1] < nao:
        factors = [(np.hstack((orbitals.co, b)), .5*np.hstack((b, orbitals.co)).T)
                   for b in columns]
    else:
        factors = [(None, d) for d in densities]
    occupied = getattr(orbitals.coulomb, '_ri_density_orbitals', None)
    ground = orbitals.mf.dm if occupied is None else 2*occupied.T

    def contract(slices):
        out = np.zeros(shape)
        projected = np.zeros((0 if adjoints is None else len(dzbar), ncoord))
        if shared and cross_bytes > _GRID_MOTION_BYTES:
            cross = _ri_storage(cross_shape)
            cross.fill(0.)
        else:
            cross = np.zeros(cross_shape)
        for sl, owner in panels(slices):
            panel = np.concatenate((g.ao[None, sl], g.ao_grad[:, sl]))
            grad = panel[1:]
            hess = (np.ascontiguousarray(stored[:, :, sl]) if evaluate is None else
                    _symmetric_ao_hessian([v.T for v in evaluate(g.coords[sl])]))
            owners = g.owners[sl] if g.moves_with_atoms else np.full(len(g.weights[sl]), -1)
            weighted = fields[:, :, sl] * g.weights[sl]

            def change(ao_dm, grad_dm):
                return _geometry_density_response(
                    grad, hess, ao_dm, grad_dm, owners, orbitals.owners, mol.natom)

            for row, (left, right) in enumerate(factors):
                q = _apply_grid_density(panel, left, right)
                out[row] += _pairs(weighted, change(q[0], q[1:]))
                del q
            if shared:
                gd = _apply_grid_density(grad, occupied, ground)
                dz = change(orbitals.ao_dm[sl], gd)
                if adjoints is None:
                    geometry[:, :, sl] = dz
                else:
                    projected += _pairs(dzbar[:, :, sl], dz)
                    if g.moves_with_atoms:
                        dw = becke_weight_response(g.coords[sl], centers, owners, g.local_weights[sl])
                        projected += np.einsum('ig,agx->iax', dwbar[:, sl], dw).reshape(projected.shape)
                basis, _ = _gga_basis_motion(g.ao[sl], grad, hess, orbitals.wv[:, sl])
                cross[-1] += basis
                if owner >= 0:
                    cross[owner] += basis
        return out, cross, projected

    per_point = 8 * ((30 if evaluate is not None else 22) * nao + 12 * mol.natom + 4 * n)
    partials = _grid_partials(contract, ng, 1024, mol.workers, per_point,
                              8*int(np.prod(shape) + np.prod(cross_shape)),
                              budget=160 << 20 if adjoints is not None else 64 << 20)
    motion, cross, response = next(partials)
    for part, basis, projection in partials:
        motion += part
        cross += basis
        response += projection
    if shared:
        # Point motion is local to its owner. Subtract the full-grid
        # derivative on each AO's own center before symmetrizing.
        for atom in range(mol.natom):
            idx = orbitals.owners == atom
            cross[atom, :, :, idx] -= cross[-1, :, :, idx]
        if adjoints is not None:
            return motion, response, cross[:-1].reshape(ncoord, nao, nao)
        orbitals._grid_motion = geometry, cross[:-1]
    return motion.reshape(n, n, mol.natom, 3)


class _TransitionPairs:
    """Geometry-local transition densities and fields shared by both CPKS paths."""

    def __init__(self, orb, x, y, energies):
        self.orb, self.x, self.y, self.energies = orb, x, y, energies
        self.rows, self.cols = np.tril_indices(len(x))
        self.vx, self.vy = (orb.cv @ v.swapaxes(1, 2) for v in (x, y))
        # Exchange needs the distinct X and Y permutations. Only the
        # symmetric part enters the local density and its gradient.
        self.density = orb.co @ self.vx.swapaxes(1, 2) + self.vy @ orb.co.T
        self.symmetric = .5 * (self.density + self.density.swapaxes(1, 2))

    def _interaction(self, jk):
        return np.stack([2*j - k for j, k in map(jk, self.density)])

    def _grid_fields(self):
        orb, grid = self.orb, self.orb.mf.grid
        n, nao, _ = self.density.shape
        # A final row holds the relaxed ground-density change in forward CPKS.
        self.variations = np.empty((n+1, 4, len(grid.weights)))
        self.transition = self.variations[:n]
        self.ft = np.empty_like(self.transition)

        def contract(slices):
            fields = np.zeros_like(self.fields)
            for sl in slices:
                ao, grad = grid.ao[sl], grid.ao_grad[:, sl]
                for t, d in zip(self.transition, self.symmetric):
                    t[:, sl] = density_variables(d, ao, grad)
                ft = np.einsum('xyg,iyg->ixg', orb.f[:, :, sl], self.transition[:, :, sl])
                self.ft[:, :, sl] = ft
                for field, v in zip(fields, ft):
                    field += 2 * potential(grid.weights[sl] * v, ao, grad)
            return fields

        for part in _grid_partials(contract, len(grid.weights), 1024, orb.mf.mol.workers,
                                   8*(4*nao+8*n), self.fields.nbytes + 16*nao**2):
            self.fields += part

    def prepare(self, coordinates, active):
        """Finish the grid solve before allocating the two RI derivative planes."""
        orb = self.orb
        defer = orb.grid_response is not None
        orb._prepare_ri_directions(active, defer_planes=defer)
        differences = None
        if orb._occupied_exchange:
            self.fields, differences = _fitted_fields(
                orb, self.density, self.x, self.y, self.vx, self.vy, len(coordinates))
        else:
            self.fields = self._interaction(orb.jk)
        self._grid_fields()
        self.adjoints = self.project = None
        if defer:
            if differences is not None and active is None:
                self.adjoints = _pair_adjoints(self, differences)
            else:
                orb._dense_response()
            orb.coulomb._prepare_ri_planes(len(orb.atoms), active, orb.sr_response)
        if self.adjoints is None and differences is not None:
            self.project = _fock_projection(orb, differences, len(self.x))
        self.pair_response = _transition_projection(
            orb, self.density, self.vx, self.vy, coordinates)

    def interaction_derivative(self, coord, full, short, djk):
        if self.pair_response is None:
            return _pairs(self.density, self._interaction(djk))
        values = self.pair_response(coord, full, short)
        result = np.empty((len(self.x), len(self.x)))
        result[self.rows, self.cols] = result[self.cols, self.rows] = values
        return result


def _forward_directions(pairs, atoms, active, directions, translation):
    """Differentiate orbitals for each requested Cartesian direction."""
    orbitals, x, y = pairs.orb, pairs.x, pairs.y
    n, no, _ = x.shape
    mf, co, cv = orbitals.mf, orbitals.co, orbitals.cv
    w = mf.grid.weights
    motion = _transition_motion(orbitals, pairs.symmetric, pairs.ft, directions)
    result = np.zeros((n + 1, len(atoms), 3))
    nac = None
    if pairs.energies is not None:
        nac = np.zeros((n + 1, n + 1, len(atoms), 3))
        overlap = mf.get_ovlp()
    for row, atom in enumerate(atoms):
        for axis in range(3):
            if active is not None and not active[atom, axis]:
                continue
            dc, f1, full_deri, djk, ejk, (dw, dz), short_deri = orbitals.direction(
                atom, axis, project=pairs.project)
            dco, dcv = dc[:, :no], dc[:, no:]
            dx, dy = (dco @ v @ cv.T + co @ v @ dcv.T for v in (x, y))
            change = dx + dy.transpose(0, 2, 1)
            derivative = f1 if pairs.project is not None else sum(
                _pairs(v, v @ f1[no:, no:] - f1[:no, :no] @ v) for v in (x, y))
            derivative += pairs.interaction_derivative(3*atom+axis, full_deri, short_deri, djk)
            # The derivative closure owns both expanded AO factor panels.
            del djk, full_deri, short_deri
            cross = _pairs(change, pairs.fields) + 2 * motion[:, :, atom, axis]
            pairs.variations[n] = dz
            dft = mixed_gga_kernel(orbitals.z, pairs.variations, range(n), [n]*n, orbitals.xc)
            derivative += 2 * _pairs(pairs.transition, dw*pairs.ft + w*dft)
            derivative += cross + cross.T
            if ejk is not None:
                result[0, row, axis] += ejk
            result[1:, row, axis] = derivative.diagonal()
            if nac is not None:
                dk = orbitals.overlap_bra[atom, axis].T
                if translation is not None:
                    dk = dk - translation[axis]
                connection = mf.mo_coeff.T @ (overlap @ dc + dk @ mf.mo_coeff)
                nac[:, :, row, axis] = _pwa_direction(x, y, pairs.energies, derivative, connection)
    return result, nac, None


def _adjoint_directions(pairs, atoms, translation):
    """Contract relaxed densities with the moving grid and explicit integrals."""
    orb, x, y = pairs.orb, pairs.x, pairs.y
    n, no, _ = x.shape
    c = orb.mf.mo_coeff
    rows, cols = pairs.rows, pairs.cols
    m = len(rows)
    relaxed, sbar, dzbar, dwbar = pairs.adjoints
    pairs.adjoints = None
    motion, values, basis = _transition_motion(
        orb, pairs.symmetric, pairs.ft, 3*len(atoms), adjoints=(dzbar, dwbar),
        columns=pairs.vx+pairs.vy)
    del dzbar, dwbar
    values[:m] += 2 * (motion[rows, cols] + motion[cols, rows])
    values[:-1] += 2 * _pairs(relaxed, basis)
    ground_xc = values[-1].reshape(-1, 3)
    result = np.zeros((n+1, len(atoms), 3))
    nac = None if pairs.energies is None else np.empty((n+1, n+1, len(atoms), 3))

    def contract(row):
        atom = atoms[row]
        for axis in range(3):
            coord = 3*atom + axis
            explicit, full, djk, ejk, short = orb._integral_direction(atom, axis)
            derivative = pairs.interaction_derivative(coord, full, short, djk)
            del full, short, djk
            bra = orb.overlap_bra[atom, axis]
            sm = c.T @ (bra + bra.T) @ c
            response = values[:-1, coord] + np.einsum('ipq,pq->i', relaxed, explicit)
            response += np.einsum('ipq,pq->i', sbar, sm)
            derivative[rows, cols] += response[:m]
            derivative[cols, rows] = derivative[rows, cols]
            if ejk is not None:
                result[0, row, axis] = ejk
            result[1:, row, axis] = derivative.diagonal()
            if nac is None:
                continue
            # U_vo has already been eliminated by z. Keep the metric and
            # one-sided overlap terms in the same PWA gauge as forward CPKS.
            ket = bra.T if translation is None else bra.T - translation[axis]
            u = -.5 * sm
            u[no:, :no] = 0.
            u[:no, no:] *= 2
            connection = u + c.T @ ket @ c
            d = _pwa_direction(x, y, pairs.energies, derivative, connection)
            d[0, 1:] += response[m:]
            d[1:, 0] -= response[m:]
            nac[:, :, row, axis] = d

    fits = orb.coulomb, orb.sr_response
    if pairs.pair_response is None or not all(fit._has_ri_centers(range(3)) for fit in fits):
        fits = ()
    _ri_center_tasks(contract, range(len(atoms)), fits, _TRANSITION_BYTES)
    return result, nac, ground_xc


def hybrid_response(td, atoms, roots, *, with_nac=False):
    """Project relaxed singlet response derivatives into the requested root space.

    CPKS adaptation of Furche and Ahlrichs (doi:10.1063/1.1508368).
    Diagonal entries give excitation gradients. Off-diagonal entries supply
    Zhang and Herbert's PWA numerator (Eq. 33, doi:10.1063/1.4907376).
    For CAM-B3LYP (doi:10.1016/j.cplett.2004.06.011), both exchange
    permutations include the short-range derivative at fixed range
    separation through OrbitalTangents. The optional RI-K fit includes
    erfc metric response at fixed rank (doi:10.1039/B204199P).
    With two RI fits, bounded transition-pair adjoints reuse each factor
    derivative across the projected response and CPKS, with both exchange
    permutations retained for nonsymmetric transition densities. When
    the two adjoints exceed 768 MiB, cached center derivatives allow
    one interaction at a time, in auxiliary panels as needed. Every
    panel retains the full metric response.
    Full-rank Cholesky fits can reuse inverse-metric coefficients and
    occupied projections. Matching fits share shell recurrences for
    the required axes. The transition and ground densities share
    moving-grid blocks across CPKS right-hand sides. Large grids use
    panel-local AO Hessians and disk-backed density changes.
    For few roots, the induced Fock response is projected onto state-pair
    difference densities. Verified reflections reduce the XC grid and,
    when both fits preserve the reflections, the full CPKS system.
    For a few full TDDFT roots with both fitted operators cached, solve
    for state-pair adjoints instead of one CPKS response per coordinate.
    The block iteration adapts GMRES (Saad and Schultz, doi:10.1137/0907058)
    and checks the original equations using independently induced fields.
    The two-step polynomial preconditioner can use a smaller quadrature.
    All physical XC terms and residuals use the requested grid. The full
    transition fields supply ground-state connections when their
    residuals pass the tighter iteration test. The block solve refines
    them otherwise. Cases outside the adjoint path use forward CPKS.
    If the initial solve left no upper
    neighbor, Davidson can reuse CPKS A+B in a separate root check.
    Moving grids use translation invariance to reconstruct one center
    for full gradients. Real isolated roots only, without quadratic
    response or embedding.
    """
    if getattr(td, "with_solvent", None) is not None:
        raise NotImplementedError("Hybrid TDDFT derivatives require a gas-phase response kernel.")
    mf = td._scf
    n = len(roots)
    if not n:
        nac = np.zeros((1, 1, 3 * len(atoms))) if with_nac else None
        return mf.grad(atmlst=atoms)[None], nac
    td.solver_info.pop('derivatives', None)
    rejected_jk = td.solver_info.get('ri_response_rejected', False)
    probe = (not rejected_jk and len(td.e)-1 in roots and len(td.e) < td.nocc*td.nvir
             and getattr(td, '_next_energy', None) is None)
    # Check known gaps before allocating CPKS. Only defer the extra solve.
    spectrum = _check_isolated_roots(td, roots, check_neighbor=not probe)
    ground = mf._gradient_driver(shared=True)
    ground._validate_grid()
    if any(np.iscomplexobj(a) for i in roots for a in td.xy[i]):
        raise ValueError("Hybrid TDDFT derivatives require real amplitudes.")
    normalized = [_xy(*td.xy[i], td.nocc, td.nvir) for i in roots]
    x, y = np.stack(normalized, axis=1).swapaxes(-1, -2)
    grid = mf.grid
    # A uniform translation leaves all integrals and the moving grid invariant.
    # Keep explicit directions for a partial atom list or a laboratory-fixed grid.
    expand = images = None
    requested = atoms
    full = atoms == list(range(mf.mol.natom))
    if grid.moves_with_atoms and len(atoms) > 1 and full:
        axes, expand = _independent_center_directions(_ao_atom_indices(mf.mol), mf.mol.natom)
        atoms = [axis // 3 for axis in axes[::3]]
    # A request for selected atoms or states can be followed by a larger
    # one at this geometry. The bounded LR operators remain read-only.
    cached = getattr(td, '_response_blocks', None)
    if full and n == len(td.e):
        td._response_blocks = None
    reference = mf
    if getattr(td, 'solver_info', {}).get('response_blocks_rejected'):
        # Never retry a rejected reduction in CPKS or the neighbouring root.
        from copy import copy
        reference = copy(mf)
        reference.mol = copy(mf.mol)
        reference.mol.symmetry_info = None
    m = n * (n+1) // 2
    iterative = (full and td.response_method == 'tddft' and not rejected_jk
                 and td.nocc * td.nvir >= orbital._ITERATIVE_MIN_VO
                 and 2*(m + (n if with_nac else 0)) <= 3*len(atoms) and m <= 6
                 and (16*m + 8*n + 8)*grid.weights.nbytes <= _TRANSITION_BYTES)
    orbitals = orbital.OrbitalTangents(reference, atoms, ground=ground, with_probe=probe,
                                       cached=cached, iterative=iterative)
    del cached
    if rejected_jk:
        # Validate each solve using a fresh induced field, independent of
        # the suspect J/K matrix. The upper probe above uses checked LR.
        orbitals._cpks = None
    if probe:
        spectrum = _check_isolated_roots(td, roots, blocks=orbitals.probe_blocks,
                                         guess=orbitals.probe_guess)
        orbitals.probe_blocks = orbitals.probe_guess = None
    energies = np.asarray(td.e)[roots] if with_nac else None
    pairs = _TransitionPairs(orbitals, x, y, energies)
    active = needed = translation = None
    if expand is not None:
        images = _response_images(orbitals, pairs.density)
        if images is not None:
            atoms, source, signs, phases, active = images
            expand = None
            needed = np.zeros_like(active)
            needed[atoms] = active[atoms]
    if with_nac and (expand is not None or images is not None):
        translation = orbitals.overlap_bra.mean(axis=0).swapaxes(-1, -2)
    coordinates = [3*atom + axis for atom in dict.fromkeys(atoms) for axis in range(3)
                   if active is None or active[atom, axis]]
    directions = len(coordinates)
    pairs.prepare(coordinates, needed)
    if pairs.adjoints is None:
        result, nac, ground_xc = _forward_directions(pairs, atoms, active, directions, translation)
    else:
        result, nac, ground_xc = _adjoint_directions(pairs, atoms, translation)
    if ground.cached is None:
        result[0] += ground.grad_elec(atmlst=atoms, with_hartree=False, xc_gradient=ground_xc,
                                      dw=orbitals.dw if ground_xc is None else None)
        result[0] += ground.nuclear(atmlst=atoms)
    if expand is not None:
        result = (result.reshape(n + 1, -1) @ expand.T).reshape(n + 1, -1, 3)
    if images is not None:
        result = result[:, source] * signs
        if with_nac:
            nac = nac[:, :, source] * signs
            nac *= (phases[:, None] * phases[None, :])[..., None]
    if ground.cached is not None:
        result[0] = ground.cached[requested]
    result[1:] += result[0]
    if with_nac:
        if expand is None:
            nac -= nac.mean(axis=2, keepdims=True)
        nac = nac.reshape(n + 1, n + 1, -1)
        if expand is not None:
            nac = nac @ expand.T
    if not np.isfinite(result).all() or (with_nac and not np.isfinite(nac).all()):
        raise FloatingPointError("Nonfinite hybrid TDDFT response.")
    if full and ground.cached is None:
        ground.store(result[0])
    gaps = np.diff(np.r_[0., spectrum, np.inf])
    td.solver_info['derivatives'] = dict(
        cpks=orbitals.cpks_method,
        directions=int(directions), max_cpks_residual=orbitals.max_cpks_residual,
        minimum_gap=float(min(gaps[i:i+2].min() for i in roots)))
    return result, nac
