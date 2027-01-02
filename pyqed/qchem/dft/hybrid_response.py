"""Relaxed derivatives of global and range-separated hybrid singlet TDA/RPA."""

import numpy as np

from pyqed.linalg import matmul
from ..basis import _ri_storage
from ..basis_derivatives import _ao_atom_indices, _independent_center_directions
from ..excited_derivatives import _check_isolated_roots
from ..excited_orbital_response import OrbitalTangents
from ..tddft_nac import _xy, _pwa_direction
from .grid import (
    _HESS_ORDERS, _basis_and_transform, _prepare_basis_derivatives, _symmetric_ao_hessian,
    _geometry_density_response, _gga_basis_motion, _grid_partials, _owner_panels,
    density_variables, potential,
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

    return fields, project


def _transition_columns(orbitals, vx, vy):
    if vx is not None and 3 * vx.shape[-1] < vx.shape[1]:
        # D_i = O X_i.T + Y_i O.T. Keep both orientations without truncation.
        return np.ascontiguousarray(np.concatenate(
            (np.broadcast_to(orbitals.co, vx.shape), vx, vy), axis=2))


def _transition_capacity(densities):
    n, nao, _ = densities.shape
    return _TRANSITION_BYTES // (8 * (n*(n+1)//2) * (nao*(nao+1)//2))


def _transition_weights(orbitals, densities, vx=None, vy=None, *, directions=None):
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
    return (full._ri_transition_weights(densities, 2., -orbitals.hyb, columns),
            short._ri_transition_weights(densities, 0., orbitals.beta, columns))


def _transition_projection(orbitals, density, vx, vy, coordinates):
    """Project integral derivatives onto the lower triangle of state pairs."""
    weights = _transition_weights(orbitals, density, vx, vy, directions=len(coordinates))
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
    full._accumulate_ri_transitions(values, coordinates, density, 2., -orbitals.hyb, columns, block)
    if len(short._ri_coefficients[0]) <= block:
        remaining = short._ri_transition_weights(density, 0., orbitals.beta, columns)
        return lambda coord, first, second: values[coord] + second._project_ri_derivative(remaining)
    short._accumulate_ri_transitions(values, coordinates, density, 0., orbitals.beta, columns, block)
    return lambda coord, first, second: values[coord]


_GRID_MOTION_BYTES = 64 << 20


def _transition_motion(orbitals, densities, fields, directions):
    """Project AO and grid motion for all directions, one grid block at a time."""
    mol, g = orbitals.mf.mol, orbitals.mf.grid
    n = len(densities)
    shape = (n, n, 3 * mol.natom)
    # The same Hessian blocks give the fixed-density change needed in
    # every CPKS right-hand side. Retain only density and AO products.
    ncoord, nao, ng = 3*mol.natom, mol.nao, len(g.weights)
    cross_bytes = 8 * (ncoord+3) * nao**2
    shared = directions >= 6 or (orbitals._hessians is None and 8*9*ng*nao > _GRID_MOTION_BYTES)
    geometry = evaluate = None
    if shared:
        # A large moving grid should not force a separate AO Hessian pass
        # per direction. Spill the much smaller density changes to scratch.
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

    def contract(slices):
        out = np.zeros(shape)
        if shared and cross_bytes > _GRID_MOTION_BYTES:
            cross = _ri_storage(cross_shape)
            cross.fill(0.)
        else:
            cross = np.zeros(cross_shape)
        for sl, owner in panels(slices):
            grad = np.ascontiguousarray(g.ao_grad[:, sl])
            hess = (np.ascontiguousarray(stored[:, :, sl]) if evaluate is None else
                    _symmetric_ao_hessian([v.T for v in evaluate(g.coords[sl])]))
            owners = g.owners[sl] if g.moves_with_atoms else np.full(len(g.weights[sl]), -1)
            weighted = fields[:, :, sl] * g.weights[sl]

            def change(d, ao_dm):
                grad_dm = matmul(grad.reshape(-1, nao), d).reshape(grad.shape)
                return _geometry_density_response(
                    grad, hess, ao_dm, grad_dm, owners, orbitals.owners, mol.natom)

            for row, d in enumerate(densities):
                out[row] += _pairs(weighted, change(d, matmul(g.ao[sl], d)))
            if shared:
                geometry[:, :, sl] = change(orbitals.mf.dm, orbitals.ao_dm[sl])
                basis, _ = _gga_basis_motion(g.ao[sl], grad, hess, orbitals.wv[:, sl])
                cross[-1] += basis
                if owner >= 0:
                    cross[owner] += basis
        return out, cross

    per_point = 8 * ((30 if evaluate is not None else 22) * nao + 12 * mol.natom + 4 * n)
    partials = _grid_partials(contract, ng, 1024, mol.workers, per_point,
                              8*int(np.prod(shape) + np.prod(cross_shape)))
    motion, cross = next(partials)
    for part, basis in partials:
        motion += part
        cross += basis
    if shared:
        # Point motion is local to its owner. Subtract the full-grid
        # derivative on each AO's own center before symmetrizing.
        for atom in range(mol.natom):
            idx = orbitals.owners == atom
            cross[atom, :, :, idx] -= cross[-1, :, :, idx]
        orbitals._grid_motion = geometry, cross[:-1]
    return motion.reshape(n, n, mol.natom, 3)


def hybrid_response(td, atoms, roots, *, with_nac=False):
    """Project relaxed singlet response derivatives into the requested root space.

    Forward CPKS adaptation of Furche and Ahlrichs (doi:10.1063/1.1508368).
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
    The upper-neighbor Davidson check reuses CPKS A+B when the extra
    RI exchange block A-B fits in the probe workspace.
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
    cached, td._response_blocks = getattr(td, '_response_blocks', None), None
    reference = mf
    if getattr(td, 'solver_info', {}).get('response_blocks_rejected'):
        # Never retry a rejected reduction in CPKS or the neighbouring root.
        from copy import copy
        reference = copy(mf)
        reference.mol = copy(mf.mol)
        reference.mol.symmetry_info = None
    orbitals = OrbitalTangents(reference, atoms, ground=ground, with_probe=probe, cached=cached)
    del cached
    if rejected_jk:
        # Validate each solve using a fresh induced field, independent of
        # the suspect J/K matrix. The upper probe above uses checked LR.
        orbitals._cpks = None
    if probe:
        spectrum = _check_isolated_roots(td, roots, blocks=orbitals.probe_blocks,
                                         guess=orbitals.probe_guess)
        orbitals.probe_blocks = orbitals.probe_guess = None
    co, cv = orbitals.co, orbitals.cv
    no = co.shape[1]
    # The transpose on Y retains the distinct A and B exchange permutations.
    vx, vy = (cv @ v.swapaxes(-1, -2) for v in (x, y))
    density = co @ vx.swapaxes(-1, -2) + vy @ co.T
    if expand is not None:
        images = _response_images(orbitals, density)
        if images is not None:
            atoms, source, signs, phases, active = images
            expand = None
    needed = None
    if images is not None:
        needed = np.zeros_like(active)
        needed[atoms] = active[atoms]
    orbitals._prepare_ri_directions(needed)

    def interaction(jk):
        return np.stack([2*j - k for j, k in map(jk, density)])

    # Only the symmetric part contributes to the local XC potential.
    symmetric = 0.5 * (density + density.transpose(0, 2, 1))
    p, ag, w = grid.ao, grid.ao_grad, grid.weights
    # The last variation is the relaxed ground density for the current coordinate.
    variations = np.empty((n + 1, 4, len(w)))
    transition = variations[:n]
    for t, d in zip(transition, symmetric):
        t[:] = density_variables(d, p, ag)
    ft = np.einsum("xyg,syg->sxg", orbitals.f, transition)
    coordinates = [3*atom + axis for atom in dict.fromkeys(atoms) for axis in range(3)
                   if images is None or active[atom, axis]]
    directions = len(coordinates)
    project = None
    if orbitals._occupied_exchange:
        fields, project = _fitted_fields(orbitals, density, x, y, vx, vy, directions)
    else:
        fields = interaction(orbitals.jk)
    pair_response = _transition_projection(orbitals, density, vx, vy, coordinates)
    if pair_response is not None:
        rows, cols = np.tril_indices(n)
    for field, v in zip(fields, ft):
        field += 2 * potential(w * v, p, ag)
    motion = _transition_motion(orbitals, symmetric, ft, directions)
    result = np.zeros((n + 1, len(atoms), 3))
    if ground.cached is None:
        result[0] = ground.grad_elec(atmlst=atoms, with_hartree=False, dw=orbitals.dw)
        result[0] += ground.nuclear(atmlst=atoms)
    nac = None
    if with_nac:
        energies = np.asarray(td.e)[roots]
        nac = np.zeros((n + 1, n + 1, len(atoms), 3))
        ket = orbitals.overlap_bra.swapaxes(-1, -2)
        # Project translation one direction at a time, leaving shared overlaps intact.
        translation = ket.mean(axis=0) if expand is not None or images is not None else None
        overlap = mf.get_ovlp()
    for row, atom in enumerate(atoms):
        for axis in range(3):
            if images is not None and not active[atom, axis]:
                result[:, row, axis] = 0.
                continue
            dc, f1, full_deri, djk, ejk, (dw, dz), short_deri = orbitals.direction(
                atom, axis, project=project)
            dco, dcv = dc[:, :no], dc[:, no:]
            dx, dy = (dco @ v @ cv.T + co @ v @ dcv.T for v in (x, y))
            change = dx + dy.transpose(0, 2, 1)
            derivative = f1 if project is not None else sum(
                _pairs(v, v @ f1[no:, no:] - f1[:no, :no] @ v) for v in (x, y))
            if pair_response is None:
                derivative += _pairs(density, interaction(djk))
            else:
                values = pair_response(3*atom + axis, full_deri, short_deri)
                projected = np.empty_like(derivative)
                projected[rows, cols] = projected[cols, rows] = values
                derivative += projected
            # The derivative closure owns both expanded AO factor panels.
            del djk, full_deri, short_deri
            cross = _pairs(change, fields) + 2 * motion[:, :, atom, axis]
            variations[n] = dz
            dft = mixed_gga_kernel(orbitals.z, variations, range(n), [n]*n, orbitals.xc)
            derivative += 2 * _pairs(transition, dw*ft + w*dft)
            derivative += cross + cross.T
            if ejk is not None:
                result[0, row, axis] += ejk
            result[1:, row, axis] = derivative.diagonal()
            if with_nac:
                dk = ket[atom, axis]
                if translation is not None:
                    dk = dk - translation[axis]
                connection = mf.mo_coeff.T @ (overlap @ dc + dk @ mf.mo_coeff)
                nac[:, :, row, axis] = _pwa_direction(x, y, energies, derivative, connection)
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
        directions=int(directions), max_cpks_residual=orbitals.max_cpks_residual,
        minimum_gap=float(min(gaps[i:i+2].min() for i in roots)))
    return result, nac
