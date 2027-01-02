#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Numerical integration helpers for AO-based DFT.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
try:
    from pyqed.qchem import _gaussian_grid
except ImportError:
    _gaussian_grid = None
from periodictable import elements
from scipy.integrate._lebedev import get_lebedev_sphere

from pyqed.qchem.basis import ContractedGaussian
from pyqed.linalg import matmul
from pyqed.units import au2angstrom
from pyqed.parallel import resolve_workers


BOHR_TO_ANGSTROM = au2angstrom
DEFAULT_N_RADIAL = 50
DEFAULT_N_ANGULAR = 110


_GRAD_ORDERS = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
_HESS_ORDERS = (
    ((0, 0), (2, 0, 0)),
    ((0, 1), (1, 1, 0)),
    ((0, 2), (1, 0, 1)),
    ((1, 1), (0, 2, 0)),
    ((1, 2), (0, 1, 1)),
    ((2, 2), (0, 0, 2)),
)


def _grid_image(grid, tree, centered, origin, rot, perm, workers, tol=1e-8):
    """Return a bijective quadrature image, including moving point ownership."""
    dist, idx = tree.query(centered @ rot.T + origin, workers=workers,
                           distance_upper_bound=np.nextafter(tol, np.inf))
    if (dist.max() > tol or not np.bincount(idx, minlength=len(idx)).all()
            or not np.allclose(grid.weights[idx], grid.weights, atol=1e-12, rtol=1e-9)
            or (grid.moves_with_atoms and not np.array_equal(
                grid.owners[idx], perm[grid.owners]))):
        return None
    return idx


def _grid_sign_images(mol, grid, dm, *, reflections=False):
    """Verify Cartesian sign changes of the geometry, density and moving quadrature."""
    from scipy.spatial import cKDTree
    from ..symmetry import _matrix_signs

    info = mol.symmetry_info
    if (info is None or info.group.linear or info.group.continuous or not grid.moves_with_atoms
            or grid.owners is None or grid.local_weights is None or grid.coords is None):
        return
    coords = mol.atom_coords() - info.origin
    points = grid.coords - info.origin
    tree = cKDTree(grid.coords)
    for name, rot in zip(info.group.operation_names, info.group.operation_matrices):
        try:
            xyz = np.array(_matrix_signs(rot))
        except NotImplementedError:
            continue
        if reflections and np.count_nonzero(xyz < 0) != 1:
            continue
        perm, ao = info.atom_permutations[name], info.ao_representations[name]
        if (np.all(xyz == 1) or not np.allclose(coords * xyz, coords[perm], atol=1e-12, rtol=0)
                or not np.allclose(ao @ dm @ ao.T, dm, atol=1e-10, rtol=0)):
            continue
        idx = _grid_image(grid, tree, points, info.origin, rot, perm, mol.workers, tol=1e-11)
        if idx is None or not np.allclose(grid.local_weights[idx], grid.local_weights, atol=1e-13, rtol=1e-12):
            continue
        yield perm, xyz, ao, idx


def _owner_panels(owners):
    """Share one stable point ordering across all grid workers."""
    if owners is None:
        return lambda slices: ((sl, -1) for sl in slices)
    permutation = None
    if np.any(owners[1:] < owners[:-1]):
        permutation = np.argsort(owners, kind='stable')

    def split(slices):
        for sl in slices:
            idx = sl if permutation is None else permutation[sl]
            sites = owners[idx]
            start = 0
            for stop in np.append(np.flatnonzero(sites[1:] != sites[:-1]) + 1, len(sites)):
                part = slice(sl.start + start, sl.start + stop)
                yield part if permutation is None else permutation[part], sites[start]
                start = stop
    return split


def _grid_partials(contract, points, block_size, workers, bytes_per_point, result_bytes,
                   *, target_points=256, budget=64 * 1024**2):
    """Reduce contiguous grid ranges in order, sharing the scratch budget across workers."""
    budget = int(budget)
    # Amortize shell setup and small matrix products before adding workers.
    # A single worker can use the whole budget since its output is the result.
    panel_bytes = min(target_points, block_size) * bytes_per_point
    workers = max(1, min(workers, points // 2048, budget // (result_bytes + panel_bytes)))
    scratch = budget if workers == 1 else budget // workers - result_bytes
    block_size = min(block_size, max(1, scratch // bytes_per_point))

    def partial(i):
        start = i * points // workers
        stop = (i + 1) * points // workers
        return contract(slice(j, min(j + block_size, stop)) for j in range(start, stop, block_size))

    if workers == 1:
        yield partial(0)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(partial, range(workers))


def _symmetric_ao_hessian(values):
    """Assemble both Cartesian triangles from the six independent AO derivatives."""
    hessian = np.empty((3, 3, *values[0].shape), dtype=float)
    for ((i, j), _), value in zip(_HESS_ORDERS, values):
        hessian[i, j] = hessian[j, i] = value
    return hessian


def _is_native_basis(basis):
    return basis is not None and len(basis) > 0 and all(
        isinstance(fn, ContractedGaussian) for fn in basis
    )


def _basis_and_transform(mol):
    basis = getattr(mol, '_bas_cart', None)
    transform = getattr(mol, '_ao_cart2sph', None)
    if basis is None:
        basis = getattr(mol, '_bas', None)
        transform = None
    if basis is None:
        raise ValueError("mol._bas is not available. Build the molecule before making an AO grid.")
    return basis, transform


def _pow_nonnegative(values, power):
    if power < 0:
        return np.zeros_like(values, dtype=float)
    return np.power(values, power)


def _gaussian_axis_derivative_poly(values, exponents, power, order):
    values = np.asarray(values, dtype=float)[None, :]
    exponents = np.asarray(exponents, dtype=float)[:, None]
    power = int(power)
    if order == 0:
        poly = _pow_nonnegative(values, power)
    elif order == 1:
        poly = (
            power * _pow_nonnegative(values, power - 1)
            - 2.0 * exponents * _pow_nonnegative(values, power + 1)
        )
    elif order == 2:
        poly = (
            power * (power - 1) * _pow_nonnegative(values, power - 2)
            - 2.0 * exponents * (2 * power + 1) * _pow_nonnegative(values, power)
            + 4.0 * exponents * exponents * _pow_nonnegative(values, power + 2)
        )
    elif order == 3:
        poly = (power*(power-1)*(power-2)*_pow_nonnegative(values, power-3)
                - 6*exponents*power*power*_pow_nonnegative(values, power-1)
                + 12*exponents**2*(power+1)*_pow_nonnegative(values, power+1)
                - 8*exponents**3*_pow_nonnegative(values, power+3))
    else:
        raise NotImplementedError("Native AO grid derivatives are implemented up to third order.")
    return poly


def _evaluate_native_basis_derivative(basis, coords, orders):
    return _evaluate_native_basis_derivatives(basis, coords, [orders])[0]


def _evaluate_native_basis_derivatives(basis, coords, orders_list, threads=None):
    """Evaluate exact contracted AOs through third derivatives in point blocks.

    Functions sharing centers/exponents reuse primitive exponentials and
    Cartesian polynomials; their individual contraction weights are retained.
    Grouping changes neither normalization nor derivative formulas. The compiled
    evaluator fuses powers, Gaussian factors and all requested derivatives per
    radial shell; the NumPy evaluator implements the same exact polynomials.
    Large point batches use OpenMP with the central worker budget (or explicit
    ``threads``); each point retains its serial primitive accumulation order.
    """
    evaluate = _prepare_basis_derivatives(basis, orders_list, threads=threads)
    return evaluate(coords)


def _prepare_basis_derivatives(basis, orders_list, *, threads=None, transform=None):
    """Pack radial shells and the AO projection once across grid panels."""
    threads = resolve_workers(threads)
    orders_list = [tuple(int(order) for order in orders) for orders in orders_list]
    for orders in orders_list:
        if len(orders) != 3 or any(order < 0 for order in orders):
            raise ValueError("orders must be a length-3 non-negative derivative order.")
        if sum(orders) > 3:
            raise NotImplementedError("Native AO grid derivatives are implemented up to third order.")

    groups = {}
    for idx, fn in enumerate(basis):
        key = (tuple(fn.origin), tuple(fn.exps))
        groups.setdefault(key, []).append((idx, fn))
    projection = _ao_projection(transform)
    orders = np.asarray(orders_list, dtype=np.int64)
    shells = []
    if _gaussian_grid is not None and orders_list:
        for (origin, exps), functions in groups.items():
            indices = np.array([idx for idx, fn in functions])
            if indices[-1] - indices[0] + 1 == len(indices):
                indices = slice(indices[0], indices[-1] + 1)
            shells.append((indices, np.asarray(origin), np.asarray(exps),
                           np.array([fn.prim_weights for idx, fn in functions]),
                           np.array([fn.shell for idx, fn in functions], dtype=np.int64)))

    def evaluate(coords):
        coords = np.asarray(coords, dtype=float)
        outputs = np.empty((len(orders), len(basis), len(coords)))
        if shells:
            for indices, origin, exps, weights, powers in shells:
                for start in range(0, len(coords), 8192):
                    sl = slice(start, start+8192)
                    outputs[:, indices, sl] = _gaussian_grid.derivatives(
                        coords[sl], origin, exps, weights, powers, orders, threads)
        else:
            _fill_basis_derivatives(outputs, groups, coords, orders_list)
        return list(outputs) if projection is None else [projection @ v for v in outputs]

    return evaluate


def _fill_basis_derivatives(outputs, groups, coords, orders_list):
    for (origin, exps), functions in groups.items():
        exponents = np.asarray(exps, dtype=float)
        for start in range(0, len(coords), 2048):
            stop = min(start+2048, len(coords))
            rel = coords[start:stop] - np.asarray(origin)
            radial = np.exp(-exponents[:, None] * np.einsum('gi,gi->g', rel, rel)[None, :])
            axis_poly = {}
            for idx, fn in functions:
                shell = tuple(int(v) for v in fn.shell)
                for axis in range(3):
                    for order in {orders[axis] for orders in orders_list}:
                        key = (axis, shell[axis], order)
                        if key not in axis_poly:
                            axis_poly[key] = _gaussian_axis_derivative_poly(
                                rel[:, axis], exponents, shell[axis], order)
                weights = np.asarray(fn.prim_weights, dtype=float)
                for out, orders in zip(outputs, orders_list):
                    primitive_values = radial.copy()
                    for axis in range(3):
                        primitive_values *= axis_poly[axis, shell[axis], orders[axis]]
                    out[idx, start:stop] = weights @ primitive_values


def _ao_projection(transform):
    if transform is not None and len(transform) >= 64 and np.count_nonzero(transform) < transform.size // 8:
        from scipy.sparse import csr_matrix
        return csr_matrix(transform.T)
    return None if transform is None else np.asarray(transform, dtype=float).T


def _transform_native_ao(values, transform):
    if transform is None:
        return np.asarray(values, dtype=float)
    return _ao_projection(transform) @ np.asarray(values, dtype=float)


def _evaluate_ao(mol, coords, screen_basis=True, tol_screen=1e-8):
    return _evaluate_ao_derivatives(
        mol,
        coords,
        [(0, 0, 0)],
        screen_basis=screen_basis,
        tol_screen=tol_screen,
    )[0]


def _evaluate_ao_derivative(mol, coords, orders, screen_basis=True, tol_screen=1e-8):
    return _evaluate_ao_derivatives(
        mol,
        coords,
        [orders],
        screen_basis=screen_basis,
        tol_screen=tol_screen,
    )[0]


def _evaluate_ao_derivatives(mol, coords, orders_list, screen_basis=True, tol_screen=1e-8, *, threads=None):
    basis, transform = _basis_and_transform(mol)
    if _is_native_basis(basis):
        evaluate = _prepare_basis_derivatives(
            basis, orders_list, transform=transform,
            threads=getattr(mol, 'workers', None) if threads is None else threads)
        return [values.T for values in evaluate(coords)]

    raise ValueError("AO-grid evaluation requires a built molecule.")


def _moving_grid_context(mol, settings, with_grad):
    """Content-based provenance for geometry-dependent atom-centered grids."""
    basis = tuple((tuple(fn.shell), np.asarray(fn.origin).tobytes(),
                   np.asarray(fn.exps).tobytes(), np.asarray(fn.prim_weights).tobytes())
                  for fn in mol._bas)
    transform = getattr(mol, '_ao_cart2sph', None)
    return (tuple(mol.atom_symbols()), np.asarray(mol.atom_coords()).tobytes(),
            repr(mol.basis), basis,
            None if transform is None else (np.shape(transform), np.asarray(transform).tobytes()),
            repr(sorted(settings.items())), bool(with_grad))


class AOGrid:
    """
    Real-space grid carrying AO values for numerical XC integration.

    Parameters
    ----------
    ao : ndarray, shape (ngrids, nao)
        AO basis values on grid points.
    weights : ndarray, shape (ngrids,)
        Quadrature weights.
    coords : ndarray, optional
        Grid coordinates with shape (ngrids, 3).
    """

    def __init__(self, ao, weights, coords=None, ao_grad=None, ao_hess=None,
                 owners=None, local_weights=None, kind='custom',
                 moves_with_atoms=False, settings=None):
        # SCF contracts point blocks repeatedly; keep each block contiguous.
        self.ao = np.ascontiguousarray(ao, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        self.coords = None if coords is None else np.asarray(coords, dtype=float)
        self.ao_grad = None if ao_grad is None else np.ascontiguousarray(ao_grad, dtype=float)
        self.ao_hess = None if ao_hess is None else np.asarray(ao_hess, dtype=float)
        self.owners = None if owners is None else np.asarray(owners, dtype=int)
        self.local_weights = (
            None if local_weights is None else np.asarray(local_weights, dtype=float)
        )
        self.kind = kind
        self.moves_with_atoms = bool(moves_with_atoms)
        self.settings = {} if settings is None else dict(settings)

        if self.ao.ndim != 2:
            raise ValueError("ao must be a 2D array with shape (ngrids, nao).")

        if self.weights.ndim != 1:
            raise ValueError("weights must be a 1D array with shape (ngrids,).")

        if self.ao.shape[0] != self.weights.shape[0]:
            raise ValueError("ao and weights must use the same number of grid points.")

        if self.coords is not None:
            if self.coords.ndim != 2 or self.coords.shape[1] != 3:
                raise ValueError("coords must have shape (ngrids, 3).")
            if self.coords.shape[0] != self.weights.shape[0]:
                raise ValueError("coords and weights must use the same number of grid points.")

        if self.ao_grad is not None:
            if self.ao_grad.ndim != 3 or self.ao_grad.shape[0] != 3:
                raise ValueError("ao_grad must have shape (3, ngrids, nao).")
            if self.ao_grad.shape[1] != self.weights.shape[0]:
                raise ValueError("ao_grad and weights must use the same number of grid points.")
            if self.ao_grad.shape[2] != self.ao.shape[1]:
                raise ValueError("ao_grad and ao must use the same number of AOs.")

        if self.ao_hess is not None:
            if self.ao_hess.ndim != 4 or self.ao_hess.shape[0] != 3 or self.ao_hess.shape[1] != 3:
                raise ValueError("ao_hess must have shape (3, 3, ngrids, nao).")
            if self.ao_hess.shape[2] != self.weights.shape[0]:
                raise ValueError("ao_hess and weights must use the same number of grid points.")
            if self.ao_hess.shape[3] != self.ao.shape[1]:
                raise ValueError("ao_hess and ao must use the same number of AOs.")

        if self.owners is not None:
            if self.owners.ndim != 1 or self.owners.shape[0] != self.weights.shape[0]:
                raise ValueError("owners must have shape (ngrids,).")

        if self.local_weights is not None:
            if self.local_weights.ndim != 1 or self.local_weights.shape[0] != self.weights.shape[0]:
                raise ValueError("local_weights must have shape (ngrids,).")

    @classmethod
    def from_molecule(cls, mol, coords, weights, screen_basis=True, tol_screen=1e-8,
                      with_grad=False, with_hess=False, kind='custom',
                      moves_with_atoms=False, owners=None, local_weights=None,
                      settings=None):
        """
        Build an AOGrid from a ``pyqed.qchem.Molecule`` with an attached AO basis.
        """
        coords = np.asarray(coords, dtype=float)
        weights = np.asarray(weights, dtype=float)
        requested_orders = [(0, 0, 0)]
        if with_grad:
            requested_orders.extend(_GRAD_ORDERS)
        if with_hess:
            requested_orders.extend(orders for _indices, orders in _HESS_ORDERS)

        evaluated = _evaluate_ao_derivatives(
            mol,
            coords,
            requested_orders,
            screen_basis=screen_basis,
            tol_screen=tol_screen,
        )
        values_by_order = dict(zip(requested_orders, evaluated))
        ao = values_by_order[(0, 0, 0)]
        ao_grad = None
        if with_grad:
            ao_grad = np.stack([values_by_order[orders] for orders in _GRAD_ORDERS], axis=0)
        ao_hess = None
        if with_hess:
            ao_hess = _symmetric_ao_hessian([values_by_order[order] for _, order in _HESS_ORDERS])
        grid = cls(
            ao=ao,
            weights=weights,
            coords=coords,
            ao_grad=ao_grad,
            ao_hess=ao_hess,
            owners=owners,
            local_weights=local_weights,
            kind=kind,
            moves_with_atoms=moves_with_atoms,
            settings=settings,
        )
        if moves_with_atoms:
            grid._build_context = _moving_grid_context(mol, grid.settings, with_grad)
        return grid

    @classmethod
    def atom_centered(cls, mol, n_radial=DEFAULT_N_RADIAL,
                      n_angular=DEFAULT_N_ANGULAR, radial_scale=1.0,
                      angular_grid='lebedev', radial_grid='treutler_ahlrichs',
                      screen_basis=True, tol_screen=1e-8, with_grad=False):
        """
        Build a simple atom-centered quadrature grid with Becke-style partitioning.

        Notes
        -----
        This is a lightweight implementation intended for AO-based DFT prototyping.
        It uses
        - a product radial-angular grid for each atom;
        - Treutler-Ahlrichs radial nodes by default;
        - Lebedev angular points by default;
        - Becke-style smooth partition weights without hetero-atomic radius shifts.

        The default size is chosen to be noticeably more accurate than the
        original prototype settings while staying lightweight for small
        molecules.
        """
        coords, weights, owners, local_weights = atom_centered_grid(
            mol,
            n_radial=n_radial,
            n_angular=n_angular,
            radial_scale=radial_scale,
            angular_grid=angular_grid,
            radial_grid=radial_grid,
            return_metadata=True,
        )
        return cls.from_molecule(
            mol,
            coords,
            weights,
            screen_basis=screen_basis,
            tol_screen=tol_screen,
            with_grad=with_grad,
            kind='atom_centered',
            moves_with_atoms=True,
            owners=owners,
            local_weights=local_weights,
            settings={
                'n_radial': n_radial,
                'n_angular': n_angular,
                'radial_scale': radial_scale,
                'angular_grid': angular_grid,
                'radial_grid': radial_grid,
                'screen_basis': screen_basis,
                'tol_screen': tol_screen,
                'with_grad': with_grad,
            },
        )

    def attach_gradients(self, mol, screen_basis=True, tol_screen=1e-8):
        """
        Populate AO gradients in place using the stored grid coordinates.
        """
        if self.coords is None:
            raise ValueError("Grid coordinates are required to build AO gradients.")

        self.ao_grad = np.ascontiguousarray(np.stack(
            _evaluate_ao_derivatives(
                mol,
                self.coords,
                _GRAD_ORDERS,
                screen_basis=screen_basis,
                tol_screen=tol_screen,
            ),
            axis=0,
        ))
        if self.moves_with_atoms:
            # Lazy GGA gradients must not trigger regeneration of a valid rotated grid.
            context = _moving_grid_context(mol, self.settings, True)
            previous = getattr(self, '_build_context', None)
            self._build_context = context if previous and previous[:-1] == context[:-1] else None
        return self

    def attach_hessians(self, mol, screen_basis=True, tol_screen=1e-8):
        """
        Populate AO Hessians in place using the stored grid coordinates.
        """
        if self.coords is None:
            raise ValueError("Grid coordinates are required to build AO Hessians.")

        evaluated = _evaluate_ao_derivatives(
            mol,
            self.coords,
            [orders for _indices, orders in _HESS_ORDERS],
            screen_basis=screen_basis,
            tol_screen=tol_screen,
        )
        self.ao_hess = _symmetric_ao_hessian(evaluated)
        return self

    @property
    def ngrids(self):
        return self.weights.size

    @property
    def nao(self):
        return self.ao.shape[1]


def occupied_density_on_grid(coefficients, ao, ao_grad=None):
    """Closed-shell density and gradient from occupied AO coefficients.

    Exact identities rho=2 sum |psi|² and grad(rho)=4 Re sum psi* grad(psi).
    Real AO products use real BLAS, with bounded grid workspace.
    """
    c = np.asarray(coefficients)
    rho = np.zeros(len(ao))
    grad = None if ao_grad is None else np.zeros((3, len(ao)))
    real_ao = np.isrealobj(ao) and (ao_grad is None or np.isrealobj(ao_grad))
    # Real/imaginary columns combine into one real contraction with the same density.
    parts = np.ascontiguousarray(np.concatenate((c.real, c.imag), axis=1) if real_ao and np.iscomplexobj(c) else c)
    for start in range(0, len(ao), 2048):
        stop = min(start + 2048, len(ao))
        psi = ao[start:stop] @ parts
        rho[start:stop] = 2*np.einsum('gi,gi->g', psi.conj(), psi).real
        if grad is not None:
            if real_ao:
                weighted = psi @ parts.T
                grad[:, start:stop] = 4*np.einsum('kgu,gu->kg', ao_grad[:, start:stop], weighted)
            else:
                for axis in range(3):
                    derivative = ao_grad[axis, start:stop] @ parts
                    grad[axis, start:stop] = 4*np.einsum('gi,gi->g', psi.conj(), derivative).real
    return rho, grad


def density_variables(dm, ao, ao_grad):
    """Density and three gradient components for a real symmetric AO density."""
    return _density_variables(ao, ao_grad, matmul(ao, dm))


def _density_variables(ao, ao_grad, weighted):
    rho = np.einsum('gi,gi->g', ao, weighted)
    if ao_grad is None:
        return rho[None]
    return np.vstack((rho, 2 * np.einsum('kgi,gi->kg', ao_grad, weighted)))


def _geometry_density_response(grad, hess, weighted, grad_dm, owners, atoms, natom):
    """Fixed-density nuclear response (3*natom, 1 or 4, npoints) of grid variables."""
    if hess is not None and _gaussian_grid is not None:
        return _gaussian_grid.geometry_density_response(
            grad, hess, weighted, grad_dm, owners, atoms, natom)
    out = np.empty((natom, 3, 1 if hess is None else 4, len(owners)))
    for atom in range(natom):
        # A fixed point has owner -1. Co-moving grid and AO terms cancel.
        mask = (owners == atom)[:, None].astype(float) - (atoms == atom)[None, :]
        dp = mask * grad
        out[atom, :, 0] = 2 * np.einsum('xgi,gi->xg', dp, weighted)
        if hess is not None:
            out[atom, :, 1:] = 2 * (np.einsum('kxgi,gi->xkg', hess, mask * weighted)
                                    + np.einsum('kgi,xgi->xkg', grad_dm, dp))
    return out.reshape(3 * natom, *out.shape[2:])


def _weighted_gradient(weights, gradients):
    """Contract three Cartesian components, including batched grid weights."""
    if _gaussian_grid is not None:
        return _gaussian_grid.weighted_gradient(weights, gradients)
    out = weights[..., 0, :, None] * gradients[..., 0, :, :]
    for axis in (1, 2):
        out += weights[..., axis, :, None] * gradients[..., axis, :, :]
    return out


def _gga_basis_motion(ao, grad, hess, va):
    """GGA potential motion on its ket AO index, before symmetrization."""
    weighted_hessian = _weighted_gradient(va[1:], hess.swapaxes(0, 1))
    basis = va[0, :, None] * ao + _weighted_gradient(va[1:], grad)
    cross = np.empty((3, ao.shape[1], ao.shape[1]))
    for k in range(3):
        matmul(basis.T, grad[k], out=cross[k])
        cross[k] += matmul(ao.T, weighted_hessian[k])
    return cross, weighted_hessian


def _projected_potential(tile, basis_panel, orbitals):
    """Apply Cartesian XC potentials to occupied columns on one grid block.

    The value plane includes the gradient on the ket. The other three
    planes put the gradient on the bra. Each perturbation has four weights.
    """
    weights = tile.transpose(1, 2, 0)
    panel = weights[..., None] * orbitals[0, :, None, :]
    panel[0] += _weighted_gradient(tile[:, 1:], orbitals[1:]).transpose(1, 0, 2)
    update = basis_panel.T @ panel.reshape(len(basis_panel), -1)
    return update.reshape(basis_panel.shape[1], len(tile), orbitals.shape[2]).transpose(1, 0, 2)


def potential(v, ao, ao_grad):
    """AO matrix of a quadrature-weighted potential in Cartesian density variables."""
    weighted = 0.5 * v[0, :, None] * ao + _weighted_gradient(v[1:], ao_grad)
    matrix = matmul(ao.T, weighted)
    return matrix + matrix.T


def density_and_gradient_on_grid(dm, ao, ao_grad=None):
    """Contract a real density and its gradient with one AO-density product.

    The Hermitian part of the density gives the real expectation value and
    gradient even for nonsymmetric trial matrices. Real AOs use its real part.
    """
    dm = np.asarray(dm)
    real_ao = np.isrealobj(ao) and (ao_grad is None or np.isrealobj(ao_grad))
    if real_ao:
        dm = dm.real
    hermitian = np.ascontiguousarray(.5 * (dm + dm.conj().T))
    rho = np.empty(ao.shape[0])
    grad = None if ao_grad is None else np.empty((3, ao.shape[0]))
    for start in range(0, ao.shape[0], 2048):
        stop = min(start + 2048, ao.shape[0])
        values = ao[start:stop]
        weighted = (values @ hermitian).conj()
        rho[start:stop] = np.einsum('gu,gu->g', values, weighted).real
        if grad is not None:
            grad[:, start:stop] = 2 * np.einsum('kgu,gu->kg', ao_grad[:, start:stop], weighted).real
    return rho, grad


def density_on_grid(dm, ao):
    """
    Electron density on a numerical grid.
    """
    return np.einsum('gu,uv,gv->g', ao, dm, ao.conj(), optimize=True).real


def density_gradient_on_grid(dm, ao, ao_grad):
    """
    Density gradient on a numerical grid.
    """
    term1 = np.einsum('kgu,uv,gv->kg', ao_grad, dm, ao.conj(), optimize=True)
    term2 = np.einsum('gu,uv,kgv->kg', ao, dm, ao_grad.conj(), optimize=True)
    return (term1 + term2).real


def density_hessian_on_grid(dm, ao, ao_grad, ao_hess):
    """
    Density Hessian on a numerical grid.
    """
    term1 = np.einsum('klgu,uv,gv->klg', ao_hess, dm, ao, optimize=True)
    term2 = np.einsum('kgu,uv,lgv->klg', ao_grad, dm, ao_grad, optimize=True)
    term3 = np.einsum('lgu,uv,kgv->klg', ao_grad, dm, ao_grad, optimize=True)
    term4 = np.einsum('gu,uv,klgv->klg', ao, dm, ao_hess, optimize=True)
    return (term1 + term2 + term3 + term4).real


def build_local_potential_matrix(values, weights, ao):
    """Build the AO matrix of a local potential using bounded grid blocks."""
    scale = np.multiply(weights, values)
    mat = np.zeros((ao.shape[1], ao.shape[1]), dtype=np.result_type(ao, scale))
    for start in range(0, len(ao), 2048):
        block = slice(start, start + 2048)
        panel = ao[block]
        mat += panel.conj().T @ (scale[block, None] * panel)
    return mat


def build_gga_potential_matrix(vrho, vsigma, rho_grad, weights, ao, ao_grad):
    """
    Build AO matrix for a restricted GGA potential.
    """
    # The two gradient terms are transposes; assemble their weighted AO
    # combination once, then use one matrix product per bounded grid block.
    from .grid_contractions import weighted_gga_block
    dtype = np.result_type(ao, ao_grad, vrho, vsigma, weights, rho_grad)
    mat = np.zeros((ao.shape[1], ao.shape[1]), dtype=dtype)
    workspace = np.empty((min(2048, len(weights)), ao.shape[1]), dtype=dtype)
    for start in range(0, len(weights), 2048):
        stop = min(start + 2048, len(weights))
        values = ao[start:stop]
        weighted = workspace[:stop-start]
        weighted_gga_block(values, ao_grad[:, start:stop], weights[start:stop],
                           vrho[start:stop], vsigma[start:stop],
                           rho_grad[:, start:stop], weighted)
        mat += values.conj().T @ weighted
    return mat + mat.conj().T


def xc_energy_from_grid(rho, eps_xc, weights):
    """
    Exchange-correlation energy from density on the integration grid.
    """
    return np.dot(weights, rho * eps_xc).real


def cartesian_box_grid(xlim, ylim, zlim, nx, ny=None, nz=None):
    """
    Uniform Cartesian quadrature on a rectangular box.

    Returns
    -------
    coords : ndarray, shape (ngrids, 3)
    weights : ndarray, shape (ngrids,)
    """
    if ny is None:
        ny = nx
    if nz is None:
        nz = nx

    x = np.linspace(xlim[0], xlim[1], nx)
    y = np.linspace(ylim[0], ylim[1], ny)
    z = np.linspace(zlim[0], zlim[1], nz)
    dx = x[1] - x[0] if nx > 1 else (xlim[1] - xlim[0])
    dy = y[1] - y[0] if ny > 1 else (ylim[1] - ylim[0])
    dz = z[1] - z[0] if nz > 1 else (zlim[1] - zlim[0])

    xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')
    coords = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    weights = np.full(coords.shape[0], dx * dy * dz)
    return coords, weights


def atom_centered_grid(mol, n_radial=DEFAULT_N_RADIAL,
                       n_angular=DEFAULT_N_ANGULAR, radial_scale=1.0,
                       angular_grid='lebedev', radial_grid='treutler_ahlrichs',
                       return_metadata=False):
    """
    Atom-centered quadrature coordinates and weights for a molecule.

    Parameters
    ----------
    mol : pyqed.qchem.Molecule-like
        Must provide ``atom_coords()``, ``atom_symbols()``, and ``natom``.
    n_radial : int
        Number of radial shells per atom.
    n_angular : int
        Number of angular points per shell.
    radial_scale : float
        Multiplier applied to the element covalent radius.
    radial_grid : str
        Radial quadrature rule. Supported: ``'treutler_ahlrichs'``,
        ``'mura_knowles'``, ``'rational'``.
    """
    atom_coords = np.asarray(mol.atom_coords(), dtype=float)
    atom_symbols = mol.atom_symbols()

    if angular_grid == 'lebedev':
        directions, angular_weights = lebedev_sphere(n_angular)
    elif angular_grid == 'fibonacci':
        directions, angular_weights = fibonacci_sphere(n_angular)
    else:
        raise ValueError("angular_grid must be 'lebedev' or 'fibonacci'.")

    all_coords = []
    all_local_weights = []
    owners = []

    for a, symbol in enumerate(atom_symbols):
        scale = radial_scale * default_atomic_radius(symbol)
        radial_points, radial_weights = radial_grid_points(
            n_radial,
            scale=scale,
            scheme=radial_grid,
        )

        atom_grid = atom_coords[a] + radial_points[:, None, None] * directions[None, :, :]
        atom_weights = radial_weights[:, None] * angular_weights[None, :]

        all_coords.append(atom_grid.reshape(-1, 3))
        all_local_weights.append(atom_weights.ravel())
        owners.append(np.full(n_radial * n_angular, a, dtype=int))

    coords = np.vstack(all_coords)
    local_weights = np.concatenate(all_local_weights)
    owners = np.concatenate(owners)

    partition = becke_partition(coords, atom_coords)
    weights = local_weights * partition[owners, np.arange(coords.shape[0])]

    if return_metadata:
        return coords, weights, owners, local_weights
    return coords, weights


def default_atomic_radius(symbol):
    """
    Default per-atom radial scale in bohr based on the covalent radius.
    """
    elem = elements.isotope(symbol)
    radius_angstrom = getattr(elem, 'covalent_radius', None)
    if radius_angstrom is None:
        radius_angstrom = 0.7
    return radius_angstrom / BOHR_TO_ANGSTROM


def radial_grid_points(n_radial, scale=1.0, scheme='treutler_ahlrichs'):
    """
    Semi-infinite radial quadrature on [0, inf).

    Parameters
    ----------
    n_radial : int
        Number of radial nodes.
    scale : float
        Atomic scale in bohr.
    scheme : str
        ``'treutler_ahlrichs'`` for a logarithmic M4 grid, ``'mura_knowles'``
        for a log-cubic grid, or ``'rational'`` for the original algebraic map.
    """
    if scheme == 'treutler_ahlrichs':
        step = np.pi / (n_radial + 1.0)
        angle = np.arange(1, n_radial + 1, dtype=float) * step
        x = np.cos(angle)
        ln2 = scale / np.log(2.0)

        r = -ln2 * (1.0 + x) ** 0.6 * np.log((1.0 - x) / 2.0)
        dr = step * np.sin(angle) * ln2 * (1.0 + x) ** 0.6
        dr *= (-0.6 / (1.0 + x) * np.log((1.0 - x) / 2.0) + 1.0 / (1.0 - x))

        r = r[::-1]
        weights = dr[::-1] * r ** 2
    elif scheme == 'mura_knowles':
        x, wx = np.polynomial.legendre.leggauss(n_radial)
        t = np.clip(0.5 * (x + 1.0), 1e-14, 1.0 - 1e-14)
        wt = 0.5 * wx

        # Logarithmic radial map with denser sampling near the nuclei and a
        # smoother description of the asymptotic tail.
        r = -scale * np.log(1.0 - t ** 3)
        dr_dt = scale * (3.0 * t ** 2) / (1.0 - t ** 3)
        weights = wt * dr_dt * r ** 2
    elif scheme == 'rational':
        x, wx = np.polynomial.legendre.leggauss(n_radial)
        t = np.clip(0.5 * (x + 1.0), 1e-14, 1.0 - 1e-14)
        wt = 0.5 * wx

        r = scale * t / (1.0 - t)
        dr_dt = scale / (1.0 - t) ** 2
        weights = wt * dr_dt * r ** 2
    else:
        raise ValueError(
            "radial_grid must be 'treutler_ahlrichs', 'mura_knowles', or 'rational'."
        )
    return r, weights


def fibonacci_sphere(n_angular):
    """
    Equal-weight angular quadrature points on the unit sphere.
    """
    idx = np.arange(n_angular, dtype=float)
    z = 1.0 - 2.0 * (idx + 0.5) / n_angular
    rho = np.sqrt(np.clip(1.0 - z ** 2, 0.0, None))
    phi = np.pi * (3.0 - np.sqrt(5.0)) * idx

    x = rho * np.cos(phi)
    y = rho * np.sin(phi)
    directions = np.column_stack((x, y, z))
    weights = np.full(n_angular, 4.0 * np.pi / n_angular)
    return directions, weights


def lebedev_sphere(n_angular):
    """
    True Lebedev angular quadrature on the unit sphere.

    Parameters
    ----------
    n_angular : int
        Number of Lebedev points, e.g. 6, 14, 26, 38, 50, 74, ...
    """
    try:
        leb = get_lebedev_sphere(n_angular)
    except Exception as exc:
        raise ValueError(
            "Unsupported Lebedev grid size. "
            "Choose one of 6, 14, 26, 38, 50, 74, 86, 110, 146, 170, 194, "
            "230, 266, 302, 350, 434, 590, 770, 974, 1202, 1454, 1730, "
            "2030, 2354, 2702, 3074, 3470, 3890, 4334, 4802, 5294, 5810."
        ) from exc
    directions = np.column_stack((leb.x, leb.y, leb.z))
    weights = np.asarray(leb.w, dtype=float)
    return directions, weights


def becke_partition(coords, atom_coords):
    """
    Smooth partition of unity over atoms using the standard Becke switching form.
    """
    coords = np.asarray(coords, dtype=float)
    atom_coords = np.asarray(atom_coords, dtype=float)

    natom = atom_coords.shape[0]
    npts = coords.shape[0]
    p = np.ones((natom, npts), dtype=float)

    dist = np.linalg.norm(coords[None, :, :] - atom_coords[:, None, :], axis=2)

    for a in range(natom):
        for b in range(a + 1, natom):
            rab_vec = atom_coords[a] - atom_coords[b]
            rab = np.linalg.norm(rab_vec)
            if rab < 1e-14:
                continue

            mu = (dist[a] - dist[b]) / rab
            g = becke_switch(mu)
            s_ab = 0.5 * (1.0 - g)
            p[a] *= s_ab
            p[b] *= (1.0 - s_ab)

    denom = p.sum(axis=0)
    denom[denom == 0] = 1.0
    return p / denom


def becke_weight_response(coords, atom_coords, owners, local_weights, *, values=None):
    """Analytic Becke response, optionally summed against point ``values``.

    Exact reverse-product adaptation of Becke, JCP 88, 2547 (1988),
    doi:10.1063/1.454033, without atom-size corrections. Includes owned-point
    motion and retains clipping/coincident-center conventions. Returns
    (natom,npts,3), or (natom,3) when values of shape (npts,) are supplied.
    With values supplied, the compiled kernel accumulates the sum directly.
    """
    coords = np.asarray(coords, dtype=float)
    atom_coords = np.asarray(atom_coords, dtype=float)
    owners = np.asarray(owners, dtype=np.int64)
    local_weights = np.asarray(local_weights, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3 or atom_coords.ndim != 2 or atom_coords.shape[1] != 3:
        raise ValueError('Grid and atom coordinates must have shape (n,3).')
    npts = len(coords)
    if owners.shape != (npts,) or local_weights.shape != (npts,):
        raise ValueError('owners and local_weights must have shape (npts,).')
    if np.any(owners < 0) or np.any(owners >= len(atom_coords)):
        raise ValueError('Grid owner is outside the atom list.')
    contracted = values is not None
    if contracted:
        values = np.asarray(values, dtype=float)
        if values.shape != (npts,):
            raise ValueError('values must have shape (npts,).')
    if _gaussian_grid is None or not len(atom_coords):
        response = _numpy_becke_weight_response(coords, atom_coords, owners, local_weights)
        return np.einsum('agx,g->ax', response, values) if contracted else response
    weights = local_weights * values if contracted else local_weights
    response = _gaussian_grid.becke_weight_response(coords, atom_coords, owners, weights, contracted)
    return response[:, 0] if contracted else response


def _numpy_becke_weight_response(coords, atom_coords, owners, local_weights):
    """Analytic Becke-weight response by blocked reverse product contraction.

    Exact reorganization of the existing three-stage Becke partition
    (A. D. Becke, JCP 88, 2547, 1988, doi:10.1063/1.454033), with the same
    clipping and coincident-center conventions, without atom-size corrections.
    Product pullbacks avoid
    division by saturated switch factors. Includes motion of owned points.
    Returns (natom,npts,3); intermediate storage is bounded by point blocks.
    """
    coords, atom_coords = np.asarray(coords, dtype=float), np.asarray(atom_coords, dtype=float)
    owners, local_weights = np.asarray(owners, dtype=int), np.asarray(local_weights, dtype=float)
    natom, npts = len(atom_coords), len(coords)
    if owners.shape != (npts,) or local_weights.shape != (npts,):
        raise ValueError('owners and local_weights must have shape (npts,).')
    if np.any(owners < 0) or np.any(owners >= natom):
        raise ValueError('Grid owner is outside the atom list.')
    output = np.zeros((natom, npts, 3))
    for start in range(0, npts, 1024):
        stop = min(start+1024, npts)
        owner, weight = owners[start:stop], local_weights[start:stop]
        indices = np.arange(stop-start)
        diff = coords[None, start:stop]-atom_coords[:, None]
        dist = np.linalg.norm(diff, axis=2)
        unit = np.divide(diff, dist[:, :, None], out=np.zeros_like(diff), where=dist[:, :, None] > 1e-14)
        product = np.ones((natom, stop-start))
        tape = []
        for a in range(natom):
            for b in range(a+1, natom):
                separation = atom_coords[a]-atom_coords[b]
                distance = np.linalg.norm(separation)
                if distance < 1e-14:
                    continue
                mu = (dist[a]-dist[b])/distance
                g, gp = becke_switch_with_derivative(mu)
                switch = .5*(1-g)
                tape.append((a, b, distance, separation/distance, mu, switch, gp,
                             product[a].copy(), product[b].copy()))
                product[a] *= switch
                product[b] *= 1-switch
        denominator = product.sum(axis=0)
        denominator[denominator == 0] = 1.
        bar = np.broadcast_to(-weight*product[owner, indices]/denominator**2, product.shape).copy()
        bar[owner, indices] += weight/denominator
        block = output[:, start:stop]
        for a, b, distance, direction, mu, switch, gp, pa, pb in reversed(tape):
            factor = -.5*gp*(bar[a]*pa-bar[b]*pb)/distance
            block[a] -= factor[:, None]*(unit[a]+mu[:, None]*direction)
            block[b] += factor[:, None]*(unit[b]+mu[:, None]*direction)
            block[owner, indices] += factor[:, None]*(unit[a]-unit[b])
            bar[a] *= switch
            bar[b] *= 1-switch
    return output


def _forward_becke_weight_response(coords, atom_coords, owners, local_weights):
    """
    Derivative of atom-centered Becke weights with respect to nuclear positions.

    Returns
    -------
    dweights : ndarray, shape (natom, npts, 3)
        ``dweights[a, g, k] = d w_g / d R_{a,k}``.
    """
    coords = np.asarray(coords, dtype=float)
    atom_coords = np.asarray(atom_coords, dtype=float)
    owners = np.asarray(owners, dtype=int)
    local_weights = np.asarray(local_weights, dtype=float)

    natom = atom_coords.shape[0]
    npts = coords.shape[0]
    if owners.shape != (npts,):
        raise ValueError("owners must have shape (npts,).")
    if local_weights.shape != (npts,):
        raise ValueError("local_weights must have shape (npts,).")

    dweights = np.zeros((natom, npts, 3), dtype=float)
    point_owner_mask = np.eye(natom, dtype=float)[owners]

    diff = coords[None, :, :] - atom_coords[:, None, :]
    dist = np.linalg.norm(diff, axis=2)
    unit = np.zeros_like(diff)
    mask = dist > 1e-14
    unit[mask] = diff[mask] / dist[mask, None]

    for target in range(natom):
        p = np.ones((natom, npts), dtype=float)
        dp = np.zeros((natom, npts, 3), dtype=float)
        owner_move = point_owner_mask[:, target][:, None]

        for a in range(natom):
            for b in range(a + 1, natom):
                rab_vec = atom_coords[a] - atom_coords[b]
                rab = np.linalg.norm(rab_vec)
                if rab < 1e-14:
                    continue

                mu = (dist[a] - dist[b]) / rab
                g, gp = becke_switch_with_derivative(mu)
                s = 0.5 * (1.0 - g)

                dda = (owner_move - float(a == target)) * unit[a]
                ddb = (owner_move - float(b == target)) * unit[b]
                drab = (float(a == target) - float(b == target)) * (rab_vec / rab)
                dmu = (dda - ddb - mu[:, None] * drab[None, :]) / rab
                ds = -0.5 * gp[:, None] * dmu

                pa = p[a].copy()
                pb = p[b].copy()
                dpa = dp[a].copy()
                dpb = dp[b].copy()

                p[a] = pa * s
                dp[a] = dpa * s[:, None] + pa[:, None] * ds

                one_minus_s = 1.0 - s
                p[b] = pb * one_minus_s
                dp[b] = dpb * one_minus_s[:, None] - pb[:, None] * ds

        denom = p.sum(axis=0)
        denom[denom == 0] = 1.0
        ddenom = dp.sum(axis=0)

        owner_p = p[owners, np.arange(npts)]
        owner_dp = dp[owners, np.arange(npts), :]
        owner_partition_grad = (
            owner_dp * denom[:, None] - owner_p[:, None] * ddenom
        ) / (denom[:, None] ** 2)
        dweights[target] = local_weights[:, None] * owner_partition_grad

    return dweights


def becke_switch(mu):
    """
    Repeated Becke polynomial smoothing.
    """
    x = np.clip(np.asarray(mu, dtype=float), -1.0, 1.0)
    for _ in range(3):
        x = 0.5 * x * (3.0 - x ** 2)
    return x


def becke_switch_with_derivative(mu):
    """
    Repeated Becke polynomial smoothing and its derivative.
    """
    mu = np.asarray(mu, dtype=float)
    x = np.clip(mu, -1.0, 1.0)
    dx_dmu = np.where((mu >= -1.0) & (mu <= 1.0), 1.0, 0.0)
    for _ in range(3):
        fprime = 1.5 * (1.0 - x ** 2)
        x = 0.5 * x * (3.0 - x ** 2)
        dx_dmu = fprime * dx_dmu
    return x, dx_dmu
