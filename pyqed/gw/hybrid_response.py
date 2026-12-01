"""Moving-grid PBE0 CPKS response for molecular block-Dyson GW/BSE."""
from copy import copy
from itertools import product

import numpy as np
from scipy.linalg import lu_factor

from pyqed.qchem.basis_derivatives import _ao_atom_indices
from pyqed.qchem.dft.curvature import weight_derivatives, _orbital_response_matrix
from pyqed.qchem.dft.grid import (_basis_and_transform, _evaluate_native_basis_derivatives,
                                  _transform_native_ao, becke_weight_response,
                                  density_variables, potential)
from pyqed.qchem.dft.xc import xc_kernel
from pyqed.qchem.hf.hessian import RHFHessian
from pyqed.qchem.hf.rhf import get_jk
from pyqed.qchem.orbital_response import OrbitalResponse
from .response import _FirstJet, _Jet, _second_array


def grid_blocks(mf, modes, order):
    """Directional AO and Becke jets, streaming the atom-owned grid."""
    grid, mol = mf.grid, mf.mol
    basis, transform = _basis_and_transform(mol)
    atoms = _ao_atom_indices(mol)
    directions = modes.reshape(len(modes), mol.natom, 3)
    axes = np.eye(3, dtype=int)
    components = [np.zeros(3, dtype=int), *axes]
    orders = [o for o in product(range(order+2), repeat=3) if 2 <= sum(o) <= order+1]
    for start in range(0, len(grid.weights), 256):
        sl = slice(start, start+256)
        points = grid.coords[sl]
        ao = {tuple(k): v for k, v in zip(components, (grid.ao[sl], *grid.ao_grad[:, sl]))}
        higher = _evaluate_native_basis_derivatives(basis, points, orders, threads=1)
        ao.update({k: _transform_native_ao(v, transform).T for k, v in zip(orders, higher)})
        velocity = -directions[:, None, atoms, :]
        weights = grid.weights[sl]
        w = (_Jet if order == 2 else _FirstJet).constant(weights, len(modes))
        if grid.moves_with_atoms:
            owners = grid.owners[sl]
            velocity = velocity + directions[:, owners, None, :]
            args = (points, mol.atom_coords(), owners, grid.local_weights[sl])
            if order == 1:
                dw = becke_weight_response(*args)
                w.d = np.einsum('xak,agk->xg', directions, dw)
            else:
                _, dw, ddw = weight_derivatives(*args)
                w.d = modes @ dw
                w.h = _second_array(len(modes), lambda i,j,x,y:
                                    np.einsum('a,b,abg->g', modes[x], modes[y], ddw, optimize=True))
        fields = []
        for k in components:
            first = sum(velocity[..., a]*ao[tuple(k+axes[a])] for a in range(3))
            if order == 1:
                fields.append(_FirstJet(ao[tuple(k)], first))
            else:
                second = _second_array(len(modes), lambda i,j,x,y: sum(
                    velocity[x,...,a]*velocity[y,...,b]*ao[tuple(k+axes[a]+axes[b])]
                    for a,b in np.ndindex(3,3)))
                fields.append(_Jet(ao[tuple(k)], first, second))
        yield fields, w


class HybridOrbitalResponse(RHFHessian):
    """Use the shared perturbed Roothaan equations with the hybrid density kernel."""

    def __init__(self, mf):
        from pyqed.qchem.dft.rks import RKS
        if not isinstance(mf, RKS) or mf.xc.lower() != 'pbe0':
            raise NotImplementedError('Molecular hybrid forward response supports builtin PBE0.')
        grid = mf.grid
        z = density_variables(mf.make_rdm1(), grid.ao, grid.ao_grad)
        _, _, kernel = xc_kernel(z[0], z[1:], mf.xc)
        def induced(dm):
            j, k = get_jk(mf.mol, dm)
            dz = density_variables(dm, grid.ao, grid.ao_grad)
            dv = np.einsum('xyg,yg->xg', kernel, dz)
            return j - .5*mf.hyb*k + potential(dv*grid.weights, grid.ao, grid.ao_grad)
        linearized = copy(mf)
        linearized.get_veff = induced
        super().__init__(linearized)
        co, cv = mf.mo_coeff[:,:mf.nocc], mf.mo_coeff[:,mf.nocc:]
        gap = mf.mo_energy[mf.nocc:,None] - mf.mo_energy[None,:mf.nocc]
        self.matrix = -_orbital_response_matrix(mf.mol, co, cv, gap, mf.hyb, grid, kernel, 512)
        self.gap = gap
        self.factor = lu_factor(self.matrix)

    solve = OrbitalResponse.solve
    apply = OrbitalResponse.apply
    apply_transpose = OrbitalResponse.apply_transpose

    def _occupied_responses(self, amplitudes, mo_coeff, cocc, factors, occidx):
        return super()._occupied_responses(amplitudes, mo_coeff, cocc, None, occidx)
