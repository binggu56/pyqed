"""Preparation of pyrazine equilibrium geometry and dimensionless modes."""
import numpy as np
from pyqed.qchem.dft.hessian import analyze_hessian
from pyqed.units import amu_to_au

ATOM = """
N   0.000000   1.340000   0.000000
C   1.160000   0.670000   0.000000
C   1.160000  -0.670000   0.000000
N   0.000000  -1.340000   0.000000
C  -1.160000  -0.670000   0.000000
C  -1.160000   0.670000   0.000000
H   2.095000   1.210000   0.000000
H   2.095000  -1.210000   0.000000
H  -2.095000  -1.210000   0.000000
H  -2.095000   1.210000   0.000000
"""


def normal_modes(basis, optimize=False, output=None, *, xc=None):
    """Build all modes and assign 6a/10a in the fixed molecular orientation."""
    from pyscf import gto, scf, lib
    lib.num_threads(1)
    reference = gto.M(atom=ATOM, unit='angstrom', basis=basis, verbose=0)
    def mean_field(mol):
        if xc is None:
            return scf.RHF(mol).run(conv_tol=1e-12)
        from pyscf import dft
        mf = dft.RKS(mol, xc=xc)
        mf.grids.level = 4
        return mf.run(conv_tol=1e-12)

    if optimize:
        from scipy.optimize import minimize
        initial = reference.atom_coords()
        # Five independent D2h coordinates: N-y, C-x/y, H-x/y.
        mapping = np.zeros((10, 3, 5))
        mapping[0, 1, 0], mapping[3, 1, 0] = 1, -1
        for atom, sx, sy in [(1,1,1),(2,1,-1),(4,-1,-1),(5,-1,1)]:
            mapping[atom,0,1], mapping[atom,1,2] = sx, sy
        for atom, sx, sy in [(6,1,1),(7,1,-1),(8,-1,-1),(9,-1,1)]:
            mapping[atom,0,3], mapping[atom,1,4] = sx, sy
        history = []
        def objective(q):
            current = reference.set_geom_(np.einsum('aik,k->ai', mapping, q), unit='bohr', inplace=False)
            calc = mean_field(current)
            if not calc.converged:
                raise RuntimeError('Optimization SCF failed')
            gradient = calc.nuc_grad_method().kernel()
            history.append([calc.e_tot, np.max(abs(gradient))])
            return calc.e_tot, np.einsum('ai,aik->k', gradient, mapping)
        q0 = [initial[0,1], initial[1,0], initial[1,1], initial[6,0], initial[6,1]]
        result = minimize(objective, q0, jac=True, method='BFGS',
                          options={'gtol': 1e-7, 'maxiter': 100})
        reference = reference.set_geom_(np.einsum('aik,k->ai', mapping, result.x), unit='bohr', inplace=False)
        np.savez(output / 'geometry_optimization.npz', history=history,
                 coords_bohr=reference.atom_coords(), success=result.success, message=str(result.message))
    mf = mean_field(reference)
    if optimize:
        residual = np.max(abs(mf.nuc_grad_method().kernel()))
        print('Optimized Cartesian gradient max:', residual, flush=True)
        if residual > 1e-6:
            raise RuntimeError('Geometry optimization did not reach the Cartesian gradient threshold')
    if not mf.converged:
        raise RuntimeError('Normal-mode SCF did not converge')
    coords = reference.atom_coords()
    masses = reference.atom_mass_list()
    hessian = mf.Hessian().kernel().transpose(0, 2, 1, 3).reshape(30, 30)
    vibration = analyze_hessian(hessian, coords, masses)
    frequencies = np.asarray(vibration['freq_cm1'])
    if len(frequencies) != 24 or np.iscomplexobj(frequencies) or np.any(frequencies <= 0):
        raise ValueError('Require 24 positive vibrational frequencies; optimize the reference geometry')
    order = np.argsort(frequencies)[::-1]
    frequencies = frequencies[order]
    vectors = vibration['modes'][order]
    # Reflection parities include both atom permutation and vector rotation.
    parities = []
    for axis in range(3):
        reflection = np.eye(3)
        reflection[axis, axis] = -1
        distance = np.linalg.norm((coords @ reflection)[:, None] - coords[None], axis=2)
        permutation = distance.argmin(axis=1)
        if np.max(distance[np.arange(10), permutation]) > 1e-6:
            raise ValueError('Reference geometry lacks the required reflection symmetry')
        reflected = vectors[:, permutation] @ reflection
        parities.append(np.einsum('mai,mai,a->m', vectors, reflected, masses))
    parities = np.array(parities).T
    explicit = []
    for label, target, signs in [('6a', 600., (1, 1, 1)),
                                  ('10a', 920., (-1, 1, -1))]:
        candidates = np.flatnonzero(np.all(abs(parities - signs) < 1e-3, axis=1))
        if not len(candidates):
            raise ValueError(f'No symmetry-pure candidate for {label}')
        selected = candidates[np.argmin(abs(frequencies[candidates] - target))]
        explicit.append(int(selected))
        print(f'{label}: mode {selected}, {frequencies[selected]:.2f} cm^-1')
    # Cartesian mass normalization uses amu; convert to dimensionless Q.
    omega = np.asarray(vibration['freq_au'])[order]
    modes = vectors / np.sqrt(amu_to_au * omega)[:, None, None]
    symbols = [reference.atom_symbol(i) for i in range(10)]
    return coords, symbols, modes, frequencies, np.array(explicit), parities
