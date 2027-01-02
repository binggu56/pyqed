"""Cache keys for ground- and excited-state nuclear response."""
import numpy as np


def _fingerprint(*values):
    import hashlib

    digest = hashlib.blake2b(digest_size=16)
    for value in values:
        if value is None:
            digest.update(b'None')
            continue
        array = np.ascontiguousarray(value)
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(memoryview(array).cast('B'))
    return digest.digest()


def _hamiltonian_key(mf):
    """Track the geometry, quadrature and integral inputs without copying ERIs or AO tables."""
    mol, grid = mf.mol, getattr(mf, 'grid', None)
    core = getattr(mol, 'hcore', None)
    data = _fingerprint(mol.atom_coords(), mol.atom_charges(), core,
                        getattr(grid, 'coords', None), getattr(grid, 'weights', None),
                        getattr(grid, 'owners', None), getattr(grid, 'local_weights', None))
    return (data, id(mol), id(core), id(grid), id(getattr(grid, 'ao', None)),
            getattr(grid, 'moves_with_atoms', False), getattr(mf, 'xc', None),
            repr(mol.builtin_options), id(mol.eri_factors), id(mol.eri),
            id(getattr(mol, 'eri_s8', None)), id(getattr(mol, 'eri_s4', None)))


def _electronic_key(mf, td=None, *, extra=()):
    roots = () if td is None else (td.e, *(v for pair in td.xy for v in pair))
    data = _fingerprint(mf.mo_coeff, mf.mo_occ, mf.mo_energy, getattr(mf, 'dm', None),
                        *extra, *roots)
    return (data, id(mf), getattr(mf, '_scf_generation', 0),
            getattr(td, 'response_method', None), getattr(td, '_next_energy', None),
            getattr(mf, 'converged', None),
            id(getattr(td, 'with_solvent', None)), id(getattr(mf, 'with_solvent', None)),
            id(getattr(mf, '_embedding_coords', None)), id(getattr(mf, 'mm_mol', None)),
            getattr(mf, 'x2c', False))


def _derivative_key(mf, td=None, *, extra=()):
    """Track mutable solution data without materializing packed ERIs or AO grids."""
    return _hamiltonian_key(mf), _electronic_key(mf, td, extra=extra)
