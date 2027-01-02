"""Analytic and root-followed finite-difference gradients for isolated electronic roots."""
from copy import copy, deepcopy
import numpy as np
from scipy.optimize import linear_sum_assignment


def displaced_reference(reference, coords):
    """Rebuild the same native Hamiltonian and reconverge its reference."""
    from .dft.scf import project_density
    from .dft.rks import RKS
    from .dft.grid import AOGrid
    from .hf import RHF
    if any(getattr(reference, name, None) is not None
           for name in ('with_solvent', 'mm_mol', '_embedding_coords')):
        raise NotImplementedError('Finite-difference forces currently require an isolated molecule.')
    if getattr(reference, 'x2c', False):
        raise NotImplementedError('Finite-difference excited forces do not yet support X2C.')
    mol = copy(reference.mol)
    mol._atom = deepcopy(reference.mol._atom)
    mol.builtin_options = dict(reference.mol.builtin_options)
    mol.symmetry = False
    mol.set_geom(coords)
    mol.build()
    dm = project_density(reference, mol)
    if isinstance(reference, RKS):
        grid = reference.grid
        if not getattr(grid, 'moves_with_atoms', False):
            raise NotImplementedError('Finite-difference DFT forces require an atom-centered moving grid.')
        grid = AOGrid.atom_centered(mol, **grid.settings)
        return RKS(mol, grid=grid, xc=reference.xc).run(dm0=dm,
            conv_tol=min(reference.conv_tol, 1e-11), conv_tol_grad=1e-10,
            max_cycle=max(reference.max_cycle, 100))
    return RHF(mol).run(dm0=dm, tol=min(reference.conv_tol, 1e-11),
                        conv_tol_grad=1e-10, max_cycle=max(reference.max_cycle, 100))


def _displaced_energy(base, coords, state, min_overlap, gap_tolerance):
    from .tddft import TDA, TDDFT
    from .tddft_nac import _response_overlap
    mf = displaced_reference(base._scf, coords)
    if state == 0:
        return mf.e_tot
    driver = (TDA if base.response_method == 'tda' else TDDFT)(mf)
    driver.run(min(len(base.e)+2, driver.nocc*driver.nvir), tolerance=1e-9)
    scores = abs(_response_overlap(base, driver)[1:, 1:])
    rows, cols = linear_sum_assignment(-scores)
    idx = cols[np.argsort(rows)][state-1]
    if scores[state-1, idx] < min_overlap:
        raise RuntimeError('Lost electronic root. Reduce the displacement step.')
    separation = abs(driver.e - driver.e[idx])
    separation[idx] = np.inf
    if np.min(separation) < gap_tolerance:
        raise RuntimeError('Nearly degenerate electronic roots require a subspace derivative.')
    return mf.e_tot + driver.e[idx]


def _finite_difference_gradient(base, state, atoms, *, step=1e-3,
                                min_overlap=.5, gap_tolerance=1e-5):
    """Central differences of relaxed energies with AO-overlap root assignment."""
    if not np.isfinite(step) or step <= 0:
        raise ValueError('step must be finite and positive.')
    if not 0 < min_overlap <= 1 or not np.isfinite(gap_tolerance) or gap_tolerance <= 0:
        raise ValueError('Invalid root-tracking thresholds.')
    if state and len(base.e) > 1:
        separation = abs(np.asarray(base.e) - base.e[state-1])
        separation[state-1] = np.inf
        if np.min(separation) < gap_tolerance:
            raise RuntimeError('Nearly degenerate reference roots require a subspace derivative.')
    coords = base.mol.atom_coords()
    result = np.empty((len(atoms), 3))
    for row, atom in enumerate(atoms):
        for axis in range(3):
            energies = []
            for sign in (-1, 1):
                displaced = coords.copy()
                displaced[atom, axis] += sign*step
                energies.append(_displaced_energy(base, displaced, state, min_overlap, gap_tolerance))
            result[row, axis] = (energies[1]-energies[0])/(2*step)
    return result


class _DegenerateRoots(RuntimeError):
    """An individual root derivative is undefined in a degenerate subspace."""

    def __init__(self, message, roots):
        super().__init__(message)
        self.roots = roots


def _check_root_gaps(spectrum, roots, *, ground=False):
    if ground:
        close = [i for i in roots if spectrum[i] < 1e-7]
        if close:
            raise _DegenerateRoots('Excited roots must be isolated from the ground state.', close)
    close = [i for i in roots if np.count_nonzero(abs(spectrum-spectrum[i]) < 1e-7) != 1]
    if close:
        raise _DegenerateRoots('Degenerate roots require a subspace derivative.', close)


def _check_isolated_roots(base, roots, *, blocks=None, guess=None, check_neighbor=True):
    """Validate zero-based roots and return the spectrum including any probe."""
    from .tddft import TDA

    spectrum = base.e
    if getattr(base, '_next_energy', None) is not None:
        spectrum = np.append(spectrum, base._next_energy)
    if isinstance(base, TDA):
        if (np.iscomplexobj(spectrum) or not np.all(np.isfinite(spectrum))
                or np.any(np.diff(spectrum) < 0)):
            raise ValueError('Expected finite, ordered real TDA/TDDFT excitation energies.')
    _check_root_gaps(spectrum, roots, ground=isinstance(base, TDA))
    if check_neighbor and len(spectrum) - 1 in roots:
        dimension = base.nocc*base.nvir if isinstance(base, TDA) else base.space.size
        if len(spectrum) < dimension:
            probe = copy(base)
            if isinstance(base, TDA) and base.response_method == 'tda':
                probe = TDA(base._scf)
            if blocks is None:
                extended = probe.run(len(spectrum)+1, tolerance=1e-10).e
            else:
                from .transition_response import _orbital_block_action
                action = _orbital_block_action(*blocks, tda=base.response_method == 'tda')
                extended = probe._solve_davidson(len(spectrum)+1, blocks[0].T.ravel(),
                                                  action, tolerance=1e-10, guess=guess).e
            if isinstance(base, TDA):
                # A small residual does not preclude skipping a lower positive root.
                # Do this before allowing a retry for an unrelated degenerate root.
                if (len(extended) != len(spectrum)+1 or np.iscomplexobj(extended)
                        or not np.all(np.isfinite(extended))
                        or np.any(np.diff(extended) < 0)
                        or not np.allclose(extended[:-1], spectrum, atol=1e-7, rtol=0)):
                    raise RuntimeError('The expanded TDA/TDDFT solve did not recover the retained '
                                       'roots in order. Solve for more roots or tighten convergence.')
                _check_root_gaps(extended, roots, ground=True)
            elif np.count_nonzero(abs(extended-spectrum[-1]) < 1e-7) != 1:
                raise _DegenerateRoots('Degenerate roots require a subspace derivative.', [len(spectrum)-1])
            return extended
    return spectrum


def _gradient_atoms(base, state, atmlst):
    from numbers import Integral
    from .mol import _gradient_atom_indices
    if isinstance(state, bool) or not isinstance(state, Integral) or not 0 <= state <= len(base.e):
        raise ValueError('state must be zero (ground) or a computed one-based excited root.')
    return _gradient_atom_indices(base.mol, atmlst)
