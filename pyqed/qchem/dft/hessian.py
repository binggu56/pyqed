#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Native Hessian utilities for AO-based RKS.
"""

from copy import copy, deepcopy
from hashlib import sha256
from pathlib import Path
import pickle
import tempfile

import numpy as np

from pyqed.parallel import resolve_workers
from pyqed.qchem.mol import Molecule
from pyqed.units import amu_to_au, au2wavenumber

from .grid import AOGrid, _moving_grid_context
from .xc import needs_gradients
from .scf import scf_settings


def _displaced_gradient(spec, coords):
    mol = Molecule(atom=spec['atom'], basis=spec['basis'], charge=spec['charge'],
                   spin=spec['spin'], unit='bohr')
    mol.set_geom(coords)
    mol.build(options=spec['options'])
    grid = AOGrid.atom_centered(mol, **spec['grid'])
    mf = spec['class'](mol, grid=grid, xc=spec['xc'], init_guess=spec['init_guess'])
    for name, value in spec['scf'].items():
        setattr(mf, name, value)
    mf.run(dm0=spec['dm'])
    return np.asarray(mf.nuc_grad_method().run(), dtype=float)


def _n_zero_modes(coords, masses_au, zero_tol=1e-7):
    centered = np.asarray(coords, dtype=float) - np.einsum(
        'i,ij->j',
        masses_au,
        coords,
    ) / masses_au.sum()
    inertia = np.zeros((3, 3), dtype=float)
    for mass, r in zip(masses_au, centered):
        rr = np.dot(r, r)
        inertia += mass * (rr * np.eye(3) - np.outer(r, r))
    eigvals = np.linalg.eigvalsh(inertia)
    if eigvals[-1] < zero_tol:
        return 6
    linear = eigvals[0] < zero_tol * max(1.0, eigvals[-1])
    return 5 if linear else 6


def _translation_rotation_vectors(coords, masses_au):
    coords = np.asarray(coords, dtype=float)
    masses_au = np.asarray(masses_au, dtype=float)
    center = np.einsum('i,ij->j', masses_au, coords) / masses_au.sum()
    centered = coords - center
    mass_sqrt = np.sqrt(masses_au)

    translations = [
        np.einsum('i,x->ix', mass_sqrt, [1.0, 0.0, 0.0]).reshape(-1),
        np.einsum('i,x->ix', mass_sqrt, [0.0, 1.0, 0.0]).reshape(-1),
        np.einsum('i,x->ix', mass_sqrt, [0.0, 0.0, 1.0]).reshape(-1),
    ]

    inertia = np.einsum('i,ix,iy->xy', masses_au, centered, centered)
    inertia = np.eye(3) * np.trace(inertia) - inertia
    _, axes = np.linalg.eigh(inertia)
    axes = axes[:, ::-1]
    ex, ey, ez = axes.T

    rotated = centered.dot(axes)
    cx, cy, cz = rotated.T
    rotations = [
        (mass_sqrt[:, None] * (cy[:, None] * ez - cz[:, None] * ey)).reshape(-1),
        (mass_sqrt[:, None] * (cz[:, None] * ex - cx[:, None] * ez)).reshape(-1),
        (mass_sqrt[:, None] * (cx[:, None] * ey - cy[:, None] * ex)).reshape(-1),
    ]
    return translations, rotations


def _project_vibrational_subspace(mass_hess, coords, masses_au, zero_tol=1e-7,
                                exclude=None):
    translations, rotations = _translation_rotation_vectors(coords, masses_au)
    tr_space = list(translations)

    n_zero = _n_zero_modes(coords, masses_au, zero_tol=zero_tol)
    if n_zero == 5:
        tr_space.extend(rotations[:2])
    elif n_zero == 6:
        tr_space.extend(rotations)

    tr_space = np.asarray(tr_space, dtype=float)
    if exclude is not None:
        extra = np.asarray(exclude, dtype=float)
        if extra.ndim == 2:
            extra = extra[None]
        if extra.ndim != 3 or extra.shape[1:] != coords.shape or not len(extra):
            raise ValueError("exclude must have shape (nvectors, natoms, 3)")
        extra = extra.reshape(len(extra), -1)
        norms = np.linalg.norm(extra, axis=1)
        if not np.all(np.isfinite(extra)) or np.any(norms == 0):
            raise ValueError("exclude vectors must be finite and nonzero")
        rigid_norms = np.linalg.norm(tr_space, axis=1)
        active = rigid_norms > zero_tol * max(1., rigid_norms.max())
        vectors = np.vstack((tr_space[active] / rigid_norms[active, None],
                             extra / norms[:, None]))
        left, singular, _ = np.linalg.svd(vectors.T, full_matrices=True)
        rank = np.count_nonzero(singular > zero_tol * singular[0])
        basis = left[:, rank:]
        if not basis.shape[1]:
            raise ValueError("exclude leaves no transverse vibrational directions")
        values, modes = np.linalg.eigh(basis.T @ mass_hess @ basis)
        return values, basis @ modes
    q, _ = np.linalg.qr(tr_space.T)
    projector = np.eye(mass_hess.shape[0]) - q.dot(q.T)
    eigvals, eigvecs = np.linalg.eigh(projector)
    basis = eigvecs[:, eigvals > zero_tol]
    reduced_hess = basis.T.dot(mass_hess).dot(basis)
    force_const_au, mode = np.linalg.eigh(reduced_hess)
    return force_const_au, basis.dot(mode)


def analyze_hessian(
    hess,
    coords,
    masses_amu,
    remove_translation_rotation=True,
    negative_imaginary=True,
    zero_tol=1e-7,
    exclude=None,
):
    """Analyze Cartesian curvature into vibrational or transverse modes.

    ``exclude`` supplies additional mass-weighted vectors with shape
    ``(nvectors, natoms, 3)`` (or one ``(natoms, 3)`` vector), such as reaction
    tangents sqrt(M) dR/dq. They are removed together with rigid motions.
    ``mass_weighted_modes`` are unit eigenvectors L, whereas ``modes`` are
    Cartesian displacements normalized using masses in amu.

    The transverse projection adapts Miller, Handy and Adams, J. Chem. Phys.
    72, 99-112 (1980), doi:10.1063/1.438959. At a prescribed nonstationary
    path these are local projected Cartesian curvatures, not equilibrium
    frequencies or a relaxed reaction-path Hamiltonian. The routine neither
    optimizes the path nor adds curved-constraint gradient corrections.
    """
    masses_au = np.asarray(masses_amu, dtype=float) * amu_to_au
    coords = np.asarray(coords, dtype=float)
    natm = coords.shape[0]

    hess = np.asarray(hess, dtype=float)
    if hess.ndim == 4:
        hess = hess.transpose(0, 2, 1, 3).reshape(natm * 3, natm * 3)
    factors = np.repeat(masses_au ** -0.5, 3)
    mass_hess = factors[:, None] * hess * factors[None, :]

    if remove_translation_rotation:
        force_const_au, mode = _project_vibrational_subspace(
            mass_hess,
            coords,
            masses_au,
            zero_tol=zero_tol,
            exclude=exclude,
        )
    else:
        if exclude is not None:
            raise ValueError("exclude requires remove_translation_rotation=True")
        force_const_au, mode = np.linalg.eigh(mass_hess)
    freq_au = np.lib.scimath.sqrt(force_const_au)
    if negative_imaginary and np.iscomplexobj(freq_au):
        freq_au = freq_au.real - np.abs(freq_au.imag)

    masses_amu = np.asarray(masses_amu, dtype=float)
    norm_mode = np.einsum(
        'z,zri->izr',
        masses_amu ** -0.5,
        mode.reshape(natm, 3, -1),
    )
    reduced_mass_amu = 1.0 / np.einsum('izr,izr->i', norm_mode, norm_mode)

    return {
        'freq_au': np.asarray(freq_au),
        'freq_cm1': np.asarray(freq_au) * au2wavenumber,
        'freq_wavenumber': np.asarray(freq_au) * au2wavenumber,
        'modes': np.asarray(norm_mode),
        'norm_mode': np.asarray(norm_mode),
        'reduced_mass_au': np.asarray(reduced_mass_amu) * amu_to_au,
        'reduced_mass_amu': np.asarray(reduced_mass_amu),
        'reduced_mass': np.asarray(reduced_mass_amu),
        'force_constants_au': np.asarray(force_const_au),
        'mass_weighted_modes': mode.T.reshape(-1, natm, 3),
    }


class Hessian:
    """
    Cartesian Hessian for native ``pyqed.qchem.dft.RKS`` objects.

    Notes
    -----
    The Hessian is currently evaluated by finite differences of analytic
    nuclear gradients.
    """

    def __init__(self, mf):
        self.base = mf
        self.mol = mf.mol
        self.hess = None
        self.coords = np.asarray(self.mol.atom_coords(), dtype=float)
        self._mf_last = None

    def run(self, step=1e-3, symmetrize=True, *, workers=None, cache_dir=None):
        """Differentiate gradients, reusing the Hessian for Wigner sampling."""
        self.hess = self._finite_difference(step, symmetrize, resolve_workers(workers), cache_dir)
        return self.hess

    def _finite_difference(self, step, symmetrize, workers, cache_dir):
        if not np.isfinite(step) or step <= 0 or int(workers) != workers or workers < 1:
            raise ValueError('step must be positive and workers a positive integer.')
        grid = self.base.grid
        if getattr(grid, 'kind', None) != 'atom_centered':
            raise NotImplementedError('Hessians require atom-centered grids.')
        settings = dict(grid.settings)
        settings.setdefault('with_grad', needs_gradients(self.base.xc))
        spec = dict(atom=deepcopy(self.mol.atom), basis=deepcopy(self.mol.basis),
                    charge=self.mol.charge, spin=self.mol.spin,
                    options=dict(self.mol.builtin_options), grid=settings,
                    xc=self.base.xc, init_guess=self.base.init_guess,
                    dm=np.array(self.base.dm, copy=True), **{'class': self.base.__class__},
                    scf=scf_settings(self.base))
        root = Path(__file__).parents[1]
        source = b''.join(path.read_bytes() for path in sorted(root.rglob('*.py')))
        source += repr([(str(p), p.stat().st_size, p.stat().st_mtime_ns)
                        for p in sorted(root.glob('*.so'))]).encode()
        basis_context = (None if self.mol._bas is None else
                         _moving_grid_context(self.mol, settings, settings['with_grad']))
        key = sha256(source + pickle.dumps((spec, basis_context, self.coords, step, symmetrize))).hexdigest()
        cached = getattr(self.base, '_hessian_cache', None)
        path = None if cache_dir is None else Path(cache_dir)/f'{key}.npz'
        if cached is not None and cached[0] == key:
            self.cache_hit = True
            return cached[1].copy()
        if path is not None and path.exists():
            with np.load(path, allow_pickle=False) as data:
                hess = data['hessian']
            self.cache_hit = True
            self.base._hessian_cache = (key, hess.copy())
            return hess
        coords0 = np.asarray(self.coords, dtype=float)
        natm = coords0.shape[0]
        ndof = 3 * natm
        hess = np.zeros((ndof, ndof), dtype=float)

        displacements = []
        for i in range(ndof):
            disp = np.zeros(ndof, dtype=float)
            disp[i] = step
            displacements.extend([(coords0.reshape(-1) + sign*disp).reshape(natm, 3)
                                  for sign in (1, -1)])
        if workers == 1:
            gradients = [_displaced_gradient(spec, coords) for coords in displacements]
        else:
            from joblib import Parallel, delayed, parallel_config
            spec['options']['workers'] = 1
            with parallel_config(backend='loky', inner_max_num_threads=1):
                gradients = Parallel(n_jobs=int(workers))(
                    delayed(_displaced_gradient)(spec, coords) for coords in displacements)
        for i in range(ndof):
            g_plus, g_minus = (g.reshape(-1) for g in gradients[2*i:2*i+2])
            hess[:, i] = (g_plus - g_minus) / (2.0 * step)

        if symmetrize:
            hess = 0.5 * (hess + hess.T)

        self.base._hessian_cache = (key, hess.copy())
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as stream:
                temporary = Path(stream.name)
                np.savez(stream, hessian=hess)
            temporary.replace(path)
        return hess

    def kernel(self, step=1e-3, symmetrize=True, **kwargs):
        """
        Alias for ``run()``.
        """
        return self.run(step=step, symmetrize=symmetrize, **kwargs)

    def vibrational_analysis(
        self,
        remove_translation_rotation=True,
        negative_imaginary=True,
        zero_tol=1e-7,
    ):
        if self.hess is None:
            raise ValueError("Run the Hessian calculation before requesting vibrational analysis.")
        return analyze_hessian(
            self.hess,
            self.coords,
            self.mol.atom_mass_list(),
            remove_translation_rotation=remove_translation_rotation,
            negative_imaginary=negative_imaginary,
            zero_tol=zero_tol,
        )

    def frequencies(self, unit='cm^-1', **kwargs):
        data = self.vibrational_analysis(**kwargs)
        unit = unit.lower()
        if unit in ('cm^-1', 'cm-1', 'wavenumber', 'wavenumbers'):
            return data['freq_cm1']
        if unit in ('au', 'a.u.', 'hartree'):
            return data['freq_au']
        raise ValueError("unit must be 'cm^-1' or 'au'.")
