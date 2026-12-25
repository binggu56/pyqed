"""Ritz residuals for finite spatial SU(2) MPS and complementary-operator MPOs."""
import numpy as np

from pyqed.mps.nonabelian.environment import (
    _left_reduced_rank_coupled_block, normalize_site_tensor_layout,
)
from pyqed.mps.nonabelian.states import (
    _backward_reachable, _forward_reachable, _fuse_spatial_sectors,
)


def _orthogonalize(rows):
    """Stack orthogonal fusion paths, sharing a single QR across all columns."""
    columns = {}
    width = 0
    dtype = float
    for row in rows:
        for key, block in row.items():
            dtype = np.result_type(dtype, block.dtype)
            if key not in columns:
                end = width + block.shape[1] * block.shape[2]
                columns[key] = slice(width, end), block.shape[1:]
                width = end
    heights = [len(next(iter(row.values()))) for row in rows]
    matrix = np.zeros((sum(heights), width), dtype=dtype)
    offset = 0
    for row, height in zip(rows, heights):
        for key, block in row.items():
            matrix[offset:offset + height, columns[key][0]] = block.reshape(height, -1)
        offset += height
    r = np.linalg.qr(matrix, mode="r")
    return {key: r[:, section].reshape(len(r), *shape)
            for key, (section, shape) in columns.items()}


def _advance(core, blocks, tensors, left, p, right, final):
    """One output fusion path, before merging with the other paths to right."""
    row = {}
    for i, site in enumerate(tensors):
        for (l, s, r), tensor in site.data.items():
            ket = tensor[:, 0, :]
            if (left, p, right) == (l, s, r) and (i, l, -1) in blocks:
                row[i, r, -1] = blocks[i, l, -1] @ ket
            routes = _left_reduced_rank_coupled_block(core, left, l, p, s, right, r)
            propagated = {}
            for (a, b), w in routes.items():
                if final and b != 0:
                    continue
                prefix = blocks.get((i, l, a))
                if prefix is None:
                    continue
                if a not in propagated:
                    propagated[a] = prefix @ ket
                term = np.einsum("rld,lm->rmd", propagated[a], w[:, :, 0, 0])
                key = i, r, b
                if key in row:
                    term = term + row[key]
                row[key] = term
    return row


def _images(snapshots, mpo):
    """Return coordinates of all ket and H-ket columns in one isometric frame.

    The normal/complementary MPO starts in channel 1 and ends in 0.
    Channel -1 carries the identity independently of the Hamiltonian.
    Each environment has axes (orthogonal prefix, MPO component, ket bond).
    """
    chains = [[normalize_site_tensor_layout(t) for t in s.tensors] for s in snapshots]
    vacuum, physical = chains[0][0].qns[0][0], chains[0][0].qns[1]
    target = chains[0][-1].qns[2][0]
    forward = _forward_reachable(physical, len(mpo), vacuum)
    allowed = _backward_reachable(physical, forward, target)
    env = {vacuum: {(i, vacuum, ch): np.ones((1, 1, 1))
                    for i in range(len(chains)) for ch in (-1, 1)}}
    for site, (core, tensors) in enumerate(zip(mpo, zip(*chains), strict=True)):
        rows = {}
        for left, blocks in env.items():
            for p in physical:
                for right in _fuse_spatial_sectors(left, p):
                    if right not in allowed[site + 1]:
                        continue
                    row = _advance(core, blocks, tensors, left, p, right,
                                   final=site == len(mpo) - 1)
                    if row:
                        rows.setdefault(right, []).append(row)
        env = {q: _orthogonalize(group) for q, group in rows.items()}
    end = env[target]
    states = np.column_stack([end[i, target, -1].ravel() for i in range(len(chains))])
    images = np.column_stack([end.get((i, target, 0), np.zeros(len(states))).ravel()
                              for i in range(len(chains))])
    return states, images


def ritz_residuals(snapshots, mpo, basis, nroots=None):
    """Compute absolute residuals without subtracting near-equal squared norms."""
    states, images = _images(snapshots, mpo)
    states, images = states @ basis, images @ basis
    h = states.conj().T @ images
    e, c = np.linalg.eigh((h + h.conj().T) * .5)
    c = c[:, :nroots]
    return np.linalg.norm(images @ c - (states @ c) * e[:nroots], axis=0)
