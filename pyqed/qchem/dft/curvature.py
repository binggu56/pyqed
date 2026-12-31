"""Moving Becke grid and hybrid orbital response. See weight_derivatives."""
import numpy as np
from .grid import _grid_partials
from ..hf.rhf import get_jk
from ..hf.hessian import _fitted_orbital_matrix


def weight_derivatives(coords, centers, owners, local_weights):
    """Value, first and second total derivatives of moving Becke weights.

    Exact second-order chain rule for Becke, JCP 88, 2547 (1988),
    doi:10.1063/1.454033; includes atom-owned grid movement and normalization.
    Compiled point-local triangular jets or NumPy block-local jets implement
    identical response terms without displaced geometry evaluations.
    Derivative axes follow atom-major Cartesian coordinates.
    """
    from .grid import _gaussian_grid

    if _gaussian_grid is not None:
        values = _gaussian_grid.becke_derivatives(coords, centers, owners, local_weights)
        n = centers.size
        return values[0], values[1 : 1 + n], values[1 + n :].reshape(n, n, len(coords))
    n = centers.size
    g = len(coords)

    def const(v):
        return np.broadcast_to(v, (g,)).copy(), np.zeros((n, g)), np.zeros((n, n, g))

    def mul(a, b):
        v, d, h = a
        w, e, k = b
        return (
            v * w,
            d * w + e * v,
            h * w + k * v + d[:, None] * e[None, :] + e[:, None] * d[None, :],
        )

    def unary(a, value, first, second):
        v, d, h = a
        return value, first * d, first * h + second * d[:, None] * d[None, :]

    def inv(a):
        v = a[0]
        return unary(a, 1 / v, -1 / v**2, 2 / v**3)

    def norm(vector, coefficients):
        r = np.linalg.norm(vector, axis=1)
        if np.any(r < 1e-14):
            raise ValueError('Becke curvature is undefined at coincident centers/grid points.')
        unit = vector / r[:, None]
        d = np.einsum('xgi,gi->xg', coefficients, unit)
        h = (np.einsum('xgi,ygi->xyg', coefficients, coefficients) - d[:, None] * d[None, :]) / r
        return r, d, h

    eye = np.eye(n).reshape(n, len(centers), 3)
    distances = []
    for a in range(len(centers)):
        velocity = eye[:, owners, :] - eye[:, a, None, :]
        distances.append(norm(coords - centers[a], velocity))
    partitions = [const(1.0) for _ in centers]
    for a in range(len(centers)):
        for b in range(a):
            separation = norm(
                np.broadcast_to(centers[a] - centers[b], (g, 3)),
                np.broadcast_to((eye[:, a] - eye[:, b])[:, None, :], (n, g, 3)),
            )
            delta = tuple(x - y for x, y in zip(distances[a], distances[b]))
            mu = mul(delta, inv(separation))
            mask = abs(mu[0]) <= 1
            mu = (np.clip(mu[0], -1, 1), mu[1] * mask, mu[2] * mask)
            for _ in range(3):
                v = mu[0]
                mu = unary(mu, 0.5 * v * (3 - v * v), 1.5 * (1 - v * v), -3 * v)
            switch = ((1 - mu[0]) / 2, -mu[1] / 2, -mu[2] / 2)
            complement = (1 - switch[0], -switch[1], -switch[2])
            partitions[a] = mul(partitions[a], switch)
            partitions[b] = mul(partitions[b], complement)
    total = tuple(sum(p[k] for p in partitions) for k in range(3))
    selected = tuple(
        np.stack([p[k] for p in partitions])[owners, ..., np.arange(g)] for k in range(3)
    )
    # Advanced indexing puts grid first; restore derivative-leading layout.
    selected = (selected[0], selected[1].T, selected[2].transpose(1, 2, 0))
    return tuple(v * local_weights for v in mul(selected, inv(total)))


def _coulomb_exchange_matrix(mol, co, cv, hyb):
    """Exact occupied-index MO blocks from packed AO pairs; 64 MiB scratch estimate.

    Two half transformations retain only occupied–virtual and occupied–occupied
    pair rows. No full AO/MO or four-virtual integral tensor is restored.
    """
    factors = getattr(mol, 'eri_factors', None)
    if factors is not None:
        return _fitted_orbital_matrix(factors, co, cv, hyb)
    source = getattr(mol, 'eri_s8', None)
    if source is None:
        source = getattr(mol, 'eri_s4', None)
    if source is None:
        return None
    return _packed_orbital_matrix(source, co, cv, hyb)


def _packed_orbital_matrix(source, co, cv, hyb, coulomb=True):
    from ..ao2mo import _ao2mo

    if _ao2mo is None or not _ao2mo.has_blas:
        return None
    no, nv = co.shape[1], cv.shape[1]
    size = no * nv
    c = np.column_stack((co, cv))
    nao, nmo = c.shape
    ap = nao * (nao + 1) // 2
    mp = nmo * (nmo + 1) // 2
    oi, oj = np.tril_indices(no)
    vir = np.arange(no, nmo)
    vo = vir[:, None] * (vir[:, None] + 1) // 2 + np.arange(no)
    selected = np.concatenate((vo.ravel(), oi * (oi + 1) // 2 + oj))
    if 8 * (len(selected) * (ap + mp) + 256 * mp + 3 * nao * nao + 5 * size * size) > 64 * 1024**2:
        return None
    half = np.empty((len(selected), ap))
    for start in range(0, ap, 128):
        stop = min(start + 128, ap)
        half[:, start:stop] = _ao2mo.packed_half_transform(source, c, start, stop)[:, selected].T
    projected = _ao2mo.packed_half_transform(half, c)
    ovov = projected[:size, vo.ravel()].reshape(nv, no, nv, no)
    matrix = 4 * ovov if coulomb else np.zeros_like(ovov)
    if hyb:
        oo = np.maximum(np.arange(no)[:, None], np.arange(no))
        oo = oo * (oo + 1) // 2 + np.minimum(np.arange(no)[:, None], np.arange(no))
        vv = np.maximum(vir[:, None], vir)
        vv = vv * (vv + 1) // 2 + np.minimum(vir[:, None], vir)
        oovv = projected[size + oo[:, :, None, None], vv[None, None, :, :]]
        matrix -= hyb * (oovv.transpose(2, 0, 3, 1) + ovov.transpose(0, 3, 2, 1))
    return matrix.reshape(size, size)


def _jk_response(mol, density, hyb, sr, beta):
    j, k = get_jk(mol, density)
    potential = j - 0.5 * hyb * k
    if sr is not None:
        potential += (0.5 * beta) * sr.contract(density)
    return potential


def _orbital_response_matrix(mol, co, cv, gap, hyb, grid, kernel, block_size, sr=None, beta=0.0):
    """Exact small-space CPKS matrix; grid transition products stay blocked."""
    size = gap.size
    matrix = (None if sr is not None and sr.factors is not None
              else _coulomb_exchange_matrix(mol, co, cv, hyb))
    if sr is not None and matrix is not None:
        t = sr.transform
        exchange = _packed_orbital_matrix(
            sr.integrals,
            co if t is None else t @ co,
            cv if t is None else t @ cv,
            -beta,
            coulomb=False,
        )
        matrix = None if exchange is None else matrix + exchange
    if matrix is None:
        matrix = np.zeros((size, size))
        for a in range(cv.shape[1]):
            for i in range(co.shape[1]):
                d = 2 * np.outer(cv[:, a], co[:, i])
                d += d.T.copy()
                potential = _jk_response(mol, d, hyb, sr, beta)
                matrix[:, a * co.shape[1] + i] = (cv.T @ potential @ co).ravel()
    matrix = np.asfortranarray(matrix)
    matrix.flat[:: size + 1] += gap.ravel()

    def contract(slices):
        partial = np.zeros_like(matrix)
        for sl in slices:
            o = grid.ao[sl] @ co
            v = grid.ao[sl] @ cv
            og = grid.ao_grad[:, sl] @ co
            vg = grid.ao_grad[:, sl] @ cv
            transitions = np.empty((len(o), 4, cv.shape[1], co.shape[1]))
            transitions[:, 0] = v[:, :, None] * o[:, None, :]
            for axis in range(3):
                transitions[:, axis + 1] = (
                    vg[axis, :, :, None] * o[:, None, :] + v[:, :, None] * og[axis, :, None, :]
                )
            transitions = transitions.reshape(len(o), 4, size)
            weighted = kernel[:, :, sl].transpose(2, 0, 1) @ transitions
            weighted *= (4 * grid.weights[sl])[:, None, None]
            partial += transitions.reshape(-1, size).T @ weighted.reshape(-1, size)
        return partial

    for partial in _grid_partials(contract, len(grid.weights), block_size, mol.workers,
                                  8 * (12 * size + 8 * mol.nao), matrix.nbytes):
        matrix += partial
    lower = np.tril_indices(size, -1)
    matrix[lower[1], lower[0]] = matrix[lower]
    return matrix
