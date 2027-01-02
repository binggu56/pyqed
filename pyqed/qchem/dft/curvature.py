"""Moving Becke grid and hybrid orbital response. See weight_derivatives."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from pyqed.linalg import matmul
from .grid import _grid_partials, _grid_sign_images, _weighted_gradient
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


def _coulomb_exchange_matrix(mol, co, cv, hyb, minus=None):
    """Exact occupied-index MO blocks from packed AO pairs.

    Two half transformations retain only occupied–virtual and occupied–occupied
    pair rows. No full AO/MO or four-virtual integral tensor is restored.
    """
    factors = getattr(mol, 'eri_factors', None)
    if factors is not None:
        return _fitted_orbital_matrix(factors, co, cv, hyb, minus=minus, workers=mol.workers)
    source = getattr(mol, 'eri_s8', None)
    if source is None:
        source = getattr(mol, 'eri_s4', None)
    if source is None:
        return None
    return _packed_orbital_matrix(source, co, cv, hyb, workers=mol.workers)


def _packed_orbital_matrix(source, co, cv, hyb, coulomb=True, *, workers=1):
    """Project J/K in virtual tiles with bounded output and transform scratch."""
    from ..ao2mo import _ao2mo

    if source is None or _ao2mo is None or not _ao2mo.has_blas:
        return None
    nao, no = co.shape
    nv = cv.shape[1]
    size = no * nv
    if not size:
        return None
    ap = nao * (nao + 1) // 2
    oo = no * (no + 1) // 2
    # Each worker unpacks one AO pair and transforms at most 128 rows at a time.
    count = min(workers, max(1, ap // 512))
    # Iteration reuses the projection at every step. Scale its allowance
    # with the existing packed ERIs and keep the small LU path unchanged.
    budget = 64 * 1024**2
    if size > 512:
        budget = max(budget, min(768 * 1024**2, np.asarray(source).nbytes // 3))
    free = budget // 8 - size**2 - (3 * count + 2) * nao**2
    width = free // (no * (ap + max(count * 128, 2 * size)))
    if hyb:
        if free < oo * (ap + count * 128):
            return None
        width = min(width, (free - oo * ap) // (oo * nv + 2 * nv))
    # Avoid repeatedly streaming the source when little workspace remains.
    if width < max(1, (nv + 7) // 8):
        return None
    co = np.ascontiguousarray(co)
    cv = np.ascontiguousarray(cv)
    transform = _ao2mo.packed_half_transform

    def half(left, right=None):
        rows = oo if right is None else left.shape[1] * right.shape[1]
        result = np.empty((rows, ap))

        def fill(start):
            stop = min(start + 128, ap)
            args = source, left, start, stop
            block = transform(*args) if right is None else transform(*args, right)
            result[:, start:stop] = block.T

        list(dispatch(fill, range(0, ap, 128)))
        return result

    matrix = np.zeros((nv, no, nv, no))
    with ThreadPoolExecutor(max_workers=count) as pool:
        dispatch = pool.map if count > 1 else map
        for start in range(0, nv, width):
            tile = matrix[start:start + width]
            rows = half(np.ascontiguousarray(cv[:, start:start + width]), co)
            vo = transform(rows, cv, 0, len(rows), co).reshape(tile.shape)
            if coulomb:
                np.multiply(vo, 4, out=tile)
            if hyb:
                tile -= hyb * vo.swapaxes(1, 3)
            del rows, vo
        if hyb:
            rows = half(co)
            i, j = np.tril_indices(no)
            for start in range(0, nv, width):
                part = np.ascontiguousarray(cv[:, start:start + width])
                vv = transform(rows, part, 0, oo, cv).reshape(oo, -1, nv)
                tile = matrix[start:start + width]
                for index, (p, q) in enumerate(zip(i, j)):
                    tile[:, p, :, q] -= hyb * vv[index]
                    if p != q:
                        tile[:, q, :, p] -= hyb * vv[index]
                del vv
    return matrix.reshape(size, size)


def _jk_response(mol, density, hyb, sr, beta):
    j, k = get_jk(mol, density)
    potential = j - 0.5 * hyb * k
    if sr is not None:
        potential += (0.5 * beta) * sr.contract(density)
    return potential


def _orbital_jk_matrix(mol, co, cv, gap, hyb, sr, beta, minus):
    """Orbital gaps and J/K in VO order, before the XC response is added."""
    size = gap.size
    if minus is not None:
        if mol.eri_factors is None or (sr is not None and sr.factors is None):
            raise ValueError('A-B accumulation requires fitted exchange.')
        minus.fill(0.)
        minus.flat[::size + 1] = gap.ravel()
    matrix = _coulomb_exchange_matrix(mol, co, cv, hyb, minus)
    if sr is not None and matrix is not None and sr.factors is not None:
        # The erfc fit contributes exchange only, with the opposite sign.
        matrix += _fitted_orbital_matrix(sr.factors, co, cv, -beta, coulomb=False,
                                         minus=minus, workers=mol.workers)
    elif sr is not None and matrix is not None:
        t = sr.transform
        exchange = _packed_orbital_matrix(
            sr.integrals,
            co if t is None else t @ co,
            cv if t is None else t @ cv,
            -beta,
            coulomb=False, workers=mol.workers,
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
    return matrix


def _orbital_response_matrix(mol, co, cv, gap, hyb, grid, kernel, block_size, sr=None, beta=0.0,
                             *, minus=None, jk=None):
    """Exact small-space CPKS matrix; grid transition products stay blocked."""
    # A copied TD object can still own the original Davidson operator.
    matrix = (_orbital_jk_matrix(mol, co, cv, gap, hyb, sr, beta, minus)
              if jk is None else jk.copy(order='F'))
    _add_orbital_xc(matrix, mol, co, cv, grid, kernel, block_size)
    # Avoid two quadratic index arrays for the triangular copy.
    for j in range(gap.size):
        matrix[:j, j] = matrix[j, :j]
    return matrix


def _reflection_basis(mol, coeff, overlap, mirrors):
    """Simultaneously diagonalize commuting reflections in one MO subspace."""
    from ..symmetry import _orbital_dual

    try:
        dual = _orbital_dual(mol, coeff, overlap, 1e-9)
    except ValueError:
        return None

    def parities(adapted):
        parity = np.zeros(coeff.shape[1], dtype=int)
        for i, mirror in enumerate(mirrors):
            image = mirror @ adapted
            odd = np.einsum('ij,ij->j', image, adapted) < 0
            if not np.allclose(image, adapted * np.where(odd, -1, 1), atol=1e-10, rtol=0):
                return None
            parity |= odd.astype(int) << i
        return parity

    # Canonical orbitals often already have definite reflection parities.
    parity = parities(coeff)
    if parity is not None:
        return None, parity
    # Binary weights distinguish all sign patterns without forcing a basis
    # choice inside a degenerate sector of the original point group.
    operator = sum((1 << i) * (dual @ mirror @ coeff) for i, mirror in enumerate(mirrors))
    _, rotation = np.linalg.eigh((operator + operator.T) * .5)
    adapted = coeff @ rotation
    parity = parities(adapted)
    return None if parity is None else (rotation, parity)


def _xc_reflection_blocks(mol, co, cv, grid, kernel, fits=()):
    """Find grid orbits and VO parity sectors of the discrete GGA response."""
    if getattr(mol, 'symmetry_info', None) is None or getattr(grid, 'kind', None) != 'atom_centered':
        return None
    points = np.arange(len(grid.weights))
    orbit = points
    scale = np.max(abs(kernel), axis=(0, 1))
    mirrors, images = [], []
    for perm, xyz, ao, idx in _grid_sign_images(mol, grid, 2 * (co @ co.T), reflections=True):
        if (not np.array_equal(idx[idx], points)
                or any(not np.array_equal(idx[j], j[idx]) for j in images)):
            continue
        # The gradient indices of f_xc both transform as Cartesian vectors.
        signs = np.r_[1., xyz]
        delta = kernel[:, :, idx] - (signs[:, None] * signs)[..., None] * kernel
        if not np.all(np.max(abs(delta), axis=(0, 1)) <= 1e-10 * scale):
            continue
        if any(fit._ri_reflection(perm, xyz) is None or not fit._ri_mask_invariant(perm)
               for fit in fits):
            continue
        orbit = np.minimum(orbit, orbit[idx])
        images.append(idx)
        mirrors.append(ao)
    if not mirrors:
        return None
    overlap = mol.overlap
    occ = _reflection_basis(mol, co, overlap, mirrors)
    vir = _reflection_basis(mol, cv, overlap, mirrors)
    if occ is None or vir is None:
        return None
    uo, po = occ
    uv, pv = vir
    parity = (pv[:, None] ^ po).ravel()
    sectors = [np.flatnonzero(parity == p) for p in np.unique(parity)]
    reps = points[orbit == points]
    weights = np.bincount(orbit, weights=grid.weights, minlength=len(points))[reps]
    return reps, weights, uo, uv, po, pv, sectors


def _orbital_xc_pairs(occ, vir, local, pairs):
    """Values, gradients and weighted kernel products for one VO sector."""
    from .grid import _gaussian_grid
    if _gaussian_grid is not None:
        return _gaussian_grid.orbital_xc_pairs(occ, vir, local, pairs)
    a, i = pairs
    x = np.empty((len(local), 4, len(a)))
    o, v = occ[0][:, i], vir[0][:, a]
    x[:, 0] = v * o
    for k in range(1, 4):
        x[:, k] = vir[k][:, a] * o + v * occ[k][:, i]
    return x, local @ x


def _add_orbital_xc(matrix, mol, co, cv, grid, kernel, block_size, *, blocks=None):
    """Accumulate the GGA response, retaining the parity blocks when requested."""
    size = co.shape[1] * cv.shape[1]
    if blocks is None:
        blocks = _xc_reflection_blocks(mol, co, cv, grid, kernel)
    if blocks is None:
        weights, sectors = grid.weights, [np.arange(size)]
    else:
        reps, weights, uo, uv, _, _, sectors = blocks
        if uo is not None:
            co = co @ uo
        if uv is not None:
            cv = cv @ uv
    pairs = [np.array(divmod(idx, co.shape[1])) for idx in sectors]
    largest = max(map(len, sectors))
    scratch = 12 * largest
    result_bytes = 8 * sum(len(idx)**2 for idx in sectors)
    tile = 128
    # Large C1 matrices cannot be duplicated across grid workers. Instead,
    # share one pair panel and accumulate disjoint rows in the same order.
    tile_workers = 1
    if result_bytes >= 64 << 20:
        tile_workers = min(mol.workers, max(1, (32 << 20) // (8*tile*largest)))

    def accumulate(part, x, y):
        def add(first):
            end = min(first + tile, len(part))
            part[first:end, :end] += matmul(x[:, first:end].T, y[:, :end])

        # Schedule the widest products first for better load balance.
        list(dispatch(add, reversed(range(0, len(part), tile))))

    def contract(slices):
        partial = [np.zeros((len(idx), len(idx))) for idx in sectors]
        for panel in slices:
            sl = panel if blocks is None else reps[panel]
            ao = np.concatenate((grid.ao[sl][None], grid.ao_grad[:, sl]))
            occ, vir = ao @ co, ao @ cv
            local = kernel[:, :, sl].transpose(2, 0, 1).copy(order='C')
            # Only the symmetric Hessian enters X.T f X, also in C1.
            local = .5 * (local + local.swapaxes(1, 2))
            local *= (4 * weights[panel])[:, None, None]
            for part, idx in zip(partial, pairs):
                x, y = _orbital_xc_pairs(occ, vir, local, idx)
                x, y = x.reshape(-1, len(part)), y.reshape(-1, len(part))
                accumulate(part, x, y)
                del x, y
        return partial

    with ThreadPoolExecutor(max_workers=tile_workers) as pool:
        dispatch = pool.map if tile_workers > 1 else map
        grid_workers = 1 if tile_workers > 1 else mol.workers
        parts = _grid_partials(contract, len(weights), block_size, grid_workers,
                               8 * (scratch + 8 * mol.nao), result_bytes)
        result = next(parts)
        for partial in parts:
            for total, part in zip(result, partial):
                total += part
    for part in result:
        for first in range(tile, len(part), tile):
            part[:first, first:first+tile] = part[first:first+tile, :first].T
    if matrix is None:
        return result
    if blocks is None:
        matrix += result[0]
        return
    if uo is None and uv is None:
        for idx, part in zip(sectors, result):
            matrix[np.ix_(idx, idx)] += part
        return

    # Rotate only a tile of VO rows at once. The right transformation
    # acts on the virtual and occupied dimensions separately.
    no, nv = co.shape[1], cv.shape[1]
    uo = np.eye(no) if uo is None else uo
    uv = np.eye(nv) if uv is None else uv
    width = max(1, (8 << 20) // (8 * size * no))
    for start in range(0, nv, width):
        tile = np.kron(uv[start:start+width], uo)
        for idx, part in zip(sectors, result):
            tile[:, idx] = matmul(np.ascontiguousarray(tile[:, idx]), part)
        restored = uv @ tile.reshape(-1, nv, no) @ uo.T
        matrix[start*no:(start+width)*no] += restored.reshape(-1, size)


def _add_occupied_xc(out, mol, co, grid, kernel, block_size, changes, batch=None,
                     *, projections=None):
    """Accumulate the semilocal response in AO or cached virtual columns."""
    from .grid import _gaussian_grid

    count, nao, no = out.shape
    if not out.size:
        return
    fused = changes is not None and _gaussian_grid is not None

    def apply_panel(basis, occupied, sl, b):
        # The grid products share columns across up to eight perturbations.
        packed = b.transpose(1, 0, 2).reshape(nao, -1)
        delta = matmul(basis, packed).reshape(4, occupied.shape[1], len(b), no)
        weighted = _gaussian_grid.occupied_xc_response(
            occupied, delta, kernel[:, :, sl], grid.weights[sl])
        update = matmul(basis.T, weighted.reshape(len(basis), -1))
        return update.reshape(nao, len(b), no).transpose(1, 0, 2)

    def contract(slices):
        partial = np.zeros_like(out)
        for sl in slices:
            ao = grid.ao[sl]
            ag = grid.ao_grad[:, sl]
            if projections is None:
                basis = np.concatenate((ao[None], ag), axis=0).reshape(-1, nao)
                occupied = (basis @ co).reshape(4, len(ao), no)
            else:
                cv, cache = projections
                key = (sl.start, sl.stop)
                if key not in cache:
                    ao_panel = np.concatenate((ao[None], ag)).reshape(-1, len(co))
                    cache[key] = (matmul(ao_panel, cv),
                                  matmul(ao_panel, co).reshape(4, len(ao), no))
                basis, occupied = cache[key]
            o, og = occupied[0], occupied[1:]
            for first in range(0, count, 8):
                tile = partial[first:first + 8]
                if fused:
                    tile += apply_panel(basis, occupied, sl, changes[first:first + 8])
                    continue
                if changes is None:
                    weighted = ao @ batch[first:first + 8]
                    dz = np.concatenate(
                        (
                            np.einsum('gi,xgi->xg', ao, weighted)[:, None],
                            2 * np.einsum('kgi,xgi->xkg', ag, weighted),
                        ),
                        axis=1,
                    )
                else:
                    b = changes[first : first + 8]
                    values = ao @ b
                    gradients = np.stack([ag[k] @ b for k in range(3)], axis=1)
                    dz = 4 * np.concatenate(
                        (
                            np.einsum('gi,xgi->xg', o, values)[:, None],
                            np.einsum('kgi,xgi->xkg', og, values)
                            + np.einsum('gi,xkgi->xkg', o, gradients),
                        ),
                        axis=1,
                    )
                dv = np.einsum('abg,xbg->xag', kernel[:, :, sl], dz) * grid.weights[sl]
                weighted = np.empty((len(dv), 4, len(o), no))
                weighted[:, 0] = dv[:, 0, :, None] * o + _weighted_gradient(dv[:, 1:], og)
                weighted[:, 1:] = dv[:, 1:, :, None] * o
                tile += basis.T @ weighted.reshape(len(dv), -1, no)
        return partial

    # Keep worker boundaries and cache keys independent of the trial count.
    tile_size = 8 if projections is not None else min(count, 8)
    workspace = 8 * nao * no * 8 if projections is not None else out.nbytes
    if fused:
        workspace += 2 * tile_size * nao * no * 8
        bytes_per_point = 8 * (4 * (nao + no) + 16 + 8 * tile_size * no)
    else:
        bytes_per_point = 8 * (4 * (nao + no) + tile_size * (2 * nao + 12 * no + 16))
    for partial in _grid_partials(contract, len(grid.weights), block_size, mol.workers,
                                  bytes_per_point, workspace, target_points=112):
        out += partial


class _CPKSConvergenceError(RuntimeError):
    """The Krylov space did not resolve every right-hand side."""


def _solve_batched_response(action, rhs, gap, max_space=128, *, initial=None, cycles=100):
    """Restarted block minimal-residual solve with symmetric gap scaling.

    Block Arnoldi adaptation of Saad and Schultz, SIAM J. Sci. Stat. Comput.
    7, 856–869 (1986), doi:10.1137/0907058. SVD removes dependent nuclear
    right-hand sides; convergence is checked for every original perturbation.
    The response action accepts rows of orbital rotations. No positive-
    definiteness assumption or full orbital Hessian is required.
    """
    scale = np.sqrt(gap.ravel())
    b = rhs.reshape(len(rhs), -1)
    solution = np.zeros_like(b)
    residual = b.copy()
    if initial is not None:
        solution[:] = initial.reshape(b.shape)
        seeded = np.flatnonzero(np.any(solution, axis=1))
        if len(seeded):
            residual[seeded] -= action(solution[seeded])
    tolerance = np.maximum(1e-13, 1e-11 * np.linalg.norm(b, axis=1))
    size = b.shape[1]
    # Q and A Q dominate the retained subspace, bounded independently of size².
    limit = min(size, max_space, max(1, 64 * 1024**2 // (32 * size)))
    for restart in range(cycles):
        # Symmetry representatives may be converged even when the rotated
        # images need correction. Freeze only independently checked rows.
        active = np.flatnonzero(~(np.linalg.norm(residual, axis=1) <= tolerance))
        if not len(active):
            return solution.reshape(rhs.shape)
        q = np.empty((0, size))
        aq = np.empty_like(q)
        candidates = residual[active] / scale
        target = candidates.T.copy()
        for iteration in range(limit):
            for _ in range(2):
                candidates -= candidates @ q.T @ q
            _, singular, vh = np.linalg.svd(candidates, full_matrices=False)
            keep = singular > max(1e-14, 1e-12 * singular[0]) if len(singular) else []
            new = vh[keep][: limit - len(q)]
            if not len(new):
                break
            applied = action(new / scale) / scale
            q = np.concatenate((q, new))
            aq = np.concatenate((aq, applied))
            coefficients = np.linalg.lstsq(aq.T, target, rcond=1e-13)[0]
            correction = coefficients.T @ q / scale
            remaining = (target - aq.T @ coefficients).T * scale
            if np.all(np.linalg.norm(remaining, axis=1) <= tolerance[active]):
                solution[active] += correction
                return solution.reshape(rhs.shape)
            if len(q) == limit:
                break
            candidates = applied.copy()
        else:
            raise _CPKSConvergenceError('CPKS block response exhausted its subspace.')
        if not len(q):
            raise _CPKSConvergenceError('CPKS block response stagnated.')
        solution[active] += correction
        # Restart from the actual operator residual, not the projected estimate.
        residual[active] = b[active] - action(solution[active])
    raise _CPKSConvergenceError('CPKS block response failed to converge.')


def _check_cpks_residuals(applied, rhs):
    """Test each perturbation in the input VO basis, including zero RHSs."""
    errors = np.linalg.norm(applied - rhs, axis=(1, 2))
    errors /= np.maximum(1., np.linalg.norm(rhs, axis=(1, 2)))
    if not np.all(errors <= 1.e-9):
        raise RuntimeError(f'CPKS response failed to converge. Maximum residual {errors.max():.3g}.')
    return errors
