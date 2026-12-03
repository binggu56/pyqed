"""Real first-order RI/CD contractions in the fixed Casida pole frame."""

def _screening_direction(dg, dv, dov, r, h, ov, u, poles, weights, *, diagonal=None):
    """Pole matrix and normalized auxiliary-weight derivatives in the Casida frame."""
    scale = poles**-.5
    if diagonal is None:
        dr = dg / (r[:, None] + r)
        left = (dr @ h) * r
        orbital = ov @ dr
    else:
        dr = diagonal / (2*r)
        left = dr[..., :, None] * h * r
        orbital = ov * dr[..., None, :]
    de = left + left.swapaxes(-1, -2) + r[:, None]*(dg + 4*dv)*r
    dw = (u.T @ de @ u) / (poles[:, None] + poles)
    dscale = -dw * (scale[:, None]*scale) / (poles[:, None]**.5 + poles**.5)
    return dw, ((dov*r + orbital) @ u)*scale + weights @ dscale


def surface_screening(gap, factors, coulomb, no, *, spectrum=None):
    """Full first-order screening in one fixed pole basis for all MO pairs."""
    import numpy as np
    from .response import _FirstJet
    from .response_storage import reference_value
    from pyqed.qchem.basis import _ao_pair_indices, _ao_pair_index_matrix

    rank, nmo, _ = factors.v.shape
    rows, cols = _ao_pair_indices(nmo)
    lookup = _ao_pair_index_matrix(nmo)
    ov = factors.v[:, :no, no:].reshape(rank, -1)
    gaps = np.diag(gap.v)
    if gaps.min() <= 1e-12:
        raise np.linalg.LinAlgError('Unstable BSE: positive orbital gaps required.')
    r = np.sqrt(gaps)
    h = gap.v + 4*coulomb.v

    def prepare():
        if (spectrum is not None and spectrum.nocc == no and spectrum.factors is not None
                and spectrum.factors.shape == factors.v.shape
                and np.array_equal(gaps, (spectrum.energy[no:] - spectrum.energy[:no,None]).ravel())
                and np.allclose(ov, spectrum.factors[:, :no, no:].reshape(rank, -1), rtol=0, atol=1e-14)):
            u, poles = spectrum.vectors, spectrum.poles
            normalized = spectrum.couplings.projection
            weights = normalized*np.sqrt(poles)
        else:
            e, u = np.linalg.eigh(r[:, None]*h*r)
            if e.min() <= 1e-12:
                raise np.linalg.LinAlgError('Unstable BSE: positive Casida matrix required.')
            poles = np.sqrt(e)
            weights = (ov*r) @ u
            normalized = weights*poles**-.5
        if poles.min() <= 1e-6:
            raise np.linalg.LinAlgError('Unstable BSE: positive Casida matrix required.')
        pair = factors.v[:,rows,cols].T
        return poles, u, weights, normalized, pair, (pair @ normalized)[lookup]

    poles,u,weights,normalized,pair,coupling = reference_value('screened_pairs', prepare)
    dw = np.empty_like(gap.d)
    dm = np.empty((gap.n, *coupling.shape))
    for i, (dg, df, dv) in enumerate(zip(gap.d, factors.d, coulomb.d)):
        diagonal = np.diag(dg)
        if np.count_nonzero(dg) != np.count_nonzero(diagonal):
            diagonal = None
        dov = df[:, :no, no:].reshape(rank, -1)
        dw[i], dn = _screening_direction(dg, dv, dov, r, h, ov, u, poles, weights,
                                         diagonal=diagonal)
        dm[i] = (df[:, rows, cols].T @ normalized + pair @ dn)[lookup]
    return _FirstJet(np.diag(poles), dw), _FirstJet(coupling, dm)


def contractions(xp, a, spectral_basis=None):
    c, f, gap = (a[k] for k in ('c', 'f', 'gap'))
    no = int(a['nocc'])
    nv = c.shape[1] - no
    r = xp.sqrt(gap)
    half = f @ c
    mo = c.T @ half
    ov = mo[:, :no, no:].reshape(len(f), -1)
    coul = ov.T @ ov
    h = xp.diag(gap) + 4*coul
    if spectral_basis is None:
        u, poles = a['basis'], a['poles']
    else:
        u, poles = spectral_basis(r[:,None]*h*r)
    scale = poles**-.5
    weights = (ov * r) @ u
    normalized = weights * scale
    i, j = xp.tril_indices(c.shape[1])
    pair = mo[:, i, j].T
    idx = xp.arange(c.shape[1])
    hi = xp.maximum(idx[:, None], idx)
    lookup = hi*(hi+1)//2 + xp.minimum(idx[:, None], idx)
    coupling = (pair @ normalized)[lookup]
    n = len(a['df'])
    result = dict(mo=mo, coul=coul, coupling=coupling)
    for key, shape in [('dmo', mo.shape), ('dcoul', coul.shape), ('dpoles', coul.shape),
                       ('dcoupling', coupling.shape)]:
        result[key] = xp.empty((n, *shape), dtype=mo.dtype)
    # Match the electronic response's three-direction working blocks.
    for start in range(0, n, 3):
        s = slice(start, start+3)
        orbital = a['dc'][s].swapaxes(-1,-2)[:,None] @ half
        dm = c.T @ (a['df'][s] @ c) + orbital + orbital.swapaxes(-1,-2)
        dov = dm[:, :, :no, no:].reshape(len(dm), len(f), no*nv)
        product = dov.swapaxes(-1,-2) @ ov
        dv = product + product.swapaxes(-1,-2)
        dg = a['dg'][s]
        dw, dn = _screening_direction(dg, dv, dov, r, h, ov, u, poles, weights)
        dpacked = dm[:, :, i, j].swapaxes(-1,-2) @ normalized + pair @ dn
        result['dmo'][s], result['dcoul'][s] = dm, dv
        result['dpoles'][s], result['dcoupling'][s] = dw, dpacked[:, lookup]
    if spectral_basis is not None:
        result["poles"] = poles
    return result


def cuda_response(factors, coefficients, energy, no):
    """Evaluate one bounded direction block, returning synchronized host jets."""
    import cupy as cp
    import numpy as np
    from .response import _FirstJet
    from .response_storage import reference_value
    from .subspace_response import gap_matrix

    gap = gap_matrix(energy, no)
    diagonal = np.diag(gap.v)
    if diagonal.min() <= 1e-12:
        raise np.linalg.LinAlgError('Unstable BSE: positive orbital gaps required.')

    def spectral_basis(casida):
        def solve():
            e, u = cp.linalg.eigh(casida)
            if float(e.min()) <= 1e-12:
                raise np.linalg.LinAlgError('Unstable BSE: positive Casida matrix required.')
            return cp.asnumpy(u), cp.asnumpy(cp.sqrt(e))
        u, poles = reference_value('surface_casida_basis', solve)
        return cp.asarray(u), cp.asarray(poles)

    data = dict(f=factors.v, df=factors.d, c=coefficients.v, dc=coefficients.d,
                gap=diagonal, dg=gap.d)
    device = {key: cp.asarray(value) for key, value in data.items()}
    values = contractions(cp, dict(device, nocc=no), spectral_basis)
    host = {key: cp.asnumpy(value) for key, value in values.items()}
    return (_FirstJet(host['mo'], host['dmo']), _FirstJet(host['coul'], host['dcoul']),
            _FirstJet(np.diag(host['poles']), host['dpoles']),
            _FirstJet(host['coupling'], host['dcoupling']))
