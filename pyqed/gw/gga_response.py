"""Restricted GGA quadrature response through second order."""
import numpy as np
from .response import _FirstJet, _Jet, _contract, _second_array


def gga_response(density, blocks, xc):
    """Differentiate the discrete restricted GGA energy and AO potential."""
    from pyqed.qchem._libxc import get_restricted_functional
    potential = type(density).constant(np.zeros_like(density.v),density.n)
    energy = type(density).constant(0.,density.n)
    functional = get_restricted_functional(xc)
    for ao,w in blocks:
        density_ao = _contract('ij,gj->gi', density, ao[0])
        rho = _contract('gi,gi->g', ao[0], density_ao)
        gradients = [2*_contract('gi,gi->g', ao[k], density_ao) for k in range(1,4)]
        sigma = gradients[0]*gradients[0]+gradients[1]*gradients[1]+gradients[2]*gradients[2]
        args = (rho.v, np.array([g.v for g in gradients]))
        if density.h is None:
            exc,vr,vs,frr,frs,fss = functional.eval_second(*args)
            er = _FirstJet(rho.v*exc,vr*rho.d+vs*sigma.d)
            cr = _FirstJet(vr,frr*rho.d+frs*sigma.d)
            cs = _FirstJet(vs,frs*rho.d+fss*sigma.d)
        else:
            exc,vr,vs,frr,frs,fss,krrr,krrs,krss,ksss = functional.eval_third(*args)
            def compose(value, a, b, aa, ab, bb):
                return _Jet(value,a*rho.d+b*sigma.d,
                    _second_array(density.n, lambda i,j,x,y:
                        a*rho.h[i,j]+b*sigma.h[i,j]+aa*rho.d[x]*rho.d[y]
                        +ab*(rho.d[x]*sigma.d[y]+sigma.d[x]*rho.d[y])
                        +bb*sigma.d[x]*sigma.d[y]))
            er = compose(rho.v*exc,vr,vs,frr,frs,fss)
            cr = compose(vr,frr,frs,krrr,krrs,krss)
            cs = compose(vs,frs,fss,krrs,krss,ksss)
        energy += _contract('g,g->',w,er)
        # In a real AO basis both GGA gradient terms are transposes.
        weighted = _contract('g,g,gi->gi', .5*w, cr, ao[0])
        for k, gradient in enumerate(gradients, 1):
            weighted += _contract('g,g,gi->gi', 2*w, cs*gradient, ao[k])
        half = _contract('gi,gj->ij', ao[0], weighted)
        v, d = half.v + half.v.T, half.d + half.d.swapaxes(-1,-2)
        potential += (_Jet(v,d,half.h + half.h.swapaxes(-1,-2)) if density.h is not None
                      else _FirstJet(v,d))
    return energy,potential
