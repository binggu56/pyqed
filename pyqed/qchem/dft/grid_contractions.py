"""Fused pointwise assembly for blocked numerical XC integration."""
from .._jit import njit


@njit(cache=True, nogil=True)
def weighted_gga_block(ao, gradients, weights, vrho, vsigma, rho_grad, out):
    """Fill the weighted AO block whose product with AO gives half Vxc.

    Algebraically identical to the local term plus three GGA gradient terms.
    Each grid worker evaluates its block serially without fast-math.
    """
    for point in range(len(weights)):
        local = .5 * weights[point] * vrho[point]
        scale = 2 * weights[point] * vsigma[point]
        x = scale * rho_grad[0, point]
        y = scale * rho_grad[1, point]
        z = scale * rho_grad[2, point]
        for orbital in range(ao.shape[1]):
            out[point, orbital] = (local * ao[point, orbital]
                                  + x * gradients[0, point, orbital]
                                  + y * gradients[1, point, orbital]
                                  + z * gradients[2, point, orbital])
