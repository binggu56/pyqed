import numpy as np


def solve_iterative_response(operator, rhs, tolerance, maxiter, preconditioner=None):
    """MINRES with physical-residual validation and unscaled retry."""
    from scipy.sparse.linalg import minres
    rtol=tolerance*1e-5/max(1.,np.linalg.norm(rhs))
    solution,info=minres(operator,rhs,rtol=rtol,maxiter=maxiter,M=preconditioner)
    residual=np.linalg.norm(operator@solution-rhs)
    if preconditioner is not None and (info != 0 or not np.isfinite(residual) or residual>tolerance):
        solution,info=minres(operator,rhs,rtol=rtol,maxiter=maxiter)
    return solution,info
