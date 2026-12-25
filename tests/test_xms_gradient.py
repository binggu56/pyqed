import numpy as np
import pytest
from benchmarks.xms_regression import calculate, match_fe


def test_archived_fe_crossing():
    cols, overlap, sv, gaps = match_fe()
    np.testing.assert_array_equal(cols, [0, 1, 2, 3, 5, 4, 6, 7])
    assert min(overlap) > 0.985 and min(sv) > 0.99999
    np.testing.assert_allclose(gaps, [0.21107, -0.43756], atol=0.00002)


@pytest.mark.parametrize("charge,shift", [(0, 0.0), (1, 0.2)])
def test_relaxed_xms_gradient(charge, shift):
    pytest.importorskip("torch")
    pt = calculate(1.2, charge, shift)
    grad = pt.gradient()
    assert grad.shape == (2, 2, 3)
    np.testing.assert_allclose(grad.sum(axis=1), 0, atol=1e-10)
    np.testing.assert_allclose(grad[:, :, :2], 0, atol=1e-10)
    fd = (
        (
            calculate(1.2001, charge, shift).e_tot
            - calculate(1.1999, charge, shift).e_tot
        )
        * 0.529177210903
        / 0.0002
    )
    np.testing.assert_allclose(grad[:, 1, 2], fd, atol=1e-7, rtol=0)
    if charge:
        assert abs(pt.reference_rotation[0, 1]) > 0.1
        np.testing.assert_allclose(
            pt.e_tot, [-2.89576174, -2.31486164], atol=5e-7, rtol=0
        )
    pt.mc.converged = False
    with pytest.raises(NotImplementedError, match="converged"):
        pt.gradient()
