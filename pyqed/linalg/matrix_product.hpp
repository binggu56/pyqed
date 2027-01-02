#pragma once

#ifdef __APPLE__
extern "C" void cblas_dgemm(int, int, int, int, int, int, double,
                            const double*, int, const double*, int,
                            double, double*, int);

namespace pyqed::linalg {
// Logical row-major matrices, with independent physical leading dimensions.
inline void matrix_product(int m, int n, int k, const double* a, int lda,
                           const double* b, int ldb, double* c, int ldc,
                           bool trans_a=false, bool trans_b=false) {
    cblas_dgemm(101, trans_a ? 112 : 111, trans_b ? 112 : 111,
                m, n, k, 1., a, lda, b, ldb, 0., c, ldc);
}
}
#endif
