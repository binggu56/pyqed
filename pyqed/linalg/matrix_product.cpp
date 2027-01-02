#include <pybind11/numpy.h>
#include <climits>
#include "matrix_product.hpp"

namespace py = pybind11;
using Matrix = py::array_t<double, 0>;

#ifdef __APPLE__
static bool row_layout(const Matrix& a) {
    return a.strides(1)==sizeof(double) && a.strides(0)%sizeof(double)==0
        && a.strides(0)>=a.shape(1)*py::ssize_t(sizeof(double))
        && a.strides(0)/sizeof(double)<=INT_MAX;
}

// NumPy handles incompatible or overlapping output views. Read-only inputs
// can use column-major storage directly by transposing at the BLAS boundary.
static void multiply(Matrix a, Matrix b, Matrix c) {
    if (a.ndim()!=2 || b.ndim()!=2 || c.ndim()!=2 || !row_layout(c)
        || a.shape(1)!=b.shape(0) || a.shape(0)!=c.shape(0) || b.shape(1)!=c.shape(1)
        || a.shape(0)>INT_MAX || a.shape(1)>INT_MAX || b.shape(1)>INT_MAX
        || !a.size() || !b.size())
        throw py::value_error("Expected compatible nonempty matrices and row-contiguous output.");
    bool ta=false, tb=false;
    auto prepare=[](Matrix x, bool& transpose) {
        if (row_layout(x)) return x;
        Matrix t=x.attr("T").cast<Matrix>();
        if (row_layout(t)) { transpose=true; return t; }
        return Matrix(py::array_t<double, py::array::c_style>::ensure(x));
    };
    a=prepare(a,ta);
    b=prepare(b,tb);
    double* out=c.mutable_data();
    py::gil_scoped_release release;
    pyqed::linalg::matrix_product(c.shape(0), c.shape(1), a.shape(ta ? 0 : 1),
        a.data(), a.strides(0)/sizeof(double), b.data(), b.strides(0)/sizeof(double),
        out, c.strides(0)/sizeof(double), ta, tb);
}
#endif

PYBIND11_MODULE(_matrix_product, m) {
#ifdef __APPLE__
    m.def("multiply", &multiply, py::arg("a").noconvert(), py::arg("b").noconvert(),
          py::arg("out").noconvert());
#endif
}
