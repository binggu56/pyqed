#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <new>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
struct Array {
    PyArrayObject* p;
    Array(PyObject* value, int type): p(reinterpret_cast<PyArrayObject*>(
        PyArray_FROM_OTF(value, type, NPY_ARRAY_IN_ARRAY))) {}
    ~Array() { Py_XDECREF(p); }
};

// Exact Cartesian Gaussian derivatives. A call handles one shared radial shell;
// contraction coefficients may differ freely between its Cartesian functions.
PyObject* derivatives(PyObject*, PyObject* args) {
    PyObject *coords_obj, *origin_obj, *exps_obj, *weights_obj, *shells_obj, *orders_obj;
    PyObject *shifts_obj=Py_None, *phases_obj=Py_None;
    int threads=1;
    if (!PyArg_ParseTuple(args,"OOOOOO|iOO",&coords_obj,&origin_obj,&exps_obj,
                         &weights_obj,&shells_obj,&orders_obj,&threads,&shifts_obj,&phases_obj)) return nullptr;
    if (threads<1) { PyErr_SetString(PyExc_ValueError,"threads must be positive."); return nullptr; }
    Array coords(coords_obj,NPY_DOUBLE), origin(origin_obj,NPY_DOUBLE),
        exps(exps_obj,NPY_DOUBLE), weights(weights_obj,NPY_DOUBLE),
        shells(shells_obj,NPY_INT64), orders(orders_obj,NPY_INT64);
    if (!coords.p || !origin.p || !exps.p || !weights.p || !shells.p || !orders.p) return nullptr;
    if (PyArray_NDIM(coords.p)!=2 || PyArray_DIM(coords.p,1)!=3 ||
        PyArray_NDIM(origin.p)!=1 || PyArray_DIM(origin.p,0)!=3 ||
        PyArray_NDIM(exps.p)!=1 || PyArray_NDIM(weights.p)!=2 ||
        PyArray_NDIM(shells.p)!=2 || PyArray_DIM(shells.p,1)!=3 ||
        PyArray_NDIM(orders.p)!=2 || PyArray_DIM(orders.p,1)!=3 ||
        PyArray_DIM(weights.p,0)!=PyArray_DIM(shells.p,0) ||
        PyArray_DIM(weights.p,1)!=PyArray_DIM(exps.p,0)) {
        PyErr_SetString(PyExc_ValueError,"Invalid Gaussian-grid array shapes."); return nullptr;
    }
    const npy_intp ng=PyArray_DIM(coords.p,0), nf=PyArray_DIM(shells.p,0),
        np=PyArray_DIM(exps.p,0), nd=PyArray_DIM(orders.p,0);
    auto* xyz=static_cast<const double*>(PyArray_DATA(coords.p));
    auto* center=static_cast<const double*>(PyArray_DATA(origin.p));
    auto* alpha=static_cast<const double*>(PyArray_DATA(exps.p));
    auto* coeff=static_cast<const double*>(PyArray_DATA(weights.p));
    auto* angular=static_cast<const std::int64_t*>(PyArray_DATA(shells.p));
    auto* deriv=static_cast<const std::int64_t*>(PyArray_DATA(orders.p));
    int max_l=0;
    for (npy_intp i=0;i<3*nf;++i) {
        if (angular[i]<0 || angular[i]>64) {
            PyErr_SetString(PyExc_ValueError,"Gaussian angular powers must lie in [0,64]."); return nullptr;
        }
        max_l=std::max(max_l,static_cast<int>(angular[i]));
    }
    for (npy_intp d=0;d<nd;++d) {
        if (deriv[3*d]<0 || deriv[3*d+1]<0 || deriv[3*d+2]<0 ||
            deriv[3*d]>3 || deriv[3*d+1]>3 || deriv[3*d+2]>3 ||
            deriv[3*d]+deriv[3*d+1]+deriv[3*d+2]>3) {
            PyErr_SetString(PyExc_ValueError,"Gaussian derivatives require total order at most three."); return nullptr;
        }
    }
    for (npy_intp p=0;p<np;++p) if (!(alpha[p]>0) || !std::isfinite(alpha[p])) {
        PyErr_SetString(PyExc_ValueError,"Gaussian exponents must be positive and finite."); return nullptr;
    }
    const bool periodic=shifts_obj!=Py_None;
    if (periodic != (phases_obj!=Py_None)) {
        PyErr_SetString(PyExc_ValueError,"Supply both image shifts and Bloch phases.");return nullptr;
    }
    Array shifts(periodic ? shifts_obj : origin_obj,NPY_DOUBLE);
    Array phases(periodic ? phases_obj : exps_obj,NPY_CDOUBLE);
    if (!shifts.p || !phases.p) return nullptr;
    if (periodic && (PyArray_NDIM(shifts.p)!=2 || PyArray_DIM(shifts.p,1)!=3 ||
        PyArray_NDIM(phases.p)!=2 || PyArray_DIM(phases.p,1)!=PyArray_DIM(shifts.p,0))) {
        PyErr_SetString(PyExc_ValueError,"Invalid image shifts or Bloch phases.");return nullptr;
    }
    const npy_intp ni=periodic ? PyArray_DIM(shifts.p,0) : 1;
    const npy_intp nk=periodic ? PyArray_DIM(phases.p,0) : 1;
    const auto* images=static_cast<const double*>(PyArray_DATA(shifts.p));
    const auto* phase=static_cast<const double*>(PyArray_DATA(phases.p));
    npy_intp dims[4]={nk,nd,nf,ng};
    PyObject* result=PyArray_ZEROS(periodic ? 4 : 3,periodic ? dims : dims+1,
                                  periodic ? NPY_CDOUBLE : NPY_DOUBLE,0);
    if (!result) return nullptr;
    auto* out=static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(result)));
    // The moving grid requests the six distinct molecular Hessian planes
    // together. Contract radial derivatives once for all Cartesian pairs.
    constexpr std::int64_t second[] = {2,0,0, 1,1,0, 1,0,1, 0,2,0, 0,1,1, 0,0,2};
    const bool hessian = !periodic && nd == 6 && std::equal(second, second+18, deriv);
    try {
        const int stride=max_l+4, poly_stride=4*(max_l+1);
        int team=1;
#ifdef _OPENMP
        if (ng*ni*np*nf*nd>=32768) team=std::min(threads,static_cast<int>((ng+31)/32));
#endif
        // Reuse axis factors across image combinations, including skew lattices
        // and incomplete image masks. No image or derivative is discarded.
        std::vector<double> axis_shifts[3];
        std::vector<npy_intp> axis_index[3];
        npy_intp offset[4]={0,0,0,0};
        for (int a=0;a<3;++a) {
            for (npy_intp i=0;i<ni;++i) axis_shifts[a].push_back(periodic ? images[3*i+a] : 0.);
            std::sort(axis_shifts[a].begin(),axis_shifts[a].end());
            axis_shifts[a].erase(std::unique(axis_shifts[a].begin(),axis_shifts[a].end()),axis_shifts[a].end());
            for (npy_intp i=0;i<ni;++i) axis_index[a].push_back(std::lower_bound(
                axis_shifts[a].begin(),axis_shifts[a].end(),periodic ? images[3*i+a] : 0.)-axis_shifts[a].begin());
            offset[a+1]=offset[a]+axis_shifts[a].size()*np*poly_stride;
        }
        const npy_intp workspace = std::max<npy_intp>(stride+offset[3]+nd*nf+2*nk*nd*nf, 3*stride+np);
        std::vector<std::vector<double>> scratch(team,std::vector<double>(workspace));
        Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
#pragma omp parallel num_threads(team) if(team>1)
        {
        const int worker=omp_get_thread_num();
#else
        {
        const int worker=0;
#endif
        double* powers=scratch[worker].data();
        double* poly=powers+stride;
        double* contracted=poly+offset[3];
        double* accumulated=contracted+nd*nf;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (npy_intp g=0;g<ng;++g) {
          if (hessian) {
            double x[3], rr = 0.;
            for (int a=0; a<3; ++a) {
                x[a] = xyz[3*g+a] - center[a];
                rr += x[a]*x[a];
                double* axis = powers + a*stride;
                axis[0] = 1.;
                for (int l=1; l<=max_l; ++l) axis[l] = x[a]*axis[l-1];
            }
            double* radial = powers + 3*stride;
            for (npy_intp p=0; p<np; ++p) radial[p] = std::exp(-alpha[p]*rr);
            for (npy_intp f=0; f<nf; ++f) {
                double r0=0., r1=0., r2=0.;
                for (npy_intp p=0; p<np; ++p) {
                    const double w = coeff[f*np+p]*radial[p], b = -2*alpha[p];
                    r0 += w;
                    r1 += b*w;
                    r2 += b*b*w;
                }
                double v[3], dv[3], ddv[3];
                for (int a=0; a<3; ++a) {
                    const int l = angular[3*f+a];
                    const double* axis = powers + a*stride;
                    v[a] = axis[l];
                    dv[a] = l ? l*axis[l-1] : 0.;
                    ddv[a] = l>1 ? l*(l-1)*axis[l-2] : 0.;
                }
                const double value = v[0]*v[1]*v[2];
                const double grad[3] = {dv[0]*v[1]*v[2], v[0]*dv[1]*v[2], v[0]*v[1]*dv[2]};
                int d=0;
                for (int a=0; a<3; ++a) for (int b=a; b<3; ++b, ++d) {
                    const double dd = a==b ? ddv[a]*v[(a+1)%3]*v[(a+2)%3]
                                           : dv[a]*dv[b]*v[3-a-b];
                    out[(d*nf+f)*ng+g] = r0*dd + r1*(x[a]*grad[b]+x[b]*grad[a]+(a==b ? value : 0.))
                                             + r2*value*x[a]*x[b];
                }
            }
            continue;
          }
          std::fill(accumulated,accumulated+2*nk*nd*nf,0.);
          for (int a=0;a<3;++a) for (size_t i=0;i<axis_shifts[a].size();++i) {
            const double x=xyz[3*g+a]-axis_shifts[a][i]-center[a];
            powers[0]=1;
            for (int l=1;l<stride;++l) powers[l]=powers[l-1]*x;
            for (npy_intp p=0;p<np;++p) {
                const double b=alpha[p], radial=std::exp(-b*x*x);
                for (int l=0;l<=max_l;++l) {
                    double* v=poly+offset[a]+(i*np+p)*poly_stride+4*l;
                    v[0]=radial*powers[l];
                    v[1]=radial*((l ? l*powers[l-1] : 0)-2*b*powers[l+1]);
                    v[2]=radial*((l>1 ? l*(l-1)*powers[l-2] : 0)-2*b*(2*l+1)*powers[l]+4*b*b*powers[l+2]);
                    v[3]=radial*((l>2 ? l*(l-1)*(l-2)*powers[l-3] : 0)
                        -(l ? 6*b*l*l*powers[l-1] : 0)+12*b*b*(l+1)*powers[l+1]-8*b*b*b*powers[l+3]);
                }
            }
          }
          for (npy_intp image=0;image<ni;++image) {
            std::fill(contracted,contracted+nd*nf,0.);
            const double* axes[3];
            for (int a=0;a<3;++a) axes[a]=poly+offset[a]+axis_index[a][image]*np*poly_stride;
            for (npy_intp p=0;p<np;++p) {
                for (npy_intp f=0;f<nf;++f) {
                    const double value=coeff[f*np+p];
                    const double *px=axes[0]+p*poly_stride+4*angular[3*f],
                        *py=axes[1]+p*poly_stride+4*angular[3*f+1],
                        *pz=axes[2]+p*poly_stride+4*angular[3*f+2];
                    for (npy_intp d=0;d<nd;++d) {
                        const double v=value*px[deriv[3*d]]*py[deriv[3*d+1]]*pz[deriv[3*d+2]];
                        contracted[d*nf+f]+=v;
                    }
                }
            }
            // Accumulate contiguous point-local values before the single
            // scatter into the grid-major output. Inner loops are vectorizable.
            for (npy_intp k=0;k<nk;++k) {
                const double re=periodic ? phase[2*(k*ni+image)] : 1.;
                const double im=periodic ? phase[2*(k*ni+image)+1] : 0.;
                double* real=accumulated+2*k*nd*nf;
                double* imag=real+nd*nf;
                for (npy_intp j=0;j<nd*nf;++j) {
                    real[j]+=re*contracted[j];
                    imag[j]+=im*contracted[j];
                }
            }
          }
          for (npy_intp k=0;k<nk;++k) for (npy_intp j=0;j<nd*nf;++j) {
              if (periodic) {
                  const npy_intp index=2*((k*nd*nf+j)*ng+g);
                  out[index]=accumulated[2*k*nd*nf+j];
                  out[index+1]=accumulated[(2*k+1)*nd*nf+j];
              } else out[j*ng+g]=accumulated[j];
          }
        }
        }
        Py_END_ALLOW_THREADS
    } catch (const std::bad_alloc&) {
        Py_DECREF(result);return PyErr_NoMemory();
    }
    return result;
}
// Point-local second-order chain rule, stored as a symmetric triangular jet.
// Becke, J. Chem. Phys. 88, 2547 (1988), doi:10.1063/1.454033.
// No partition-factor divisions, screening, or finite differences are used.
struct Jet {
    int n;
    std::vector<double> data;
    explicit Jet(int size): n(size),data(1+size+size*(size+1)/2) {}
    void constant(double value) { std::fill(data.begin(),data.end(),0.);data[0]=value; }
    void unary(double value,double first,double second) {
        int h=1+n;
        for (int i=0;i<n;++i) for (int j=0;j<=i;++j,++h)
            data[h]=first*data[h]+second*data[1+i]*data[1+j];
        for (int i=1;i<=n;++i) data[i]*=first;
        data[0]=value;
    }
    void inverse() { const double v=data[0];unary(1/v,-1/(v*v),2/(v*v*v)); }
};
void multiply(const Jet& a,const Jet& b,Jet& out) {
    out.data[0]=a.data[0]*b.data[0];
    int h=1+a.n;
    for (int i=0;i<a.n;++i) {
        out.data[1+i]=a.data[1+i]*b.data[0]+b.data[1+i]*a.data[0];
        for (int j=0;j<=i;++j,++h)
            out.data[h]=a.data[h]*b.data[0]+b.data[h]*a.data[0]
                +a.data[1+i]*b.data[1+j]+b.data[1+i]*a.data[1+j];
    }
}
bool distance_jet(const double* vector,int positive,int negative,Jet& out) {
    const double r=std::sqrt(vector[0]*vector[0]+vector[1]*vector[1]+vector[2]*vector[2]);
    if (r<1e-14) return false;
    out.data[0]=r;
    int h=1+out.n;
    for (int i=0;i<out.n;++i) {
        const int ci=(i/3==positive)-(i/3==negative);
        out.data[1+i]=ci*vector[i%3]/r;
        for (int j=0;j<=i;++j,++h) {
            const int cj=(j/3==positive)-(j/3==negative);
            out.data[h]=((i%3==j%3 ? ci*cj : 0)-out.data[1+i]*out.data[1+j])/r;
        }
    }
    return true;
}
// A switch depends only on the two centers and the moving point's owner.
// Update a full partition in place, keeping its old gradient until the
// Hessian product rule is complete. This also works at a zero switch.
void apply_switch(Jet& partition, const Jet& factor, const int* axes) {
    const int n = partition.n;
    double* d = partition.data.data()+1;
    double* h = d+n;
    const double v = partition.data[0], w = factor.data[0];
    for (int k=0; k<n*(n+1)/2; ++k) h[k] *= w;
    int k = 1+factor.n;
    for (int i=0; i<factor.n; ++i) {
        const int x = axes[i];
        const double a = factor.data[1+i];
        if (a != 0.) {
            double* row = h+x*(x+1)/2;
            for (int y=0; y<=x; ++y) row[y] += a*d[y];
            for (int y=x; y<n; ++y) h[y*(y+1)/2+x] += a*d[y];
        }
        for (int j=0; j<=i; ++j, ++k) {
            const int y = axes[j], hi = std::max(x,y), lo = std::min(x,y);
            // Both triangles contribute when a center is also the owner.
            h[hi*(hi+1)/2+lo] += (x==y && i!=j ? 2. : 1.)*v*factor.data[k];
        }
    }
    for (int i=0; i<n; ++i) d[i] *= w;
    for (int i=0; i<factor.n; ++i) d[axes[i]] += v*factor.data[1+i];
    partition.data[0] *= w;
}

// Reverse the products used for the first derivative. Retain the inputs of
// each multiplication so clipping a switch to zero never requires division.
PyObject* becke_gradient(const double* xyz, const double* atoms, const std::int64_t* owner,
                         const double* weights, npy_intp ng, int na, bool sum) {
    struct Pair {
        int a, b;
        double distance, direction[3];
        double mu, weight, slope, left, right;
    };
    struct Site {
        double distance, direction[3], product, bar;
    };
    std::vector<Site> sites(na);
    std::vector<Pair> pairs;
    pairs.reserve(na*(na-1)/2);
    auto distance = [](const double* x, const double* y, double* unit, bool pair) {
        double rr=0.;
        for (int k=0; k<3; ++k) {
            unit[k]=x[k]-y[k];
            rr+=unit[k]*unit[k];
        }
        const double r=std::sqrt(rr);
        // Match the distinct pair and point cutoffs in the NumPy quadrature.
        const bool normalize = pair ? r>=1.e-14 : r>1.e-14;
        for (int k=0; k<3; ++k) unit[k]=normalize ? unit[k]/r : 0.;
        return r;
    };
    for (int a=0; a<na; ++a) for (int b=a+1; b<na; ++b) {
        Pair p{};
        p.a=a;
        p.b=b;
        p.distance=distance(atoms+3*a, atoms+3*b, p.direction, true);
        if (p.distance >= 1.e-14) pairs.push_back(p);
    }
    const npy_intp width=sum ? 1 : ng;
    npy_intp dims[3]={na,width,3};
    PyObject* result=PyArray_ZEROS(3,dims,NPY_DOUBLE,0);
    if (!result) return nullptr;
    auto* out=static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(result)));
    Py_BEGIN_ALLOW_THREADS
    for (npy_intp g=0; g<ng; ++g) {
        const auto c=owner[g];
        for (int a=0; a<na; ++a) {
            sites[a].distance=distance(xyz+3*g, atoms+3*a, sites[a].direction, false);
            sites[a].product=1.;
        }
        for (auto& p: pairs) {
            Site& a=sites[p.a];
            Site& b=sites[p.b];
            p.mu=(a.distance-b.distance)/p.distance;
            double x=std::clamp(p.mu,-1.,1.);
            p.slope=1.;
            for (int stage=0; stage<3; ++stage) {
                p.slope*=1.5*(1.-x*x);
                x=.5*x*(3.-x*x);
            }
            p.weight=.5*(1.-x);
            p.left=a.product;
            p.right=b.product;
            a.product*=p.weight;
            b.product*=1.-p.weight;
        }
        double denom=0.;
        for (const auto& a: sites) denom+=a.product;
        if (!denom) denom=1.;
        const double bar=-weights[g]*sites[c].product/(denom*denom);
        for (auto& a: sites) a.bar=bar;
        sites[c].bar+=weights[g]/denom;
        double* row=out+(sum ? 0 : 3*g);
        for (auto it=pairs.rbegin(); it!=pairs.rend(); ++it) {
            const auto& p=*it;
            Site& a=sites[p.a];
            Site& b=sites[p.b];
            const double w=-.5*p.slope*(a.bar*p.left-b.bar*p.right)/p.distance;
            for (int k=0; k<3; ++k) {
                const double d=p.mu*p.direction[k];
                row[3*width*p.a+k]-=w*(a.direction[k]+d);
                row[3*width*p.b+k]+=w*(b.direction[k]+d);
                row[3*width*c+k]+=w*(a.direction[k]-b.direction[k]);
            }
            a.bar*=p.weight;
            b.bar*=1.-p.weight;
        }
    }
    Py_END_ALLOW_THREADS
    return result;
}

template<bool first_only>
PyObject* becke_derivatives(PyObject*,PyObject* args) {
    PyObject *coords_obj,*centers_obj,*owners_obj,*local_obj;
    int sum=0;
    if (!PyArg_ParseTuple(args, first_only ? "OOOOp" : "OOOO",
                          &coords_obj,&centers_obj,&owners_obj,&local_obj,&sum)) return nullptr;
    Array coords(coords_obj,NPY_DOUBLE),centers(centers_obj,NPY_DOUBLE),
        owners(owners_obj,NPY_INT64),local(local_obj,NPY_DOUBLE);
    if (!coords.p || !centers.p || !owners.p || !local.p) return nullptr;
    if (PyArray_NDIM(coords.p)!=2 || PyArray_DIM(coords.p,1)!=3 ||
        PyArray_NDIM(centers.p)!=2 || PyArray_DIM(centers.p,1)!=3 ||
        PyArray_NDIM(owners.p)!=1 || PyArray_NDIM(local.p)!=1 ||
        PyArray_DIM(owners.p,0)!=PyArray_DIM(coords.p,0) ||
        PyArray_DIM(local.p,0)!=PyArray_DIM(coords.p,0) || PyArray_DIM(centers.p,0)<1) {
        PyErr_SetString(PyExc_ValueError,"Invalid Becke-grid array shapes.");return nullptr;
    }
    const npy_intp ng=PyArray_DIM(coords.p,0),nat=PyArray_DIM(centers.p,0);
    // Checked before narrowing indices or allocating quadratic response storage.
    if (nat>10000) { PyErr_SetString(PyExc_ValueError,"Too many Becke centers.");return nullptr; }
    const int na=static_cast<int>(nat),n=3*na;
    auto* xyz=static_cast<const double*>(PyArray_DATA(coords.p));
    auto* atoms=static_cast<const double*>(PyArray_DATA(centers.p));
    auto* owner=static_cast<const std::int64_t*>(PyArray_DATA(owners.p));
    auto* weights=static_cast<const double*>(PyArray_DATA(local.p));
    for (npy_intp g=0;g<ng;++g) if (owner[g]<0 || owner[g]>=na) {
        PyErr_SetString(PyExc_ValueError,"Becke owner outside center range.");return nullptr;
    }
    if (first_only) {
        try {
            return becke_gradient(xyz,atoms,owner,weights,ng,na,sum);
        } catch (const std::bad_alloc&) {
            return PyErr_NoMemory();
        }
    }
    npy_intp dims[2]={1+n+static_cast<npy_intp>(n)*n,ng};
    PyObject* result=PyArray_SimpleNew(2,dims,NPY_DOUBLE);
    if (!result) return nullptr;
    auto* out=static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(result)));
    bool valid=true;
    try {
        std::vector<Jet> distances,partitions,separations;
        distances.reserve(2*na);partitions.reserve(na);separations.reserve(na*(na-1)/2);
        for (int a=0;a<na;++a) {
            distances.emplace_back(9);distances.emplace_back(9);partitions.emplace_back(n);
            for (int b=0;b<a;++b) {
                separations.emplace_back(9);
                double delta[3];for (int k=0;k<3;++k) delta[k]=atoms[3*a+k]-atoms[3*b+k];
                valid=distance_jet(delta,0,1,separations.back()) && valid;
                if (valid) separations.back().inverse();
            }
        }
        Jet delta(9),mu(9),scratch(n),total(n);
        Py_BEGIN_ALLOW_THREADS
        for (npy_intp g=0;g<ng && valid;++g) {
            for (int a=0;a<na;++a) {
                double vector[3];for (int k=0;k<3;++k) vector[k]=xyz[3*g+k]-atoms[3*a+k];
                // Slots 0 and 1 denote the pair centers, slot 2 the owner.
                // An atom's own grid has a constant distance to its center.
                for (int slot=0; slot<2; ++slot)
                    valid=distance_jet(vector,owner[g]==a ? slot : 2,slot,distances[2*a+slot]) && valid;
                partitions[a].constant(1.);
            }
            if (!valid) break;
            for (int a=0;a<na;++a) for (int b=0;b<a;++b) {
                for (std::size_t i=0;i<delta.data.size();++i)
                    delta.data[i]=distances[2*a].data[i]-distances[2*b+1].data[i];
                multiply(delta,separations[a*(a-1)/2+b],mu);
                if (mu.data[0]>1.) mu.constant(1.);
                else if (mu.data[0]<-1.) mu.constant(-1.);
                for (int iteration=0;iteration<3;++iteration) {
                    const double v=mu.data[0];mu.unary(.5*v*(3-v*v),1.5*(1-v*v),-3*v);
                }
                for (double& v:mu.data) v*=-.5;
                mu.data[0]+=.5;
                const int o=static_cast<int>(owner[g]);
                const int axes[9]={3*a,3*a+1,3*a+2,3*b,3*b+1,3*b+2,3*o,3*o+1,3*o+2};
                apply_switch(partitions[a],mu,axes);
                for (double& v:mu.data) v=-v;
                mu.data[0]+=1.;
                apply_switch(partitions[b],mu,axes);
            }
            total.constant(0.);
            for (const Jet& partition:partitions)
                for (std::size_t i=0;i<total.data.size();++i) total.data[i]+=partition.data[i];
            total.inverse();multiply(partitions[owner[g]],total,scratch);
            out[g]=weights[g]*scratch.data[0];
            int h=1+n;
            for (int i=0;i<n;++i) {
                out[(1+i)*ng+g]=weights[g]*scratch.data[1+i];
                for (int j=0;j<=i;++j,++h) {
                    const double value=weights[g]*scratch.data[h];
                    out[(1+n+i*n+j)*ng+g]=value;out[(1+n+j*n+i)*ng+g]=value;
                }
            }
        }
        Py_END_ALLOW_THREADS
    } catch (const std::bad_alloc&) { Py_DECREF(result);return PyErr_NoMemory(); }
    if (!valid) {
        Py_DECREF(result);PyErr_SetString(PyExc_ValueError,"Becke curvature is undefined at coincident centers/grid points.");return nullptr;
    }
    return result;
}

// The geometry coefficient is +1 on the moving-grid owner and -1 on
// the AO center. Scatter only those two contributions, never an atom tensor.
PyObject* geometry_density_response(PyObject*, PyObject* args) {
    PyObject *ag_obj,*ah_obj,*d_obj,*dg_obj,*owners_obj,*atoms_obj;int natom;
    if (!PyArg_ParseTuple(args,"OOOOOOi",&ag_obj,&ah_obj,&d_obj,&dg_obj,&owners_obj,&atoms_obj,&natom)) return nullptr;
    Array ag(ag_obj,NPY_DOUBLE),ah(ah_obj,NPY_DOUBLE),d(d_obj,NPY_DOUBLE),dg(dg_obj,NPY_DOUBLE),
        owners(owners_obj,NPY_INT64),atoms(atoms_obj,NPY_INT64);
    if (!ag.p || !ah.p || !d.p || !dg.p || !owners.p || !atoms.p) return nullptr;
    if (natom<1 || PyArray_NDIM(d.p)!=2 || PyArray_NDIM(ag.p)!=3 || PyArray_DIM(ag.p,0)!=3 ||
        PyArray_NDIM(ah.p)!=4 || PyArray_DIM(ah.p,0)!=3 || PyArray_DIM(ah.p,1)!=3 ||
        PyArray_NDIM(dg.p)!=3 || PyArray_DIM(dg.p,0)!=3 || PyArray_NDIM(owners.p)!=1 || PyArray_NDIM(atoms.p)!=1) {
        PyErr_SetString(PyExc_ValueError,"Invalid geometry density response shapes.");return nullptr;
    }
    const npy_intp ng=PyArray_DIM(d.p,0),na=PyArray_DIM(d.p,1),stride=ng*na;
    if (PyArray_DIM(ag.p,1)!=ng || PyArray_DIM(ag.p,2)!=na || PyArray_DIM(ah.p,2)!=ng || PyArray_DIM(ah.p,3)!=na ||
        PyArray_DIM(dg.p,1)!=ng || PyArray_DIM(dg.p,2)!=na || PyArray_DIM(owners.p,0)!=ng || PyArray_DIM(atoms.p,0)!=na) {
        PyErr_SetString(PyExc_ValueError,"Inconsistent geometry density response shapes.");return nullptr;
    }
    auto* owner=static_cast<const std::int64_t*>(PyArray_DATA(owners.p));
    auto* atom=static_cast<const std::int64_t*>(PyArray_DATA(atoms.p));
    for (npy_intp g=0;g<ng;++g) if (owner[g]<-1 || owner[g]>=natom) {
        PyErr_SetString(PyExc_ValueError,"Invalid grid owner.");return nullptr;
    }
    for (npy_intp i=0;i<na;++i) if (atom[i]<0 || atom[i]>=natom) {
        PyErr_SetString(PyExc_ValueError,"Invalid AO owner.");return nullptr;
    }
    npy_intp dims[3]={3*natom,4,ng};PyObject* result=PyArray_ZEROS(3,dims,NPY_DOUBLE,0);
    if (!result) return nullptr;
    auto* out=static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(result)));
    auto* grad=static_cast<const double*>(PyArray_DATA(ag.p));auto* hess=static_cast<const double*>(PyArray_DATA(ah.p));
    auto* weighted=static_cast<const double*>(PyArray_DATA(d.p));auto* grad_dm=static_cast<const double*>(PyArray_DATA(dg.p));
    Py_BEGIN_ALLOW_THREADS
    // Keep all Cartesian Hessian rows for one point hot while reducing
    // contiguous AO runs. A run can repeat for an unsorted basis.
    for (npy_intp g=0;g<ng;++g) {
        for (npy_intp start=0,stop;start<na;start=stop) {
            const auto center=atom[start];
            stop=start+1;
            while (stop<na && atom[stop]==center) ++stop;
            if (owner[g]==center) continue;
            for (int k=0;k<3;++k) {
                double values[4]={};
                for (npy_intp i=g*na+start;i<g*na+stop;++i) {
                    const double v=grad[k*stride+i];
                    values[0]+=v*weighted[i];
                    for (int t=0;t<3;++t)
                        values[t+1]+=hess[(t*3+k)*stride+i]*weighted[i]+grad_dm[t*stride+i]*v;
                }
                for (int t=0;t<4;++t) {
                    out[((3*center+k)*4+t)*ng+g]-=2*values[t];
                    if (owner[g]>=0) out[((3*owner[g]+k)*4+t)*ng+g]+=2*values[t];
                }
            }
        }
    }
    Py_END_ALLOW_THREADS
    return result;
}

PyObject* center_pair_contraction(PyObject*, PyObject* args) {
    PyObject *values_obj,*owners_obj,*atoms_obj;int natom;
    if (!PyArg_ParseTuple(args,"OOOi",&values_obj,&owners_obj,&atoms_obj,&natom)) return nullptr;
    Array values(values_obj,NPY_DOUBLE),owners(owners_obj,NPY_INT64),atoms(atoms_obj,NPY_INT64);
    if (!values.p || !owners.p || !atoms.p) return nullptr;
    if (natom<1 || PyArray_NDIM(values.p)!=2 || PyArray_NDIM(owners.p)!=1 || PyArray_NDIM(atoms.p)!=1 ||
        PyArray_DIM(values.p,0)!=PyArray_DIM(owners.p,0) || PyArray_DIM(values.p,1)!=PyArray_DIM(atoms.p,0)) {
        PyErr_SetString(PyExc_ValueError,"Invalid center contraction shapes.");return nullptr;
    }
    const npy_intp ng=PyArray_DIM(values.p,0),na=PyArray_DIM(values.p,1);
    auto* v=static_cast<const double*>(PyArray_DATA(values.p));
    auto* owner=static_cast<const std::int64_t*>(PyArray_DATA(owners.p));auto* atom=static_cast<const std::int64_t*>(PyArray_DATA(atoms.p));
    for (npy_intp g=0;g<ng;++g) if (owner[g]<-1 || owner[g]>=natom) {
        PyErr_SetString(PyExc_ValueError,"Invalid grid owner.");return nullptr;
    }
    for (npy_intp i=0;i<na;++i) if (atom[i]<0 || atom[i]>=natom) {
        PyErr_SetString(PyExc_ValueError,"Invalid AO owner.");return nullptr;
    }
    npy_intp dims[2]={natom,natom};PyObject* result=PyArray_ZEROS(2,dims,NPY_DOUBLE,0);
    if (!result) return nullptr;
    auto* out=static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(result)));
    Py_BEGIN_ALLOW_THREADS
    for (npy_intp g=0;g<ng;++g) for (npy_intp i=0;i<na;++i) {
        const auto a=atom[i],b=owner[g];if (a==b) continue;
        const double value=v[g*na+i];out[a*natom+a]+=value;
        if (b>=0) { out[b*natom+b]+=value;out[a*natom+b]-=value;out[b*natom+a]-=value; }
    }
    Py_END_ALLOW_THREADS
    return result;
}

// Input planes are the values and three gradients of occupied orbitals
// and their changes. Keep the density and potential variations local.
PyObject* occupied_xc_response(PyObject*, PyObject* args) {
    PyObject *occ_obj, *delta_obj, *kernel_obj, *weights_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &occ_obj, &delta_obj, &kernel_obj, &weights_obj))
        return nullptr;
    Array occ(occ_obj, NPY_DOUBLE), delta(delta_obj, NPY_DOUBLE),
          kernel(kernel_obj, NPY_DOUBLE), weights(weights_obj, NPY_DOUBLE);
    if (!occ.p || !delta.p || !kernel.p || !weights.p) return nullptr;
    if (PyArray_NDIM(occ.p) != 3 || PyArray_DIM(occ.p, 0) != 4 ||
        PyArray_NDIM(delta.p) != 4 || PyArray_DIM(delta.p, 0) != 4 ||
        PyArray_DIM(delta.p, 1) != PyArray_DIM(occ.p, 1) ||
        PyArray_DIM(delta.p, 3) != PyArray_DIM(occ.p, 2) ||
        PyArray_NDIM(kernel.p) != 3 || PyArray_DIM(kernel.p, 0) != 4 ||
        PyArray_DIM(kernel.p, 1) != 4 || PyArray_DIM(kernel.p, 2) != PyArray_DIM(occ.p, 1) ||
        PyArray_NDIM(weights.p) != 1 || PyArray_DIM(weights.p, 0) != PyArray_DIM(occ.p, 1)) {
        PyErr_SetString(PyExc_ValueError, "Inconsistent occupied XC response dimensions.");
        return nullptr;
    }
    const npy_intp ng = PyArray_DIM(occ.p, 1), no = PyArray_DIM(occ.p, 2),
                   nb = PyArray_DIM(delta.p, 2), plane = ng * no, stride = plane * nb;
    PyObject* result = PyArray_SimpleNew(4, PyArray_DIMS(delta.p), NPY_DOUBLE);
    if (!result || !stride) return result;
    auto* o = static_cast<const double*>(PyArray_DATA(occ.p));
    auto* d = static_cast<const double*>(PyArray_DATA(delta.p));
    auto* f = static_cast<const double*>(PyArray_DATA(kernel.p));
    auto* w = static_cast<const double*>(PyArray_DATA(weights.p));
    auto* out = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(result)));
    Py_BEGIN_ALLOW_THREADS
    for (npy_intp g = 0; g < ng; ++g) {
        const double* a = o + g * no;
        for (npy_intp b = 0; b < nb; ++b) {
            const auto start = (g * nb + b) * no;
            const double* x = d + start;
            double dz[4] = {}, dv[4] = {};
            for (npy_intp i = 0; i < no; ++i) {
                dz[0] += a[i] * x[i];
                for (int k = 1; k < 4; ++k)
                    dz[k] += a[k * plane + i] * x[i] + a[i] * x[k * stride + i];
            }
            for (int k = 0; k < 4; ++k) {
                for (int j = 0; j < 4; ++j)
                    dv[k] += f[(4*k+j) * ng + g] * dz[j];
                dv[k] *= 4 * w[g];
            }
            double* y = out + start;
            for (npy_intp i = 0; i < no; ++i) {
                double value = dv[0] * a[i];
                for (int k = 1; k < 4; ++k) {
                    value += dv[k] * a[k * plane + i];
                    y[k * stride + i] = dv[k] * a[i];
                }
                y[i] = value;
            }
        }
    }
    Py_END_ALLOW_THREADS
    return result;
}

// Build a VO sector directly in the layout used by the CPKS matrix product.
// The first plane holds the value, the remaining three its Cartesian gradient.
PyObject* orbital_xc_pairs(PyObject*, PyObject* args) {
    PyObject *oo, *vv, *ff, *pp;
    if (!PyArg_ParseTuple(args, "OOOO", &oo, &vv, &ff, &pp)) return nullptr;
    Array occ(oo, NPY_DOUBLE), vir(vv, NPY_DOUBLE), kernel(ff, NPY_DOUBLE), pairs(pp, NPY_INTP);
    if (!occ.p || !vir.p || !kernel.p || !pairs.p) return nullptr;
    if (PyArray_NDIM(occ.p) != 3 || PyArray_DIM(occ.p, 0) != 4 ||
        PyArray_NDIM(vir.p) != 3 || PyArray_DIM(vir.p, 0) != 4 ||
        PyArray_DIM(vir.p, 1) != PyArray_DIM(occ.p, 1) ||
        PyArray_NDIM(kernel.p) != 3 || PyArray_DIM(kernel.p, 0) != PyArray_DIM(occ.p, 1) ||
        PyArray_DIM(kernel.p, 1) != 4 || PyArray_DIM(kernel.p, 2) != 4 ||
        PyArray_NDIM(pairs.p) != 2 || PyArray_DIM(pairs.p, 0) != 2) {
        PyErr_SetString(PyExc_ValueError, "Inconsistent orbital XC pair dimensions.");
        return nullptr;
    }
    const npy_intp ng = PyArray_DIM(occ.p, 1), no = PyArray_DIM(occ.p, 2),
                   nv = PyArray_DIM(vir.p, 2), count = PyArray_DIM(pairs.p, 1);
    auto* idx = static_cast<const npy_intp*>(PyArray_DATA(pairs.p));
    for (npy_intp t = 0; t < count; ++t) {
        if (idx[t] < 0 || idx[t] >= nv || idx[count+t] < 0 || idx[count+t] >= no) {
            PyErr_SetString(PyExc_ValueError, "Invalid VO pair index.");
            return nullptr;
        }
    }
    npy_intp shape[] = {2, ng, 4, count};
    PyObject* result = PyArray_SimpleNew(4, shape, NPY_DOUBLE);
    if (!result || !count || !ng) return result;
    auto* o = static_cast<const double*>(PyArray_DATA(occ.p));
    auto* v = static_cast<const double*>(PyArray_DATA(vir.p));
    auto* f = static_cast<const double*>(PyArray_DATA(kernel.p));
    auto* out = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(result)));
    Py_BEGIN_ALLOW_THREADS
    for (npy_intp g = 0; g < ng; ++g) {
        const double* w = f + 16*g;
        double* x = out + 4*g*count;
        double* y = x + 4*ng*count;
        for (npy_intp t = 0; t < count; ++t) {
            const double* a = v + g*nv + idx[t];
            const double* i = o + g*no + idx[count+t];
            double z[4] = {a[0]*i[0]};
            for (int k = 1; k < 4; ++k)
                z[k] = a[k*ng*nv]*i[0] + a[0]*i[k*ng*no];
            for (int k = 0; k < 4; ++k) {
                x[k*count+t] = z[k];
                y[k*count+t] = w[4*k]*z[0] + w[4*k+1]*z[1] + w[4*k+2]*z[2] + w[4*k+3]*z[3];
            }
        }
    }
    Py_END_ALLOW_THREADS
    return result;
}

// Fuse the Cartesian sum without materializing one AO-sized product per axis.
PyObject* weighted_gradient(PyObject*, PyObject* args) {
    PyObject *weights_obj,*gradients_obj;
    if (!PyArg_ParseTuple(args,"OO",&weights_obj,&gradients_obj)) return nullptr;
    PyArrayObject* w=reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(weights_obj,NPY_DOUBLE,NPY_ARRAY_ALIGNED));
    PyArrayObject* a=reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(gradients_obj,NPY_DOUBLE,NPY_ARRAY_ALIGNED));
    if (!w || !a) { Py_XDECREF(w);Py_XDECREF(a);return nullptr; }
    const int wd=PyArray_NDIM(w),ad=PyArray_NDIM(a);
    if ((wd!=2 && wd!=3) || (ad!=3 && ad!=4) ||
        PyArray_DIM(w,wd-2)!=3 || PyArray_DIM(a,ad-3)!=3 ||
        PyArray_DIM(w,wd-1)!=PyArray_DIM(a,ad-2) ||
        (wd==3 && ad==4 && PyArray_DIM(w,0)!=PyArray_DIM(a,0) &&
         PyArray_DIM(w,0)!=1 && PyArray_DIM(a,0)!=1)) {
        Py_DECREF(w);Py_DECREF(a);PyErr_SetString(PyExc_ValueError,"Invalid Cartesian contraction shapes.");return nullptr;
    }
    const npy_intp wb=wd==3 ? PyArray_DIM(w,0):1,ab=ad==4 ? PyArray_DIM(a,0):1;
    const npy_intp nb=wb==1 ? ab:wb,ng=PyArray_DIM(w,wd-1),na=PyArray_DIM(a,ad-1);
    npy_intp dims[3]={nb,ng,na};const bool batch=wd==3 || ad==4;
    PyObject* result=PyArray_SimpleNew(batch ? 3:2,batch ? dims:dims+1,NPY_DOUBLE);
    if (!result) { Py_DECREF(w);Py_DECREF(a);return nullptr; }
    auto* out=static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(result)));
    const char *wp=PyArray_BYTES(w),*ap=PyArray_BYTES(a);
    const npy_intp *ws=PyArray_STRIDES(w),*as=PyArray_STRIDES(a);
    Py_BEGIN_ALLOW_THREADS
    for (npy_intp b=0;b<nb;++b) for (npy_intp g=0;g<ng;++g) {
        const char* wg=wp+(wb==1 ? 0:b*ws[0])+g*ws[wd-1];
        const double w0=*reinterpret_cast<const double*>(wg),
            w1=*reinterpret_cast<const double*>(wg+ws[wd-2]),
            w2=*reinterpret_cast<const double*>(wg+2*ws[wd-2]);
        const char* ag=ap+(ab==1 ? 0:b*as[0])+g*as[ad-2];
        for (npy_intp i=0;i<na;++i) {
            const char* ai=ag+i*as[ad-1];
            out[(b*ng+g)*na+i]=w0 * *reinterpret_cast<const double*>(ai)
                +w1 * *reinterpret_cast<const double*>(ai+as[ad-3])
                +w2 * *reinterpret_cast<const double*>(ai+2*as[ad-3]);
        }
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(w);Py_DECREF(a);return result;
}

PyMethodDef methods[]={
    {"occupied_xc_response", occupied_xc_response, METH_VARARGS, "Batched occupied LDA/GGA kernel action."},
    {"orbital_xc_pairs", orbital_xc_pairs, METH_VARARGS, "VO transition variables and their weighted XC action."},
    {"geometry_density_response", geometry_density_response, METH_VARARGS, "First density-variable geometry response."},
    {"center_pair_contraction", center_pair_contraction, METH_VARARGS, "Sparse AO/grid-center pair contraction."},
    {"weighted_gradient", weighted_gradient, METH_VARARGS, "Blocked Cartesian weighted AO contraction."},
    {"derivatives", derivatives, METH_VARARGS, "Contracted Cartesian Gaussian derivatives through third order."},
    {"becke_weight_response", becke_derivatives<true>, METH_VARARGS, "Reverse moving Becke weight derivatives."},
    {"becke_derivatives", becke_derivatives<false>, METH_VARARGS, "Value, first and second moving Becke weight derivatives."},
    {nullptr,nullptr,0,nullptr}};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_gaussian_grid",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__gaussian_grid() { import_array(); return PyModule_Create(&module); }
