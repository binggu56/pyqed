// Exact -C D^-1 C.T action. One thread per implicit orbital-pair group.
extern "C" __global__ void schur_feedback(
    const double* x, double* y, const long long* pairs,
    const double* he, const double* ve, const double* cross,
    const long long* offsets, const long long* ranks, const double* energies,
    const long long* edges, const double* blocks,
    long long npair, long long nh, long long nv, long long energy_stride,
    double eta2, double tol, int* error, int phase, const double* integrals,
    const double* projections, double* diagnostics, int nbra, double real_shift) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= npair * nv * nv) return;
    long long b = tid % nv, a = (tid / nv) % nv, pair = tid / (nv * nv);
    if (phase && b < a) {
        for (int k=0; k<10+nbra; ++k) diagnostics[k*nv*nv+tid]=0.;
    }
    if (b < a) return;
    long long i = pairs[2*pair], j = pairs[2*pair+1];
    int pattern = (i != j ? 2 : 0) + (a != b ? 1 : 0);
    long long rank = ranks[pattern];
    long long hp = i == j ? i : i*(2*nh-i-1)/2+j-i-1;
    long long vp = a == b ? a : a*(2*nv-a-1)/2+b-a-1;
    double amplitude[2] = {0., 0.}, coupling[2] = {0., 0.};
    bool coupled[2] = {false, false};
    for (int pass=0; pass<2; ++pass) {
        for (long long e=offsets[pattern]; e<offsets[pattern+1]; ++e) {
            const long long* edge = edges + 6*e;
            long long dh=edge[0], dv=edge[1], pr=edge[3];
            long long hole=dh==0 ? i : j, virt=dv==0 ? a : b;
            long long hr=dh<0 ? hp : (dh==0 ? j : i);
            long long vr=dv<0 ? vp : (dv==0 ? b : a);
            long long row=edge[2]+(hr*edge[4]+vr)*pr;
            long long block=edge[5];
            if (dv<0) block += hole*rank*pr;
            if (dh<0) block += virt*rank*pr;
            double scale=dh>=0 && dv>=0 ? cross[virt*nh+hole] : 1.;
            if (scale==0.) continue;
            for (long long k=0; k<pr; ++k) {
                double contribution=0.;
                for (long long mode=0; mode<rank; ++mode) {
                    double coefficient=scale*blocks[block+mode*pr+k];
                    if (pass==0) {
                        if (phase!=1) amplitude[mode] += coefficient*x[row+k];
                        coupled[mode] |= coefficient!=0.;
                    } else contribution += coefficient*amplitude[mode];
                }
                if (pass==1 && contribution!=0.) atomicAdd(y+row+k, contribution);
            }
        }
        if (pass==0) for (long long mode=0; mode<rank; ++mode) {
            double d=energies[pattern*energy_stride+mode]+he[i]+he[j]-ve[a]-ve[b];
            double inverse=0.;
            if (eta2!=0.) {
                if (fabs(d)<tol) d=copysign(tol,d);
                inverse=d/(d*d+eta2);
            } else if (fabs(d)>=tol) inverse=1./d;
            else if (coupled[mode]) atomicExch(error,1);
            coupling[mode]=amplitude[mode];
            if (!phase) amplitude[mode] *= -inverse;
            else {
                double direct=integrals[a*nv+b], exchange=integrals[b*nv+a];
                double rhs=direct*projections[pattern*4+mode]+exchange*projections[pattern*4+2+mode];
                if (inverse==0. && fabs(rhs)>tol) atomicExch(error,1);
                amplitude[mode]=(rhs-coupling[mode])*inverse;
            }
        }
    }
    if (phase) {
        double totals[18]={0.};
        double direct=integrals[a*nv+b], exchange=integrals[b*nv+a];
        for (int mode=0; mode<rank; ++mode) {
            double d=energies[pattern*energy_stride+mode]+he[i]+he[j]-ve[a]-ve[b];
            double shifted=d;
            if (eta2!=0.) {
                if (fabs(shifted)<tol) shifted=copysign(tol,shifted);
                shifted += eta2/shifted;
            }
            double rhs=direct*projections[pattern*4+mode]+exchange*projections[pattern*4+2+mode];
            double amp=amplitude[mode], applied=(d+real_shift)*amp+coupling[mode];
            totals[0] += amp*(2*rhs-applied);
            totals[1] += rhs*amp;
            totals[2] += amp*amp;
            totals[3] += rhs*rhs;
            double r=applied-real_shift*amp-rhs;
            totals[4] += r*r;
            r=shifted*amp+coupling[mode]-rhs;
            totals[5] += r*r;
            for (int k=0; k<nbra; ++k) {
                const double* proj=projections+16*(k+1)+4*pattern;
                totals[6+k] += (direct*proj[mode]+exchange*proj[2+mode])*amp;
            }
            totals[6+nbra+mode]=amp;
            totals[8+nbra+mode]=coupling[mode];
        }
        for (int k=0; k<10+nbra; ++k) diagnostics[k*nv*nv+tid]=totals[k];
    }
}
