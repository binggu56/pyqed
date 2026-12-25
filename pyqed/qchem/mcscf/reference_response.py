"""Cross-reference overlap jets from retained conventional-CAS response.

Adaptation of coupled MCSCF response (Helgaker et al., JCP 84, 6266, 1986,
doi:10.1063/1.450771) and determinant multilinearity. The bra is fixed;
only real Gaussian ket-center derivatives and saved orbital/CI response
are included. Matching conventional CAS determinant spaces are required.
Nonlinear coordinate and body-frame chain rules are not included.
"""
import numpy as np


def cross_ao_jets(bra, ket, directions, *, ket_coordinates=None, order=2, backend="native"):
    """Analytic ket-center cross-overlap derivatives, including mixed pairs.

    Uses PyQED's native Gaussian one-index recurrence on a combined AO basis;
    only ket centers move. This is a contraction-order adaptation of the
    response formulation cited above, with no alignment terms omitted.
    backend='python' retains the explicit raising/lowering reference.
    """
    from pyqed.qchem.basis_derivatives import _atom_ids_for_basis, _axis_order, _second_order, _contracted_one_deriv
    if order not in (1, 2):
        raise ValueError('Overlap derivative order must be 1 or 2')
    bs,tb=bra._cart_basis();ks,tk=ket._cart_basis()
    coords=ket.atom_coords() if ket_coordinates is None else ket_coordinates
    atoms=_atom_ids_for_basis(ks,np.asarray(coords))
    n=len(directions);modes=np.asarray(directions).reshape(n,-1,3)
    if backend not in ('native','python'):raise ValueError('Expected native or python overlap derivatives')
    overlap=None
    if backend=='native':
        from pyqed.qchem import basis_derivatives as bd
        from pyqed.qchem.basis import _compute_one_electron_shellblocked_cython
        from pyqed.parallel import resolve_workers
        signatures=tuple(bd._basis_signature(fn) for fn in (*bs,*ks))
        arrays=bd._pack_signatures_for_numba(signatures)
        arrays=[np.ascontiguousarray(a,dtype=t) for a,t in zip(arrays,(np.int64,float,float,float,np.int64))]
        owners=np.zeros(len(bs)+len(ks),dtype=np.int64);workers=resolve_workers(None)
        def jet(degree):
            return bd._integrals_cpp.compute_one_index_one_electron_derivatives(
                *arrays,owners,1,0,1,degree,workers)
        first=jet(1)[0,:,:len(bs),len(bs):]
        weights=modes[:,atoms,:]
        d1=np.einsum('xqa,apq->xpq',weights,first,optimize=True)
        d2=None
        if order==2:
            second=jet(2)[0,:,0,:,:len(bs),len(bs):]
            d2=np.einsum('xqa,yqb,abpq->xypq',weights,weights,second,optimize=True)
        matrices=_compute_one_electron_shellblocked_cython(signatures,np.empty((0,3)),np.empty(0),workers)
        if matrices is not None:
            overlap=matrices[0][:len(bs),len(bs):]
            if tb is not None:overlap=tb.T@overlap
            if tk is not None:overlap=overlap@tk
    else:
        d1=np.zeros((n,len(bs),len(ks)));d2=np.zeros((n,n,len(bs),len(ks))) if order == 2 else None
        for p,b in enumerate(bs):
            for q,k in enumerate(ks):
                v=modes[:,atoms[q],:]
                first=np.array([_contracted_one_deriv(b,k,'overlap',order_b=_axis_order(a)) for a in range(3)])
                d1[:,p,q]=v@first
                if order == 2:
                    second=np.array([[_contracted_one_deriv(b,k,'overlap',order_b=_second_order(a,c)) for c in range(3)] for a in range(3)])
                    d2[:,:,p,q]=v@second@v.T
    if tb is not None:
        d1=np.einsum('pa,xpq->xaq',tb,d1)
        if order == 2:d2=np.einsum('pa,xypq->xyaq',tb,d2)
    if tk is not None:
        d1=d1@tk
        if order == 2:d2=d2@tk
    if overlap is None:overlap=bra.overlap(ket)
    if order == 1:return overlap,d1
    return overlap,d1,d2
