"""Implicit matrix-Dyson pullbacks for the local block model.

Extends the resolvent adjoints in gw.adjoint (Tölle, Kitsaras and Loos,
JPCL 16, 11134, 2025, doi:10.1021/acs.jpclett.5c02219) to normalized split
Dyson eigenpairs and their polar Hermitian operator. This is an independent
matrix-response adaptation, with the approximations of block_dyson.py.
All internal orbitals/poles and mixed frequency responses are retained.
"""
import numpy as np


def quasiparticles(bse, energy, poles, coupling, *, cached, root, store, tangent):
    """Matrix-QP primitive with analytic JVP and differentiated implicit VJP.

    The caller supplies a fixed screening-pole frame, diagonal at reference.
    Nuclear derivatives remain full matrices in that frame; no pole
    eigenvector derivatives or finite differences enter this primitive.
    """
    import torch as t
    from torch.autograd.forward_ad import unpack_dual,make_dual
    from .block_dyson import solve_block,block_operator,root_response,operator_response
    from .response_storage import read
    groups=bse.qp_blocks;no=bse.nocc;nm=bse.nso
    array=lambda x:unpack_dual(x)[0].detach().numpy()
    tensor=lambda x:t.tensor(np.asarray(x),dtype=t.float64)
    regions=((slice(0,no),1),(slice(no,nm),-1))

    class Block(t.autograd.Function):
        @staticmethod
        def forward(ctx,en,w,m):
            def prepare():
                e,p,c=array(en),array(w),array(m)
                if (np.max(abs(e-np.diag(np.diag(e))))>1e-10 or
                        np.max(abs(p-np.diag(np.diag(p))))>1e-10):
                    raise ValueError('Matrix-QP adjoint requires diagonal reference HF/pole operators.')
                roots=np.empty(nm);vectors=np.zeros((nm,nm));operator=e.copy()
                for group in groups:
                    r,u=solve_block(e,p,c,no,group,bse.e_qp[group])
                    roots[group]=r;vectors[np.ix_(group,group)]=u
                    operator[np.ix_(group,group)]=block_operator(r,u)
                if np.max(abs(operator-bse.qp_matrix))>2e-8:
                    raise ValueError('Block-Dyson adjoint reference does not match BSE.')
                return tensor(roots),tensor(vectors),tensor(operator)
            roots,vectors,operator=cached('matrix_qp_reference',prepare)
            ctx.reference=(roots,vectors)
            ctx.save_for_backward(en,w,m)
            if tangent:ctx.save_for_forward(en,w,m)
            return operator

        @staticmethod
        def jvp(ctx,de,dw,dm):
            en,w,m=ctx.saved_tensors;e,p,c=map(array,(en,w,m))
            de,dw,dm=map(array,(de,dw,dm));roots,vectors=map(array,ctx.reference)
            result=de.copy();ctx.first=[];ctx.directions={}
            ctx.inputs=store.put((de,dm))
            for ig,group in enumerate(groups):
                size=len(group);u=vectors[np.ix_(group,group)];rd=np.empty(size);ud=np.empty_like(u)
                for k,omega in enumerate(roots[group]):
                    sigma=np.zeros((size,size));metric=np.eye(size);driving=de[np.ix_(group,group)].copy();pieces=[]
                    for ir,(region,sign) in enumerate(regions):
                        block=c[region][:,group,:].transpose(0,2,1)
                        delta=dm[region][:,group,:].transpose(0,2,1)
                        den=omega-np.diag(e)[region,None]+sign*np.diag(p)[None,:]
                        y=array(cached(('matrix_qp_vector',ig,k,ir),lambda:(tensor(block/den[:,:,None]),))[0])
                        dy=(delta+np.einsum('rs,sLp->rLp',de[region,region],y,optimize=True)
                            -sign*np.einsum('LK,rKp->rLp',dw,y,optimize=True))/den[:,:,None]
                        sigma+=2*np.einsum('rLp,rLq->pq',block,y,optimize=True)
                        metric+=2*np.einsum('rLp,rLq->pq',y,y,optimize=True)
                        driving+=2*(np.einsum('rLp,rLq->pq',delta,y,optimize=True)
                                    +np.einsum('rLp,rLq->pq',block,dy,optimize=True))
                        pieces.append((ir,y,dy,den))
                    matrix=e[np.ix_(group,group)]+sigma-omega*np.eye(size)
                    dr,du=root_response(matrix,metric,u[:,k],driving[None])
                    rd[k],ud[:,k]=dr[0],du[0]
                    for ir,y,dy,den in pieces:
                        ctx.directions[ig,k,ir]=store.put(dy-rd[k]*y/den[:,:,None])
                ctx.first.append(store.put((rd,ud)))
                result[np.ix_(group,group)]=operator_response(roots[group],u,rd[None],ud[None]).d[0]
            return tensor(result)

        @staticmethod
        def backward(ctx,bar):
            en,w,m=ctx.saved_tensors
            en,w,m=(unpack_dual(x)[0] for x in (en,w,m))
            if tangent:
                de,dm=read(ctx.inputs);en=make_dual(en,tensor(de));m=make_dual(m,tensor(dm))
            roots,vectors=ctx.reference
            def zeros(shape):
                x=t.zeros(shape,dtype=t.float64)
                return make_dual(x,t.zeros_like(x)) if tangent else x
            eb=(bar+bar.T)/2;eb=eb.clone();wb=zeros(tuple(w.shape));mb=zeros(tuple(m.shape))
            pole_terms={sign:([],[]) for _,sign in regions}
            def flush(sign):
                nonlocal wb
                left,right=pole_terms[sign]
                if left:
                    # Sum root/orbital channels before forming a dense pole
                    # pullback. This also batches both analytic tangent terms.
                    wb=wb-2*sign*(t.cat(left,dim=1)@t.cat(right,dim=1).T)
                    left.clear();right.clear()
            for group in groups:
                ids=t.tensor(group,dtype=t.long);eb[ids[:,None],ids]=0.
            for ig,group in enumerate(groups):
                ids=t.tensor(group,dtype=t.long);size=len(group);eye=t.eye(size,dtype=t.float64)
                r=roots[ids];u=vectors[ids[:,None],ids]
                if tangent:
                    dr,du=read(ctx.first[ig]);r=make_dual(r,tensor(dr));u=make_dual(u,tensor(du))
                blockbar=(bar[ids[:,None],ids]+bar[ids[:,None],ids].T)/2
                if size==1:
                    rb=t.diag(blockbar);ub=zeros((1,1))
                else:
                    s=root(u.T@u);polar=u@t.linalg.inv(s);b=polar.T@blockbar@polar
                    rb=t.diag(b);c=b*(r[None,:]-r[:,None])
                    sylvester=t.kron(s.contiguous(),eye)+t.kron(eye,s.T.contiguous())
                    ub=2*polar@t.linalg.solve(sylvester,c.reshape(-1)).reshape(size,size)
                for k in range(size):
                    sigma=zeros((size,size));metric=eye.clone();parts=[]
                    for ir,(region,sign) in enumerate(regions):
                        mm=m[region][:,ids,:].permute(0,2,1)
                        def vector():
                            den=r[k].detach()-t.diag(en.detach())[region,None]+sign*t.diag(w)[None,:]
                            return (unpack_dual(mm)[0]/den[:,:,None],)
                        y=cached(('matrix_qp_vector',ig,k,ir),vector)[0]
                        if tangent:y=make_dual(y,tensor(read(ctx.directions[ig,k,ir])))
                        sigma=sigma+2*t.einsum('rLp,rLq->pq',mm,y)
                        metric=metric+2*t.einsum('rLp,rLq->pq',y,y)
                        parts.append((region,sign,y))
                    state=u[:,k];matrix=en[ids[:,None],ids]+sigma-r[k]*eye
                    jacobian=t.cat((t.cat((matrix,-(metric@state)[:,None]),dim=1),
                                    t.cat((state,zeros((1,))))[None,:]),dim=0)
                    rhs=t.cat((ub[:,k],rb[k:k+1]))
                    lam=t.linalg.solve(jacobian.T,rhs)[:size]
                    weight=-.5*(lam[:,None]*state[None,:]+state[:,None]*lam[None,:])
                    eb[ids[:,None],ids]=eb[ids[:,None],ids]+weight
                    for region,sign,y in parts:
                        weighted=t.einsum('rLp,pq->rLq',y,weight)
                        eb[region,region]=eb[region,region]+2*t.einsum('rLp,sLp->rs',weighted,y)
                        left,right=pole_terms[sign]
                        left.append(weighted.permute(1,0,2).reshape(len(w),-1))
                        right.append(y.permute(1,0,2).reshape(len(w),-1))
                        if len(left)==8:flush(sign)
                        mb[region][:,ids,:]=mb[region][:,ids,:]+4*weighted.permute(0,2,1)
            for _,sign in regions:flush(sign)
            return eb,wb,mb
    return Block.apply(energy,poles,coupling)
