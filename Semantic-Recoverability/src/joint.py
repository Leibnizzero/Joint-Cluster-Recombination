import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix,vstack


def radial(a,m,s):
    return np.maximum(0,np.minimum(2*a-m,a-s//2))

def parts(x,inv,w,k):
    h=csr_matrix((np.ones(len(x)),(np.arange(len(x)),inv)),shape=(len(x),len(w)))
    sums=h.T@x
    m=(2*len(x)+k)//(2*k)
    assert (np.linalg.norm(sums,axis=1)>0).all()
    sim=sums@x.T
    rank=np.argsort(-sim,axis=1,kind='stable')[:,:m]
    overlap=np.stack([np.bincount(inv[row],minlength=len(w))for row in rank])
    assert (overlap.sum(1)==m).all()
    return sums,overlap

def ward(idx,w,sums):
    """Exact weighted Ward on whole cells. No sample-level reassignment."""
    g=[(int(j),)for j in idx]
    a=sums[idx].copy();v=w[idx].astype(float)
    while True:
        if len(g)<=3:yield from g
        if len(g)==1:return
        z=a/v[:,None];b=z@z.T;d=np.diag(b)
        loss=(d[:,None]+d[None,:]-2*b)/(1/v[:,None]+1/v[None,:])
        loss[np.tril_indices(len(g))]=np.inf
        i,j=np.unravel_index(loss.argmin(),loss.shape)
        g[i]=g[i]+g[j];del g[j]
        a[i]+=a[j];v[i]+=v[j];a=np.delete(a,j,0);v=np.delete(v,j)

def library(w,v,pool,sums,k):
    t=pool[0];L=len(w);cols={};src=[]
    def add(u,tag):
        h=tuple(sorted(u))
        if h not in cols:
            assert len(h)>0
            cols[h]=len(cols);src.append(tag)
        return cols[h]
    def part(p,tag):
        return [add(np.flatnonzero(p==j),tag)for j in range(k)]
    prev=np.asarray([part(p,'bank')for p in pool]);border=len(cols)
    for p in v.T:part(p,'view')
    for i in range(L):add([i],'cell')
    T=np.eye(k)[t].T;u=T@sums;u/=np.linalg.norm(u,axis=1,keepdims=True)
    B=np.eye(k)[v].reshape(L,-1)
    z=(T*w)@B/(T@w)[:,None]
    pairs=set()
    for a,positive in [(u@u.T,False),(z@z.T,True)]:
        np.fill_diagonal(a,-np.inf)
        for i in range(k):
            for j in np.argsort(-a[i],kind='stable')[:2]:
                if not positive or a[i,j]>0:pairs.add(tuple(sorted((i,int(j)))))
    for origins in [(i,)for i in range(k)]+sorted(pairs):
        ix=np.flatnonzero(np.isin(t,origins))
        for g in ward(ix,w,sums):add(g,'ward'+str(len(origins)))
    C=np.zeros((L,len(cols)),np.int64)
    for col,j in cols.items():C[list(col),j]=1
    assert np.array_equal(C[:,prev[0]],T.T)
    return C,prev,border,np.array(src)

def system(C,w,O,initial):
    """Intersection radii and safeguarded common support by column."""
    s=w@C;m=int(O[0].sum())
    assert np.all(O.sum(1)==m)
    votes=np.rint(O.astype(float)@C).astype(np.int64)
    r=radial(votes,m,s[None,:])*C
    live=(r>0).astype(np.int64)
    old=live[:,initial]
    active=np.flatnonzero(2*(w@old)>s[initial])
    shared=np.rint((old[:,active].T*w).astype(float)@live).astype(np.int64)
    H=2*shared>np.maximum(s[initial[active],None],s[None,:])
    assert (H.sum(0)<=1).all()and(H[:,initial].sum(1)==1).all()
    return dict(r=r,votes=votes*C,live=live,active=active,H=H.astype(int),s=s)

def costs(C,w,S,sums,initial):
    n=int(w.sum());size=S['s'];k=len(initial)
    same=np.zeros(len(size),np.int64);same[initial]=size[initial]
    out={}
    raw=C.T@sums
    out['Raw']=((raw*raw).sum(1)/size)
    out['Balance']=-np.abs(size*k-n)
    for name,field in [('Local','votes'),('LocalGuard','votes'),('CountGuard','live'),
                       ('Radius','r'),('Joint','r'),('Library','r'),('Single','r')]:
        out[name]=((w@S[field])*(n+1)+same)
    out['Balance']=out['Balance']*(n+1)+same
    return out

def valid(C,H,k,sel):
    return (len(sel)==k and len(np.unique(sel))==k and (C[:,sel].sum(1)==1).all()
            and (H[:,sel].sum(1)>=1).all())

def solve(C,H,k,c,initial,limit=15):
    assert valid(C,H,k,initial)
    # Exactly one successor per protected cluster follows from the strict majority.
    A=vstack([csr_matrix(C),csr_matrix(H),csr_matrix(np.ones((1,len(c))))],format='csr')
    rhs=np.r_[np.ones(A.shape[0]-1),k]
    result=milp(-c.astype(float),integrality=np.ones(len(c)),bounds=Bounds(0,1),
          constraints=LinearConstraint(A,rhs,rhs),options={'time_limit':limit,'mip_rel_gap':0.0})
    pick=initial
    if result.x is not None:
        cand=np.flatnonzero(result.x>.5)
        assert valid(C,H,k,cand)
        if c[cand].sum()>c[initial].sum():pick=cand
    if result.status==0: assert np.isclose(c[pick].sum(),-result.fun,atol=1e-5,rtol=1e-11)
    else:assert result.status==1
    return pick,dict(status=int(result.status),gap=None if result.mip_gap is None else float(result.mip_gap),
                     nodes=None if result.mip_node_count is None else int(result.mip_node_count))
