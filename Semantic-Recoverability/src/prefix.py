import time
import numpy as np
from scipy.sparse import csr_matrix
from . import joint as j
from .exchange import aligned
MAIN=('KMU','Radius','Joint','Size','Freeze','AllScale')


def ranking(x,inv,w):
    A=csr_matrix((np.ones(len(x)),(np.arange(len(x)),inv)),shape=(len(x),len(w)))
    sums=A.T@x
    order=np.argsort(-(sums@x.T),axis=1,kind='stable')
    return sums,inv[order]

def build_rows(C,w,p,ranks,M,H):
    """For each blind T, tabulate the eligible successor sets by prefix, then intersect."""
    s=w@C
    sets={m:[]for m in MAIN[3:]};logs=[]
    for u,col in enumerate(p):
        a=int(s[col])
        if 2*a>M:continue
        hh=np.flatnonzero(C[:,col])
        ix=np.flatnonzero(2*(w[hh]@C[hh])>np.maximum(s,a))
        assert col in ix and not H[:,col].any()
        ts=np.arange(1,2*a)
        rr=ranks[hh,:2*a-1]
        mass=C[rr,col].cumsum(1)
        old=2*mass>np.maximum(a,ts)[None,:]
        active=2*(w[hh]@old)>a
        carry=np.zeros((len(ts),len(ix)),np.int64)
        for row,h in enumerate(hh):
            m=C[rr[row]][:,ix].cumsum(0)
            good=(2*m>np.maximum(ts[:,None],s[None,ix]))&old[row,:,None]&(C[h,ix]>0)
            carry+=w[h]*good
        B=2*carry>np.maximum(a,s[None,ix])
        assert np.array_equal(B[:,ix==col].ravel(),active)
        record=dict(position=u,old_size=a,scales=ts[active].tolist(),size_active=bool(active[a-1]))
        for mode,take in [('Size',active&(ts==a)),('AllScale',active)]:
            if take.any():
                ids=ix[np.all(B[take],axis=0)]
                assert col in ids
                sets[mode].append(ids);record[mode]=ids.tolist()
            else:record[mode]=None
        sets['Freeze'].append([col]);logs.append(record)
    out={}
    for name,rows in sets.items():
        extra=np.zeros((len(rows),C.shape[1]),int)
        for i,cols in enumerate(rows):extra[i,cols]=1
        out[name]=np.vstack((H,extra))
        assert (out[name][:,p].sum(1)==1).all()and(out[name].sum(0)<=1).all()
    return out,logs

def objective(C,w,p,O):
    # Blocked dot products avoid multiple dense temporary matrices for the expanded library.
    ini=j.system(C[:,p].astype(int),w,O,np.arange(len(p)))
    active=ini['active'];old=ini['live'][:,active]
    oldsize=ini['s'][active];M=int(O[0].sum());cost=[];rows=[]
    for a in range(0,C.shape[1],1200):
        D=C[:,a:a+1200].astype(np.int64);size=w@D
        v=np.rint(O.astype(float)@D).astype(int)
        r=j.radial(v,M,size[None,:])*D
        cost.append(w@r)
        shared=(old.T*w)@(r>0)
        rows.append(2*shared>np.maximum(oldsize[:,None],size[None,:]))
    g=np.concatenate(cost)*(int(w.sum())+1);g[p]+=w@C[:,p]
    return g,np.hstack(rows).astype(int)

def output(C,H,w,p,c,inv,limit,same=None):
    start=time.perf_counter();k=len(p)
    if same is None:
        sel,meta=j.solve(C,H,k,c,p,limit=limit)
    else:
        sel=same;meta=dict(status=0,gap=0,nodes=0)
    assert j.valid(C,H,k,sel)
    t=C[:,p].argmax(1);d=aligned(t,C[:,sel].argmax(1),w,k)[inv]
    meta.update(seconds=time.perf_counter()-start,rows=len(H),reused=same is not None,
                value=int(c[sel].sum()),unchanged_columns=int(np.isin(sel,p).sum()))
    return d,sel,meta
