import numpy as np
import itertools
from functools import lru_cache


def local(C,H,k,c,p,depth):
    # Each cluster is represented by the cells AND the protection rows it covers.
    # In a feasible partition each row occurs once, so local union mask must be conserved.
    mat=np.vstack((C,H))
    order=np.argsort(mat.sum(1),kind='stable')
    mask=[int.from_bytes(b.tobytes(),'little') for b in np.packbits(mat[order].T.astype(np.uint8),axis=1,bitorder='little')]
    by={b:i for i,b in enumerate(mask)}
    assert len(by)==len(mask)
    row=[[int(u)for u in np.flatnonzero(line)]for line in mat[order]]
    @lru_cache(maxsize=200000)
    def best(b,r):
        if r==1:
            if b in by:return c[by[b]],(by[b],)
            return -np.inf,()
        if not b:return -np.inf,()
        score=-np.inf;sel=()
        for j in row[(b&-b).bit_length()-1]:
            M=mask[j]
            if M&b!=M:continue
            val,ids=best(b^M,r-1)
            if val+c[j]>score:score=val+c[j];sel=(j,)+ids
        return score,sel
    sel=list(p);steps=0
    while steps<100:
        best_gain=0;record=None
        # triples include all pair moves by leaving one cluster unchanged
        for ids in itertools.combinations(sel,depth):
            if depth==2:a,b=ids;u=mask[a]|mask[b];cur=c[a]+c[b]
            else:a,b,z=ids;u=mask[a]|mask[b]|mask[z];cur=c[a]+c[b]+c[z]
            val,q=best(u,depth)
            if val-cur>best_gain:best_gain=val-cur;record=ids,q
        if not record:break
        ids,q=record
        sel=sorted((set(sel)-set(ids))|set(q));steps+=1
    assert len(sel)==k and np.all(mat[:,sel].sum(1)==1)
    best.cache_clear()
    return np.asarray(sel),dict(steps=steps,limit=int(steps==100))

def scores(C,w,p,O,S,sums,V,k):
    a=S['votes'];m=O[0].sum();s=w@C;N=w.sum()
    same=np.zeros(len(s),np.int64);same[p]=s[p]
    def integer(u):return u*(N+1)+same
    def flo(u):return integer(np.rint(u*1e5))
    def wsum(x):return w@x
    R=(V*w[:,None]).T@C
    pair=2*(R*(R-1)).sum(0)//2-5*s*(s-1)//2
    return dict(SSEg=flo((np.sum((C.T@sums)**2,1)/s)),
            VoteSSEg=flo((R*R).sum(0)/s),BinderG=integer(pair),
            BalanceG=integer(-np.abs(k*s-N)),CountG=integer(wsum(S['live'])),
            DiceG=flo(wsum(2*a/(m+s))),JaccardG=flo(wsum(a/(m+s-a))),
            AssocG=flo(wsum(a)/s),
            SymMarginG=integer(wsum(np.maximum(2*a-np.maximum(m,s),0))),
            ReplaceG=integer(wsum(np.maximum(a-np.maximum(m,s)//2,0))),
            Edit=integer(wsum(S['r'])))

def guards(C,w,p,H):
    s=w@C
    common=(C[:,p]*w[:,None]).T@C
    simple=(2*common>np.maximum(s[p,None],s[None,:])).astype(int)
    active=np.flatnonzero(H[:,p].sum(0)>0)
    keep=simple[active]
    same=np.eye(len(s),dtype=np.uint8)[p[active]]
    assert np.all(H<=simple[H[:,p].argmax(1)]) if len(H) else True
    return dict(Overlap=keep,OverlapAll=simple,Lock=same)
