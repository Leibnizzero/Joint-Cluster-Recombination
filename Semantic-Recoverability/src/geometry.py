import time
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans


def means(X,w,d,k,spherical=False):
    t=csr_matrix((w,(d,np.arange(len(d)))),shape=(k,len(d)))
    c=t@X
    n=np.asarray(t.sum(1)).ravel()
    if n.min()==0:return None
    r=np.linalg.norm(c,axis=1) if spherical else n
    if r.min()<=0:return None
    return c/r[:,None]

def dist(X,c):
    return np.maximum(0.,np.einsum('ij,ij->i',X,X)[:,None]-2*(X@c.T)+np.einsum('ij,ij->i',c,c))

def loss(X,w,d,c):
    a=X-c[d]
    return float(w@np.einsum('ij,ij->i',a,a))

def iterate(X,w,c,sph=False,steps=300):
    last=None
    for i in range(steps):
        d=np.argmin(dist(X,c),axis=1)
        if last is not None and np.array_equal(last,d):break
        c=means(X,w,d,len(c),sph)
        if c is None:return None
        last=d
    return d,c,loss(X,w,d,c)

def start(X,w,d,k,sph=False):
    c=means(X,w,d,k,sph)
    out=iterate(X,w,c,sph)
    return out if out is not None else (d,c,loss(X,w,d,c))

def two(X,w,rng):
    # One weighted k-means++ draw, then 2-means Lloyd. Difference within cells is constant.
    i=rng.choice(len(w),p=w/w.sum())
    v=w*np.einsum('ij,ij->i',X-X[i],X-X[i])
    if v.sum()<1e-14:return None
    return iterate(X,w,X[[i,rng.choice(len(w),p=v/v.sum())]])

def move(X,w,initial,seed,how):
    # 1 try and up to 5 retries per incumbent. Best-so-far monotone.
    rng=np.random.default_rng(seed)
    d,c,L=initial
    k=len(c);failed=steps=accepted=0
    while failed<=5 and steps<300:
        D=dist(X,c);n=np.bincount(d,weights=w,minlength=k)
        err=np.bincount(d,weights=w*D[np.arange(len(X)),d],minlength=k)
        cc=c.copy()
        if how=='KMU':
            u=np.partition(D,1,axis=1)[:,:2]
            utility=np.bincount(d,weights=w*(u[:,1]-u[:,0]),minlength=k)
            a=int(utility.argmin());b=int(err.argmax())
            if a==b or err[b]<1e-12:break
            noise=rng.standard_normal(c.shape[1])
            offset=noise*(.01*np.sqrt(err[b]/n[b])/np.linalg.norm(noise))
            cc[a],cc[b]=c[b]+offset,c[b]-offset
        else:
            cost=dist(c,c)/(1/n[:,None]+1/n[None,:])
            cost[np.tril_indices(k)]=np.inf
            a,b=np.unravel_index(np.argmin(cost),cost.shape)
            err[[a,b]]=-1
            r=err.argmax()
            if err[r]<1e-12:break
            part=two(X[d==r],w[d==r],rng)
            if part is None:break
            cc[a]=(n[a]*c[a]+n[b]*c[b])/(n[a]+n[b]);cc[[b,r]]=part[1]
        trial=iterate(X,w,cc)
        steps+=1
        if trial is not None and trial[2]<L-1e-10:
            d,c,L=trial;failed=0;accepted+=1
        else:failed+=1
    return d,dict(attempts=steps,accepted=accepted,end_sse=L,initial_sse=initial[2],limit=int(steps==300))

def msc(X,w,initial,seed):
    # Pair neighborhoods (Nielsen & Nock style): all unordered pairs, up to five sweeps.
    rng=np.random.default_rng(seed)
    d,c,L=initial;d=d.copy();c=c.copy();k=len(c)
    pairs=np.array(np.triu_indices(k,1)).T
    D=w*np.einsum('ij,ij->i',X-c[d],X-c[d])
    accepted=tried=0
    for sweep in range(5):
        before=accepted
        for a,b in rng.permutation(pairs):
            sub=(d==a)|(d==b)
            if sub.sum()<=2:continue
            trial=two(X[sub],w[sub],rng);tried+=1
            if trial is None or trial[2]>=D[sub].sum()-1e-10:continue
            lab,cc,_=trial
            d[sub]=np.where(lab==0,a,b);c[[a,b]]=cc
            q=X[sub]-cc[lab];D[sub]=w[sub]*np.einsum('ij,ij->i',q,q)
            accepted+=1
        if before==accepted:break
    assert np.isclose(loss(X,w,d,c),D.sum()) and D.sum()<=L+1e-9
    return d,dict(attempts=tried,accepted=accepted,initial_sse=L,end_sse=float(D.sum()),sweeps=sweep+1,limit=int(before!=accepted))

def benchmark(X,w,inv,t,k,seed,x):
    w=w.astype(float)
    ini=t[inv];ones=np.ones(len(x))
    out={};meta={}
    for tag,W,Z,p in [('Cell',w,X,t),('Image',ones,x,ini)]:
        for sph in (False,True):
            s=time.perf_counter()
            init=start(Z,W,p,k,sph)
            elapsed=time.perf_counter()-s
            m=tag+('Sphere' if sph else 'Lloyd')
            out[m]=init[0] if tag=='Image' else init[0][inv]
            meta[m]=dict(seconds=elapsed,criterion=init[2])
            if not sph and tag=='Cell':
                for v in ['KMU','WardSplit','MSC']:
                    s=time.perf_counter()
                    y,log=msc(Z,W,init,seed) if v=='MSC' else move(Z,W,init,seed,v)
                    out[tag+v]=y[inv]
                    meta[tag+v]=dict(seconds=elapsed+time.perf_counter()-s,**log)
    return out,meta
