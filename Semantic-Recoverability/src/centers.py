import numpy as np
from sklearn.cluster import KMeans


def fit(X,c):
    f=KMeans(n_clusters=len(c),init=c.copy(),n_init=1,max_iter=300,algorithm='lloyd',tol=1e-4,random_state=0).fit(X)
    return f.cluster_centers_,f.inertia_,f.labels_.astype(int)

def stats(X,c):
    return np.maximum(0,(X*X).sum(1)[:,None]-2*X@c.T+(c*c).sum(1))

def warm(X,p,k):
    return fit(X,(np.eye(k)[p].T@X)/np.bincount(p)[:,None])

def relocate(X,start,seed):
    rng=np.random.RandomState(seed)
    c,loss,z=start;fails=attempts=0;k=len(c)
    while fails<=5:
        dist=stats(X,c);first=dist.argmin(1)
        v=np.partition(dist,1,axis=1)[:,:2]
        err=np.bincount(first,weights=v[:,0],minlength=k)
        utility=np.bincount(first,weights=v[:,1]-v[:,0],minlength=k)
        a=utility.argmin();b=err.argmax()
        if a==b or len(set(first))<k or err[b]==0:break
        noise=rng.normal(size=X.shape[1]);rng.rand()
        noise*=.01*np.sqrt(err[b]/(first==b).sum())/np.linalg.norm(noise)
        cc=c.copy();cc[a]=c[b]+noise;cc[b]-=noise
        trial=fit(X,cc);attempts+=1
        if len(set(trial[2]))!=k:return (c,loss,z),dict(attempts=attempts,stop='empty')
        if trial[1]<loss:c,loss,z=trial;fails=0
        else:fails+=1
        assert attempts<1000
    return (c,loss,z),dict(attempts=attempts,stop='failures' if fails>5 else 'same_or_degenerate')
