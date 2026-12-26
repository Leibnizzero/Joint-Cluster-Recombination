import numpy as np
from scipy.optimize import linear_sum_assignment


def overlap(v,d,w,k):
    return np.bincount((v*k+d),weights=w,minlength=k*k).reshape(k,k).astype(np.int64)

def canon(d):
    _,ix,inv=np.unique(d,return_index=True,return_inverse=True)
    return np.argsort(np.argsort(ix))[inv].astype(np.int16)

def aligned(t,d,w,k):
    i,j=linear_sum_assignment(overlap(t,d,w,k),maximize=True)
    return i[np.argsort(j)][d].astype(np.int16)

def compress(v,t):
    u,ix,inv,w=np.unique(v,axis=0,return_index=True,return_inverse=True,return_counts=True)
    assert np.array_equal(t[ix][inv],t)
    return u,t[ix],w,inv

def centers(feat,d,w,k):
    mass=np.bincount(d,weights=w,minlength=k)
    if not np.all(mass):return None
    freq=np.bincount((d[:,None]*feat.shape[1]*k+feat).ravel(),
                     weights=np.repeat(w,feat.shape[1]),minlength=feat.shape[1]*k*k)
    return freq.reshape(k,-1)/mass[:,None]

def nearest(feat,c):
    # one nonzero for each input partition
    ds=(c*c).sum(1)[:,None]-2*sum(c[:,f] for f in feat.T)
    return np.round(ds,12).argmin(0)

def split_centers(feat,t,w,k):
    """Each receiving cluster split by its best single membership test."""
    out={};logs={}
    for j in range(k):
        ids=np.where(t==j)[0]
        if len(ids)<2:continue
        x=np.zeros((len(ids),feat.shape[1]*k))
        x[np.arange(len(ids))[:,None],feat[ids]]=1.
        wt=w[ids];n=wt.sum();z=x*wt[:,None];mass=z.sum(0)
        cols=np.flatnonzero((mass>0)&(mass<n))
        if not len(cols):continue
        a=mass[cols];b=n-a;yes=x[:,cols].T@z
        pos=yes/a[:,None];neg=(mass-yes)/b[:,None]
        val=(a*b/n)*((pos-neg)**2).sum(1)
        q=int(np.round(val,12).argmax())
        out[j]=(pos[q],neg[q]);logs[int(j)]=[int(cols[q]),float(val[q])]
    return out,logs

def lloyd(feat,c,w,k):
    last=None
    for r in range(1,301):
        d=nearest(feat,c)
        if last is not None and np.array_equal(last,d):return d,r,'ok'
        c=centers(feat,d,w,k)
        if c is None:return None,r,'empty'
        last=d
    return None,300,'limit'

def proposal(v,t,w,k):
    feat=v+np.arange(v.shape[1])[None,:]*k
    init=centers(feat,t,w,k)
    splits,logs=split_centers(feat,t,w,k)
    seen={canon(t).tobytes()}
    pool=[t.astype(np.int16)];actions=[(-1,-1,0)]
    meta=dict(proposed=0,empty=0,limit=0,repeated=0,axes=logs,iterations=0)
    for a in range(k):
        for j,pair in splits.items():
            if j==a:continue
            c=init.copy();c[[a,j]]=pair
            d,r,how=lloyd(feat,c,w,k)
            meta['proposed']+=1;meta['iterations']+=r
            if d is None:meta[how]+=1;continue
            key=canon(d).tobytes()
            if key in seen:meta['repeated']+=1;continue
            seen.add(key)
            pool.append(aligned(t,d,w,k))
            actions.append((a,j,r))
    meta['distinct_nontrivial']=len(pool)-1
    assert meta['proposed']==len(pool)-1+meta['repeated']+meta['empty']+meta['limit']
    return np.stack(pool),np.array(actions),meta
