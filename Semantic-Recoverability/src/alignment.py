import numpy as np
from scipy.optimize import linear_sum_assignment


def table(p,v,k):
    return np.bincount(p*k+v,minlength=k*k).reshape(k,k)

def represented(t):
    return 2*t>np.maximum(t.sum(0)[None,:],t.sum(1)[:,None])

def canon(a):
    _,ix,inv=np.unique(a,return_index=True,return_inverse=True)
    return np.argsort(np.argsort(ix))[inv].astype(np.int64)

def aligned(p,v,k):
    t=table(p,v,k)
    a,b=linear_sum_assignment(-t)
    return np.argsort(b)[v] if np.array_equal(a,np.arange(k)) else a[np.argsort(b)][v]
