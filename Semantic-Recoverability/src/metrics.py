import numpy as np
from scipy.optimize import linear_sum_assignment
import sys
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
from .alignment import canon, represented
ev=sys.modules[__name__]


def counts(y,d,k):
    return np.bincount(y*k+d,minlength=(k+1)*k).reshape(k+1,k)

def match(y,p,k):
    a=counts(y,p,k)[:-1]
    r,c=linear_sum_assignment(-a)
    return c, int(a[r,c].sum())

def C2(x):return int((x*(x-1)//2).sum())

def errors(T):
    a=T[:-1]
    return C2(a.sum(1))-C2(a),C2(a.sum(0))-C2(a)

def calc(y,d,k,old,rep0,good,gold,cc,new):
    T=ev.counts(y,d,k);rep=ev.represented(T).any(1)[:-1]
    valid=y<k;N=int(valid.sum());m,hits=ev.match(y,d,k)
    added=(rep&~rep0).sum();lost=(rep0&~rep).sum();keep=rep0.sum()-lost
    fixed=int(((gold==d)&~good).sum());damaged=int((good&(gold!=d)).sum())
    split,merge=ev.errors(T)
    assigned=(d==np.r_[m,k][y])
    assert hits==assigned.sum()
    return dict(N=N,acc=100*hits/N,correct=hits,delta=100*(hits-cc)/N,
        ari=adjusted_rand_score(y[valid],d[valid]),nmi=normalized_mutual_info_score(y[valid],d[valid]),
        old=int(rep0.sum()),kept=int(keep),retention=100*keep/rep0.sum(),rep=int(rep.sum()),
        added=int(added),lost=int(lost),split=split,merge=merge,fixed=fixed,damaged=damaged,rematch=hits-cc-fixed+damaged,
        gained=int((assigned&~good).sum()),hurt=int((~assigned&good).sum()),
        moved=int((old!=d).sum()),equiv=int(np.array_equal(canon(d[valid]),canon(new[valid]))),
        equal_full=int(np.array_equal(canon(d),canon(new))))
