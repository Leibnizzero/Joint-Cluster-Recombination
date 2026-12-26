import time
import numpy as np
from . import alignment as inf, centers as ct, exchange as ex, joint as j
from . import prefix as pr, geometry as geo, exact


def run(x,ids,D,arm,s,k,seeds):
    start=time.perf_counter();n=len(x)
    p=D[arm,s];V=np.column_stack([p]+[inf.aligned(p,D[arm,u],k)for u in seeds if s!=u])
    X=np.eye(k)[V].reshape(n,-1)
    ini=ct.warm(X,p,k)
    b,ls=ct.relocate(X,ini,s);old=inf.aligned(p,b[2],k)
    d={};logs={};selections={}
    def add(name,z,meta,sel=None):
        assert z.shape==(n,) and np.array_equal(np.unique(z),np.arange(k)),name
        a=inf.aligned(old,z.astype(int),k)
        d[name]=(a if (old==a).sum()>(old==z).sum()else z).astype('i2')
        logs[name]=meta
        if sel is not None:
            assert np.array_equal(inf.canon(z),inf.canon(C[:,sel].argmax(1)[inv]))
            selections['sel_'+name]=sel
    add('P',p,dict(seconds=0))
    add('KMU',old,dict(seconds=time.perf_counter()-start,**ls))
    v,t,w,inv=ex.compress(V,old);pool,_,info=ex.proposal(v,t,w,k)
    pool=pool.astype(np.int64)
    sums,O=j.parts(x,inv,w,k);C,prev,border,tags=j.library(w,v,pool,sums,k)
    base=prev[0];S=j.system(C,w,O,base);H=S['H']
    c=j.costs(C,w,S,sums,base)['Joint']
    sums2,ranks=pr.ranking(x,inv,w);M=int(O[0].sum())
    assert np.array_equal(sums2,sums) and np.array_equal(np.stack([np.bincount(z[:M],minlength=len(w))for z in ranks]),O)
    G,blind=pr.build_rows(C,w,base,ranks,M,H)
    del ranks
    check,B=pr.objective(C,w,base,O)
    assert np.array_equal(c,check) and np.array_equal(H,B)
    h=G['AllScale'];guard=exact.guards(C,w,base,h)['Overlap']
    costs=exact.scores(C,w,base,O,S,sums,np.eye(k)[v].reshape(len(w),-1),k)
    assert np.array_equal(costs['Edit'],c)
    setup=time.perf_counter()-start
    def opt(name,B,cost,same=None):
        z,sel,log=pr.output(C,B,w,base,cost,inv,15,same=same)
        add(name,z,log,sel)
        return sel
    a=opt('Joint',H,c)
    for m in ('Size','AllScale'):
        opt(m,G[m],c,a if logs['Joint']['status']==0 and np.array_equal(H,G[m])else None)
    opt('Radius',H[:0],c)
    opt('Overlap',guard,c)
    opt('BalanceG',h,costs['BalanceG'])
    opt('CountG',h,costs['CountG'])
    tic=time.perf_counter()
    pick,lg=exact.local(C,h,k,c,base,3)
    assert j.valid(C,h,k,pick)
    add('Move3',C[:,pick].argmax(1)[inv],dict(seconds=time.perf_counter()-tic,value=int(c[pick].sum()),**lg),pick)
    gd,gl=geo.benchmark(sums/w[:,None],w,inv,t,k,s,x)
    for name,z in gd.items():add(name,z,gl[name])
    meta=dict(arm=arm,seed=s,k=k,n=n,cells=len(w),columns=len(c),fixed_rows=len(H),blind=len(blind),size_rows=len(G['Size']),all_rows=len(h),excluded=int(guard.sum()-h.sum()),setup_incl_KMU=setup,wall=time.perf_counter()-start,meta=logs)
    return dict(ids=ids,**d,**selections,C=C.astype('u1'),w=w,inv=inv,base=base,H=h.astype('u1'),cost=c),meta
