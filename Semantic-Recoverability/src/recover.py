"""Offline only. The CP models take a table [true classes + background, original clusters]."""
import time
from itertools import combinations
from ortools.sat.python import cp_model
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

def compatible(T):
    l=T.sum(1)[:,None];r=T.sum(0)[None,:]
    gap=np.maximum(0,np.maximum(l//2+1-r,r//2+1-l))
    return T>gap

def represented(T):
    return set(map(int,np.where(2*T[:-1]>np.maximum(T[:-1].sum(1)[:,None],T.sum(0)))[0]))

def check(A,U,q,mode):
    assert (U>=0).all() and (U.sum(2)==A).all()
    v=U.sum(0);n=v.sum(0)
    assert n.min()>0
    ids=int((2*v>np.maximum(v.sum(1)[:,None],n)).sum())
    old=represented(A);new=represented(U.sum(1))
    i,j=linear_sum_assignment(-v)
    moved=int(A.sum()-v[i,j].sum())
    assert len(new)>=q
    if mode!='dropClass':assert old<=new
    if mode!='dropID':assert ids==len(A)-1
    return dict(cover=len(new),lost_class=sorted(old-new),lost_id=len(A)-1-ids,cost=moved,
                destinations=[list(map(int,ix))+[int(U[ix])]for ix in zip(*np.nonzero(U))if ix[1]!=ix[2]])

def replay(A,q,mode,rec):
    u=np.zeros((*A.shape,A.shape[1]),'i8')
    for i,j in zip(*np.nonzero(A)):u[i,j,j]=A[i,j]
    for i,j,c,v in rec['destinations']:
        assert j!=c and v>0
        u[i,j,c]+=v;u[i,j,j]-=v
    got=check(A,u,q,mode)
    assert got==rec
    return got

def solve(A,q,mode,sec=20,upper=None,workers=1):
    k=A.shape[1];N=int(A.sum());T=A[:-1];s=A.sum(0);r=T.sum(1)
    assert A.shape==(k+1,k) and min(r)>0 and min(s)>0 and mode in ['full','dropClass','dropID']
    old=represented(A);hold=mode!='dropClass';identity=mode!='dropID'
    if q<=len(old):
        U=np.zeros((k+1,k,k),dtype='i8')
        for j in range(k):U[:,j,j]=A[:,j]
        return dict(status='OPTIMAL',lb=0,ub=0,w=check(A,U,q,mode),seconds=0)
    start=time.perf_counter()
    prob=cp_model.CpModel()
    def v(n,low=0):return prob.new_int_var(int(low),int(n),'')
    def flag():return prob.new_bool_var('')
    p={(i,j):v(A[i,j])for i,j in zip(*np.nonzero(A))}
    a=[v(t,t//2+1 if identity else 0)for t in s]
    for j in range(k):prob.add(a[j]==sum(p.get((i,j),0) for i in range(k+1)))
    G=compatible(A)[:-1] if identity else np.ones((k,k),bool)
    z={};delta={};shared={};total=[]
    # delta: extra required members imported into a semantic destination.
    # shared: retained members simultaneously counting towards its representative.
    for i in range(k):
        for j in np.flatnonzero(G[i]):
            j=int(j);t=int(T[i,j]);m=int(r[i]);n=int(s[j]);ij=(i,j)
            lo=max(0,m//2+1-t);out=max(0,n+1-t-m)
            if upper is not None and lo+out>upper:continue
            x=z[ij]=flag()
            d=delta[ij]=v(m-t)
            prob.add(d<=(m-t)*x);prob.add(d>=lo*x)
            if identity:
                prob.add(p[i,j]==t).only_enforce_if(x)
                shared[ij]=t*x
            elif t:
                w=shared[ij]=v(t)
                prob.add(w<=t*x);prob.add(w<=p[i,j]);prob.add(w>=p[i,j]+t*(x-1))
            else:shared[ij]=0
            prob.add(shared[ij]+d>=(m//2+1)*x)
        terms=[(i,j)for j in range(k)if (i,j) in z]
        selected=sum(z[t]for t in terms)
        total.append(selected)
        prob.add(selected<=1)
        if hold and i in old:prob.add(selected==1)
        # Exclude the matched cell as a source of imported members.
        prob.add(sum(p.get((i,j),0)for j in range(k))+sum(delta[t]+int(T[t])*z[t]-shared[t]for t in terms)<=int(r[i]))
    prob.add(sum(total)==int(q))
    nnew=[]
    for j in range(k):
        terms=[(i,j)for i in range(k)if (i,j)in z]
        sel=sum(z[t]for t in terms);prob.add(sel<=1)
        n=int(s[j]);d=sum(delta[t]for t in terms);w=sum(shared[t]for t in terms)
        upper_size=2*n-1 if identity else max(N,1)
        u=v(upper_size,1);nnew.append(u)
        prob.add(u>=a[j]+d)
        prob.add(a[j]<=2*w+d-sel+n*(1-sel))
        prob.add(u<=2*(w+d)-sel+upper_size*(1-sel))
        if identity:prob.add(u<=2*a[j]-1)
        prob.add(n-a[j]>=sum(max(0,n+1-int(T[t])-int(r[t[0]]))*z[t]for t in terms))
        prob.add(u+n-2*a[j]>=sum(max(0,n+1-2*int(T[t]),int(r[t[0]])//2+1-int(T[t]))*z[t]for t in terms))
    prob.add(sum(nnew)==N)
    cost=N-sum(a)
    if upper is not None:prob.add(cost<=int(upper))
    prob.minimize(cost)
    S=cp_model.CpSolver();S.parameters.num_search_workers=workers;S.parameters.random_seed=0
    S.parameters.max_time_in_seconds=sec;S.parameters.linearization_level=2
    status=S.solve(prob)
    ret=dict(status=S.status_name(status),seconds=time.perf_counter()-start,lb=None,ub=None,w=None)
    if status==cp_model.INFEASIBLE:
        assert upper is None
        return ret
    assert status in (cp_model.UNKNOWN,cp_model.OPTIMAL,cp_model.FEASIBLE),ret
    ret['lb']=max(0,int(np.ceil(S.best_objective_bound-1e-6)))
    if status==cp_model.UNKNOWN:return ret
    U=np.zeros((k+1,k,k),'i8');rem=A.copy()
    for (i,j),x in p.items():
        val=S.value(x);U[i,j,j]=val;rem[i,j]-=val
    for (i,j),x in z.items():
        if S.value(x):
            need=S.value(delta[i,j])
            for h in np.flatnonzero(rem[i]):
                if h==j:continue
                t=min(need,rem[i,h]);U[i,h,j]+=t;rem[i,h]-=t;need-=t
            assert need==0
    free=np.array([S.value(n)for n in nnew])-U.sum((0,1))
    assert free.min()>=0
    for i,j in zip(*np.nonzero(rem)):
        for c in np.flatnonzero(free):
            a0=min(rem[i,j],free[c]);rem[i,j]-=a0;U[i,j,c]+=a0;free[c]-=a0
            if not rem[i,j]:break
    w=check(A,U,q,mode)
    assert ret['lb']<=w['cost']<=round(S.objective_value)
    ret.update(ub=w['cost'],w=w)
    if ret['ub']==ret['lb']:ret['status']='OPTIMAL'
    if status==cp_model.OPTIMAL:assert ret['lb']==ret['ub']
    replay(A,q,mode,w)
    return ret

def restore(A,mode,rec):
    # Reconstruct from integers only. A no-ID lower relaxation may leave an
    # unmatched column empty. Never treat that as a feasible upper certificate.
    k=A.shape[1];e=np.asarray(rec['e']);h=np.asarray(rec['h'])
    mat=dict(rec['match']);r=A[:-1].sum(1);s=A.sum(0);a=s-e;ident=mode!='dropID'
    hard=A.copy();b=np.zeros(k,'i8')
    for i,j in mat.items():
        hard[i,j]=0;b[i]=h[i]+A[i,j]
        assert b[i]*2>r[i] and a[j]>=A[i,j]
    net=np.zeros((2*k+2,2*k+2),'i8')
    net[0,1:k+1]=h;net[1:k+1,k+1:-1]=hard[:-1];net[k+1:-1,-1]=e
    z=maximum_flow(csr_matrix(net),0,2*k+1)
    assert z.flow_value==h.sum()
    incoming=z.flow.toarray()[1:k+1,k+1:-1]
    x=np.zeros((*A.shape,k),'i8');rem=A.copy();can=A.sum()*np.ones(k,'i8') if not ident else 2*a-1
    for i,j in mat.items():
        x[i,:,j]=incoming[i];rem[i]-=incoming[i];can[j]=min(can[j],2*b[i]-1)
        x[i,j,j]=rem[i,j];rem[i,j]=0
    for j in range(k):
        need=a[j]-x[:,j,j].sum()
        for i in np.flatnonzero(rem[:,j]):
            n=min(rem[i,j],need);x[i,j,j]+=n;rem[i,j]-=n;need-=n
        assert need==0
    free=can-x.sum((0,1));assert min(free)>=0 and free.sum()>=rem.sum()
    empty=np.flatnonzero(x.sum((0,1))==0)
    if len(empty)>rem.sum():return None
    for j in empty:
        i,l=np.argwhere(rem>0)[0];x[i,l,j]+=1;rem[i,l]-=1;free[j]-=1
    for i,j in np.argwhere(rem>0):
        for c in np.flatnonzero(free):
            n=min(rem[i,j],free[c]);x[i,j,c]+=n;free[c]-=n;rem[i,j]-=n
            if not rem[i,j]:break
    return x

def edge(A,mode,sec,cuts=(),low=0,high=None,cap=None,must=None,single=False,workers=1):
    T=A[:-1];s=A.sum(0);r=T.sum(1);k=len(s);N=int(A.sum())
    start=time.perf_counter();B=N//20 if cap is None else cap
    M=cp_model.CpModel()
    def var(n):return M.new_int_var(0,int(n),'')
    def flag():return M.new_bool_var('')
    old=represented(A)
    z={};d={};y={};u={};e=[var((v-1)//2)for v in s];h=[var(v)for v in r]
    g=[var(t-1)for t in s]
    for i,j in zip(*np.nonzero(compatible(A)[:-1])):
        i=int(i);j=int(j);ij=i,j
        t=int(T[ij]);n=int(s[j]);R=int(r[i])
        a=max(0,R//2+1-t,n//2+2-2*t);b=min(n-1,R-t)
        z[ij]=x=flag();d[ij]=v=var(b)
        M.add(v<=b*x);M.add(v>=a*x)
        if mode=='positive'and a==0 and b:
            y[ij]=flag();M.add(v>=y[ij]);M.add(v<=b*y[ij]);M.add(y[ij]<=x)
        elif mode=='positive'and not b:y[ij]=0
        else:y[ij]=x
        M.add(g[j]-e[j]<=2*v+2*t-n-1).only_enforce_if(x)
    for i in range(k):
        row=sum(f for(l,j),f in z.items()if l==i)
        M.add(row<=1)
        if mode!='dropClass' and i in old:M.add(row==1)
        M.add(sum(f for(l,j),f in d.items()if l==i)==h[i])
        if mode in ['full','dropClass']:
            for j in np.flatnonzero(T[i]):
                j=int(j);t=int(T[i,j])
                w=u[i,j]=var(t);M.add(w<=t*(row-z.get((i,j),0)))
            M.add(sum(f for(l,j),f in u.items()if l==i)==h[i])
    total=sum(z.values())
    M.add(total>=low)
    if high!=None:M.add(total<=int(high))
    if must!=None:M.add(total==int(must))
    for j in range(k):
        col=[i for (i,c)in z if c==j];n=int(s[j])
        M.add(sum(z[i,j]for i in col)<=1)
        M.add(g[j]+e[j]<=n-1);M.add(g[j]<=sum(e)-e[j])
        dj=sum(d[i,j]for i in col)
        M.add(g[j]>=dj)
        M.add(e[j]>=sum(max(0,n+1-int(T[i,j])-int(r[i]))*z[i,j]for i in col))
        M.add(e[j]<=n-sum(int(T[i,j])*z[i,j]for i in col))
        M.add(e[j]+dj>=sum(max(0,int(r[i])//2+1-int(T[i,j]),n+1-2*int(T[i,j]))*z[i,j]for i in col))
        M.add(g[j]-e[j]<=n-1+2*dj-sum(2*(n-int(T[i,j]))*z[i,j]for i in col))
        if u:M.add(sum(w for(i,c),w in u.items()if c==j)<=e[j])
    M.add(sum(g)==sum(e));M.add(sum(e)<=B)
    if not u:
        for S in [(i,)for i in range(k)]+sorted(cuts)+([None]if mode in ['positive','all'] else []):
            avail=[]
            for j in range(k):
                v0=int(sum(T[i,j] for i in S)) if S!=None else int(s[j])
                if not v0:continue
                w=var(min(v0,(s[j]-1)//2));M.add(w<=e[j])
                if S==None:M.add(w<=sum(int(T[i,j])*v for(i,c),v in y.items()if c!=j and T[i,j]))
                else:M.add(w<=v0-sum(int(T[i,j])*z.get((i,j),0)for i in S))
                avail.append(w)
            M.add(sum(avail)>=(sum(h) if S==None else sum(h[i]for i in S)))
    if must==None:M.maximize(total)
    elif not single:M.minimize(sum(e))
    solver=cp_model.CpSolver()
    solver.parameters.max_time_in_seconds=sec;solver.parameters.num_search_workers=workers;solver.parameters.random_seed=0
    solver.parameters.linearization_level=2
    ret=solver.solve(M);t=dict(mode=mode,sec=time.perf_counter()-start,status=solver.status_name(ret),lower=low,upper=high,B=B)
    if must==None and ret in [cp_model.OPTIMAL,cp_model.FEASIBLE]:
        t['upper']=int(round(solver.best_objective_bound))
    if must!=None and not single and ret in [cp_model.OPTIMAL,cp_model.FEASIBLE]:
        t['cost_lb']=round(solver.best_objective_bound)
    if ret not in [cp_model.OPTIMAL,cp_model.FEASIBLE]:return t
    mat={i:j for (i,j),v in z.items()if solver.value(v)}
    E=np.array([solver.value(a)for a in e]);H=np.array([solver.value(a)for a in h])
    P=T.copy()
    for i,j in mat.items():P[i,j]=0
    v=solver.value(total);assert v==len(mat)
    G=np.array([solver.value(a)for a in g])
    aux=dict(e=E,h=H,g=G,match=sorted(mat.items()))
    t.update(n=v,cost=int(E.sum()),aux=aux)
    assert G.sum()==E.sum()<=B and np.all(2*(s-E)>np.maximum(s,s-E+G))
    assert all(2*(T[i,j]+H[i])>max(r[i],s[j]-E[j]+G[j])and H[i]<=G[j]for i,j in mat.items())
    if u:
        U=restore(A,mode,aux);w=check(A,U,v,mode)
        assert w['cost']<=B
        t.update(w=w,lower=w['cover'])
    else:
        bad=[(int(i),int(j))for i,j in combinations(np.flatnonzero(H),2)if H[i]+H[j]>np.minimum(E,P[i]+P[j]).sum()]
        assert not set(cuts).intersection(bad)
        if mode in ['positive','all']:
            active=[i for i in mat if mode=='all' or H[i]]
            assert H.sum()<=np.minimum(E,P[active].sum(0)).sum()
        t.update(bad=bad)
        if not bad:t['lower']=v
    return t
