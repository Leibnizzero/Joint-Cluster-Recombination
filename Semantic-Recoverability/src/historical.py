"""CIFAR and CUB historical curve solver, adapted imports only."""
import time,math,psutil
from .proofs import check_witness
from itertools import combinations
from .io_utils import ROOT,read,save,sha,Path
from ortools.sat.python import cp_model
PLAN=read(ROOT/'configs/historical.json')
def require(ok,why):
    if not ok:raise ValueError(str(why))

"""Diagnostic only, row classes and protected column groups. All indices zero-based."""
import numpy as np
from scipy.sparse.csgraph import maximum_flow
from scipy.optimize import linear_sum_assignment, milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
def compatible(T):
    l=T.sum(1)[:,None];r=T.sum(0)[None,:]
    gap=np.maximum(0,np.maximum(l//2+1-r,r//2+1-l))
    return T>gap

def tab(a,b,k):
    return np.bincount(a.astype('i8')*k+b,minlength=k*k).reshape(k,k)

def match(G):
    if not G.size:return 0
    return int(G[linear_sum_assignment(1-G)].sum())

def hits(U):
    v=U.sum(1);a=v[:-1];return int((2*a>np.maximum(a.sum(1)[:,None],v.sum(0)[None,:])).sum())

def verify_flow(A,U):
    assert np.array_equal(U.sum(2),A) and U.min()>=0
    q=U.sum(0)
    assert np.all(2*q.diagonal()>np.maximum(q.sum(0),q.sum(1)))

def construct(A,pair,a,b):
    # Build integral reserves from the aggregate solution, even for fractional LP routes.
    k=A.shape[1];n=A.sum()
    U=np.zeros((k+1,k,k),'i8');pool=A.copy()
    left=a.copy();right=b.copy()
    for i,j in pair.items():
        U[i,j,j]=A[i,j];pool[i,j]=0;left[j]-=A[i,j];right[i]-=A[i,j]
    i0,j0=np.nonzero(pool);h=len(i0);sink=h+2*k+1
    G=np.zeros((sink+1,sink+1),'i8')
    for v,(i,j) in enumerate(zip(i0,j0),1):
        G[0,v]=pool[i,j];G[v,h+1+j]=pool[i,j]
        if i in pair:G[v,h+1+k+i]=pool[i,j]
    G[h+1:sink,sink]=np.r_[left,right]
    assert G.min()==0
    flow=maximum_flow(coo_matrix(G).tocsr(),0,sink)
    assert flow.flow_value==sum(left)+sum(right)
    F=flow.flow.toarray()
    for v,(i,j) in enumerate(zip(i0,j0),1):
        U[i,j,j]+=F[v,h+1+j]
        if i in pair:U[i,j,pair[i]]+=F[v,h+1+k+i]
    cap=2*a-1
    for i,j in pair.items():cap[j]=min(cap[j],2*b[i]-1)
    free=cap-U.sum((0,1))
    assert min(free)>=0 and cap.sum()>=n
    for i,j in zip(*np.nonzero(A-U.sum(2))):
        l=A[i,j]-U[i,j].sum()
        for g in np.flatnonzero(free):
            take=min(l,free[g]);U[i,j,g]+=take;free[g]-=take;l-=take
            if not l:break
    verify_flow(A,U)
    return U

def compact(A,hold=True,budget=4,mode='maximum'):
    assert mode in ('maximum','minimum')
    least=mode=='minimum'
    k=A.shape[1];r=A[:-1].sum(1);s=A.sum(0);N=A.sum()
    assert (r>0).all()and(s>0).all()
    hit=(2*A[:-1]>np.maximum(r[:,None],s[None,:]))
    start=int(hit.sum())
    G=A[:-1]>np.maximum(s[None,:]//2+1-r[:,None],r[:,None]//2+1-s[None,:]).clip(0)
    upper=match(G)
    I=[];J=[];V=[];L=[];H=[];C=[];D=[];B=[]
    def var(bound,integer=False,c=0):
        C.append(c);D.append(int(integer));B.append(int(bound));return len(C)-1
    def add(terms,l=0,h=np.inf):
        for u,c in terms:
            if c!=0:I.append(len(L));J.append(u);V.append(c)
        L.append(l);H.append(h)
    a=[var(v,True,-1 if least else 0)for v in s];b=[var(v,True)for v in r];size=[var(2*v-1)for v in s]
    parts={(i,j):var(1,True,0 if least else -1)for i,j in zip(*np.nonzero(G))}
    P=[[]for _ in s];Q=[[]for _ in r]
    for i,j in zip(*np.nonzero(A)):
        d=A[i,j];p=var(d);P[j].append((p,1))
        if i==k:continue
        q=var(d);Q[i].append((q,1))
        if (i,j)in parts:
            z=parts[i,j]
            add([(p,1),(q,1),(z,-d)],-np.inf,d)
            add([(p,1),(z,-d)]);add([(q,1),(z,-d)])
            add([(size[j],1),(b[i],-2),(z,2*s[j])],-np.inf,2*s[j]-1)
            add([(size[j],1),(a[j],-1),(b[i],-1),(z,d-r[i])],-r[i])
        else:add([(p,1),(q,1)],0,d)
    for j in range(k):
        add([(a[j],-1)]+P[j],0,0);add([(a[j],1)],s[j]//2+1)
        add([(size[j],1),(a[j],-1)])
        add([(a[j],2),(size[j],-1)],1)
        add([(t,1) for (h,v),t in parts.items() if j==v],0,1)
    add([(u,1)for u in size],N,N)
    for i in range(k):
        S=[t for (h,v),t in parts.items() if i==h]
        add([(b[i],-1)]+Q[i],0,0)
        add([(u,1)for u in S],int(hold and hit[i].any()),1)
        add([(b[i],1)]+[(u,-(r[i]//2+1))for u in S])
        add([(b[i],-1)]+[(u,r[i])for u in S])
    add([(t,1)for t in parts.values()],start+1,upper)
    record=dict(lb=start,ub=upper,nvars=len(C),integral=sum(D),status='graph')
    if start==upper:return dict(record,original=start,local=upper,minimum=None),{}
    T=coo_matrix((V,(I,J)),shape=(len(L),len(C))).tocsc()
    sol=milp(C,integrality=D,bounds=Bounds(0,B),constraints=LinearConstraint(T,L,H),
             options=dict(time_limit=budget,node_limit=1000*budget,mip_rel_gap=0.,presolve=False))
    record.update(status='solver'+str(sol.status))
    witness={}
    record.update(original=start,local=upper,minimum=None)
    assert sol.status in [0,1,2],sol.message
    if sol.x is not None:
        v=np.rint(sol.x).astype('i8')
        pair={int(i):int(j)for (i,j),u in parts.items()if v[u]}
        U=construct(A,pair,v[a],v[b])
        y=U.sum(1)
        verified=(2*y[:-1]>np.maximum(r[:,None],y.sum(0)[None,:]))
        assert all(verified[i,j] for i,j in pair.items())
        assert not hold or (verified.any(1)[hit.any(1)]).all()
        assert start<hits(U)<=upper
        record.update(lb=hits(U))
        moved=int(N-U.sum(0).trace())
        if least and sol.status==0: assert moved==int(N-v[a].sum())
        record.update(moved=moved)
        if least and sol.status==0:record.update(minimum=moved)
        witness=dict(match=[[i,j]for i,j in pair.items()],res_a=v[a].tolist(),res_b=v[b].tolist())
    if sol.status==2 or (sol.status==0 and not least):record.update(ub=record['lb'])
    if sol.status==0:assert sol.x is not None
    return record,witness



def singleton(A,q,budget=4):
    T=A[:-1];k=len(T);N=int(A.sum());s=A.sum(0).tolist();r=T.sum(1).tolist()
    old=(2*T>np.maximum(s,np.array(r)[:,None])).any(1)
    G=compatible(A)[:-1]
    prob=cp_model.CpModel()
    v=lambda b:prob.new_int_var(0,int(b),'')
    z={(i,j):prob.new_bool_var('')for i in range(k)for j in range(k)if G[i,j]}
    a=[prob.new_int_var(t//2+1,t,'')for t in s]
    L=[v(2*t-1)for t in s]
    b=[v(t)for t in r]
    prob.add(sum(L)==N)
    prob.add(sum(z.values())==int(q))
    for i in range(k):
        row=sum(t for (row,col),t in z.items()if row==i)
        prob.add(row<=1)
        if old[i]:prob.add(row==1)
        prob.add(b[i]>=(r[i]//2+1)*row)
        prob.add(b[i]<=r[i]*row)
        # No coordination among rows. Each can draw up to the whole outgoing column supply on its own.
        received=[]
        for j in range(k):
            cap=int(T[i,j])
            if not cap:continue
            t=v(cap);prob.add(t<=s[j]-a[j])
            if (i,j) in z:prob.add(t==0).only_enforce_if(z[i,j])
            received.append(t)
        own=sum(int(T[i,col])*t for (r0,col),t in z.items() if r0==i)
        prob.add(b[i]<=sum(received)+own)
    for j in range(k):
        prob.add(L[j]>=a[j]);prob.add(L[j]<2*a[j])
        prob.add(sum(t for (row,col),t in z.items()if col==j)<=1)
        prob.add(s[j]+L[j]-2*a[j]<=N-sum(a))
        inc=[];diff=[];depart=[]
        for (i,col),flag in z.items():
            if col!=j:continue
            t=int(T[i,j])

            prob.add(a[j]>=t).only_enforce_if(flag)
            prob.add(b[i]>=t).only_enforce_if(flag)
            prob.add(L[j]>=a[j]+b[i]-t).only_enforce_if(flag)
            prob.add(L[j]<2*b[i]).only_enforce_if(flag)
            lower=max(0,r[i]//2+1-t)
            inc.append(lower*flag);diff.append(max(lower,s[j]-2*t+1)*flag);depart.append(max(0,s[j]+1-t-r[i])*flag)
        prob.add(L[j]-a[j]>=sum(inc));prob.add(s[j]+L[j]-2*a[j]>=sum(diff));prob.add(s[j]-a[j]>=sum(depart))
    prob.minimize(N-sum(a))
    solve=cp_model.CpSolver();solve.parameters.num_search_workers=1
    solve.parameters.max_time_in_seconds=budget;solve.parameters.random_seed=0
    stat=solve.solve(prob)
    if stat==cp_model.INFEASIBLE:return None,'infeasible',None
    if stat not in (cp_model.OPTIMAL,cp_model.FEASIBLE):return None,'unknown',None
    proof=dict(match=[[i,j]for (i,j),t in z.items()if solve.value(t)],res_a=[solve.value(t)for t in a],res_b=[solve.value(t)for t in b])
    cost=int(round(solve.objective_value));lb=int(round(solve.best_objective_bound))
    return (cost if stat==cp_model.OPTIMAL else None),[lb,cost],proof

def two(A,q,cuts,budget=4):
    T=A[:-1];k=len(T);N=int(A.sum());s=A.sum(0).tolist();r=T.sum(1).tolist()
    old=(2*T>np.maximum(s,np.array(r)[:,None])).any(1)
    G=compatible(A)[:-1]
    prob=cp_model.CpModel()
    v=lambda b:prob.new_int_var(0,int(b),'')
    z={(i,j):prob.new_bool_var('')for i in range(k)for j in range(k)if G[i,j]}
    a=[prob.new_int_var(t//2+1,t,'')for t in s]
    L=[v(2*t-1)for t in s]
    b=[v(t)for t in r]
    prob.add(sum(L)==N)
    prob.add(sum(z.values())==int(q))
    for i in range(k):
        row=sum(t for (row,col),t in z.items()if row==i)
        prob.add(row<=1)
        if old[i]:prob.add(row==1)
        prob.add(b[i]>=(r[i]//2+1)*row)
        prob.add(b[i]<=r[i]*row)
        # No coordination among rows. Each can draw up to the whole outgoing column supply on its own.
        received=[]
        for j in range(k):
            cap=int(T[i,j])
            if not cap:continue
            t=v(cap);prob.add(t<=s[j]-a[j])
            if (i,j) in z:prob.add(t==0).only_enforce_if(z[i,j])
            received.append(t)
        own=sum(int(T[i,col])*t for (r0,col),t in z.items() if r0==i)
        prob.add(b[i]<=sum(received)+own)
    for j in range(k):
        prob.add(L[j]>=a[j]);prob.add(L[j]<2*a[j])
        prob.add(sum(t for (row,col),t in z.items()if col==j)<=1)
        prob.add(s[j]+L[j]-2*a[j]<=N-sum(a))
        inc=[];diff=[];depart=[]
        for (i,col),flag in z.items():
            if col!=j:continue
            t=int(T[i,j])

            prob.add(a[j]>=t).only_enforce_if(flag)
            prob.add(b[i]>=t).only_enforce_if(flag)
            prob.add(L[j]>=a[j]+b[i]-t).only_enforce_if(flag)
            prob.add(L[j]<2*b[i]).only_enforce_if(flag)
            lower=max(0,r[i]//2+1-t)
            inc.append(lower*flag);diff.append(max(lower,s[j]-2*t+1)*flag);depart.append(max(0,s[j]+1-t-r[i])*flag)
        prob.add(L[j]-a[j]>=sum(inc));prob.add(s[j]+L[j]-2*a[j]>=sum(diff));prob.add(s[j]-a[j]>=sum(depart))
    for i,l in cuts:
        inc=[]
        for j in range(k):
            cap=int(T[i,j]+T[l,j])
            if cap==0:continue
            d=v(cap)
            own=sum(int(T[r,j])*z.get((r,j),0)for r in [i,l])
            prob.add(d<=s[j]-a[j]);prob.add(d<=cap-own)
            inc.append(d)
        own=sum(int(T[r,j])*f for (r,j),f in z.items() if r in (i,l))
        prob.add(b[i]+b[l]<=sum(inc)+own)
    prob.minimize(N-sum(a))
    solve=cp_model.CpSolver();solve.parameters.num_search_workers=1
    solve.parameters.max_time_in_seconds=budget;solve.parameters.random_seed=0
    stat=solve.solve(prob)
    if stat==cp_model.INFEASIBLE:return None,'infeasible',None
    if stat not in (cp_model.OPTIMAL,cp_model.FEASIBLE):return None,'unknown',None
    proof=dict(match=[[i,j]for (i,j),t in z.items()if solve.value(t)],res_a=[solve.value(t)for t in a],res_b=[solve.value(t)for t in b])
    cost=int(round(solve.objective_value));lb=int(round(solve.best_objective_bound))
    return (cost if stat==cp_model.OPTIMAL else None),[lb,cost],proof

def independent(A,q,abstract=False,budget=4):
    T=A[:-1];k=len(T);N=int(A.sum());s=A.sum(0).tolist();r=T.sum(1).tolist()
    old=(2*T>np.maximum(s,np.array(r)[:,None])).any(1)
    G=compatible(A)[:-1]
    prob=cp_model.CpModel()
    v=lambda b:prob.new_int_var(0,int(b),'')
    z={(i,j):prob.new_bool_var('')for i in range(k)for j in range(k)if G[i,j]}
    a=[prob.new_int_var(t//2+1,t,'')for t in s]
    L=[v(2*t-1)for t in s]
    b=[v(t)for t in r]
    prob.add(sum(L)==N)
    # Each matched row draws its outside members ONLY from cells not reserved by the source.
    if not abstract:
        p={(i,j):v(A[i,j])for i in range(k+1)for j in range(k)if A[i,j]}
        for j in range(k):prob.add(a[j]==sum(t for (row,col),t in p.items()if col==j))
    prob.add(sum(z.values())==int(q))
    for i in range(k):
        row=sum(t for (row,col),t in z.items()if row==i)
        prob.add(row<=1)
        if old[i]:prob.add(row==1)
        prob.add(b[i]>=(r[i]//2+1)*row)
        prob.add(b[i]<=r[i]*row)
        if not abstract:
            used=sum(t for (row,col),t in p.items()if row==i)
            own=sum(int(T[i,col])*t for (row,col),t in z.items()if row==i)
            prob.add(b[i]<=r[i]-used+own)
    for j in range(k):
        prob.add(L[j]>=a[j]);prob.add(L[j]<2*a[j])
        prob.add(sum(t for (row,col),t in z.items()if col==j)<=1)
        inc=[];diff=[];depart=[]
        for (i,col),flag in z.items():
            if col!=j:continue
            t=int(T[i,j])
            if not abstract:prob.add(p[i,j]==t).only_enforce_if(flag)
            prob.add(a[j]>=t).only_enforce_if(flag)
            prob.add(b[i]>=t).only_enforce_if(flag)
            prob.add(L[j]>=a[j]+b[i]-t).only_enforce_if(flag)
            prob.add(L[j]<2*b[i]).only_enforce_if(flag)
            lower=max(0,r[i]//2+1-t)
            inc.append(lower*flag);diff.append(max(lower,s[j]-2*t+1)*flag);depart.append(max(0,s[j]+1-t-r[i])*flag)
        prob.add(L[j]-a[j]>=sum(inc));prob.add(s[j]+L[j]-2*a[j]>=sum(diff));prob.add(s[j]-a[j]>=sum(depart))
    prob.minimize(N-sum(a))
    solve=cp_model.CpSolver();solve.parameters.num_search_workers=1
    solve.parameters.max_time_in_seconds=budget;solve.parameters.random_seed=0
    stat=solve.solve(prob)
    if stat==cp_model.INFEASIBLE:return None,'infeasible',None
    if stat not in (cp_model.OPTIMAL,cp_model.FEASIBLE):return None,'unknown',None
    proof=dict(match=[[i,j]for (i,j),t in z.items()if solve.value(t)],res_a=[solve.value(t)for t in a],res_b=[solve.value(t)for t in b])
    cost=int(round(solve.objective_value));lb=int(round(solve.best_objective_bound))
    if not abstract:
        covered,moved=check_witness(A,proof);assert covered>=q and moved<=cost
        if stat==cp_model.OPTIMAL:assert moved==cost
    return (cost if stat==cp_model.OPTIMAL else None),[lb,cost],proof

def assignment_lb(A):
    """Lower bound for the cost of gaining >=1 with all previously hit rows retained, None means impossible."""
    s=A.sum(0);r=A[:-1].sum(1);T=A[:-1]
    old=(2*T>np.maximum(s,r[:,None])).any(1);G=compatible(A)[:-1]
    incoming=(r[:,None]//2+1-T).clip(0)
    outgoing=(s-T-r[:,None]+1).clip(0)
    diff=np.maximum(incoming,s-2*T+1)
    vals=[]
    for i in np.flatnonzero(~old):
        rows=np.r_[np.flatnonzero(old),i]
        def best(weights):
            u,v=linear_sum_assignment(np.where(G[rows],weights[rows],A.sum()*4+1))
            return int(weights[rows[u],v].sum())if G[rows[u],v].all() else None
        a=best(incoming)
        if a is not None:vals.append(max(a,best(outgoing),(best(diff)+1)//2))
    return min(vals,default=None)

def stronger(A,target):
    T=A[:-1];k=len(T);s=A.sum(0);r=T.sum(1)
    G=compatible(A)[:-1];required=(2*T>np.maximum(s,r[:,None])).any(1)
    L=(r[:,None]//2+1-T).clip(0);U=(s-T-r[:,None]+1).clip(0)
    W=np.maximum(L,s+1-2*T)
    big=10*int(A.sum())+1
    def work(cost,edges):
        C=np.full((2*k-target,)*2,big,dtype='i8')
        C[:k,:k]=np.where(edges,cost,big);C[k:,:k]=0;C[np.flatnonzero(~required),k:]=0
        i,j=linear_sum_assignment(C)
        return int(C[i,j].sum())
    a=work(L,G);b=work(U,G);c=work(W,G)
    assert max(a,b,c)<big
    steps=np.unique(W[G]);l=-1;h=len(steps)-1
    while h-l>1:
        mid=(l+h)//2
        if work(W,G&(W<=steps[mid]))<big:h=mid
        else:l=mid
    # The original one-add estimate minimises over the extra row AFTER taking
    # three bounds. Each larger feasible matching must cover some extra row too.

    return max(assignment_lb(A),a,b,(c+1)//2),int(steps[h])

def curve(A,target,relax=False,budget=4):
    mode="minimum";hold=True
    assert mode in ('maximum','minimum')
    least=mode=='minimum'
    k=A.shape[1];r=A[:-1].sum(1);s=A.sum(0);N=A.sum()
    assert (r>0).all()and(s>0).all()
    hit=(2*A[:-1]>np.maximum(r[:,None],s[None,:]))
    start=int(hit.sum())
    G=A[:-1]>np.maximum(s[None,:]//2+1-r[:,None],r[:,None]//2+1-s[None,:]).clip(0)
    upper=match(G)
    I=[];J=[];V=[];L=[];H=[];C=[];D=[];B=[]
    def var(bound,integer=False,c=0):
        C.append(c);D.append(int(integer));B.append(int(bound));return len(C)-1
    def add(terms,l=0,h=np.inf):
        for u,c in terms:
            if c!=0:I.append(len(L));J.append(u);V.append(c)
        L.append(l);H.append(h)
    a=[var(v,True,-1 if least else 0)for v in s];b=[var(v,True)for v in r];size=[var(2*v-1)for v in s]
    parts={(i,j):var(1,True,0 if least else -1)for i,j in zip(*np.nonzero(G))}
    cols=[[] for _ in s];targets=[[]for _ in r]
    for (i,j),z in parts.items():
        t=A[i,j];g=var(r[i]);targets[i].append((g,1))
        add([(g,1),(z,-r[i])],-np.inf,0)
        add([(g,1),(z,-max(t,r[i]//2+1,s[j]//2+2-t))],0,np.inf)
        cols[j].append((g,t,z))
    for i in range(k):add([(b[i],-1)]+targets[i],0,0)
    for j in range(k):
        add([(size[j],1),(a[j],-1)]+[u for g,t,z in cols[j] for u in [(g,-1),(z,t)]])
        add([(size[j],1)]+[u for g,t,z in cols[j] for u in [(g,-2),(z,2*s[j])]],-np.inf,2*s[j]-1)
        add([(a[j],1)]+[u for g,t,z in cols[j] for u in [(g,-1),(z,s[j]-t+1)]],-np.inf,s[j])
    for (i,j),z in parts.items():
        d=A[i,j]
        add([(size[j],1),(b[i],-2),(z,2*s[j])],-np.inf,2*s[j]-1)
        add([(size[j],1),(a[j],-1),(b[i],-1),(z,d-r[i])],-r[i])
        add([(a[j],1),(z,-d)],0,np.inf)
        add([(b[i],1),(z,-d)],0,np.inf)
    if not relax:
        P=[[]for _ in s];Q=[[]for _ in r]
        for i,j in zip(*np.nonzero(A)):
            d=A[i,j];p=var(d);P[j].append((p,1))
            if i==k:continue
            q=var(d);Q[i].append((q,1))
            add([(q,-1)]+[(z,d) for (row,col),z in parts.items() if row==i])
            if (i,j)in parts:
                z=parts[i,j]
                add([(p,1),(q,1),(z,-d)],-np.inf,d)
                add([(p,1),(z,-d)]);add([(q,1),(z,-d)])
            else:add([(p,1),(q,1)],0,d)
    for j in range(k):
        if not relax:add([(a[j],-1)]+P[j],0,0)
        add([(a[j],1)],s[j]//2+1)
        # Implied inequalities from every active location; also valid without cell constraints.
        inc=[];diff=[];depart=[]
        for (i,col),z in parts.items():
            if col!=j:continue
            l=max(0,r[i]//2+1-A[i,j])
            inc.append((z,-l));diff.append((z,-max(l,s[j]+1-2*A[i,j])))
            depart.append((z,-max(0,s[j]+1-A[i,j]-r[i])))
        add([(size[j],1),(a[j],-1)]+inc)
        add([(size[j],1),(a[j],-2)]+diff,-s[j])
        add([(a[j],-1)]+depart,-s[j])
        add([(size[j],1),(a[j],-1)])
        add([(a[j],2),(size[j],-1)],1)
        add([(t,1) for (h,v),t in parts.items() if j==v],0,1)
    add([(u,1)for u in size],N,N)
    for i in range(k):
        S=[t for (h,v),t in parts.items() if i==h]
        if not relax:add([(b[i],-1)]+Q[i],0,0)
        add([(u,1)for u in S],int(hold and hit[i].any()),1)
        add([(b[i],1)]+[(u,-(r[i]//2+1))for u in S])
        add([(b[i],-1)]+[(u,r[i])for u in S])
    add([(t,1)for t in parts.values()],target,upper)
    record=dict(lb=start,ub=upper,nvars=len(C),integral=sum(D),status='graph')
    assert start<target<=upper
    T=coo_matrix((V,(I,J)),shape=(len(L),len(C))).tocsc()
    sol=milp(C,integrality=D,bounds=Bounds(0,B),constraints=LinearConstraint(T,L,H),
             options=dict(time_limit=budget,node_limit=1000*budget,mip_rel_gap=0.,presolve=False))
    record.update(status='solver'+str(sol.status))
    witness={}
    record.update(original=start,local=upper,minimum=None)
    assert sol.status in [0,1,2],sol.message
    if sol.x is not None:
        v=np.rint(sol.x).astype('i8')
        pair={int(i):int(j)for (i,j),u in parts.items()if v[u]}
        if relax:
            return (int(N-v[a].sum()) if sol.status==0 else None),dict(status=int(sol.status))
        U=construct(A,pair,v[a],v[b])
        y=U.sum(1)
        verified=(2*y[:-1]>np.maximum(r[:,None],y.sum(0)[None,:]))
        assert all(verified[i,j] for i,j in pair.items())
        assert not hold or (verified.any(1)[hit.any(1)]).all()
        assert target<=hits(U)<=upper
        record.update(lb=hits(U))
        moved=int(N-U.sum(0).trace())
        if least and sol.status==0: assert moved==int(N-v[a].sum())
        record.update(moved=moved)
        if least and sol.status==0:record.update(minimum=moved)
        witness=dict(match=[[i,j]for i,j in pair.items()],res_a=v[a].tolist(),res_b=v[b].tolist())
    assert sol.status in (0,1)
    return record['minimum'],witness

def counts(A):
    clean=A[:-1]
    k=len(clean);r=clean.sum(1);s=A.sum(0)
    h=2*clean>np.maximum(r[:,None],s)
    return int(h.sum()),match(compatible(A)[:-1])

def extra_controls(A,q,full,strong,seconds,rounds):
    meta=dict(L1=None,L2=None,pair_cuts=0)
    if strong==full:
        return dict(meta,L1=full,L2=full,mode='sandwich')
    for sec in seconds:
        value,state,w=singleton(A,q,sec)
        if value is not None:break
    if value is None:return dict(meta,mode='singleton_open')
    lower=max(value,strong);assert lower<=full
    meta.update(L1=lower)
    if lower==full:return dict(meta,L2=full,mode='single_sandwich')
    cuts=set()
    for it in range(rounds):
        ticket=dict(w['match']);b=np.array(w['res_b']);T=A.copy()
        for i,j in ticket.items():
            b[i]-=A[i,j];T[i,j]=0
        e=A.sum(0)-w['res_a']
        bad={(int(i),int(j))for i,j in combinations(np.flatnonzero(b),2)
             if b[i]+b[j]>np.minimum(e,T[i]+T[j]).sum()}
        if not bad:
            # A signed residual cut is a witness for this relaxed solution, not a global gap.
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import maximum_flow,breadth_first_order
            k=len(b);net=np.zeros((2*k+2,2*k+2),dtype='i8')
            net[0,1:k+1]=b;net[1:k+1,k+1:2*k+1]=T[:-1];net[k+1:2*k+1,-1]=e
            mat=csr_matrix(net);flow=maximum_flow(mat,0,2*k+1)
            reachable=breadth_first_order(mat-flow.flow,0,directed=True,return_predecessors=False)
            rows=sorted(int(j-1) for j in reachable if 1<=j<=k)
            benefit=int(b[rows].sum());supply=int(np.minimum(e,T[rows].sum(0)).sum())
            assert len(rows)>=3 and benefit>supply
            return dict(meta,L2=lower,mode='pair_checked',certificate=dict(rows=rows,need=benefit,supply=supply,solution=w))
        assert not bad&cuts
        cuts.update(bad);meta['pair_cuts']=len(cuts)
        for sec in seconds:
            value,state,w=two(A,q,sorted(cuts),sec)
            if value is not None:break
        if value is None:break
        assert lower<=max(value,strong)<=full
        lower=max(value,strong)
        if lower==full:return dict(meta,L2=full,mode='pair_sandwich')
    return dict(meta,mode='pair_open',pair_lower=lower)

def cp(A,q,relax,seconds):
    for sec in seconds:
        v,b,w=independent(A,q,relax,sec)
        if v is not None or b=='infeasible':break
    return v,b,w

def one(A,q,plan):
    start=time.perf_counter()
    s=plan['solver_seconds']
    lo,btl=stronger(A,q)
    quota,limit,_=cp(A,q,True,s)
    assert limit!='infeasible'
    t=time.perf_counter()
    cost,bound,w=cp(A,q,False,s)
    assert bound!='infeasible'
    how='cp_sat'
    if cost is None:
        for sec in s:
            candidate,h=curve(A,q,False,sec)
            if candidate is not None:cost=candidate;w=h;how='highs';break
    if cost is not None:
        n,m=check_witness(A,w)
        assert n>=q and m==cost and cost>=max(lo,btl,quota or 0)
        if isinstance(bound,list):assert bound[0]<=cost<=bound[1]
    t2=time.perf_counter()
    lb=max(lo,btl,quota or 0, bound[0]if isinstance(bound,list)else 0,limit[0]if isinstance(limit,list)else 0)
    ub=bound[1]if isinstance(bound,list)else None
    if cost is not None:lb=ub=cost
    elif ub is not None:
        assert w is not None
        n,m=check_witness(A,w);assert n>=q and lb<=m<=ub
        ub=m
    if lb==ub and ub is not None and cost is None:cost=lb;how='bounds_match'
    l0=max(lo,btl,quota) if quota is not None else None
    return dict(target=q,assignment=lo,bottleneck=btl,quota=quota,L0=l0,quota_status=limit,
                exact=cost,lower=lb,upper=ub,proof=w,primary_bound=bound,
                solve=how if cost is not None else 'open',ctrl_s=t-start,exact_s=t2-t)

def profile(task):
    name,table0,folder=task;d=Path(folder)/name;A=np.array(table0,dtype='i8')
    d.mkdir(parents=True,exist_ok=True)
    f=d/'finished.json'
    if f.exists():
        info=read(f)
        require(info['T']==table0,'old table')
        return name,True
    import time
    start=time.perf_counter()
    j,u=counts(A)
    fp=d/'max.json'
    if not fp.exists():
        for sec in PLAN['solver_seconds']:
            rec,w=compact(A,True,sec,'maximum')
            if rec['lb']==rec['ub']:break
        assert j<=rec['lb']<=rec['ub']<=u and check_witness(A,w)[0]==rec['lb']
        # If the optimizer left a gap, try the alternative formulation at unresolved levels.
        l,r=int(rec['lb']),int(rec['ub'])
        while l<r:
            q=(l+r+1)//2;cost,bound,other=cp(A,q,False,PLAN['solver_seconds'])
            if bound=='infeasible':r=q-1
            elif other:
                n,_=check_witness(A,other);assert q<=n<=r
                l=n;w=other
            else:break
        save(fp,dict(T=table0,K=len(A)-1,j0=j,local=u,R_lb=l,R_ub=r,proof=w,original=rec,seconds=time.perf_counter()-start))
    info=read(fp)
    assert info['T']==table0 and check_witness(A,info['proof'])[0]==info['R_lb']
    last=0
    for q in range(j+1,info['R_lb']+1):
        path=d/f'q{q}.json'
        if not path.exists():save(path,one(A,q,PLAN))
        z=read(path)
        assert z['target']==q
        if z['exact']is not None:
            a,c=check_witness(A,z['proof']);assert a>=q and c==z['exact'] and c>=last
            last=c
    end=dict(mode='no_gain',L1=None,L2=None,seconds=0.)
    if info['R_lb']!=info['R_ub']:end['mode']='R_open'
    elif info['R_lb']>j:
        end['mode']='price_open'
        if z['exact']is not None and z['L0']is not None:
            tick=time.perf_counter()
            end=extra_controls(A,q,z['exact'],z['L0'],PLAN['solver_seconds'],PLAN['max_pair_rounds'])
            end['seconds']=time.perf_counter()-tick
    proc=psutil.Process().memory_info()
    save(f,dict(info,endpoint=end,worker_rss_mib=proc.rss/(1<<20),
                process_peak_mib=getattr(proc,'peak_wset',0)/(1<<20) or None,
                hashes={p.name:sha(p)for p in d.glob('*.json')}))
    return name,False
