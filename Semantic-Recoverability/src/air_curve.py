"""The original Aircraft follow-up. Seed bounds are from the earlier budget runs."""
from .io_utils import read,save,DATA
from .recover import edge,represented,compatible,check,cp_model
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import maximum_flow
from scipy.sparse import coo_matrix
air=DATA/'theory/air_start'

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

def check_witness(A,proof,hold=True):
    if not proof:return int((2*A[:-1]>np.maximum(A.sum(0),A[:-1].sum(1)[:,None])).sum()),0
    T=construct(A,dict(proof['match']),np.array(proof['res_a']),np.array(proof['res_b']))
    old=(2*A[:-1]>np.maximum(A.sum(0),A[:-1].sum(1)[:,None])).any(1)
    u=T.sum(1)
    ht=(2*u[:-1]>np.maximum(A[:-1].sum(1)[:,None],u.sum(0))).any(1)
    assert (not hold or ht[old].all())and hits(T)==ht.sum()
    return int(ht.sum()),int(A.sum()-T.sum(0).trace())

def interval(x,m):
    folder=air/'budgets'/x['uid']
    t=[read(f)for f in folder.glob(m+'_*.json')]
    return max([x['j']]+[v['lower']for v in t]),min([x['local']]+[v['upper']for v in t])

def limits(x,m):
    t=dict(x,**read(air/'costs'/x['uid']/'max.json'));l,h=interval(t,m)
    if m!='full':l=max(l,interval(t,'full')[0])
    if m!='dropClass':h=min(h,t['r'])
    if m in ('L2','all','positive'):
        v=['L2','all','positive']
        for a in v[:v.index(m)]:h=min(h,interval(t,a)[1])
        for a in v[v.index(m)+1:]:l=max(l,interval(t,a)[0])
    if m=='full':
        for a in ['L2','all','positive','dropClass']:h=min(h,interval(t,a)[1])
    assert l<=h
    return int(l),int(h)

def band(x):
    l,h=limits(x,'full')
    for f in (air/'budgets'/x['uid']).glob('dropClass*.json'):
        for t in read(f)['trials']:
            if t.get('w')and not t['w']['lost_class']:l=max(l,t['w']['cover'])
    assert l<=h;return l,h

def current(x):
    modes=['L2','all','positive','full','dropClass','dropID']
    r=read(air/'costs'/x['uid']/'max.json')
    b={m:list(limits(x,m)) for m in modes[:-1]}
    b['dropID']=[r['j'],50]
    b['full'][0]=max(b['full'][0],band(x)[0])
    for f in (air/'fixed'/x['uid']).glob('*.json'):
        w=read(f);v=b[w['mode']]
        if w['decision']=='NO':v[1]=min(v[1],w['q']-1)
        if w['decision']=='YES':
            v[0]=max(v[0],w['q'])
            if w['mode']=='dropClass' and not w['trials'][-1]['w']['lost_class']:
                b['full'][0]=max(b['full'][0],w['q'])
    for f in (air/'budget_noid'/x['uid']).glob('*.json'):
        w=read(f);v=b['dropID']
        if w['lb']>r['B']:v[1]=min(v[1],w['q']-1)
        if w['ub']!=None and w['ub']<=r['B']:v[0]=max(v[0],w['q'])
    for left,right in [('L2','all'),('all','positive'),('positive','full'),('dropClass','full'),('dropID','full')]:
        b[right][1]=min(b[right][1],b[left][1])
    for left,right in [('L2','all'),('all','positive'),('positive','full'),('dropClass','full'),('dropID','full')][::-1]:
        b[left][0]=max(b[left][0],b[right][0])
    assert all(l<=h for l,h in b.values()),b
    return b

def cheapest(A,q):
    k=A.shape[1];cost=np.zeros((2*k-q,2*k-q),dtype=int)
    cost[k:,k:]=10**6
    cost[:k,:k]=np.maximum(A[:-1].sum(1)[:,None]//2+1-A[:-1],0)
    src,dst=linear_sum_assignment(cost)
    return int(cost[src,dst].sum())

def route(A,q,m,upper,sec,hard=False,workers=1):
    T=A[:-1];r=T.sum(1);s=A.sum(0);k=len(s);N=int(s.sum());ident=m!='dropID'
    st=time.perf_counter();model=cp_model.CpModel()
    def var(hi):return model.new_int_var(0,int(hi),'')
    def flag():return model.new_bool_var('')
    e=[var((v-1)//2 if ident else v) for v in s];h=[var(v) for v in r]
    out=[var(v-1) for v in s]if ident else None
    ok=compatible(A)[:-1] if ident else T>0
    old=represented(A);z={};d={};loss={};xx={}
    supply={(i,j):var(T[i,j]) for i,j in zip(*np.nonzero(T))}
    for i in range(k):
        if not ident:xx[i]=flag()
        R=int(r[i])
        for j in np.flatnonzero(ok[i]):
            ij=i,int(j);t=int(T[i,j]);n=int(s[j]);need=max(0,R//2+1-t)
            x=z[ij]=flag()
            g=d[ij]=var(R-t)
            model.add(g>=need*x);model.add(g<=(R-t)*x)
            model.add(g+e[j]>=max(need,n+1-2*t)*x)
            if ident:
                model.add(g>=(n//2+2-2*t)*x)
                model.add(out[j]>=g)
                model.add(out[j]-e[j]<=2*g+2*t-1-n).only_enforce_if(x)
            model.add(supply[ij]<=t*(1-x))
        row=[a for (l,j),a in z.items() if l==i];lst=[a for (l,j),a in d.items() if l==i]
        if not ident:
            row.append(xx[i]);dd=var(R);model.add(dd<=R*xx[i]);model.add(dd>=(R//2+1)*xx[i]);lst.append(dd)
        model.add(sum(row)<=1)
        if m!='dropClass'and i in old:model.add(sum(row)==1)
        model.add(sum(lst)==h[i]);model.add(h[i]==sum(a for (l,j),a in supply.items() if l==i))
        for (l,j),a in supply.items():
            if l==i:model.add(a<=int(T[i,j])*(sum(row)-z.get((i,j),0)))
    for j in range(k):
        col=[a for(i,l),a in z.items()if l==j];model.add(sum(col)<=1)
        n=int(s[j]);model.add(e[j]>=sum(a for(i,l),a in supply.items()if l==j))
        model.add(e[j]<=n-sum(int(T[i,l])*a for (i,l),a in z.items()if l==j))
        inbound=sum(a for (i,l),a in d.items()if l==j)
        model.add(e[j]+inbound>=sum(max(n+1-2*int(T[i,l]),int(r[i])//2+1-int(T[i,l]),0)*a for (i,l),a in z.items()if l==j))
        if ident:
            model.add(e[j]+out[j]<=n-1);model.add(out[j]>=inbound)
            model.add(out[j]<=sum(e)-e[j])
            model.add(out[j]-e[j]<=n-1+2*inbound-sum(2*(n-int(T[i,l]))*a for (i,l),a in z.items()if l==j))
    model.add(sum(z.values())+sum(xx.values())==q)
    if ident:model.add(sum(out)==sum(e))
    elif q==k:model.add(2*sum(h)+sum(2*int(T[i,j])*x for (i,j),x in z.items())>=N+k)
    if hard and not ident:
        # An assignment of the unpaired rows to distinct free columns with
        # s_j - e_j + 1 <= h_i exists iff the sorted thresholds admit it.
        for v in range(min(r)//2+1,max(r)+1):
            small=[];cols=[]
            for i in range(k):
                if v<r[i]//2+1:continue
                if r[i]<=v:small.append(xx[i]); continue
                x=flag();model.add(h[i]>=v+1).only_enforce_if([xx[i],x.Not()]);small.append(x)
            for j in range(k):
                col=sum(a for(i,l),a in z.items()if l==j)
                if s[j]<v:cols.append(1-col);continue
                x=flag();model.add(x+col<=1);model.add(e[j]>=int(s[j]+1-v)*x);cols.append(x)
            model.add(sum(cols)>=sum(small))
    test_class=hard and ident and m=='dropClass' and upper is not None and len(old)>0
    if test_class:
        # For strict improvement over a feasible Full optimum at least
        # one formerly represented row must be absent from the match.
        model.add(sum(a for (i,j),a in z.items() if i in old)<len(old))
        model.add(sum(e)<upper)
    elif upper is not None:model.add(sum(e)<=upper)
    model.minimize(sum(e))
    sol=cp_model.CpSolver();sol.parameters.num_search_workers=workers;sol.parameters.random_seed=0
    sol.parameters.max_time_in_seconds=sec;sol.parameters.linearization_level=2
    status=sol.solve(model)
    if status==cp_model.INFEASIBLE and test_class:
        return dict(lb=upper,ub=None,status='OPEN',w=None,seconds=time.perf_counter()-st,exclusion='no cheaper class-dropping solution')
    if status==cp_model.INFEASIBLE:assert upper is None
    ret=dict(lb=None if status==cp_model.INFEASIBLE else max(0,round(sol.best_objective_bound)),ub=None,status='INFEASIBLE' if status==cp_model.INFEASIBLE else 'OPEN',w=None,seconds=time.perf_counter()-st)
    if test_class:ret['lb']=min(upper,ret['lb'])
    if status not in [cp_model.OPTIMAL,cp_model.FEASIBLE]:return ret
    m0={i:j for (i,j),x in z.items() if sol.value(x)}
    extra=sorted((sol.value(h[i]),i) for i,x in xx.items()if sol.value(x))
    free=sorted((s[j]-sol.value(e[j])+1,j)for j in range(k) if j not in m0.values())
    ret['dummy']=extra
    if not all(g>=a for (g,i),(a,j) in zip(extra,free)):
        ret['hall']=False;return ret
    U=np.zeros((*A.shape,k),'i8')
    for j in range(k):U[:,j,j]=A[:,j]
    for (g,i),(a,j)in zip(extra,free):m0[i]=j
    for (i,j),a in supply.items():
        g=sol.value(a)
        if g:U[i,j,j]-=g;U[i,j,m0[i]]+=g
    rem=np.zeros_like(A)
    for j in range(k):
        need=sol.value(e[j])-sum(sol.value(a) for (i,l),a in supply.items()if l==j)
        for i in range(k+1):
            if m0.get(i)==j:continue
            n=min(need,U[i,j,j]);rem[i,j]=n;U[i,j,j]-=n;need-=n
        assert not need
    cap=2*(s-np.array([sol.value(a)for a in e]))-1 if ident else np.full(k,N)
    for i,j in m0.items():cap[j]=min(cap[j],2*U[i,:,j].sum()-1)
    room=cap-U.sum((0,1))
    assert room.min()>=0 and room.sum()>=rem.sum()
    for j in np.flatnonzero(U.sum((0,1))==0):
        if not rem.sum():return ret
        i,l=np.argwhere(rem>0)[0];rem[i,l]-=1;U[i,l,j]+=1;room[j]-=1
    for i,l in np.argwhere(rem>0):
        for j in np.flatnonzero(room):
            t=min(room[j],rem[i,l]);room[j]-=t;U[i,l,j]+=t;rem[i,l]-=t
            if not rem[i,l]:break
    w=check(A,U,q,m);assert ret['lb']<=w['cost']<=round(sol.objective_value)
    ret.update(w=w,ub=w['cost'],status='OPTIMAL' if ret['lb']==w['cost']else 'OPEN')
    return ret

def compute(params):
    x,q,seconds,workers,folder,is_key=params
    A=np.array(x['A']);lim=current(x);base=read(air/'costs'/x['uid']/'max.json')
    N=int(A.sum());B=N//20;old=air/'costs'/x['uid']/f'q{q}.json'
    cached=read(old)if old.exists()else {}
    p=folder/'points'/x['uid']/f'{q}.json'
    if p.exists():
        row=read(p)['row']
        assert row['uid']==x['uid'] and row['q']==q
        return row
    lower=cheapest(A,q);U=check_witness(A,base['w'])[1]
    v=dict(uid=x['uid'],method=x['method'],seed=x['seed'],q=q,mid=int(q==base['j']+(50-base['j']+1)//2),
           boundary=int(q==lim['full'][0]+1),B=B)
    logs={};cuts=set()
    if q==lim['full'][0]+1:
        for f in list((air/'budgets'/x['uid']).glob('*.json'))+list((air/'fixed'/x['uid']).glob('*.json')):
            for t in read(f)['trials']:cuts.update(map(tuple,t.get('bad',[])))
    for m in ['full','dropClass','dropID','L2','all','positive']:
        if not is_key and m in ['dropClass','dropID']:continue
        l=max(lower,100 if q>lim[m][1]else 0);h=min(U,99 if q<=lim[m][0]else N)
        if m=='full':
            l=max(l,cached.get('lower')or 0);h=min(h,cached.get('upper')or N)
        if m in ['all','positive']:l=max(l,v[('L2'if m=='all'else 'all')+'_lb'])
        if m=='dropID' or m=='dropClass':
            for f in (air/'budget_noid'/x['uid']).glob(f'q{q}_*.json') if m=='dropID' else []:
                t=read(f);l=max(l,t['lb']or 0);h=min(h,t['ub']or N)
        assert l<=h,(m,q,l,h)
        tic=time.perf_counter();tr=[]
        if l<h and m=='dropID':
            t=route(A,q,m,h,seconds,True,workers)
            tr.append(t);l=max(l,t['lb']or 0);h=min(h,t['ub']or N)
        else:
            for _ in range(51):
                rem=seconds-(time.perf_counter()-tic)
                if l==h or rem<=0:break
                t=edge(A,m,rem,cuts,0,None,h,q,workers=workers)
                tr.append(t)
                assert t['status']!='INFEASIBLE',(x['uid'],q,m,h)
                l=max(l,t.get('cost_lb')or 0)
                if t.get('bad'):
                    cuts.update(map(tuple,t['bad']))
                    continue
                if t.get('w'):h=min(h,t['w']['cost'])
                elif 'cost'in t:h=min(h,t['cost'])
                break
        assert l<=h,(q,m,l,h)
        if m=='full':U=h
        logs[m]=tr
        v[m+'_lb']=l;v[m+'_ub']=h;v[m+'_exact']=l if l==h else None
        v[m+'_seconds']=time.perf_counter()-tic
    if is_key:
        for m in ['dropClass','dropID']:
            v[m+'_witness_lost']=next((t['w']['lost_id']+len(t['w']['lost_class'])for t in logs[m] if t.get('w')and t['w']['cost']==v[m+'_ub']),None)
    save(p,dict(row=v,log=logs))
    return v
