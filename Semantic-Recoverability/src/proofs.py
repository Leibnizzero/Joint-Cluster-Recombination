"""Reconstruct the interval table from solver trials. Only full costs are monotone in q."""
from .io_utils import DATA,read,rows,write_rows
import json, zipfile, collections
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import maximum_flow
from scipy.sparse import coo_matrix
D=DATA/'theory'
def compatible(T):
    l=T.sum(1)[:,None];r=T.sum(0)[None,:]
    gap=np.maximum(0,np.maximum(l//2+1-r,r//2+1-l))
    return T>gap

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

def reps(a):
    return set(np.flatnonzero((2*a[:-1]>np.maximum(a[:-1].sum(1)[:,None],a.sum(0))).any(1)))
def replay(A,q,m,w):
    # A maps reference class x original instance group (last row is background).
    T=A.copy();V=np.diag(A.sum(0));remaining=A.copy()
    for i,j,c,v in w['destinations']:
        assert j!=c and v>0
        remaining[i,j]-=v
        V[j,j]-=v;V[j,c]+=v;T[i,j]-=v;T[i,c]+=v
    assert remaining.min()>=0 and T.sum(0).min()>0 and np.array_equal(T.sum(0),V.sum(0))
    new=reps(T);lost=reps(A)-new
    I,J=linear_sum_assignment(V,maximize=True)
    unkept=V.shape[0]-int((2*V>np.maximum(V.sum(0),V.sum(1)[:,None])).sum())
    assert w['cost']==A.sum()-V[I,J].sum() and len(new)==w['cover']>=q
    assert sorted(lost)==w['lost_class'] and w['lost_id']==unkept
    assert (m=='dropClass'or not lost) and (m=='dropID'or unkept==0)
def check_relax(A,q,m,t):
    a=t['aux'];h,e,g=[np.array(a[v],int)for v in ('h','e','g')];match=dict(a['match'])
    k=len(h);T=A[:-1].copy();r=T.sum(1);s=A.sum(0)
    assert len(match)==len(set(match.values()))==q and reps(A)<=match.keys()
    assert h.min()>=0 and e.min()>=0 and g.min()>=0
    assert e.sum()==g.sum()==t['cost']<=t['B'] and (g+e<=e.sum()).all()
    assert (2*(s-e)>np.maximum(s,s-e+g)).all()
    ix=np.flatnonzero(h)
    assert set(ix)<=match.keys()
    ok=compatible(A)
    for i,j in match.items():
        n=T[i,j]
        assert ok[i,j] and 0<n<=s[j]-e[j] and h[i]<=g[j] and n+h[i]<=r[i]
        assert 2*(n+h[i])>max(r[i],s[j]-e[j]+g[j])
        T[i,j]=0
    assert (np.minimum(T,e).sum(1)>=h).all()
    # Check every two-row deficit, including the trial steps before a new cut.
    left,right=np.triu_indices(len(ix),1);u,v=ix[left],ix[right]
    bad=h[u]+h[v]>np.minimum(T[u]+T[v],e).sum(1)
    assert list(zip(u[bad],v[bad]))==list(map(tuple,t['bad']))
    if m in ('all','positive'):assert np.minimum(T[list(match)].sum(0),e).sum()>=h.sum()
    if m=='positive':assert np.minimum(T[ix].sum(0),e).sum()>=h.sum()
    return not t['bad']

def check_history():
    tables=read(D/'tables.json')
    audit_rows=rows(D/'frontier.csv')
    claimed={(i['uid'],int(i['target'])):i for i in audit_rows}
    seen=0
    with zipfile.ZipFile(D/'historical_trials.zip')as z:
        for uid,d in tables.items():
            if d['task']=='air':continue
            meta=json.loads(z.read(uid+'/finished.json'))
            assert meta['T']==d['table']
            T=np.array(d['table'])
            assert check_witness(T,meta['proof'])[0]==meta['R_lb']
            for q in range(meta['j0']+1,meta['R_lb']+1):
                item=json.loads(z.read(uid+f'/q{q}.json'))
                a,n=check_witness(T,item['proof'])
                r=claimed[uid,q]
                assert a>=q and n==int(r['upper'])==item['upper']
                assert item['lower']==int(r['lower'])<=n
                assert (r['exact']=='NA')==(item['exact'] is None)
                seen+=1
    assert seen==len(claimed)==len(audit_rows)==1438
    print('Verified',seen,'historical upper witnesses.')
    budget=rows(D/'budget.csv')
    higher={r['uid']:r for r in rows(D/'aggregate25.csv')}
    assert len(budget)==126
    relaxed=set()
    for x in budget:
        uid=x['uid'];q=int(x['target']);B=int(x['budget5'])
        assert B==int(x['n'])//20 and q==int(x['R5_lb'])+1
        assert float(x['exact'])>B and float(claimed[uid,q]['exact'])==float(x['exact'])
        assert x['L2']!='NA' or max(float(x[m])for m in ('L0','L1') if x[m]!='NA')>B
        permits=x['L2']!='NA' and float(x['L2'])<=B
        if permits:
            relaxed.add(uid)
            r=higher[uid]
            assert B==int(r['B']) and q==int(r['q']) and float(x['L2'])==int(r['L2'])
            assert int(r['L2'])<=int(r['all'])<=int(r['positive'])<=int(r['full'])==float(x['exact'])
    assert set(higher)==relaxed
    print('Budget misses L2 / all / positive:',[sum(int(r[m])<=int(r['B'])for r in higher.values())for m in ['L2','all','positive']])

def audit(out,source=None):
    archived=source is None
    ts={t['uid']:t for t in read(D/'air_start/tables.json')}
    budget={r['uid']:r for r in rows(D/'air_boundary.csv')}
    quick={(a['uid'],int(a['q'])):a for a in rows(D/'air_early.csv')}
    curves={}
    flags=collections.Counter();witness=collections.Counter();times=collections.Counter()
    if archived:
        with zipfile.ZipFile(D/'air_trials.zip')as z:
            for n in z.namelist():
                uid,name=n.split('/')
                curves[uid,int(name[:-5])]=json.loads(z.read(n))
    else:
        for path in (source/'points').glob('*/*.json'):
            curves[path.parent.name,int(path.stem)]=read(path)
    assert len(curves)==394
    modes=['L2','all','positive','full']
    output=[];checkpoints=[];detail=[]
    for uid,x in ts.items():
        A=np.asarray(x['A'],int);assert A.shape==(51,50)and A.sum()==1998 and A[-1].sum()==333
        d=D/'air_start/costs'/uid;meta=read(d/'max.json');ini=meta['j'];top=meta['r'];B=meta['B'];b=budget[uid]
        assert B==99 and ini==len(reps(A)) and check_witness(A,meta['w'])[0]==top
        assert int(b['full_lo'])==int(b['full_hi'])
        assert {q for u,q in curves if u==uid}==set(range(ini+1,top+1))
        current=[]
        for q in range(ini+1,top+1):
            bundle=curves[uid,q];r=bundle['row'];logs=bundle['log']
            bd=int(b['full_lo'])+1==q;mid=q==ini+(50-ini+1)//2
            assert x['method']==r['method'] and r['seed']==x['seed'] and r['B']==B
            assert (r['mid'],r['boundary'])==(int(mid),int(bd))
            assert (mid or bd)==((uid,q)in quick)
            rec={k:r[k]for k in ('uid','method','seed','q','mid','boundary','B')}
            rec.update(j0=ini,R=top,R5=int(b['full_lo']))
            assert set(logs)==set(modes+(['dropClass','dropID']if (bd or mid)else []))
            for m,log in logs.items():
                l,h=r[m+'_lb'],r[m+'_ub']
                assert l<=h and (l if l==h else None)==r[m+'_exact']
                flags[m+'_raw_exact']+=l==h;flags[m+'_points']+=1;flags[m+'_reused']+=not log
                times[m]+=r[m+'_seconds']
                for t in log:
                    flags[m+'_'+t['status']]+=1
                    if t.get('w'):
                        replay(A,q,m,t['w']);witness[m]+=1
                    if m in modes[:-1] and t.get('aux'):
                        valid=check_relax(A,q,m,t);witness[m]+=int(valid)
                if bd:
                    if int(b[m+'_lo'])>=q:h=min(h,B)
                    if int(b[m+'_hi'])<q:l=max(l,B+1)
                if (uid,q) in quick:
                    old=quick[uid,q]
                    l=max(l,int(old[m+'_lb']));h=min(h,int(old[m+'_ub']))
                if m=='full':
                    src=d/f'q{q}.json'
                    old=read(src) if src.is_file() else {}
                    l=max(l,old.get('lower') or 0);h=min(h,old.get('upper') or 1998)
                    if old.get('proof'):
                        nn,cost=check_witness(A,old['proof']);assert nn>=q and cost<=old['upper']
                    if q<=int(b['full_lo']):h=min(h,B)
                    else:l=max(l,B+1)
                assert l<=h,(uid,q,m,l,h)
                rec[m+'_lb']=l;rec[m+'_ub']=h
            current.append(rec)
        # No monotonicity across q for dynamic aggregate relaxations.
        for prev,cur in zip(current,current[1:]):
            cur['full_lb']=max(cur['full_lb'],prev['full_lb'])
        for prev,cur in reversed(list(zip(current,current[1:]))):
            prev['full_ub']=min(prev['full_ub'],cur['full_ub'])
        for v in current:
            for a,b2 in zip(modes,modes[1:]):
                v[b2+'_lb']=max(v[b2+'_lb'],v[a+'_lb'])
            for a,b2 in reversed(list(zip(modes,modes[1:]))):
                v[a+'_ub']=min(v[a+'_ub'],v[b2+'_ub'])
            for m in modes+['dropClass','dropID']:
                if m+'_lb'not in v:continue
                if m.startswith('drop'):v[m+'_ub']=min(v[m+'_ub'],v['full_ub'])
                lo,hi=v[m+'_lb'],v[m+'_ub'];assert lo<=hi,(uid,v['q'],m)
                flags[m+'_closed']+=lo==hi
                v[m+'_exact']=lo if lo==hi else ''
                if m!='full':
                    low=max(0,v['full_lb']-hi);high=v['full_ub']-lo
                    assert high>=low
                    v[m+'_gap_min']=low;v[m+'_gap_max']=high
                    v[m+'_gap_pct_min']=low*100/1998;v[m+'_gap_pct_max']=high*100/1998
                    v[m+'_result']='strict' if low else 'equal' if high==0 else 'open'
                    v[m+'_budget']='miss'if hi<=B<v['full_lb'] else 'excluded' if lo>B else 'within' if v['full_ub']<=B else 'open'
            if v['mid'] or v['boundary']:checkpoints.append(dict(v))
            output.append({k:a for k,a in v.items()if not k.startswith('drop')})
        detail.append(dict(method=x['method'],seed=x['seed'],uid=uid,targets=len(current),
            closed=sum(i['full_ub']==i['full_lb']for i in current),strict_pos=sum(i['positive_result']=='strict' for i in current),
            equal_pos=sum(i['positive_result']=='equal'for i in current),open_pos=sum(i['positive_result']=='open'for i in current),
            next_pos=next(i['positive_budget']for i in current if i['boundary'])))

    for records,name in [(output,'aircraft_cost_intervals'),(checkpoints,'aircraft_key')]:
        if archived:
            ref={(a['uid'],int(a['q'])):a for a in rows(D/(name+'.csv'))}
            assert len(ref)==len(records)
            for record in records:
                for field,val in record.items():
                    assert str(val)==ref[record['uid'],record['q']][field], (name,field,val)
        write_rows(out/(name+'.csv'),records)
    write_rows(out/'air_summary.csv',detail)
    print('Aircraft: checked 394 targets. Witness counts',dict(witness))
    return output
