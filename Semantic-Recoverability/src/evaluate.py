"""Score frozen results only. Background participates in purity, not ACC/ARI/NMI."""
import csv
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from .io_utils import (ROOT,DATA,STAGES,TASK,ARMS,BANKS,METHODS,predname,
                       read,save,checkseal,splits,load,write_rows,rows,sha)
from .metrics import match,counts,calc,canon,represented

THEORY=DATA/'theory'
SETS=('cifar','cub')


def labels(t):
    z=load(DATA/'evaluation'/(t+'.npz'))
    assert np.array_equal(z['ids'],splits(t)['ids'])
    y=z['y'].astype(np.int64)
    assert y.min()>=0 and y.max()<=TASK[t]['k']
    return y


def audit_tables():
    """The order of predicted columns carries no semantics."""
    def sortedcols(T):
        return sorted(map(tuple,T.T))
    tables=read(THEORY/'tables.json')
    units={}
    for t in TASK:
        y=labels(t)
        k=TASK[t]['k']
        a=load(DATA/('banks/B0_air.npz' if t=='air' else f'historical/{t}.npz'))
        assert np.array_equal(a.pop('ids'),splits(t)['ids'])
        seen=set()
        for uid,r in tables.items():
            if r['task']!=t:continue
            name=r['method']+('_'+str(r['seed']) if t=='air' else '')
            p=canon(a[name])
            assert sortedcols(counts(y,p,k))==sortedcols(np.array(r['table'])),uid
            assert p.tobytes() not in seen
            seen.add(p.tobytes())
        assert seen=={canon(v).tobytes() for v in a.values()},t
        units[t]=len(seen)
    assert sum(units.values())==169
    return units


def boundary(y,k,old,new,z):
    T,U=counts(y,old,k),counts(y,new,k)
    L=counts(old,new,k)[:-1]
    cont=represented(L)
    a,b=represented(T)[:-1],represented(U)[:-1]
    reg=z['H'][:,z['base']].sum(0)>0
    assert cont[reg].any(1).all()
    lost=a.any(1)&~b.any(1)
    rights=a[:,reg].any(1)
    allc=cont.any(1).all()
    both=allc and not lost.any()
    extra=both and b.sum()>a.sum()
    moves=len(y)-L[linear_sum_assignment(-L)].sum()
    if allc:assert moves==len(y)-L[cont].sum()
    out=dict(registered=int(rights.sum()),rlost=int((rights&lost).sum()),allc=int(allc),
             both=int(both),plus=int(extra),unlabelled_distance=int(moves))
    cert=whole=stable=0
    for i,j in zip(*a.nonzero()):
        if not reg[j]: continue
        g=cont[j].argmax()
        change=U[i,g]-T[i,j]
        ds=U[:,g].sum()-T[:,j].sum()
        left=T[:,j].sum()-L[j,g]
        if 2*(T[i,j]-left)>max(T[i].sum(),U[:,g].sum()):
            assert b[i,g]
            cert+=1
        if change>=0:assert bool(lost[i])==bool(ds-2*change>=2*T[i,j]-T[:,j].sum())
        if lost[i]:
            whole+=int(left==0)
            stable+=int(((y==i)&(old==j)&(new!=g)).sum()==0)
    return dict(out,sufficient=cert,whole=whole,no_exit=stable)


def check_columns(z,k):
    c,h,p,w,inv=z['C'],z['H'],z['base'],z['w'],z['inv']
    assert np.array_equal(w,np.bincount(inv))
    for name in ['KMU','AllScale','Move3','Joint','Size','CountG','Radius','Overlap','BalanceG']:
        sel=p if name=='KMU' else z['sel_'+name]
        assert len(sel)==k and (c[:,sel].sum(1)==1).all()
        if name in ('KMU','AllScale','Move3','CountG','BalanceG'):
            assert (h[:,sel].sum(1)==1).all()
        assert np.array_equal(canon(c[:,sel].argmax(1)[inv]),canon(z[name]))
    assert np.array_equal(c[:,p].argmax(1)[inv],z['KMU'])


def score(folder,tasks,banks):
    for t in tasks:
        y=labels(t)
        k=TASK[t]['k']
        ids=splits(t)['ids']
        if 0 in banks:
            p=DATA/'historical'/(t+'.npz') if folder==DATA/'predictions' else folder/(t+'_classical.npz')
            classical=load(p)
            assert np.array_equal(ids,classical['ids'])
        for bank in banks:
            for head in ARMS:
                for seed in BANKS[bank]:
                    z=load(folder/predname(t,bank,head,seed))
                    assert np.array_equal(ids,z['ids'])
                    check_columns(z,k)
                    old,new=z['KMU'].astype(int),z['AllScale'].astype(int)
                    rep0=represented(counts(y,old,k)).any(1)[:-1]
                    m,cc=match(y,old,k)
                    gold=np.r_[m,k][y]
                    extras=boundary(y,k,old,new,z)
                    modes=list(METHODS)
                    if head==ARMS[0] and bank==0:
                        for method in ['kmeans','spectral','mini','ward']:
                            if method=='ward' and seed!=0:continue
                            z[method]=classical[method+'_'+str(-1 if method=='ward' else seed)]
                            modes.append(method)
                    for method in modes:
                        d=z[method].astype(int)
                        assert np.array_equal(np.unique(d),np.arange(k))
                        detail=calc(y,d,k,old,rep0,gold==old,gold,cc,new)
                        if method in ['kmeans','spectral','mini','ward']:
                            for f in ['moved','fixed','damaged','rematch']:detail[f]=None
                        yield dict(task=t,bank=bank,head=head,seed=seed,method=method,
                                   **detail,**{key:(v if method=='AllScale' else None) for key,v in extras.items()})
        print('Scored',t,flush=True)


def aircraft(data=None):
    if data is None:data=rows(THEORY/'aircraft_cost_intervals.csv')
    assert len({(r['uid'],r['q'])for r in data})==len(data)==394
    totals=[]
    for mode in ['L2','all','positive']:
        c=np.zeros(6,int)
        for row in data:
            f,g,a,b,B=[int(row[i])for i in ('full_lb','full_ub',mode+'_lb',mode+'_ub','B')]
            assert f<=g and a<=b and a<=g
            c[0 if f>b else 1 if f==g==a==b else 2]+=1
            if int(row['boundary']):
                assert B<f
                c[3 if a>B else 4 if b<=B else 5]+=1
        assert c[3:].sum()==10
        totals.append(c.tolist())
    return totals


def tables(records,only_base=False):
    def sample(ds,m,h='OmniAdapt',b=0,s=''):
        rr=[r for r in records if r['method']==m and r['head']==h and r['task'].startswith(ds)
            and r['task'].endswith(s) and (r['bank']==b if b is not None else r['bank']!=0)]
        assert len(rr)==(5 if s else 10)*(5 if b is None else 1)
        return rr
    def vec(rr,k):return np.array([r[k]for r in rr])
    def pm(a,n):return f'{a.mean():.{n}f}±{a.std(ddof=1):.{n}f}'
    m1,m2,m3,m4,m5=[],[],[],[],[]
    for method,head in [('kmeans',ARMS[0]),('spectral',ARMS[0]),('KMU','TSNE2'),('AllScale','TSNE2')]+[
        (m,'OmniAdapt')for m in ['P','KMU','CellWardSplit','CellMSC','CellLloyd','CellSphere','AllScale']]:
        m1.append([f'{vec(sample(d,method,head),k).mean():.{n}f}'for d in SETS for k,n in [('acc',2),('ari',4),('nmi',4)]])
    for stage in ['2','3']:
        for method in ['KMU','AllScale']:
            r=[]
            for d in SETS:
                rr=sample(d,method,s=stage)
                r.extend([pm(vec(rr,'acc'),2)]+[f'{vec(rr,f).mean():,.1f}'for f in ['split','merge']])
            m2.append(r)
    for m in ['Radius','Overlap','BalanceG','CountG','Move3','Joint','AllScale']:
        r=[]
        for d in SETS:
            rr=sample(d,m)
            total=lambda f: int(vec(rr,f).sum())
            r.extend([f"{vec(rr,'acc').mean():.3f}",f"{100*total('kept')/total('old'):.2f}",
                      f"{total('added')} / {total('lost')}",total('equiv') if m!='AllScale' else '—'])
        m3.append(r)
    if only_base:return [m1,m2,m3]
    for h in ARMS:
        for d in SETS:
            a,b=[[vec(sample(d,m,h,i),'acc').mean()for i in range(1,6)]for m in ['KMU','AllScale']]
            delta=np.array(b)-a
            rr=sample(d,'AllScale',h,None)
            n=lambda f: int(vec(rr,f).sum())
            m4.append([pm(np.array(a),3),pm(np.array(b),3),('+' if delta.mean()>0 else '')+pm(delta,3),
                       '/'.join(str(x.sum())for x in [delta>0,delta==0,delta<0]),f"{n('added')}/{n('lost')}"])
            m5.append([f"{n('rlost')}/{n('registered')}",f"{n('lost')-n('rlost')}/{n('old')-n('registered')}",
                       n('allc'),n('both'),n('plus')])
    return [m1,m2,m3,m4,m5]


def compare(out,values,i):
    with (ROOT/'reference'/f'T{i}.csv').open(encoding='utf-8-sig') as f:
        ref=list(csv.reader(f))
    first=1 if i in [4,5] else 2
    names=2 if i in [4,5] else 1
    result=ref[:first]
    differences=[]
    for j,(r,d) in enumerate(zip(ref[first:],values,strict=True),first+1):
        result.append(r[:names]+d)
        for k,(x,y) in enumerate(zip(r[names:],d,strict=True),names+1):
            if x.replace(' ','')!=str(y).replace(' ',''):
                differences.append([i,j,k,x,y])
    write_rows(out/f'T{i}.csv',result)
    return differences


def supplementary(rec,out):
    """Same-weight averages and paired bank summaries, incl. negative controls."""
    groups=[]
    for d in SETS:
        for h in ARMS:
            for b in range(6):
                rr=[r for r in rec if r['task'].startswith(d) and r['bank']==b and r['head']==h]
                for m in METHODS:
                    z=[r for r in rr if r['method']==m]
                    if not z:continue
                    assert len(z)==10
                    row=dict(dataset=d,head=h,bank=b,method=m)
                    for key in ('acc','ari','nmi','rep','delta','split','merge'):
                        row[key]=float(np.mean([r[key]for r in z]))
                    for key in ('added','lost','old','kept','fixed','damaged','rematch','equiv','equal_full'):
                        row[key]=sum(r[key]for r in z)
                    row['retained_pct']=100*row['kept']/row['old'] if row['old'] else None
                    groups.append(row)
    write_rows(out/'per_bank.csv',groups)
    if len(groups)==len(SETS)*len(ARMS)*6*len(METHODS):
        extended=[]
        for d in SETS:
            for h in ARMS:
                for m in METHODS:
                    rr=[r for r in groups if r['dataset']==d and r['head']==h and r['method']==m and r['bank']>0]
                    assert len(rr)==5
                    r=dict(dataset=d,head=h,method=m)
                    for k in ['acc','ari','nmi','rep','delta','split','merge']:
                        values=[z[k]for z in rr]
                        r[k]=float(np.mean(values))
                        r[k+'_sd']=float(np.std(values,ddof=1))
                    for k in ['added','lost','old','kept','fixed','damaged','rematch','equiv','equal_full']:
                        r[k]=sum(z[k]for z in rr)
                    extended.append(r)
        write_rows(out/'all_controls_B1_B5.csv',extended)


def main(args):
    archived=args.action=='replay'
    folder=DATA/'predictions' if archived else args.predictions
    if archived:
        tasks,banks=STAGES,list(range(6))
    else:
        meta=checkseal(folder)
        assert meta['action']=='predict' and meta['protocol']==sha(ROOT/'configs/protocol.json')
        tasks,banks=meta['tasks'],meta['banks']
    out=args.out
    out.mkdir(exist_ok=False,parents=True)
    rec=list(score(folder,tasks,banks))
    write_rows(out/'per_start.csv',rec)
    diff=[]
    if set(tasks)==set(STAGES):
        supplementary(rec,out)
        for i,tab in enumerate(tables(rec,only_base=set(banks)!=set(range(6))) if 0 in banks else [],1):
            diff+=compare(out,tab,i)
    audit={}
    if archived:
        audit=audit_tables()
        from .proofs import audit as audit_proofs,check_history
        check_history()
        diff+=compare(out,aircraft(audit_proofs(out)),6)
    save(out/'audit.json',dict(source='archive' if archived else 'sealed rerun',rows=len(rec),
         tables_checked=6 if archived else ((5 if set(banks)==set(range(6)) else 3) if set(tasks)==set(STAGES) and 0 in banks else 0),
         differences=diff,partitions=audit))
    print('Rows',len(rec),'differences (table,row,column,expected,actual)',diff[:12])
    if archived and diff:raise RuntimeError('Archive did not reproduce manuscript cells')
