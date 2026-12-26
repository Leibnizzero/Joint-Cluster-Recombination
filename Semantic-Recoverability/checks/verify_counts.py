"""Offline independent recomputation of Tables 4 and 5. No raw images, IDs or fitting."""
from pathlib import Path
from collections import Counter, defaultdict
import csv,json,statistics as st
import numpy as np
from scipy.optimize import linear_sum_assignment
if not __debug__: raise RuntimeError('Use Python without -O.')
root=Path(__file__).resolve().parent

def majority(v):
    return 2*v>np.maximum(v.sum(1)[:,None],v.sum(0))
def acc(v):
    a=v[:-1]
    return 100*a[linear_sum_assignment(-a)].sum()/a.sum()
def summary(a,sign=''):
    return f'{st.mean(a):{sign}.3f} ± {st.stdev(a):.3f}'
def read(name):
    with (root/name).open(encoding='utf-8-sig')as f:return list(csv.reader(f))[1:]
def calc(bundle):
    x=Counter(); banks=defaultdict(list); examples=[]
    assert len(bundle)==50
    for task,head,h,s,k,registered,rows in bundle:
        v=np.zeros((k+1,k,k),dtype=np.int64)
        i,j,g,n=np.asarray(rows,dtype=int).T
        v[i,j,g]=n
        assert v.sum()==n.sum() and n.min()>0
        T,U,L=v.sum(2),v.sum(1),v.sum(0)
        assert L.sum(0).min()>0 and L.sum(1).min()>0
        orig=majority(T)[:-1];new=majority(U)[:-1]
        cont=majority(L);a=orig.any(1);b=new.any(1)
        assert cont[registered].any(1).all()
        x['total']+=int(a.sum()); x['added']+=int((~a&b).sum());x['lost']+=int((a&~b).sum())
        allc=cont.any(1).all();keep=bool((~a|b).all())
        x['all']+=int(allc);x['both']+=int(allc and keep)
        x['no_loss_plus']+=int(keep and b.sum()>a.sum())
        if allc and keep and b.sum()>a.sum():
            x['plus']+=1
            d=int(v.sum()-L[linear_sum_assignment(-L)].sum())
            assert d==int(v.sum()-L[cont].sum())
            examples.append((task,s,int(a.sum()),int(b.sum()),d))
        for i,j in zip(*orig.nonzero()):
            r=int(T[i].sum());old=int(T[i,j]);size=int(T[:,j].sum())
            if j not in registered:
                if not b[i] and not cont[j].any():x['lost_no_successor']+=1
                continue
            x['reg']+=1
            g=int(cont[j].argmax());u=int(size-L[j,g]);delta=int(U[i,g]-old);ds=int(U[:,g].sum()-size)
            if 2*(old-u)>max(r,size+ds):
                assert new[i,g];x['safe']+=1
            if delta>=0:
                assert (not b[i])==(ds-2*delta>=2*old-size)
            if b[i]:continue
            x['rlost']+=1
            x['no_out']+=int(v[i,j,g]==old)
            x['kept_whole']+=int(u==0)
            x['new_true']+=int(delta>0)
            if task=='cub2' and head=='OmniAdapt' and s==3043 and i==5:
                assert (r,old,size,old+delta,size+ds,u,T[-1,j],U[-1,g])==(20,20,30,20,43,0,10,23)
        banks[h].append((task,s,acc(T),acc(U)))
    scores=[]
    assert sorted(banks)==[1,2,3,4,5]
    for h,rr in sorted(banks.items()):
        assert len(rr)==10 and len({(a,b)for a,b,*_ in rr})==10
        assert set(int(a[-1])for a,*_ in rr)=={2,3}
        assert all(sorted(b-1000*h for a,b,*_ in rr if int(a[-1])==i)==[0,17,43,71,101]for i in [2,3])
        scores.append(np.mean(np.array([v[2:]for v in rr]),axis=0))
    left,right=np.array(scores).T;d=right-left
    v4=[summary(left),summary(right),summary(d,'+'),'/'.join(str(int(e.sum()))for e in (d>0,d==0,d<0)),f"{x['added']}/{x['lost']}"]
    v5=[f"{x['rlost']}/{x['reg']}",f"{x['lost']-x['rlost']}/{x['total']-x['reg']}",str(x['all']),str(x['both']),str(x['plus'])]
    return v4,v5,dict(x),examples
a=defaultdict(list)
for row in (root/'counts.jsonl').read_text('utf8').splitlines():
    t=json.loads(row);a[t[0][:-1],t[1]].append(t)
assert len(a)==4
for r,q in zip(read('表4_重建稳定性.csv'),read('表5_理论条件核验.csv'),strict=True):
    assert r[:2]==q[:2]
    left,right,more,witness=calc(a[('cifar' if r[0]=='CIFAR-100' else 'cub'),('OmniAdapt' if r[1]=='Omni' else 'TSNE2')])
    assert r[2:]==left,(r,left)
    assert q[2:]==right,(q,right)
    print('PASS',r[:2],left,right,more,witness)
print('Verified 200 outputs. No clustering or hyperparameter selection performed.')
