"""Independent check. For each recorded minimum, rule out a solution one image cheaper
with the assignment, capacity and class supply model, the supply inequalities and Appendix B.
For each Aircraft strict case validate the witness, the pair constraints and all single-source cuts.
"""
from pathlib import Path
import json,csv,sys,itertools
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
here=Path(__file__).resolve().parent
root=here.parent
if not (root/'Semantic-Recoverability').is_dir():root=Path.cwd()
src=root/'Semantic-Recoverability/data/theory'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def majority(x):return 2*x>np.maximum(x.sum(1)[:,None],x.sum(0))
def tau(n):return n//2+1
def verify_min(T,q,E):
    k=T.shape[1];r=T[:-1].sum(1);s=T.sum(0);old=majority(T)[:-1].any(1)
    assert q==old.sum()+1
    if E<=1:return E==1
    R=[];C=[];D=[];L=[];U=[];cap=[]
    def var(h):
        cap.append(int(h));return len(cap)-1
    def add(ts,l=-np.inf,u=np.inf):
        for idx,b in ts:
            R.append(len(L));C.append(idx);D.append(b)
        L.append(l);U.append(u)
    e=[var((v-1)//2) for v in s]
    g=[var(v-1) for v in s]
    add([(a,1)for a in e],u=E-1)
    add([(a,1)for a in e]+[(a,-1)for a in g],0,0)
    z={};need={};f={}
    for i,j in zip(*np.nonzero(T[:-1])):
        m=int(T[i,j]);a=int(s[j]);b=int(r[i])
        f[i,j]=var(m)
        if m<=max(0,tau(b)-a,tau(a)-b):continue
        z[i,j]=x=var(1)
        need[i,j]=v=var(b-m)
        add([(v,1),(x,-(b-m))],u=0)
        add([(v,1),(x,-max(0,tau(b)-m,tau(a)+1-2*m))],l=0)
        add([(e[j],1),(x,m)],u=a)
        add([(g[j],1),(e[j],-1),(v,-2),(x,2*(a-m))],u=a-1)
        add([(f[i,j],1),(x,m)],u=m)
        add([(e[j],1),(v,1),(x,-max(0,tau(b)-m,a+1-2*m))],l=0)
    add([(x,1)for x in z.values()],q,q)
    for i in range(k):
        add([(x,1) for(a,j),x in z.items()if a==i],int(old[i]),1)
        add([(x,1) for(a,j),x in need.items()if a==i]+[(x,-1) for(a,j),x in f.items()if a==i],0,0)
    for j in range(k):
        add([(x,1)for(i,b),x in z.items()if b==j],0,1)
        add([(g[j],1),(e[j],1)],u=int(s[j])-1)
        add([(g[j],1)]+[(x,-1)for(i,b),x in need.items()if b==j],l=0)
        add([(e[j],1)]+[(x,-1)for(i,b),x in f.items()if b==j],l=0)
    M=coo_matrix((D,(R,C)),shape=(len(L),len(cap))).tocsc()
    opt=milp(np.zeros(len(cap)),integrality=np.ones(len(cap)),bounds=Bounds(0,cap),
             constraints=LinearConstraint(M,L,U),options={'presolve':True,'time_limit':10.0,'mip_rel_gap':0})
    return opt.status==2
allw=read(here/'cost_witness.json')['cases']
assert len(allw)==100
for case in allw.values():
    A=np.array(case['table']); N=A.sum();k=len(A)-1
    w=case['proof'];E=case['minimum'];q=case['q']
    X=np.zeros((k+1,k,k),dtype='i8');X[:,np.arange(k),np.arange(k)]=A
    for i,j,g,t in w['transfers']:
        X[i,j,j]-=t;X[i,j,g]+=t
    assert X.min()>=0 and np.array_equal(X.sum(2),A)
    assert majority(X.sum(0)).diagonal().all() and N-X.sum(0).trace()==E
    J=majority(X.sum(1))[:-1].any(1)
    assert (majority(A)[:-1].any(1)<=J).all() and J.sum()>=q
    assert verify_min(A,q,E), (q,E)
print('PASS: 100 matched feasible witnesses, no cheaper solution (alternative formulation).')
ats={t['uid']:np.array(t['A'])for t in read(src/'air_start/tables.json')}
with (src/'aircraft_cost_intervals.csv').open(encoding='utf-8-sig') as f:
    bounds={r['uid']+'_'+r['q']:int(r['full_lb']) for r in csv.DictReader(f)}
proof=read(here/'source_witness.json')
assert len(proof)==200
for key,item in proof.items():
    uid,q=key.rsplit('_',1);A=ats[uid];T=A[:-1].copy();s=A.sum(0);r=T.sum(1);k=len(s);a=item['aux']
    h,e,g=[np.array(a[w],int)for w in ['h','e','g']]
    assert len(h)==len(e)==len(g)==k and min(h.min(),g.min(),e.min())>=0
    assert sum(e)==sum(g)==item['cost']<bounds[key]
    assert ((g+e)<=np.minimum(s-1,e.sum())).all() and (2*e<s).all()
    m=dict(a['match'])
    assert len(m)==len(set(m.values()))==int(q)
    assert set(np.flatnonzero(majority(A)[:-1].any(1)))<=set(m)
    assert set(np.flatnonzero(h))<=set(m)
    for i,j in m.items():
        t=T[i,j]
        assert t>max(0,tau(r[i])-s[j],tau(s[j])-r[i]) and t<=s[j]-e[j]
        assert max(0,tau(r[i])-t,tau(s[j])+1-2*t)<=h[i]<=min(s[j]-1,r[i]-t,g[j])
        assert g[j]-e[j]<=2*(t+h[i])-s[j]-1 and e[j]>=max(0,s[j]+1-r[i]-t)
        assert e[j]+h[i]>=max(0,tau(r[i])-t,s[j]+1-2*t)
        T[i,j]=0
    ix=np.flatnonzero(h);assert np.minimum(T[ix].sum(0),e).sum()>=h.sum()
    assert (np.minimum(T,e).sum(1)>=h).all()
    for i,j in itertools.combinations(ix,2):assert np.minimum(T[i]+T[j],e).sum()>=h[i]+h[j]
    for j in range(k):assert np.maximum(0,h-np.delete(T,j,axis=1).sum(1)).sum()<=e[j]
print('PASS: 200 archived witnesses including single-source, Appendix B relaxations and strict separation from the archived full lower bound.')
