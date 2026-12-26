"""Read-only audit of frozen OmniAdapt predictions. Run from anywhere in project.
Python 3.12, NumPy 1.26.4, SciPy 1.13.1. Reuses the original compact MILP
without importing the unrelated CP-SAT backend. No clustering or model selection.
"""
from pathlib import Path
import csv,json,hashlib,ast
from statistics import mean,stdev
import numpy as np
from scipy.sparse.csgraph import maximum_flow
from scipy.optimize import linear_sum_assignment, milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from collections import Counter
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
if not (ROOT/'Semantic-Recoverability').is_dir():ROOT=Path.cwd()
repo=ROOT/'Semantic-Recoverability'
data=repo/'data'
paper=ROOT/'Semantic-Recoverability-validation'/'paper'
js=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def records(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,L):
    with (HERE/p).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(L[0]));writer.writeheader();writer.writerows(L)
def matrix(a,b,n,k):return np.bincount(a*k+b,minlength=n*k).reshape(n,k)
def majority(t):return 2*t>np.maximum(t.sum(1)[:,None],t.sum(0)[None,:])
def score(y,z,k):
    T=matrix(y,z,k+1,k)
    a=T[:-1];return int(a[linear_sum_assignment(-a)].sum()),majority(T).any(1)[:-1]
plan=js(repo/'configs/repeat.json')
assert plan['primary']=='OmniAdapt' and len(plan['banks'])==5
source=repo/'src/historical.py'
need={'match','hits','verify_flow','compact','construct'}
nodes=[f for f in ast.parse(source.read_text('utf8')).body if isinstance(f,ast.FunctionDef) and f.name in need]
assert {f.name for f in nodes}==need
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'))
# Equal metric counterexample (Appendix A): each needs one move for q=2.
for t in [[[1,0,1],[1,1,1],[0,2,3]],[[1,1,0],[0,1,2],[1,1,3]]]:
    assert compact(np.array(t+[[0]*3]),mode='minimum')[0]['minimum']==1
raw={(r['task'],int(r['bank']),int(r['seed'])):r for r in records(paper/'per_start.csv') if r['head']==plan['primary'] and r['method']=='AllScale' and r['bank']!='0'}
assert len(raw)==100
out=[];witness={};cache={};sha={str(source.name):digest(source)}
for key,r in sorted(raw.items()):
    t,b,seed=key
    k=plan['tasks'][t]['k']
    path=data/'predictions'/f'B{b}_{t}_OmniAdapt_{seed}.npz'
    label=data/'evaluation'/(t+'.npz')
    with np.load(label) as ef,np.load(path) as f,np.load(data/'splits'/(t+'.npz')) as spl:
        ids=ef['ids'];assert np.array_equal(ids,f['ids']) and np.array_equal(ids,spl['ids']) and len(np.unique(ids))==len(ids)
        y,p,z=(a.astype('i8') for a in [ef['y'],f['KMU'],f['AllScale']])
    sha[path.name]=digest(path);sha[label.name]=digest(label)
    h0,a=score(y,p,k);h1,c=score(y,z,k)
    assert r['old']==str(a.sum()) and r['rep']==str(c.sum()) and int(r['correct'])==h1
    assert abs((h1-h0)*100/(y<k).sum()-float(r['delta']))<1e-9
    A=matrix(y,p,k+1,k); L=matrix(p,z,k,k)
    move=int(len(y)-L[linear_sum_assignment(-L)].sum())
    allc=majority(L).any(1).all();ret=(a<=c).all();plus=allc and ret and c.sum()>a.sum()
    assert (move,allc,allc and ret,plus)==tuple(int(r[j]) for j in ['unlabelled_distance','allc','both','plus'])
    q=int(a.sum())+1
    sig=hashlib.sha256(A.tobytes()).hexdigest()
    if sig not in cache:
        if q>k:status,mn,proof='full_coverage',None,{}
        else:
            rec,proof=compact(A,hold=True,budget=4,mode='minimum')
            assert rec['original']==q-1
            status={'graph':'infeasible','solver2':'infeasible','solver0':'optimal','solver1':'open'}[rec['status']]
            mn=rec['minimum']
            if status=='optimal':
                pairs=dict(proof['match'])
                U=construct(A,pairs,np.array(proof['res_a']),np.array(proof['res_b']))
                assert np.array_equal(U.sum(2),A)
                assert majority(U.sum(0)).diagonal().all()
                J=majority(U.sum(1)).any(1)[:-1]
                assert (a<=J).all() and J.sum()>=q and len(y)-U.sum(0).trace()==mn
                proof['transfers']=[[int(i),int(j),int(g),int(U[i,j,g])]for i,j,g in zip(*np.nonzero(U)) if j!=g]
        cache[sig]=status,mn,proof
    status,mn,proof=cache[sig]
    if plus:
        assert c.sum()==q and status!='infeasible' and (mn is None or mn<=move)
    witness[sig]=dict(table=A.tolist(),q=q,status=status,minimum=mn,proof=proof)
    out.append(dict(task=t,bank=b,seed=seed,table_sha256=sig,N=len(y),old=int(a.sum()),target=q,final=int(c.sum()),
        lost=int((a&~c).sum()),added=int((c&~a).sum()),allc=int(allc),retain=int(ret),plus=int(plus),
        status=status,minimum=mn,moved=move,excess=move-mn if plus and mn is not None else None,
        correct_change=h1-h0,paired_pp=float(r['delta'])))
    if len(out)%25==0:print('audited',len(out),flush=True)
save('matched_cost.csv',out)
(HERE/'cost_witness.json').write_text(json.dumps(dict(sources=sha,cases=witness),ensure_ascii=False),encoding='utf8')
for ds in ['cifar','cub']:
    s=[r for r in out if r['task'].startswith(ds)]
    print(ds,Counter(r['status']for r in s),len(set(r['table_sha256']for r in s)))
    print('strict expansions',[(r['seed'],r['old'],r['target'],r['minimum'],r['moved'],r['correct_change']) for r in s if r['plus']])
    print('no loss and added class',sum(r['retain'] and r['added']>0 for r in s))
    print('enough moves by count',sum(r['status']=='optimal' and r['minimum']<=r['moved'] for r in s))
banks=records(paper/'per_bank.csv')
paired=[]
for head in sorted(set(r['head'] for r in banks)):
    for ds in ['cifar','cub']:
        grp=[r for r in banks if r['dataset']==ds and r['head']==head and r['bank']!='0']
        sub=[]
        for i in range(1,6):
            x,y=[next(r for r in grp if r['method']==m and r['bank']==str(i)) for m in ['KMU','AllScale']]
            diff=float(y['acc'])-float(x['acc'])
            assert abs(diff-float(y['delta']))<1e-9
            if head=='OmniAdapt':assert abs(diff-mean(r['paired_pp'] for r in out if r['task'].startswith(ds) and r['bank']==i))<1e-9
            sub.append(dict(dataset=ds,head=head,bank=i,initial_pct=x['acc'],final_pct=y['acc'],delta_pp=diff,
                            initial_coverage=x['rep'],final_coverage=y['rep'],added=y['added'],lost=y['lost']))
        best=max(sub,key=lambda r:r['delta_pp'])
        for r in sub:r['largest_delta']=int(r is best)
        print('max',best)
        paired+=sub
save('paired_runs.csv',paired)
