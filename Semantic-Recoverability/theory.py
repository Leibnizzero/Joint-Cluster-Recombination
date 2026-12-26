"""Label-visible diagnostics only. Run separately from PyTorch/ONNX."""
import os,sys
if os.name=='nt':
    import ctypes
    ctypes.windll.kernel32.SetErrorMode(0x8003)
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[n]='1'
import argparse,itertools,tempfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from src.io_utils import Path,ROOT,DATA,read,save,rows,write_rows,sha
from src import air_curve as air
from src.recover import edge,solve,replay
from src.examples import example
from src.historical import profile,curve,independent,PLAN,counts
D=DATA/'theory'


def demo():
    pairs=[[[1,0,1],[1,1,1],[0,2,3]],[[1,1,0],[0,1,2],[1,1,3]]]
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    from scipy.optimize import linear_sum_assignment
    summary=[]
    for t,expected in zip(pairs,[3,2]):
        a=np.array(t+[[0]*3])
        c,y,x=a[:-1],*np.indices((3,3))
        ix=np.repeat(np.arange(9),c.ravel())
        u,v=y.ravel()[ix],x.ravel()[ix]
        s=[c[linear_sum_assignment(-c)].sum()/len(u),adjusted_rand_score(u,v),
           normalized_mutual_info_score(u,v),counts(a)[0]]
        summary.append(s)
        r=solve(a,3,'full',5)
        assert r['lb']==r['ub']==expected
        replay(a,3,'full',r['w'])
        print('Equal-metric example',s,'minimum edits',r['ub'])
    assert np.allclose(*summary)
    for b in [2,3]:
        a=example(b)
        k=a.shape[1]
        results=[]
        for m in ['full','L2','all','positive']:
            cuts=[] if m=='full' else list(itertools.combinations(range(k),2))
            z=edge(a,m,12,cap=int(a.sum()),must=k,cuts=cuts)
            assert z['status']=='OPTIMAL' and not z.get('bad')
            results.append(z['cost'])
        assert results==[3*b,2*b,2*b,2*b+1]
        assert independent(a,k,False,10)[0]==curve(a,k,False,10)[0]==3*b
        print('b',b,'full / L2 / all / positive',results)
    with tempfile.TemporaryDirectory()as d:
        profile(('tiny',example(2).tolist(),d))
        x=read(air.air/'tables.json')[0]
        print('Small Aircraft solver check',air.compute((x,4,3,1,Path(d),False))['full_exact'])
    print('PASS')


def recheck_boundaries(args,tables):
    # No archived cost limits or labels outside the given contingency table.
    import time
    results=[]
    for r in rows(D/'budget.csv'):
        uid=r['uid']
        if args.uid and args.uid!=uid:continue
        A=np.array(tables[uid]['table'])
        q=int(r['target']);B=int(A.sum())//20
        record=dict(uid=uid,q=q,B=B)
        cuts=set()
        for m in ['full','L2','all','positive']:
            tic=time.monotonic();lower=0;upper=None;log=[]
            while time.monotonic()-tic<args.seconds:
                s=max(.001,args.seconds-(time.monotonic()-tic))
                v=edge(A,m,s,cuts=cuts,cap=int(A.sum()),must=q,workers=args.workers)
                log.append(v)
                lower=max(lower,v.get('cost_lb',0))
                if v.get('bad'):
                    cuts.update(v['bad'])
                    continue
                upper=v['w']['cost'] if 'w' in v else v.get('cost')
                break
            assert upper is None or upper>=lower
            record.update({m+'_lower':lower,m+'_upper':upper,m+'_verdict':
                           'excluded' if lower>B else 'within' if upper is not None and upper<=B else 'open'})
            save(args.out/uid/(m+'.json'),log)
        print(record,flush=True)
        results.append(record)
    if not results:raise ValueError('Not an eligible historical boundary')
    write_rows(args.out/'budget_rerun.csv',results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['demo','history','air','solve','aggregate','boundaries'])
    p.add_argument('--out',type=Path)
    p.add_argument('--uid')
    p.add_argument('--q',type=int)
    p.add_argument('--seconds',type=int,default=90)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--scope',choices=['boundary','key','curve'],default='curve')
    p.add_argument('--trials',type=Path)
    a=p.parse_args()
    if a.action=='demo':return demo()
    if not a.out:p.error('--out required')
    assert min(a.workers,a.seconds,a.jobs)>0
    if a.action=='aggregate':
        from src.proofs import audit
        from src.evaluate import compare,aircraft
        a.out.mkdir(exist_ok=False,parents=True)
        x=audit(a.out,a.trials)
        print('Differences vs manuscript',compare(a.out,aircraft(x),6))
        return
    tables=read(D/'tables.json')
    if a.uid and a.uid not in tables:p.error('Unknown UID. See data/theory/tables.json.')
    if a.action=='boundaries':
        a.out.mkdir(exist_ok=False,parents=True)
        return recheck_boundaries(a,tables)
    if a.action=='solve':
        if not a.uid or not a.q:p.error('solve requires --uid and --q')
        A=np.array(tables[a.uid]['table'])
        if not 1<=a.q<=A.shape[1]:p.error('q outside 1..K')
        a.out.mkdir(exist_ok=False,parents=True)
        for m in ['full','dropClass','dropID']:
            z=solve(A,a.q,m,a.seconds,workers=a.workers)
            if z['w']:replay(A,a.q,m,z['w'])
            save(a.out/(m+'.json'),z)
            print(m,z['status'],z['lb'],z['ub'])
        return
    meta=dict(action=a.action,uid=a.uid,table=sha(D/'tables.json'),solver=sha(Path(__file__)),
              preset=PLAN if a.action=='history' else dict(scope=a.scope,seconds=a.seconds,workers=a.workers))
    if a.out.exists():
        assert read(a.out/'job.json')==meta,'Use a new output path'
    else:save(a.out/'job.json',meta)
    if a.action=='history':
        work=[(u,v['table'],a.out) for u,v in tables.items() if v['task']!='air' and (not a.uid or a.uid==u)]
        fn=profile
    else:
        work=[]
        for x in read(air.air/'tables.json'):
            uid=x['uid']
            assert tables[uid]['table']==x['A']
            if a.uid and uid!=a.uid:continue
            info=read(air.air/'costs'/uid/'max.json')
            j=info['j']
            boundary=air.current(x)['full'][0]+1
            for q in range(j+1,info['r']+1):
                key=q in (j+(50-j+1)//2,boundary)
                if (a.scope=='key' and not key) or (a.scope=='boundary' and q!=boundary):continue
                work.append((x,q,a.seconds,a.workers,a.out,key))
        work.sort(key=lambda x:(not x[-1],x[1]))
        fn=air.compute
    if not work:p.error('No matching targets')
    with ProcessPoolExecutor(max_workers=a.jobs)as executor:
        for i,z in enumerate(executor.map(fn,work),1):
            print(i,'/',len(work),z if fn==profile else (z['uid'],z['q'],z['full_lb'],z['full_ub']),flush=True)
    if fn==profile:
        result=[]
        for uid,T,path in work:
            z=read(path/uid/'finished.json')
            for q in range(z['j0']+1,z['R_lb']+1):
                r=read(path/uid/f'q{q}.json')
                result.append(dict(uid=uid,q=q,lower=r['lower'],upper=r['upper'],status=r['solve']))
        if result:write_rows(a.out/'new_frontier.csv',result)
    elif len(work)==394:
        from src.proofs import audit
        from src.evaluate import compare,aircraft
        table=audit(a.out,a.out)
        print('Differences vs manuscript',compare(a.out,aircraft(table),6))

if __name__=='__main__':main()
