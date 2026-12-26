"""Replay only the saved input to the KMU step, then evaluate after freezing.
Usage: python -B replay_centers.py PATH_TO_Semantic-Recoverability OUTPUT_FOLDER
"""
from pathlib import Path
import os,sys,csv,hashlib
from statistics import fmean
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from threadpoolctl import threadpool_limits
root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
out.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(root))
from src import alignment as inf, centers as ct, metrics as met
base=root/'data'
def dump(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def sha(x):
    return hashlib.sha256(np.asarray(x,dtype='<i8').tobytes()).hexdigest()
frozen=[]
with threadpool_limits(1):
    for t in ('cifar2','cifar3','cub2','cub3'):
        k=20 if t.startswith('cifar')else 40
        for b in range(6):
            seeds=[1000*b+s for s in (0,17,43,71,101)]
            with np.load(base/'banks'/f'B{b}_{t}.npz',allow_pickle=False) as z:
                ids=z['ids']
                for a in ('OmniAdapt','TSNE2'):
                    d={s:inf.canon(z[f'{a}_{s}']) for s in seeds}
                    for s in seeds:
                        p=d[s]
                        v=np.column_stack([p]+[inf.aligned(p,d[u],k)for u in seeds if u!=s])
                        X=np.eye(k)[v].reshape(len(p),-1)
                        ini=ct.warm(X,p,k)
                        warm=ini[2].astype(np.int64).copy()
                        fit,log=ct.relocate(X,ini,s)
                        kmu=inf.aligned(p,fit[2],k)
                        with np.load(base/'predictions'/f'B{b}_{t}_{a}_{s}.npz',allow_pickle=False)as arc:
                            assert np.array_equal(arc['ids'],ids)
                            assert np.array_equal(inf.canon(arc['P']),p)
                            assert np.array_equal(kmu,arc['KMU']),(t,b,a,s,'KMU mismatch')
                            full=arc['AllScale'].astype(np.int64)
                        frozen.append((t,k,b,a,s,ids,p,warm,kmu,full))
            print('archived match',t,b,len(frozen),flush=True)
assert len(frozen)==240
rows=[]
for t,k,b,a,s,ids,p,warm,kmu,full in frozen:
    with np.load(base/'evaluation'/f'{t}.npz',allow_pickle=False) as arc:
        assert np.array_equal(ids,arc['ids'])
        y=arc['y'].astype(np.int64)
    n=int((y<k).sum())
    r=dict(task=t,head=a,bank=b,seed=s,N=n)
    for m,q in zip(('P','Warm','KMU','AllScale'),(p,warm,kmu,full)):
        assert np.array_equal(np.unique(q),np.arange(k))
        r[m+'_hits']=met.match(y,q.astype(np.int64),k)[1]
        r[m+'_pct']=100*r[m+'_hits']/n
    mask=y<k
    r['Warm_ari']=adjusted_rand_score(y[mask],warm[mask])
    r['Warm_nmi']=normalized_mutual_info_score(y[mask],warm[mask],average_method='arithmetic')
    r['Warm_split'],r['Warm_merge']=met.errors(met.counts(y,warm,k))
    r['center_pp']=100*(r['KMU_hits']-r['Warm_hits'])/n
    r['joint_pp']=100*(r['AllScale_hits']-r['KMU_hits'])/n
    r['changed_partition']=int(not np.array_equal(inf.canon(kmu),inf.canon(warm)))
    r['warm_sha256']=sha(warm)
    r['KMU_sha256']=sha(kmu)
    rows.append(r)
dump('replay_by_start.csv',rows)
groups=[]
for a in ('OmniAdapt','TSNE2'):
    for t in ('cifar','cub'):
        block=[]
        for b in range(6):
            sub=[r for r in rows if r['head']==a and r['bank']==b and r['task'][:-1]==t]
            assert len(sub)==10 and sum(r['task']==t+'2' for r in sub)==5
            g=dict(dataset=t,head=a,bank=b)
            for m in ('P_pct','Warm_pct','KMU_pct','center_pp','AllScale_pct','joint_pp'):
                g[m]=fmean(z[m]for z in sub)
            g['changed_runs']=sum(z['changed_partition'] for z in sub)
            block.append(g)
        for g in block:
            g['min_center']=int(g['bank']!=0 and g['center_pp']==min(q['center_pp'] for q in block[1:]))
            g['max_joint']=int(g['bank']!=0 and g['joint_pp']==max(q['joint_pp'] for q in block[1:]))
            groups.append(g)
dump('replay_groups.csv',groups)
