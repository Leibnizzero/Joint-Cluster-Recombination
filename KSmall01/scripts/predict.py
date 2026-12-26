"""Three scales, no evaluation data. Same routine and solver as the paper; retain each feasible set."""
import os
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import sys,hashlib,json,time
import numpy as np
from threadpoolctl import threadpool_limits
R=Path(__file__).resolve().parents[1];P=R.parent
sys.path.insert(0,str(P/'Semantic-Recoverability'))
from src import alignment as inf,centers as ct,exchange as ex,joint as j,prefix as pr
modules=[inf,ct,ex,j,pr]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
seeds=[0,17,43,71,101]
arms=['OmniAdapt','TSNE2'];methods=['Joint','Size','AllScale']
def run(x,ids,D,arm,s,k):
    start=time.perf_counter(); n=len(x)
    p=D[arm,s];V=np.column_stack([p]+[inf.aligned(p,D[arm,u],k)for u in seeds if s!=u])
    X=np.eye(k)[V].reshape(n,-1)
    ini=ct.warm(X,p,k)
    b,ls=ct.relocate(X,ini,s);old=inf.aligned(p,b[2],k)
    v,t,w,inv=ex.compress(V,old);pool,_,info=ex.proposal(v,t,w,k)
    pool=pool.astype(np.int64)
    sums,O=j.parts(x,inv,w,k);C,prev,border,tags=j.library(w,v,pool,sums,k)
    base=prev[0];S=j.system(C,w,O,base);H=S['H']
    c=j.costs(C,w,S,sums,base)['Joint']
    sums2,ranks=pr.ranking(x,inv,w);M=int(O[0].sum())
    assert np.array_equal(sums2,sums) and np.array_equal(np.stack([np.bincount(z[:M],minlength=len(w))for z in ranks]),O)
    G,blind=pr.build_rows(C,w,base,ranks,M,H)
    check,B=pr.objective(C,w,base,O)
    assert np.array_equal(c,check) and np.array_equal(H,B)
    G['Joint']=H
    d=dict(ids=ids,KMU=old.astype('i2'),C=C.astype('u1'),w=w,base=base,inv=inv,cost=c)
    assert np.array_equal(old,C[:,base].argmax(1)[inv])
    logs={};setup=time.perf_counter()-start
    for m in methods:
        same=None
        if m!='Joint' and logs['Joint']['status']==0 and np.array_equal(H,G[m]):same=d['sel_Joint']
        z,sel,lg=pr.output(C,G[m],w,base,c,inv,15,same=same)
        assert z.shape==(n,) and np.array_equal(np.unique(z),np.arange(k))
        a=inf.aligned(old,z.astype(int),k)
        d[m]=(a if (old==a).sum()>(old==z).sum()else z).astype('i2')
        assert np.array_equal(inf.canon(d[m]),inf.canon(C[:,sel].argmax(1)[inv]))
        d['sel_'+m]=sel
        d['H_'+m]=G[m].astype('u1')
        logs[m]=lg
    for a,b in zip(methods,methods[1:]):
        assert j.valid(C,G[a],k,d['sel_'+b])
        if logs[a]['status']==0: assert logs[a]['value']>=logs[b]['value']
    return d,dict(arm=arm,seed=s,k=k,n=n,scale=M,blind=blind,setup=setup,wall=time.perf_counter()-start,solver=logs)
def unpack(z):
    return {(a,s):inf.canon(z[f'{a}_{s}'])for a in arms for s in seeds}
def check():
    root=P/'Semantic-Recoverability/data'
    with np.load(P/'Semantic-Recoverability-features/features/cub2.npz')as f,np.load(root/'banks/B0_cub2.npz')as b,np.load(root/'predictions/B0_cub2_OmniAdapt_0.npz')as ref:
        assert np.array_equal(f['ids'],b['ids']) and np.array_equal(f['ids'],ref['ids'])
        d,_=run(f['x'],f['ids'],unpack(b),'OmniAdapt',0,40)
        keys=['KMU',*methods,'C','cost','base','w','inv','sel_Joint','sel_Size','sel_AllScale']
        for key in keys:assert np.array_equal(d[key],ref[key]),key
        assert np.array_equal(d['H_AllScale'],ref['H'])
        print('CUB2 B0 archived arrays match:',keys,'H')
def validcode():
    return {Path(m.__file__).name:sha(m.__file__) for m in modules}|{'predict.py':sha(__file__)}
def part(name,ref):
    p=R/'input'/f'{name}.npz';q=R/'bank'/p.name
    log=q.with_suffix('.json')
    if not log.exists(): return False
    bmeta=json.loads(log.read_text());h=bmeta['sha']
    assert sha(p)==ref['input']==bmeta['input'] and h==sha(q)
    assert bmeta['script']==sha(R/'scripts/bank.py') and bmeta['upstream']==sha(P/'Semantic-Recoverability/src/upstream.py')
    with np.load(p)as f,np.load(q)as b:
        ids=f['ids'];x=f['x'];k=int(f['k'])
        assert np.array_equal(ids,b['ids']) and len(ids)==ref['n'] and k==ref['k']
        D=unpack(b)
    code=validcode()
    for arm in arms:
        for s in seeds:
            dest=R/'pred'/f'{name}_{arm}_{s}.npz';log=dest.with_suffix('.json')
            if log.exists():
                m=json.loads(log.read_text())
                assert m['sha']==sha(dest) and m['code']==code and m['bank']==h
                continue
            d,meta=run(x,ids,D,arm,s,k)
            np.savez_compressed(dest,**d)
            meta.update(sha=sha(dest),bank=h,code=code)
            log.write_text(json.dumps(meta,default=lambda x:x.item(),indent=1))
    return True
def main():
    if 'check' in sys.argv: check();return
    q=R/'checks/splits.json'
    split=json.loads(q.read_text('utf8'))
    assert split['plan']==sha(R/'PLAN.md')
    todo={k:v for ds in ('Cal','Flo')for k,v in split[ds]['tasks'].items()}
    for name,ref in todo.items():
        t=time.time()
        while not part(name,ref):
            if time.time()-t>240:raise RuntimeError('missing bank: '+name)
            time.sleep(3)
        print(name,'done',round(time.time()-t,2),flush=True)
    paths=[R/'PLAN.md',q,*sorted((R/'bank').glob('*')),*sorted((R/'pred').glob('*')),*sorted((R/'input').glob('*.npz'))]
    assert len(list((R/'pred').glob('*.npz')))==len(todo)*10==240
    stamp={p.relative_to(R).as_posix():sha(p)for p in paths}
    lock=R/'checks/frozen.json'
    if lock.exists():assert json.loads(lock.read_text())==stamp
    else:lock.write_text(json.dumps(stamp,indent=2))
    print('FROZEN',sha(lock))
if __name__=='__main__':
    with threadpool_limits(1):main()
