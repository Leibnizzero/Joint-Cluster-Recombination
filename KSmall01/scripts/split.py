"""Task construction only. Evaluation classes are saved outside the model input."""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.io import loadmat
R=Path(__file__).resolve().parents[1];P=R.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')
def prepare(tag):
    if tag=='Cal':
        p=R/'raw/caltech_vectors.npz';labels=R/'holdout/caltech_classes.json'
        a=np.array([s[0]for s in json.loads(labels.read_text('utf8'))])
        classes=sorted(set(a)-{'Faces_easy','BACKGROUND_Google'})
        assert len(classes)==100
        y=np.array([classes.index(c)+1 if c in classes else -1 for c in a])
        assert sha(p)==json.loads((R/'raw/features_log.json').read_text())['hash']
    else:
        r=P/'论文写作材料/DINOv2_全候选间距_外部验证与拆并对照'
        p=r/'features_dml/features.npz';labels=r/'oxford_raw/imagelabels.mat'
        y=loadmat(labels)['labels'].ravel().astype(int)
        classes=['F%03d'%i for i in range(1,103)]
        assert hashlib.md5(labels.read_bytes()).hexdigest()=='e0620be6f572b9609742df49c70aed4d'
    with np.load(p)as f:
        X=f['x'].astype(float); ids=f['ids'].astype(int);pix=f['pixel_sha']
    X/=np.linalg.norm(X,axis=1)[:,None]
    assert X.shape==(len(y),768) and np.isfinite(X).all() and np.array_equal(ids,np.arange(1,len(y)+1))
    ok=np.zeros(len(y),bool);ok[np.unique(pix,return_index=True)[1]]=True
    rng=np.random.default_rng(37001)
    gs=np.array_split(rng.permutation(np.arange(1,len(classes)+1)),5)
    ss=[];dups=[];seen=set()
    for t,g in enumerate(gs):
        rows=rng.permutation(np.flatnonzero(np.isin(y,g)))
        if tag=='Flo':
            with np.load(P/f'KRecovery_v1/inputs/F{t}.npz')as f:
                assert np.array_equal(ids[rows],f['ids']) and np.allclose(X[rows],f['x'],rtol=0,atol=1e-14)
        dups+=ids[rows[~ok[rows]]].tolist()
        rows=rows[ok[rows]]
        assert not seen.intersection(pix[rows]);seen.update(pix[rows])
        assert len(set(y[rows]))==len(g) and not any(set(y[rows])&set(y[s]) for s in ss)
        ss.append(rows)
    rng=np.random.default_rng(0)
    support=np.concatenate([rng.choice(ss[0][y[ss[0]]==c],5,replace=False)for c in gs[0]])
    sy=np.repeat(np.arange(len(gs[0])),5)
    res=dict(cache=sha(p),labels=sha(labels),duplicates_removed=dups,n_support=len(sy),tasks={})
    for t in range(1,5):
        g=gs[t]; k=len(g); rows=ss[t]
        z=np.array([list(g).index(c)for c in y[rows]])
        assert np.min(np.bincount(z))>=10
        for mode in ('Natural','Stress0','Stress1'):
            thin=np.zeros(k,bool)
            if mode!='Natural':thin=np.arange(k)%2==int(mode[-1])
            use=np.ones(len(rows),bool)
            for v in np.flatnonzero(thin):use[np.flatnonzero(z==v)[10:]]=False
            ix=rows[use]; task=f'{tag}{t}_{mode}'
            assert not set(ix)&set(support)
            ip=R/'input'/f'{task}.npz'; hp=R/'holdout'/ip.name
            np.savez(ip,x=X[ix],ids=ids[ix],sx=X[support],sy=sy,sid=ids[support],k=k)
            np.savez(hp,ids=ids[ix],y=z[use],names=np.array(classes)[g-1],thin=thin,support_names=np.array(classes)[gs[0]-1])
            res['tasks'][task]=dict(k=k,n=len(ix),input=sha(ip),holdout=sha(hp))
            print(task,k,len(ix))
    return res
if __name__=='__main__':
    assert not (R/'checks/splits.json').exists()
    for f in ['input','checks','pred','holdout']:(R/f).mkdir(exist_ok=True)
    record=dict(plan=sha(R/'PLAN.md'),script=sha(Path(__file__)),Cal=prepare('Cal'),Flo=prepare('Flo'))
    save(R/'checks/splits.json',record)
